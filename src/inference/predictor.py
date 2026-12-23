"""Inference pipeline. Reuses the training code path (load_audio -> extract_sequence -> FeaturePipeline -> model)."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import librosa
import json

import numpy as np
import torch

from src.data.validation import validate_for_inference
from src.deployment import describe
from src.feature_engineering.extractors import column_names, extract_by_spec, extract_sequence
from src.models.architectures import build_model
from src.preprocessing.audio import standardize
from src.utils.common import read_json
from src.utils.config import load_saved_config, resolve


class Predictor:
    def __init__(self, exp_dir: Path, limits: dict, device: str = "cpu"):
        self.exp_dir = Path(exp_dir)
        self.cfg = load_saved_config(self.exp_dir / "config.yaml")          # EFFECTIVE training config
        self.meta = read_json(self.exp_dir / "model_meta.json")
        self.labels: list[str] = read_json(self.exp_dir / "labels.json")
        self.pipeline = joblib.load(self.exp_dir / "pipeline.joblib")
        self.limits = limits
        self.device = torch.device(device)
        self.model = build_model(self.cfg["models"], self.cfg["model"], self.meta["input_size"], len(self.labels))
        self.model.load_state_dict(torch.load(self.exp_dir / "best.pt", map_location=self.device, weights_only=True))
        self.model.to(self.device).eval()
        if self.pipeline.out_dim != self.meta["input_size"]:
            raise RuntimeError("Feature pipeline output does not match model input size (mismatched artifacts)")

    @classmethod
    def from_experiment(cls, exp_id: str, limits: dict, device: str = "cpu") -> "Predictor":
        exp_dir = resolve("artifacts") / "experiments" / exp_id
        if not exp_dir.exists():
            raise FileNotFoundError(f"Experiment not found: {exp_dir}")
        return cls(exp_dir, limits, device)

    def _windows(self, path: str | Path) -> list[np.ndarray]:
        """Short clips are handled exactly as in training; long ones are split into half-overlapping windows."""
        pp = self.cfg["preprocessing"]
        y, sr = librosa.load(str(path), sr=pp["sample_rate"], mono=True)
        if pp["trim_silence"]:
            y, _ = librosa.effects.trim(y, top_db=pp["trim_top_db"])
        size = int(round(sr * pp["duration"]["target_sec"]))
        no_trim = {**pp, "trim_silence": False}
        if len(y) <= size:
            return [standardize(y, no_trim)]
        starts = list(range(0, len(y) - size, size // 2)) + [len(y) - size]
        chunks = [y[s:s + size] for s in starts]
        rms = np.array([np.sqrt(np.mean(c ** 2)) for c in chunks])
        return [standardize(c, no_trim) for c, r in zip(chunks, rms) if r >= 0.1 * rms.max()]

    @torch.no_grad()
    def predict(self, path: str | Path) -> dict:
        t0 = time.perf_counter()
        validate_for_inference(path, self.limits)                           # raises InputValidationError
        pp = self.cfg["preprocessing"]
        seqs = [extract_sequence(w, pp["sample_rate"], self.cfg["features"]) for w in self._windows(path)]
        x = self.pipeline.transform(np.stack(seqs))
        t1 = time.perf_counter()
        logits = self.model(torch.from_numpy(x).to(self.device))
        proba = torch.softmax(logits, dim=1).mean(0).cpu().numpy()
        t2 = time.perf_counter()
        k = int(proba.argmax())
        return {"windows": len(seqs), "emotion": self.labels[k], "confidence": float(proba[k]),
                "probabilities": {l: float(p) for l, p in zip(self.labels, proba)},
                "latency_ms": {"preprocess_and_features": round((t1 - t0) * 1000, 2),
                               "model": round((t2 - t1) * 1000, 2), "total": round((t2 - t0) * 1000, 2)}}

    # ------------------------------------------------------------------ for the web app
    def _optional(self, name: str):
        path = self.exp_dir / name
        return read_json(path) if path.exists() else None

    def _profile_row(self) -> dict | None:
        import pandas as pd
        from src.utils.config import ROOT
        for p in (self.exp_dir / "architecture_profile.csv", ROOT / "reports" / "model_comparison" / "architecture_profile.csv"):
            if p.exists():
                df = pd.read_csv(p)
                df = df[df["model"] == self.cfg["model"]]
                return json.loads(df.iloc[0].to_json()) if len(df) else None
        return None

    def info(self) -> dict:
        """Architecture, features, coefficients, training settings and measured performance."""
        metrics, hist = self._optional("metrics.json"), self._optional("history.json")
        perf = None
        if metrics:
            pick = lambda m: {k: m.get(k) for k in ("n", "accuracy", "uar", "macro_f1", "macro_f1_ci95", "mcc", "roc_auc_ovr_macro", "ece")}
            perf = {"test": pick(metrics["test"]) if "test" in metrics else None,
                    "unseen": pick(metrics["unseen"]) if "unseen" in metrics else None,
                    "operational": metrics.get("operational"), "per_class": metrics.get("test", {}).get("per_class")}
        return {"experiment": self.cfg.get("exp_id"), "labels": self.labels,
                "architecture": describe.architecture(self.model, self.cfg, self.meta),
                "features": describe.features(self.cfg, self.meta, self._optional("reduction.json")),
                "performance": perf, "profile": self._profile_row(),
                "history": {k: hist[k] for k in ("train_loss", "val_loss", "val_macro_f1", "best_epoch", "epochs_run",
                                                 "train_time_sec", "time_to_best_sec", "mean_epoch_sec")
                            if k in hist} if hist else None}

    def explain(self, path: str | Path) -> dict:
        """Waveform envelope and feature heat-maps for the most energetic window of a clip."""
        pp, sr = self.cfg["preprocessing"], self.cfg["preprocessing"]["sample_rate"]
        wins = self._windows(path)
        y = max(wins, key=lambda w: float(np.mean(w ** 2)))
        bins = np.array_split(y, 400)
        items = []
        for spec, arr in extract_by_spec(y, sr, self.cfg["features"]):
            names = column_names(spec, arr.shape[1], self.cfg["features"]["params"])
            items.append((spec.label, describe.CATALOG[spec.name]["title"] + (f"  ({spec.label})" if spec.sliced else ""),
                          names, arr, spec.name not in ("mel", "chroma")))
        seq = extract_sequence(y, sr, self.cfg["features"])
        model_in = self.pipeline.transform(seq[None])[0]
        items.append(("model_input", "What the network receives (after scaling and reduction)",
                      [f"x{i}" for i in range(model_in.shape[1])], model_in, True))
        return {"seconds": pp["duration"]["target_sec"], "waveform_min": [float(b.min()) for b in bins],
                "waveform_max": [float(b.max()) for b in bins], "panels": describe.heat_panels(items)}
