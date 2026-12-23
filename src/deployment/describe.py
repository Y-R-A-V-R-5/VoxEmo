"""Human-readable description of a trained model, for the web app's Model and Features pages."""
from __future__ import annotations

import numpy as np
import torch.nn as nn

from src.feature_engineering.catalog import CATALOG  # noqa: F401  (re-exported for the predictor)
from src.feature_engineering.extractors import extract_by_spec
from src.feature_engineering.spec import specs_from_cfg

RNN_NAMES = {"rnn": "Simple RNN", "lstm": "LSTM", "gru": "GRU", "ligru": "Li-GRU"}


def _n(module: nn.Module | None) -> int:
    return sum(p.numel() for p in module.parameters()) if module is not None else 0


def architecture(model, cfg: dict, meta: dict) -> dict:
    p = {**cfg["models"].get("defaults", {}), **cfg["models"]["presets"][cfg["model"]]}
    pp, fp = cfg["preprocessing"], cfg["features"]
    frames = 1 + int(round(pp["sample_rate"] * pp["duration"]["target_sec"])) // fp["params"]["hop_length"]
    bi = p.get("bidirectional", False)
    rnn = ("Bidirectional " if bi else "") + RNN_NAMES[p["rnn_type"]]
    layers = [{"kind": "input", "title": "Input", "detail": f"{frames} frames × {meta['input_size']} features",
               "params": 0}]
    conv, cur = [], None
    if model.cnn is not None:
        for m in model.cnn:
            if isinstance(m, nn.Conv1d):
                cur = {"in": m.in_channels, "out": m.out_channels, "k": m.kernel_size[0], "params": 0, "pool": False}
                conv.append(cur)
            if cur is not None and isinstance(m, (nn.Conv1d, nn.BatchNorm1d)):
                cur["params"] += _n(m)
            if isinstance(m, nn.MaxPool1d):
                cur["pool"] = True
        for c in conv:
            layers.append({"kind": "cnn", "title": "1-D convolution block",
                           "detail": f"{c['in']} → {c['out']} channels, kernel {c['k']}, batch-norm, ReLU"
                                     + (", max-pool ×2 (halves the time axis)" if c["pool"] else ""),
                           "params": c["params"]})
    out_dim = p["hidden_size"] * (2 if bi else 1)
    layers.append({"kind": "rnn", "title": rnn,
                   "detail": f"{p['num_layers']} layer(s), {p['hidden_size']} hidden units"
                             + (f" per direction → {out_dim} outputs" if bi else ""), "params": _n(model.rnn)})
    pool = {"last": "final hidden state", "mean": "mean over time", "attention": "attention-weighted sum"}[p["pooling"]]
    layers.append({"kind": "pool", "title": "Pooling", "detail": pool, "params": _n(model.attn)})
    layers.append({"kind": "dropout", "title": "Dropout", "detail": f"p = {p['dropout']}", "params": 0})
    layers.append({"kind": "dense", "title": "Linear + softmax",
                   "detail": f"{out_dim} → {model.fc.out_features} emotions", "params": _n(model.fc)})
    family = ("CNN + " if conv else "") + rnn
    return {"preset": cfg["model"], "family": family, "layers": layers, "n_params": meta.get("n_params"),
            "hyperparameters": {"RNN cell": RNN_NAMES[p["rnn_type"]], "Bidirectional": "yes" if bi else "no",
                                "Layers": p["num_layers"], "Hidden size": p["hidden_size"], "Dropout": p["dropout"],
                                "Pooling": p["pooling"], "CNN channels": p.get("cnn_channels") or "none"},
            "training": {"Optimizer": cfg["training"]["optimizer"]["name"], "Learning rate": cfg["training"]["optimizer"]["lr"],
                         "Batch size": cfg["training"]["batch_size"], "Class weights": cfg["training"]["class_weights"],
                         "Early stopping": f"{cfg['training']['early_stopping']['monitor']}, patience {cfg['training']['early_stopping']['patience']}",
                         "Augmentation": "on" if cfg["training"].get("augment", {}).get("enabled") else "off"}}


def features(cfg: dict, meta: dict, reduction: dict | None) -> dict:
    fcfg, pp = cfg["features"], cfg["preprocessing"]
    p, sr = fcfg["params"], pp["sample_rate"]
    dummy = (np.random.default_rng(0).standard_normal(sr) * 0.1).astype(np.float32)
    used = []
    for spec, arr in extract_by_spec(dummy, sr, fcfg):
        info = CATALOG[spec.name]
        used.append({"label": spec.label, "family": spec.name, "title": info["title"], "short": info["short"],
                     "measures": info["measures"], "how": info["how"], "emotion": info["emotion"],
                     "sliced": spec.sliced, "start": spec.lo, "stop": spec.hi, "total": spec.n,
                     "dims": int(arr.shape[1]), "coefficient_note": info["coefficients"]})
    return {"used": used,
            "available": [{"family": k, **{f: v[f] for f in ("title", "short", "measures")}} for k, v in CATALOG.items()],
            "framing": {"sample_rate": sr, "clip_seconds": pp["duration"]["target_sec"], "n_fft": p["n_fft"],
                        "window_ms": round(1000 * p["n_fft"] / sr, 1), "hop": p["hop_length"],
                        "hop_ms": round(1000 * p["hop_length"] / sr, 1), "trim_silence": pp["trim_silence"],
                        "normalize": pp["normalize"]},
            "reduction": {"transform": fcfg["transform"],
                          "dim_in": (reduction or {}).get("dim_in", meta.get("feature_dim_in")),
                          "dim_after_filters": (reduction or {}).get("dim_after_filters"),
                          "dim_out": meta["input_size"], "dropped": (reduction or {}).get("dropped", [])}}


def heat_panels(items: list[tuple[str, str, list[str], np.ndarray, bool]], max_cols: int = 120) -> list[dict]:
    """(id, title, column names, (T, D) matrix, per_column_scaling) -> uint8 heat-map payloads."""
    panels = []
    for pid, title, names, M, per_col in items:
        M = np.asarray(M, dtype=np.float32)
        idx = np.linspace(0, len(M) - 1, min(len(M), max_cols)).astype(int)
        M = M[idx]
        if per_col:
            lo, hi = np.percentile(M, 2, axis=0), np.percentile(M, 98, axis=0)
        else:
            lo, hi = np.full(M.shape[1], np.percentile(M, 2)), np.full(M.shape[1], np.percentile(M, 98))
        scaled = np.clip((M - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
        panels.append({"id": pid, "title": title, "names": names, "frames": int(M.shape[0]), "dims": int(M.shape[1]),
                       "data": (scaled * 255).astype(np.uint8).ravel().tolist()})
    return panels
