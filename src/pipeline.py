"""Pipeline stages. execute.py only parses arguments and calls these functions."""
from __future__ import annotations

import time
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.analysis import dataset_report
from src.data.manifest import build_manifest, load_manifest
from src.data.splits import make_splits
from src.evaluation.compare import compare_experiments, is_complete, make_record, pick_for_deployment, select_model
from src.evaluation.metrics import bootstrap_ci, compute_metrics, grouped_metrics
from src.evaluation import plots
from src.feature_engineering.analysis import analyze_features
from src.feature_engineering.extractors import feature_families
from src.feature_engineering.store import load_or_extract
from src.feature_engineering.transforms import FeaturePipeline
from src.utils.ids import canonical_hash, config_key, experiment_id, split_seed
from src.utils.common import Timer, get_logger, read_json, set_seed, write_json
from src.utils.config import config_hash, load_saved_config, resolve, save_config, validate_config

log = get_logger("pipeline")


def exp_dir(exp_id: str) -> Path:
    return resolve("artifacts") / "experiments" / exp_id


def report_dir(kind: str, exp_id: str) -> Path:
    d = resolve("reports") / kind / exp_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- stage: manifest
def stage_manifest(cfg: dict) -> pd.DataFrame:
    full, usable = build_manifest(cfg)
    dataset_report(full, usable, resolve("reports") / "data_analysis")
    return usable


# ---------------------------------------------------------------- stage: features
def stage_features(cfg: dict):
    manifest = load_manifest(cfg)
    return manifest, *load_or_extract(cfg, manifest)


def _rows(index: pd.DataFrame, ids: pd.Series) -> np.ndarray:
    lookup = pd.Series(np.arange(len(index)), index=index["file_id"])
    return lookup.loc[ids].to_numpy()


# ---------------------------------------------------------------- stage: train
def resolve_experiment_id(cfg: dict) -> str:
    """Deterministic id. If the id is taken by a genuinely different configuration, a short hash is appended."""
    exp_id = experiment_id(cfg)
    saved = exp_dir(exp_id) / "config.yaml"
    if saved.exists() and canonical_hash(load_saved_config(saved)) != canonical_hash(cfg):
        exp_id += f"__{canonical_hash(cfg)[:5]}"
    return exp_id


def stage_train(cfg: dict, force: bool = False) -> str:
    from src.models.architectures import build_model, count_parameters
    from src.training.trainer import get_device, make_loader, train_model
    validate_config(cfg)
    exp_id = resolve_experiment_id(cfg)
    if is_complete(exp_dir(exp_id)) and not force:
        log.info("Reusing finished experiment %s", exp_id)
        return exp_id
    for d in (exp_dir(exp_id), *(resolve("reports") / k / exp_id for k in ("training", "evaluation", "feature_analysis"))):
        shutil.rmtree(d, ignore_errors=True)                   # unfinished or forced: start clean
    set_seed(cfg["seed"])
    manifest, X_all, index, names = stage_features(cfg)
    classes = sorted(cfg["data"]["label_set"])
    cls_idx = {c: i for i, c in enumerate(classes)}

    df = make_splits(manifest, cfg["datasets"], cfg["unseen_datasets"], cfg["data"]["split"], split_seed(cfg))
    df["y"] = df["emotion"].map(cls_idx)
    df["row"] = _rows(index, df["file_id"])

    out = exp_dir(exp_id)
    out.mkdir(parents=True)
    cfg["exp_id"], cfg["config_key"], cfg["config_hash"] = exp_id, config_key(cfg), canonical_hash(cfg)
    save_config(cfg, out / "config.yaml")
    df.drop(columns=["row"]).to_csv(out / "split.csv", index=False)
    write_json(classes, out / "labels.json")
    log.info("Experiment %s | datasets=%s unseen=%s features=%s model=%s", exp_id, cfg["datasets"],
             cfg["unseen_datasets"], cfg["features"]["groups"], cfg["model"])

    sp = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    X_tr, X_va = X_all[sp["train"]["row"].to_numpy()], X_all[sp["val"]["row"].to_numpy()]
    y_tr, y_va = sp["train"]["y"].to_numpy(), sp["val"]["y"].to_numpy()

    if not cfg.get("skip_analysis"):
        analyze_features(X_tr, y_tr, names, report_dir("feature_analysis", exp_id),
                         families=feature_families(cfg["features"], cfg["preprocessing"]["sample_rate"]))   # TRAIN data only
    fp = FeaturePipeline(cfg["features"]["transform"], cfg["seed"]).fit(X_tr, y_tr)  # TRAIN data only
    joblib.dump(fp, out / "pipeline.joblib")
    kept = fp.surviving(names)
    write_json({"specs": cfg["features"]["groups"], "dim_in": fp.in_dim, "dim_after_filters": len(kept),
                "dim_out": fp.out_dim, "pca": bool(cfg["features"]["transform"].get("pca_components")),
                "dropped": [n for n in names if n not in set(kept)]}, out / "reduction.json")
    Xtr_t, Xva_t = fp.transform(X_tr), fp.transform(X_va)
    log.info("Feature dim: %d -> %d", fp.in_dim, fp.out_dim)

    t = cfg["training"]
    device = get_device(t["device"])
    model = build_model(cfg["models"], cfg["model"], fp.out_dim, len(classes))
    n_params = count_parameters(model)
    log.info("Model %s: %s trainable parameters on %s", cfg["model"], f"{n_params:,}", device)
    tl = make_loader(Xtr_t, y_tr, t["batch_size"], True, cfg["seed"], t["num_workers"])
    vl = make_loader(Xva_t, y_va, t["batch_size"], False, cfg["seed"])
    hist = train_model(model, tl, vl, y_tr, len(classes), t, out / "best.pt", device)
    write_json(hist, out / "history.json")
    write_json({"input_size": fp.out_dim, "feature_dim_in": fp.in_dim, "num_classes": len(classes), "n_params": n_params,
                "ckpt_mb": round((out / "best.pt").stat().st_size / 1e6, 3)}, out / "model_meta.json")
    plots.history_plot(hist, report_dir("training", exp_id) / "training_curves.png", exp_id)
    return exp_id


# ---------------------------------------------------------------- stage: evaluate
def stage_evaluate(cfg_base: dict, exp_id: str, force: bool = False) -> dict:
    import torch
    from src.models.architectures import build_model
    from src.training.trainer import get_device, predict_proba
    out = exp_dir(exp_id)
    if is_complete(out) and not force:
        return read_json(out / "metrics.json")
    cfg = load_saved_config(out / "config.yaml")          # evaluate with the TRAINING-time config
    manifest = load_manifest(cfg)
    X_all, index, _ = load_or_extract(cfg, manifest)
    split = pd.read_csv(out / "split.csv")
    classes = read_json(out / "labels.json")
    meta = read_json(out / "model_meta.json")
    hist = read_json(out / "history.json")
    fp = joblib.load(out / "pipeline.joblib")
    device = get_device(cfg["training"]["device"])
    model = build_model(cfg["models"], cfg["model"], meta["input_size"], len(classes)).to(device)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))

    ev = cfg["evaluation"]
    split["row"] = _rows(index, split["file_id"])
    rep = report_dir("evaluation", exp_id)
    results: dict = {}
    probas: dict = {}
    for name in ("val", "test", "unseen"):
        part = split[split["split"] == name].reset_index(drop=True)
        if part.empty:
            continue
        proba = predict_proba(model, fp.transform(X_all[part["row"].to_numpy()]), device)
        y = part["y"].to_numpy().astype(int)
        m = compute_metrics(y, proba, classes, ev["ece_bins"], ev["top_k"])
        if name != "val":
            m["macro_f1_ci95"] = bootstrap_ci(y, proba, part["speaker_id"])
        results[name] = m
        probas[name] = (part, y, proba)
        plots.confusion_plot(m["confusion_matrix"], classes, rep / f"confusion_{name}.png", f"{exp_id[:40]} – {name}")
        plots.per_class_plot(m["per_class"], rep / f"per_class_{name}.png", f"Per-class scores – {name}")
        plots.calibration_plot(y, proba, rep / f"calibration_{name}.png", name)
        log.info("%-6s n=%d acc=%.3f bal_acc=%.3f macroF1=%.3f ECE=%.3f", name, m["n"], m["accuracy"],
                 m["balanced_accuracy"], m["macro_f1"], m["ece"])
        if name in ("test", "unseen"):
            grouped_metrics(part, y, proba, classes, "dataset").to_csv(rep / f"by_dataset_{name}.csv", index=False)
            if ev["per_speaker_metrics"]:
                grouped_metrics(part, y, proba, classes, "speaker_id").to_csv(rep / f"by_speaker_{name}.csv", index=False)

    unseen_f1 = np.nan
    if "unseen" in probas:
        part, y, proba = probas["unseen"]
        per_ds = grouped_metrics(part, y, proba, classes, "dataset")
        unseen_f1 = float(per_ds["macro_f1"].mean())            # unweighted mean over unseen datasets
        results["unseen_per_dataset"] = per_ds.set_index("dataset")["macro_f1"].to_dict()

    results["operational"] = {"n_params": meta["n_params"], "ckpt_mb": meta["ckpt_mb"], "train_time_s": hist["train_time_sec"],
                              "epochs_run": hist["epochs_run"], "best_epoch": hist["best_epoch"],
                              "time_to_best_s": hist.get("time_to_best_sec"), "mean_epoch_s": hist.get("mean_epoch_sec"),
                              "time_after_best_s": hist.get("time_after_best_sec"),
                              "feat_dim_in": meta.get("feature_dim_in"), "feat_dim_out": meta["input_size"]}
    write_json(results, out / "metrics.json")
    write_json(make_record(exp_id), out / "record.json")          # written last: its presence marks "finished"
    return results


def stage_profile(cfg: dict):
    """Parameters and latency per architecture, measured once on a fixed input (see src/evaluation/profile.py)."""
    from src.evaluation.profile import profile_architectures
    return profile_architectures(cfg)


# ---------------------------------------------------------------- stage: compare
def stage_compare() -> pd.DataFrame:
    agg = compare_experiments()
    exp_id = pick_for_deployment(agg)
    select_model(exp_id)
    log.info("Selected for deployment (validation macro-F1): %s", exp_id)
    return agg
