"""Experiment records and cross-experiment comparison.

Each finished experiment owns a record.json next to its config and metrics, so the registry is simply the set of
folders: nothing to keep in sync and no duplicate rows when something is re-run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.plots import bar_compare
from src.utils.common import write_json
from src.utils.config import load_saved_config, resolve
from src.utils.ids import canonical_hash, config_key, feature_tag, reduction_label, split_seed

def is_complete(exp_dir: Path) -> bool:
    return (exp_dir / "record.json").exists()


def make_record(exp_id: str, root: Path | None = None) -> dict:
    """One flat row per finished experiment, rebuilt from the files in its folder (config + metrics)."""
    d = (root or resolve("artifacts") / "experiments") / exp_id
    cfg = load_saved_config(d / "config.yaml")
    res = json.loads((d / "metrics.json").read_text())
    ops, g = res["operational"], lambda split, k: res.get(split, {}).get(k)
    unseen = res.get("unseen_per_dataset")
    return {"exp_id": exp_id, "config_key": config_key(cfg), "config_hash": canonical_hash(cfg), "model": cfg["model"],
            "seed": cfg["seed"], "split_seed": split_seed(cfg), "features": "+".join(cfg["features"]["groups"]),
            "reduction": reduction_label(cfg), "datasets": "+".join(cfg["datasets"]),
            "unseen": "+".join(cfg["unseen_datasets"]), "split_mode": cfg["data"]["split"]["mode"],
            "val_macro_f1": g("val", "macro_f1"), "test_macro_f1": g("test", "macro_f1"),
            "test_balanced_accuracy": g("test", "balanced_accuracy"), "test_accuracy": g("test", "accuracy"),
            "test_uar": g("test", "uar"), "test_mcc": g("test", "mcc"), "test_roc_auc": g("test", "roc_auc_ovr_macro"),
            "test_pr_auc": g("test", "pr_auc_macro"), "test_ece": g("test", "ece"),
            "test_macro_f1_ci_low": (g("test", "macro_f1_ci95") or [None, None])[0],
            "test_macro_f1_ci_high": (g("test", "macro_f1_ci95") or [None, None])[1],
            "unseen_macro_f1": float(np.mean(list(unseen.values()))) if unseen else None, **ops}


def load_registry(root: Path | None = None) -> pd.DataFrame:
    """All finished experiments: every artifacts/experiments/*/record.json (no separate log to drift out of sync)."""
    root = root or resolve("artifacts") / "experiments"
    rows = [json.loads(p.read_text()) for p in sorted(root.glob("*/record.json"))]
    if not rows:
        raise FileNotFoundError("No finished experiments yet. Run: python benchmark.py all")
    return pd.DataFrame(rows)


def load_profile() -> pd.DataFrame | None:
    path = resolve("reports") / "model_comparison" / "architecture_profile.csv"
    return pd.read_csv(path) if path.exists() else None


def pareto_front(df: pd.DataFrame, score: str, cost: str) -> pd.Series:
    """True for rows not dominated by any other row (higher score AND lower cost is better)."""
    flags = []
    for i, r in df.iterrows():
        dominated = ((df[score] >= r[score]) & (df[cost] <= r[cost]) & ((df[score] > r[score]) | (df[cost] < r[cost]))).any()
        flags.append(not dominated)
    return pd.Series(flags, index=df.index)


def pick_for_deployment(agg: pd.DataFrame) -> str:
    """Best mean validation macro-F1 (never the test set); returns the best-validation seed of that configuration."""
    ok = agg[(agg["split_mode"] != "random") & agg["val_macro_f1"].notna()]
    if ok.empty:
        raise ValueError("No speaker-independent experiment to select from")
    return ok.loc[ok["val_macro_f1"].idxmax(), "exp_id"]


def compare_experiments(out_dir: Path | None = None) -> pd.DataFrame:
    """One row per UNIQUE configuration (seeds averaged). Parameters and latency are architecture properties, so
    latency comes from the one-off architecture profile, not from each run."""
    from src.suites import suite_membership
    from src.utils.config import load_config
    out_dir = out_dir or resolve("reports") / "model_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_registry()
    metrics = ["val_macro_f1", "test_macro_f1", "test_balanced_accuracy", "test_accuracy", "unseen_macro_f1",
               "test_uar", "test_mcc", "test_roc_auc", "test_pr_auc", "test_ece"]
    cost = ["train_time_s", "time_to_best_s", "mean_epoch_s", "time_after_best_s", "best_epoch", "epochs_run", "n_params",
            "feat_dim_in", "feat_dim_out"]
    for col in metrics + cost:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    df = df.sort_values("val_macro_f1")      # so "last" = the best-validation seed of each configuration
    agg = df.groupby("config_key").agg(
        exp_id=("exp_id", "last"), model=("model", "first"), features=("features", "first"), reduction=("reduction", "first"),
        datasets=("datasets", "first"), unseen=("unseen", "first"), split_mode=("split_mode", "first"), runs=("seed", "nunique"),
        **{c: (c, "mean") for c in cost}, **{m: (m, "mean") for m in metrics}, **{m + "_std": (m, "std") for m in metrics}).reset_index()
    members = suite_membership(load_config())
    agg["suites"] = agg["config_key"].map(lambda k: ",".join(sorted({s for s, _ in members.get(k, [])})))
    agg["variant"] = agg["config_key"].map(lambda k: (members.get(k) or [("", k)])[0][1])
    fparams = load_config()["features"]["params"]
    agg["label"] = agg.apply(lambda r: " · ".join([r.model, feature_tag(r.features.split("+"), fparams)]
                                                  + ([r.reduction] if r.reduction != "none" else [])), axis=1)
    prof = load_profile()
    if prof is not None:
        agg = agg.merge(prof[["model", "latency_cpu_ms", "size_mb"]].rename(columns={"latency_cpu_ms": "latency_ms"}),
                        on="model", how="left")
    else:
        agg["latency_ms"] = np.nan
    agg["pareto_optimal"] = False       # not dominated on (test macro-F1 up, training time down)
    valid = agg.dropna(subset=["test_macro_f1", "train_time_s"])
    if len(valid):
        agg.loc[valid.index, "pareto_optimal"] = pareto_front(valid, "test_macro_f1", "train_time_s").values
    agg.to_csv(out_dir / "comparison_table.csv", index=False)

    picks: dict = {}
    if agg["val_macro_f1"].notna().any():
        picks["selection_for_deployment"] = pick_for_deployment(agg)
    if agg["test_macro_f1"].notna().any():
        picks["best_test_macro_f1"] = agg.loc[agg["test_macro_f1"].idxmax(), "config_key"]
    if agg["unseen_macro_f1"].notna().any():
        picks["best_unseen_dataset_macro_f1"] = agg.loc[agg["unseen_macro_f1"].idxmax(), "config_key"]
    if agg["latency_ms"].notna().any():
        picks["lowest_latency"] = agg.loc[agg["latency_ms"].idxmin(), "model"]
    write_json(picks, out_dir / "picks.json")

    if len(agg):
        bar_compare(agg, "label", "test_macro_f1", out_dir / "test_macro_f1.png", "Held-out-speaker test macro-F1",
                    err="test_macro_f1_std")
        bar_compare(agg, "label", "train_time_s", out_dir / "train_time_s.png", "Total training time (s)")
    return agg


def select_model(exp_id: str) -> Path:
    path = resolve("artifacts") / "selected_model.json"
    write_json({"exp_id": exp_id}, path)
    return path
