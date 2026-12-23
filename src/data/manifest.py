"""Build the unified, validated dataset manifest.

Outputs (data/metadata/):
  manifest_full.csv   every recognised file with a `status` (ok / label_excluded / corrupt / too_short / silent / duplicate)
  manifest.csv        only usable rows (status == ok)  <- the single source of truth for training
  quality_summary.csv per-dataset counts by status
  label_mapping.json  the mapping + label_set that produced this manifest (provenance)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data.adapters import discover
from src.data.validation import inspect_audio
from src.utils.common import get_logger, write_json
from src.utils.config import resolve

log = get_logger("manifest")


def map_label(dataset: str, raw: str, data_cfg: dict) -> str | None:
    common = data_cfg["label_mapping"].get(dataset, {}).get(raw)
    return common if common in data_cfg["label_set"] else None


def build_manifest(cfg: dict, enabled_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = cfg["data"]
    raw_root, meta_dir = resolve(d["raw_root"]), resolve(d["metadata_dir"])
    rows: list[dict] = []
    for ds, spec in d["datasets"].items():
        if enabled_only and not spec.get("enabled", True):
            log.info("Skipping disabled dataset %s", ds)
            continue
        recs = discover(ds, raw_root, spec["dir"], d.get("ravdess_vocal_channels"))
        log.info("%s: %d files discovered", ds, len(recs))
        rows += recs
    df = pd.DataFrame(rows)
    df["emotion"] = [map_label(r.dataset, r.raw_emotion, d) for r in df.itertuples()]
    df["status"] = np.where(df["emotion"].isna(), "label_excluded", "ok")

    # Inspect (decode) only files that are candidates for training.
    v = d["validation"]
    cand = df.index[df["status"] == "ok"]
    log.info("Inspecting %d audio files (decode, duration, silence, md5)...", len(cand))
    infos = Parallel(n_jobs=v["n_jobs"])(
        delayed(inspect_audio)(raw_root / df.at[i, "rel_path"], v["silence_peak_threshold"]) for i in cand)
    info_df = pd.DataFrame(infos, index=cand)
    for col in ["sample_rate", "duration", "channels", "peak", "md5", "error"]:
        df.loc[cand, col] = info_df[col]

    df.loc[df["error"].notna(), "status"] = "corrupt"
    ok = df["status"] == "ok"
    df.loc[ok & (df["duration"] < v["min_duration_sec"]), "status"] = "too_short"
    df.loc[(df["status"] == "ok") & (df["peak"] < v["silence_peak_threshold"]), "status"] = "silent"
    if v["drop_duplicates"]:
        ok = df["status"] == "ok"
        dup = df[ok].duplicated(subset="md5", keep="first")
        df.loc[dup[dup].index, "status"] = "duplicate"

    usable = df[df["status"] == "ok"].drop(columns=["error"]).reset_index(drop=True)
    summary = df.pivot_table(index="dataset", columns="status", values="file_id", aggfunc="count", fill_value=0)
    meta_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(meta_dir / "manifest_full.csv", index=False)
    usable.to_csv(meta_dir / "manifest.csv", index=False)
    summary.to_csv(meta_dir / "quality_summary.csv")
    write_json({"label_set": d["label_set"], "label_mapping": d["label_mapping"],
                "ravdess_vocal_channels": d.get("ravdess_vocal_channels")}, meta_dir / "label_mapping.json")
    log.info("Manifest: %d usable of %d recognised files\n%s", len(usable), len(df), summary.to_string())
    return df, usable


def load_manifest(cfg: dict) -> pd.DataFrame:
    path = resolve(cfg["data"]["metadata_dir"]) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python execute.py --stage manifest")
    return pd.read_csv(path)
