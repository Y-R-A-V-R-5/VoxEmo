"""Feature caching, one cache per feature FAMILY.

Each family (e.g. mfcc at 40 coefficients, mel at 64 bands, pitch) is extracted once for the whole manifest and
stored on disk. Any combination or coefficient slice (mfcc-0/13/40, mfcc-1/20/40, ...) is then assembled from these
caches in memory, so trying a new feature set costs seconds, not another pass over the audio.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.feature_engineering.extractors import family_sequence, feature_names
from src.feature_engineering.spec import specs_from_cfg
from src.preprocessing.audio import load_audio
from src.utils.common import get_logger, write_json
from src.utils.config import resolve

log = get_logger("features")


def _relevant(name: str, p: dict) -> dict:
    keys = {"n_fft", "hop_length"}
    if name.startswith("mfcc"):
        keys.add("n_mels")
    elif name == "spectral":
        keys |= {"contrast_bands", "contrast_fmin"}
    elif name == "pitch":
        keys |= {"f0_fmin", "f0_fmax", "pyin_frame_length"}
    return {k: p[k] for k in sorted(keys) if k in p}


def unit_key(cfg: dict, manifest: pd.DataFrame, unit: tuple[str, int]) -> str:
    payload = json.dumps({"pp": cfg["preprocessing"], "unit": list(unit),
                          "p": _relevant(unit[0], cfg["features"]["params"]),
                          "ids": sorted(manifest["file_id"].tolist())}, sort_keys=True)
    return f"{unit[0]}_{unit[1]}_{hashlib.sha1(payload.encode()).hexdigest()[:10]}"


def _one(path: str, pp: dict, params: dict, units: list) -> dict:
    y = load_audio(path, pp)
    ctx: dict = {}                                  # lets mfcc / delta / delta2 share one MFCC computation
    return {u: family_sequence(y, pp["sample_rate"], params, u[0], u[1], ctx) for u in units}


def _extract_missing(cfg: dict, manifest: pd.DataFrame, units: list, dirs: dict) -> None:
    pp, fcfg = cfg["preprocessing"], cfg["features"]
    raw_root = resolve(cfg["data"]["raw_root"])
    sr = pp["sample_rate"]
    dummy = (np.random.default_rng(0).standard_normal(sr) * 0.1).astype(np.float32)
    T = 1 + int(round(sr * pp["duration"]["target_sec"])) // fcfg["params"]["hop_length"]
    N = len(manifest)
    mm = {}
    for u in units:
        d = family_sequence(dummy, sr, fcfg["params"], u[0], u[1]).shape[1]
        dirs[u].mkdir(parents=True, exist_ok=True)
        mm[u] = np.lib.format.open_memmap(dirs[u] / "X.npy", mode="w+", dtype=np.float32, shape=(N, T, d))
    log.info("Extracting %s for %d files", [f"{n}@{k}" for n, k in units], N)
    paths = [str(raw_root / r) for r in manifest["rel_path"]]
    chunk = 256
    for s in range(0, N, chunk):
        res = Parallel(n_jobs=fcfg["n_jobs"])(delayed(_one)(p, pp, fcfg["params"], units) for p in paths[s:s + chunk])
        for k, out in enumerate(res):
            for u in units:
                if out[u].shape != mm[u].shape[1:]:
                    raise RuntimeError(f"{u}: shape {out[u].shape} != {mm[u].shape[1:]} for {paths[s + k]}")
                mm[u][s + k] = out[u]
        log.info("  %d/%d", min(s + chunk, N), N)
    for u in units:
        mm[u].flush()
        if not np.isfinite(mm[u]).all():
            raise RuntimeError(f"Non-finite values in extracted features: {u}")   # fail loudly, never silently
        write_json({"family": u[0], "n": u[1], "shape": list(mm[u].shape)}, dirs[u] / "meta.json")


def load_or_extract(cfg: dict, manifest: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Return (X [N, T, D], index df with file_id, feature names). Row i of X == manifest row i."""
    fcfg = cfg["features"]
    specs = specs_from_cfg(fcfg)
    units = sorted({s.unit for s in specs})
    root = resolve(fcfg["cache_dir"])
    dirs = {u: root / unit_key(cfg, manifest, u) for u in units}
    missing = [u for u in units if not (dirs[u] / "meta.json").exists()]
    if missing:
        _extract_missing(cfg, manifest, missing, dirs)
    else:
        log.info("Feature cache hit: %s", [f"{n}@{k}" for n, k in units])
    cache = {u: np.load(dirs[u] / "X.npy", mmap_mode="r") for u in units}
    X = np.concatenate([cache[s.unit][:, :, s.lo:s.hi] if s.sliced else cache[s.unit] for s in specs], axis=2)
    names = feature_names(fcfg, cfg["preprocessing"]["sample_rate"])
    assert X.shape[2] == len(names)
    return np.ascontiguousarray(X, dtype=np.float32), manifest[["file_id"]].reset_index(drop=True), names
