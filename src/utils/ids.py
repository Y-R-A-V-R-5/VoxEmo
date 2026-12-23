"""Experiment identity.

One experiment = one unique configuration + one training seed. Its id is deterministic and readable:

    rnn__s42                        baseline features (mfcc-0/40/40), no reduction
    bigru__s26
    rnn__mel__s42                   one feature family
    rnn__mfcc-0-13-40__s42          a coefficient slice
    rnn__all6__corr0.9__s42         all six families, correlation filter at 0.9
    rnn__tuned__s42                 tag set by tune.py

The same configuration always maps to the same id, so it is trained once and re-used by every suite that needs it.
"""
from __future__ import annotations

import hashlib
import json

from src.feature_engineering.spec import BASE_FEATURES, SIX_FAMILIES, default_n, parse_spec

DEFAULT_SPLIT_SEED = 42
_NOT_IDENTITY = {"name", "suite", "variant", "protocol", "tag", "exp_id", "config_hash", "config_key", "skip_analysis"}


def reduction_label(cfg: dict) -> str:
    t = cfg["features"]["transform"]
    parts = [f"corr{t['corr_threshold']}" if t.get("corr_threshold") else "",
             f"pca{t['pca_components']}" if t.get("pca_components") else "",
             f"top{t['select_k']}" if t.get("select_k") else ""]
    return "+".join(p for p in parts if p) or "none"


def feature_tag(groups: list[str], params: dict) -> str:
    if sorted(groups) == sorted(SIX_FAMILIES):
        return "all6"
    out = []
    for g in groups:
        s = parse_spec(g, params)
        full = s.sliced and s.lo == 0 and s.hi == s.n == default_n(s.name, params)
        out.append(s.name if full or not s.sliced else f"{s.name}-{s.lo}-{s.hi}-{s.n}")
    return "+".join(out)


def split_seed(cfg: dict) -> int:
    return cfg["data"]["split"].get("seed", DEFAULT_SPLIT_SEED)


def config_key(cfg: dict) -> str:
    """Identity of a configuration, without the training seed."""
    parts = [cfg["model"]]
    red = reduction_label(cfg)
    if cfg["features"]["groups"] != BASE_FEATURES or red != "none":
        parts.append(feature_tag(cfg["features"]["groups"], cfg["features"]["params"]))
    if red != "none":
        parts.append(red)
    if cfg.get("tag"):
        parts.append(str(cfg["tag"]))
    split = cfg["data"]["split"]
    if sorted(cfg["datasets"]) != sorted(["RAVDESS", "SAVEE", "TESS", "CREMA-D"]) or cfg["unseen_datasets"]:
        parts.append("ds-" + "+".join(sorted(cfg["datasets"])) + ("-unseen-" + "+".join(sorted(cfg["unseen_datasets"])) if cfg["unseen_datasets"] else ""))
    if split["mode"] != "speaker_independent" or split_seed(cfg) != DEFAULT_SPLIT_SEED:
        parts.append(f"{split['mode']}-split{split_seed(cfg)}")
    return "__".join(parts)


def experiment_id(cfg: dict) -> str:
    return f"{config_key(cfg)}__s{cfg['seed']}"


def label_of(cfg: dict) -> str:
    """Short human label: 'rnn · mfcc', 'rnn · all6 · corr0.9'."""
    red = reduction_label(cfg)
    return " · ".join([cfg["model"], feature_tag(cfg["features"]["groups"], cfg["features"]["params"])]
                      + ([red] if red != "none" else []) + ([str(cfg["tag"])] if cfg.get("tag") else []))


def canonical_hash(cfg: dict) -> str:
    """Hash of everything that determines the result: used to prove two runs are the same experiment."""
    p = cfg["models"]["presets"][cfg["model"]]
    payload = {
        "model": {**cfg["models"].get("defaults", {}), **p, "name": cfg["model"]},
        "preprocessing": cfg["preprocessing"],
        "features": {"groups": cfg["features"]["groups"], "params": cfg["features"]["params"],
                     "transform": cfg["features"]["transform"]},
        "training": {k: v for k, v in cfg["training"].items() if k not in ("num_workers", "device")},
        "datasets": sorted(cfg["datasets"]), "unseen": sorted(cfg["unseen_datasets"]),
        "split": {**cfg["data"]["split"], "seed": split_seed(cfg)}, "seed": cfg["seed"],
        "labels": sorted(cfg["data"]["label_set"]),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
