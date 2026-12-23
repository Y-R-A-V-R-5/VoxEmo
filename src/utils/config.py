"""Configuration loading, merging and validation.

Layering (later wins):  configs/*.yaml  ->  configs/local.yaml (git-ignored)  ->  experiment file  ->  CLI overrides
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from src.feature_engineering.spec import specs_from_cfg

ROOT = Path(__file__).resolve().parents[2]
BASE_FILES = ["data", "preprocessing", "features", "models", "training", "evaluation", "deployment"]
KNOWN_DATASETS = ["RAVDESS", "SAVEE", "TESS", "CREMA-D"]



class ConfigError(ValueError):
    pass


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(experiment: str | Path | None = None, overrides: dict | None = None,
                config_dir: str | Path | None = None) -> dict:
    """Return the effective configuration dict (not yet validated)."""
    config_dir = Path(config_dir) if config_dir else ROOT / "configs"
    cfg: dict[str, Any] = {}
    for name in BASE_FILES:
        path = config_dir / f"{name}.yaml"
        if not path.exists():
            raise ConfigError(f"Missing base config: {path}")
        cfg[name] = _read_yaml(path)

    local = config_dir / "local.yaml"          # machine-specific paths; never committed
    if local.exists():
        cfg = deep_merge(cfg, _read_yaml(local))

    cfg["name"], cfg["seed"], cfg["model"] = "adhoc", 42, cfg["models"].get("baseline", "bilstm")
    cfg["unseen_datasets"] = []
    cfg["datasets"] = [d for d, v in cfg["data"]["datasets"].items() if v.get("enabled", True)]

    if experiment:
        exp = _read_yaml(Path(experiment))
        for key in ("name", "seed", "model"):
            if key in exp:
                cfg[key] = exp[key]
        exp_data = exp.get("data", {})
        if "datasets" in exp_data:
            cfg["datasets"] = list(exp_data["datasets"])
        if "unseen_datasets" in exp_data:
            cfg["unseen_datasets"] = list(exp_data["unseen_datasets"])
        # everything else in the experiment file merges over the matching base section
        for section in ("data", "preprocessing", "features", "training", "evaluation", "models"):
            extra = exp.get(section, {})
            if section == "data":
                extra = {k: v for k, v in extra.items() if k not in ("datasets", "unseen_datasets")}
            if extra:
                cfg[section] = deep_merge(cfg[section], extra)

    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def validate_config(cfg: dict) -> dict:
    """Fail early with readable messages instead of crashing mid-pipeline."""
    d, p, f, t = cfg["data"], cfg["preprocessing"], cfg["features"], cfg["training"]
    for ds in cfg["datasets"] + cfg["unseen_datasets"]:
        if ds not in KNOWN_DATASETS:
            raise ConfigError(f"Unknown dataset '{ds}'. Known: {KNOWN_DATASETS}")
        if not d["datasets"].get(ds, {}).get("enabled", True):
            raise ConfigError(f"Dataset '{ds}' is disabled in configs/data.yaml")
    if not cfg["datasets"]:
        raise ConfigError("No training datasets selected")
    if set(cfg["datasets"]) & set(cfg["unseen_datasets"]):
        raise ConfigError("Dataset leakage: a dataset cannot be both training and unseen")
    if not d["label_set"]:
        raise ConfigError("data.label_set is empty")
    if d["split"]["mode"] not in ("speaker_independent", "random", "kfold"):
        raise ConfigError("split.mode must be speaker_independent, kfold or random")
    if d["split"]["val_speaker_fraction"] + d["split"]["test_speaker_fraction"] >= 0.8:
        raise ConfigError("val + test speaker fractions leave too little training data")
    try:
        specs = specs_from_cfg(f)
    except (ValueError, KeyError) as exc:
        raise ConfigError(f"Invalid feature groups: {exc}") from exc
    if not specs:
        raise ConfigError("features.groups is empty")
    ct = f["transform"].get("corr_threshold")
    if ct is not None and not 0 < ct <= 1:
        raise ConfigError("features.transform.corr_threshold must be in (0, 1]")
    if cfg["model"] not in cfg["models"]["presets"]:
        raise ConfigError(f"Unknown model '{cfg['model']}'. Known: {list(cfg['models']['presets'])}")
    if p["sample_rate"] < 8000:
        raise ConfigError("preprocessing.sample_rate looks wrong (<8000)")
    if p["duration"]["target_sec"] <= 0:
        raise ConfigError("preprocessing.duration.target_sec must be > 0")
    if p["duration"]["crop"] not in ("center", "start"):
        raise ConfigError("preprocessing.duration.crop must be center or start")
    if f["params"]["n_fft"] < f["params"]["hop_length"]:
        raise ConfigError("features.params.n_fft must be >= hop_length")
    if f["transform"].get("select_k") and f["transform"].get("pca_components"):
        raise ConfigError("Use either select_k or pca_components, not both (keeps ablations interpretable)")
    if t["optimizer"]["name"] not in ("adam", "adamw", "sgd"):
        raise ConfigError("training.optimizer.name must be adam | adamw | sgd")
    if t["scheduler"]["name"] not in ("none", "cosine", "plateau", "step"):
        raise ConfigError("training.scheduler.name must be none | cosine | plateau | step")
    if t["early_stopping"]["monitor"] not in ("val_loss", "val_macro_f1"):
        raise ConfigError("early_stopping.monitor must be val_loss or val_macro_f1")
    if any(sp.name == "voice_quality" for sp in specs):
        try:
            import parselmouth  # noqa: F401
        except ImportError as exc:
            raise ConfigError("Feature group 'voice_quality' needs: pip install praat-parselmouth") from exc
    return cfg


def config_hash(cfg: dict, sections: list[str]) -> str:
    payload = json.dumps({s: cfg[s] for s in sections}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def load_saved_config(path: str | Path) -> dict:
    return _read_yaml(Path(path))


def resolve(path: str | Path) -> Path:
    """Resolve a config-relative path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
