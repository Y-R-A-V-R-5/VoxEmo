import numpy as np
import pytest

from src.data.manifest import build_manifest
from src.feature_engineering.extractors import extract_sequence, feature_names, functionals
from src.feature_engineering.store import load_or_extract
from src.feature_engineering.transforms import FeaturePipeline
from src.preprocessing.audio import load_audio, standardize
from src.utils.config import ConfigError, load_config, validate_config


def test_resampling_and_fixed_length(cfg, raw_root):
    pp = cfg["preprocessing"]
    for rel, sr in [("RAVDESS/Actor_01/03-01-01-01-01-01-01.wav", 48000), ("TESS/OAF_sad/OAF_back_sad.wav", 24414)]:
        y = load_audio(str(raw_root / rel), pp)
        assert len(y) == pp["sample_rate"] * 1 and y.dtype == np.float32 and np.isfinite(y).all()


def test_short_clip_is_padded_long_is_cropped(cfg):
    pp = cfg["preprocessing"]
    pp["trim_silence"] = False
    assert len(standardize(np.ones(100, np.float32), pp)) == 16000
    assert len(standardize(np.ones(50000, np.float32), pp)) == 16000


@pytest.mark.parametrize("groups", [["mfcc"], ["mfcc", "mfcc_delta", "mfcc_delta2"], ["mel"], ["spectral"], ["chroma"],
                                    ["energy"], ["pitch"], ["mfcc-0/13/40", "mel-0/32/64", "chroma", "spectral", "energy", "pitch"]])
def test_every_group_has_consistent_shape(cfg, groups):
    cfg["features"]["groups"] = groups
    y = (np.random.default_rng(0).standard_normal(16000) * 0.1).astype(np.float32)
    seq = extract_sequence(y, 16000, cfg["features"])
    assert seq.shape == (1 + 16000 // 256, len(feature_names(cfg["features"], 16000)))
    assert np.isfinite(seq).all()


def test_feature_cache_roundtrip(cfg):
    _, usable = build_manifest(cfg)
    X, idx, names = load_or_extract(cfg, usable)
    assert X.shape[0] == len(usable) and X.shape[2] == len(names)
    X2, _, _ = load_or_extract(cfg, usable)             # cache hit
    assert np.array_equal(X, X2)


def test_feature_pipeline_fits_on_train_only():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 2.0, (50, 10, 4)).astype(np.float32)
    other = rng.normal(100.0, 2.0, (50, 10, 4)).astype(np.float32)
    fp = FeaturePipeline({"scale": True}, 0).fit(train, np.zeros(50, int))
    assert abs(fp.transform(train).mean()) < 1e-3
    assert fp.transform(other).mean() > 20             # test data must NOT be re-centred


def test_pca_and_selection_dimensions():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 8, 12)).astype(np.float32), rng.integers(0, 3, 40)
    assert FeaturePipeline({"scale": True, "pca_components": 5}, 0).fit(X, y).transform(X).shape == (40, 8, 5)
    assert FeaturePipeline({"scale": True, "select_k": 4}, 0).fit(X, y).transform(X).shape == (40, 8, 4)
    assert functionals(X).shape == (40, 60)


def test_config_validation_errors():
    c = load_config()
    c["datasets"] = ["RAVDESS", "NOPE"]
    with pytest.raises(ConfigError):
        validate_config(c)
    c = load_config(); c["unseen_datasets"] = ["RAVDESS"]
    with pytest.raises(ConfigError):
        validate_config(c)
    c = load_config(); c["features"]["groups"] = ["bogus"]
    with pytest.raises(ConfigError):
        validate_config(c)
    c = load_config(); c["model"] = "transformer"
    with pytest.raises(ConfigError):
        validate_config(c)
    validate_config(load_config())


def test_all_experiment_files_load_and_validate():
    from pathlib import Path
    for f in Path("configs/experiments").glob("*.yaml"):
        validate_config(load_config(f))
