import pandas as pd
import pytest
import torch

from src.data.splits import make_splits
from src.evaluation.compare import pick_for_deployment
from src.models.architectures import SequenceClassifier
from src.utils.config import load_config


def test_only_bidirectional_lstm_and_gru_presets():
    for name, p in load_config()["models"]["presets"].items():
        if p["rnn_type"] in ("lstm", "gru"):
            assert p["bidirectional"], name


@pytest.mark.parametrize("extra", [{"rnn_type": "ligru", "bidirectional": True}, {"pooling": "attention"}])
def test_optional_variants_still_work(extra):
    model = SequenceClassifier(13, 6, **{"rnn_type": "lstm", **extra})
    model(torch.randn(2, 20, 13)).sum().backward()


def _manifest(ds, speakers):
    rows = [{"file_id": f"{ds}{s}{e}{i}", "dataset": ds, "speaker_id": f"{ds}_{s}", "emotion": e}
            for s in range(speakers) for e in ("happy", "sad") for i in range(5)]
    return pd.DataFrame(rows)


def test_two_speaker_corpus_gets_a_validation_set():
    cfg = {"mode": "speaker_independent", "val_speaker_fraction": 0.15, "test_speaker_fraction": 0.15}
    df = make_splits(_manifest("TESS", 2), ["TESS"], [], cfg, 1)
    assert {"train", "val", "test"} <= set(df["split"])
    assert not set(df[df.split == "test"].speaker_id) & set(df[df.split != "test"].speaker_id)


def test_kfold_speakers_are_disjoint():
    for fold in range(5):
        df = make_splits(_manifest("RAVDESS", 10), ["RAVDESS"], [], {"mode": "kfold", "folds": 5, "fold": fold}, 1)
        assert df.groupby("speaker_id")["split"].nunique().max() == 1


def test_selection_ignores_leaky_runs_and_uses_validation():
    agg = pd.DataFrame({"exp_id": ["leaky", "good", "worse"], "split_mode": ["random"] + ["speaker_independent"] * 2,
                        "val_macro_f1": [0.99, 0.6, 0.5], "test_macro_f1": [0.99, 0.5, 0.9]})
    assert pick_for_deployment(agg) == "good"          # test score is never used for selection


def test_coefficient_slice_equals_columns_of_full_computation():
    import numpy as np
    from src.feature_engineering.extractors import extract_sequence
    cfg = load_config()["features"]
    y = (np.random.default_rng(0).standard_normal(16000) * 0.1).astype("float32")
    full = extract_sequence(y, 16000, {**cfg, "groups": ["mfcc-0/40/40"]})
    assert np.allclose(extract_sequence(y, 16000, {**cfg, "groups": ["mfcc-0/13/40"]}), full[:, :13], atol=1e-5)
    assert np.allclose(extract_sequence(y, 16000, {**cfg, "groups": ["mfcc-13/40/40"]}), full[:, 13:], atol=1e-5)


@pytest.mark.parametrize("bad", ["mfcc-5/3/40", "mfcc-0/50/40", "pitch-0/1/2", "mfcc-a/b/c", "chroma-0/6/6", "nope"])
def test_bad_specs_are_rejected(bad):
    from src.feature_engineering.spec import parse_spec
    with pytest.raises(ValueError):
        parse_spec(bad, {"n_mfcc": 40, "n_mels": 64})


def test_correlation_filter_removes_duplicates_and_keeps_order():
    import numpy as np
    from src.feature_engineering.transforms import FeaturePipeline
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(30, 10, 1)), rng.normal(size=(30, 10, 1))
    X = np.concatenate([a, a * 2 + 0.001 * rng.normal(size=a.shape), b], axis=2).astype("float32")
    fp = FeaturePipeline({"scale": True, "corr_threshold": 0.95}, 0).fit(X, np.zeros(30, int))
    assert fp.out_dim == 2 and fp.surviving(["a", "a_copy", "b"]) == ["a", "b"]


def test_suites_validate_and_overlap_is_one_experiment():
    from src.suites import SUITES, suite_configs, suite_membership
    from src.utils.config import validate_config
    from src.utils.ids import config_key
    cfg = load_config()
    cfg["model"] = cfg["models"]["baseline"]
    planned = 0
    for suite in SUITES:
        for variant, c in suite_configs(cfg, suite):
            assert "/" not in variant and ":" not in variant
            validate_config(c)
            planned += 1
    members = suite_membership(cfg)
    assert planned == 25 and len(members) == 21
    assert {s for s, _ in members["rnn"]} == {"baseline", "arch", "features", "coeffs"}      # one run, four suites
    assert {s for s, _ in members["rnn__mel"]} == {"features", "coeffs"}


def test_experiment_ids_are_short_deterministic_and_distinct():
    from src.feature_engineering.spec import SIX_FAMILIES
    from src.utils.ids import config_key, experiment_id
    c = load_config()
    assert experiment_id(c) == "rnn__s42"
    c["model"], c["seed"] = "cnn_bigru", 26
    assert experiment_id(c) == "cnn_bigru__s26"
    c["features"]["groups"] = ["mfcc-0/13/40"]
    assert experiment_id(c) == "cnn_bigru__mfcc-0-13-40__s26"
    c["features"]["groups"] = SIX_FAMILIES
    c["features"]["transform"]["corr_threshold"] = 0.9
    assert experiment_id(c) == "cnn_bigru__all6__corr0.9__s26"
    assert config_key(c).count("s26") == 0                    # key has no seed


def test_architecture_profile_is_one_row_per_architecture():
    from src.evaluation.profile import profile_architectures
    cfg = load_config()
    cfg["evaluation"]["latency"] = {"warmup": 2, "runs": 5}
    prof = profile_architectures(cfg, save=False)
    assert list(prof.model) == list(cfg["models"]["presets"]) and (prof.n_params > 0).all() and (prof.latency_cpu_ms > 0).all()
    assert prof.input_dim.nunique() == 1                      # identical input for every architecture
    assert prof.set_index("model").n_params["bilstm"] > prof.set_index("model").n_params["rnn"]
