from pathlib import Path

import pytest

from src.data.adapters import parse_cremad, parse_ravdess, parse_savee, parse_tess
from src.data.manifest import build_manifest
from src.data.splits import assert_no_leakage, make_splits


def test_adapters_parse_real_conventions():
    r = parse_ravdess(Path("03-01-06-02-01-02-12.wav"))
    assert (r["raw_emotion"], r["speaker_local"], r["gender"], r["intensity"]) == ("fearful", "12", "female", "strong")
    assert parse_savee(Path("JE_sa02.wav"))["raw_emotion"] == "sad"
    assert parse_savee(Path("KL_su15.wav"))["raw_emotion"] == "surprised"
    assert parse_tess(Path("YAF_back_ps.wav"))["raw_emotion"] == "surprised"
    assert parse_tess(Path("OAF_bar_fear.wav"))["raw_emotion"] == "fearful"
    assert parse_cremad(Path("1001_DFA_ANG_XX.wav"))["raw_emotion"] == "angry"
    assert parse_ravdess(Path("random.wav")) is None and parse_cremad(Path("1001_DFA_XXX_XX.wav")) is None


def test_manifest_flags_bad_files(cfg):
    full, usable = build_manifest(cfg)
    status = full.set_index("file_id")["status"]
    assert status["CREMA-D/AudioWAV/1001_ITS_ANG_XX.wav"] == "corrupt"
    assert status["CREMA-D/AudioWAV/1002_ITS_SAD_XX.wav"] == "silent"
    assert (status == "duplicate").sum() == 1
    assert set(usable["emotion"]) == set(cfg["data"]["label_set"])
    assert usable["md5"].is_unique
    assert set(usable["dataset"]) == {"RAVDESS", "SAVEE", "TESS", "CREMA-D"}
    assert all(r.speaker_id.startswith(r.dataset + "_") for r in usable.itertuples())      # provenance in speaker id


def test_label_exclusion_is_config_driven(cfg):
    cfg["data"]["label_set"] = ["angry", "happy"]
    _, usable = build_manifest(cfg)
    assert set(usable["emotion"]) == {"angry", "happy"}


def test_speaker_independent_split_has_no_overlap(cfg):
    _, usable = build_manifest(cfg)
    df = make_splits(usable, ["RAVDESS", "SAVEE", "CREMA-D"], ["TESS"], cfg["data"]["split"], seed=1)
    sp = {s: set(g["speaker_id"]) for s, g in df.groupby("split")}
    assert not (sp["train"] & sp["val"]) and not (sp["train"] & sp["test"]) and not (sp["val"] & sp["test"])
    assert set(df[df["split"] == "unseen"]["dataset"]) == {"TESS"}
    assert df["split"].ne("").all()


def test_split_is_deterministic(cfg):
    _, usable = build_manifest(cfg)
    a = make_splits(usable, ["RAVDESS", "CREMA-D"], [], cfg["data"]["split"], seed=7)
    b = make_splits(usable, ["RAVDESS", "CREMA-D"], [], cfg["data"]["split"], seed=7)
    assert a["split"].tolist() == b["split"].tolist()


def test_leakage_check_catches_shared_speaker(cfg):
    _, usable = build_manifest(cfg)
    df = make_splits(usable, ["RAVDESS"], [], cfg["data"]["split"], seed=1)
    spk = df[df["split"] == "train"]["speaker_id"].iloc[0]
    df.loc[(df["split"] == "test").idxmax(), "speaker_id"] = spk
    with pytest.raises(AssertionError):
        assert_no_leakage(df)


def test_dataset_leakage_check(cfg):
    _, usable = build_manifest(cfg)
    df = make_splits(usable, ["RAVDESS"], ["SAVEE"], cfg["data"]["split"], seed=1)
    df.loc[df["dataset"] == "SAVEE", "split"] = "train"
    df.loc[df.index[0], "split"] = "unseen"
    df.loc[df.index[0], "dataset"] = "SAVEE"
    with pytest.raises(AssertionError):
        assert_no_leakage(df)


def test_download_skips_existing_and_saves_into_raw(cfg, tmp_path):
    import numpy as np
    import soundfile as sf
    from src.data.download import download_datasets

    cfg["data"]["raw_root"] = str(tmp_path / "raw")
    (tmp_path / "raw" / "RAVDESS").mkdir(parents=True)
    sf.write(tmp_path / "raw" / "RAVDESS" / "x.wav", np.full(100, 0.1, dtype="float32"), 16000)
    calls = []

    def fake(slug, target):
        calls.append(slug)
        (target / "sub").mkdir(parents=True, exist_ok=True)
        sf.write(target / "sub" / "a.wav", np.full(100, 0.1, dtype="float32"), 16000)

    out = download_datasets(cfg, ["RAVDESS", "SAVEE"], downloader=fake)
    assert calls == [cfg["data"]["datasets"]["SAVEE"]["kaggle"]]            # RAVDESS skipped
    assert out["SAVEE"] == tmp_path / "raw" / "SAVEE" and (out["SAVEE"] / "sub" / "a.wav").exists()
