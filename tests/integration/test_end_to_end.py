"""Synthetic end-to-end smoke test: manifest -> features -> train -> evaluate -> inference -> API."""
import pytest

pytest.importorskip("torch")

from pathlib import Path  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from src import pipeline as P  # noqa: E402
from src.data.validation import InputValidationError  # noqa: E402
from src.deployment.api import create_app  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402
from src.utils.config import load_saved_config, validate_config  # noqa: E402


def test_full_pipeline(cfg, raw_root, tmp_path, monkeypatch):
    import src.utils.config as C
    monkeypatch.setattr(C, "ROOT", tmp_path)                    # keep artifacts/reports out of the repo
    cfg["name"], cfg["model"] = "smoke", "rnn"
    cfg["unseen_datasets"], cfg["datasets"] = ["TESS"], ["RAVDESS", "SAVEE", "CREMA-D"]
    cfg["training"]["device"] = "cpu"
    validate_config(cfg)
    P.stage_manifest(cfg)
    exp_id = P.stage_train(cfg)
    res = P.stage_evaluate(cfg, exp_id)
    assert exp_id == "rnn__ds-CREMA-D+RAVDESS+SAVEE-unseen-TESS__s42"
    assert P.stage_train(cfg) == exp_id and len(list((tmp_path / "artifacts" / "experiments").iterdir())) == 1   # reused
    other = P.stage_train({**cfg, "seed": 7})                          # another training seed, SAME speaker split
    import pandas as pd
    a, b = (pd.read_csv(P.exp_dir(i) / "split.csv").set_index("file_id")["split"] for i in (exp_id, other))
    assert a.equals(b.reindex(a.index))
    assert other.endswith("__s7")
    import shutil
    shutil.rmtree(P.exp_dir(other))
    assert res["test"]["macro_f1"] > 0.3 and "unseen" in res
    exp = P.exp_dir(exp_id)
    limits = {"max_upload_mb": 5, "max_duration_sec": 30, "min_duration_sec": 0.3, "allowed_extensions": [".wav"]}
    pred = Predictor(exp, limits)
    wav = next(Path(raw_root, "SAVEE").rglob("*.wav"))
    out = pred.predict(wav)
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-4
    with pytest.raises(InputValidationError):
        pred.predict(next(Path(raw_root, "CREMA-D").rglob("1001_ITS_ANG_XX.wav")))   # corrupt file
    client = TestClient(create_app(pred, exp_id))
    assert client.get("/health").status_code == 200
    assert client.post("/predict", files={"file": ("a.wav", wav.read_bytes(), "audio/wav")}).status_code == 200
    assert client.post("/predict", files={"file": ("a.wav", b"garbage", "audio/wav")}).status_code == 422
    assert client.get("/").status_code == 200
    import numpy as np
    import soundfile as sf
    long = tmp_path / "long.wav"
    sf.write(long, (0.3 * np.sin(np.arange(16000 * 4) / 10)).astype("float32"), 16000)
    assert pred.predict(long)["windows"] > 1
    assert {"uar", "pr_auc_macro", "macro_specificity", "macro_f1_ci95"} <= set(res["test"])
    for page in ("/model", "/features", "/results"):
        assert client.get(page).status_code == 200
    info = client.get("/api/model").json()
    assert info["architecture"]["layers"][0]["kind"] == "input" and info["features"]["used"][0]["label"].startswith("mfcc")
    assert info["history"]["time_to_best_sec"] > 0 and info["performance"]["operational"]["time_to_best_s"] > 0
    out = client.post("/predict?explain=true", files={"file": ("a.wav", wav.read_bytes(), "audio/wav")}).json()
    assert out["analysis"]["panels"][-1]["id"] == "model_input" and len(out["analysis"]["waveform_min"]) == 400
    assert client.get("/api/results").json()["rows"] is not None
