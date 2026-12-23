"""FastAPI application. Thin: all logic lives in src/inference and src/deployment/describe."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.data.validation import InputValidationError
from src.inference.predictor import Predictor
from src.utils.config import ROOT

STATIC = Path(__file__).parent / "static"
PAGES = {"/": "index.html", "/model": "model.html", "/features": "features.html", "/results": "results.html"}
RESULT_COLUMNS = ["label", "config_key", "suites", "variant", "model", "features", "reduction", "feat_dim_in", "feat_dim_out",
                  "val_macro_f1", "test_macro_f1", "test_macro_f1_std", "test_uar", "test_accuracy", "unseen_macro_f1",
                  "n_params", "train_time_s", "time_to_best_s", "mean_epoch_s", "best_epoch", "epochs_run", "latency_ms",
                  "runs"]


def create_app(predictor: Predictor, exp_id: str, results_csv: Path | None = None) -> FastAPI:
    app = FastAPI(title="Speech Emotion Recognition", version="2.0")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    csv_candidates = [results_csv, predictor.exp_dir / "comparison_table.csv",
                      ROOT / "reports" / "model_comparison" / "comparison_table.csv"]

    for route, page in PAGES.items():
        app.add_api_route(route, (lambda p=page: FileResponse(STATIC / p)), include_in_schema=False)

    @app.get("/health")
    def health():
        return {"status": "ok", "experiment": exp_id}

    @app.get("/model-info")
    @app.get("/api/model")
    def model_info():
        return {"experiment": exp_id, **predictor.info(), "sample_rate": predictor.cfg["preprocessing"]["sample_rate"]}

    @app.get("/api/results")
    def results():
        path = next((c for c in csv_candidates if c and Path(c).exists()), None)
        if path is None:
            return {"rows": [], "selected": exp_id}
        df = pd.read_csv(path)
        df = df[[c for c in RESULT_COLUMNS if c in df]]
        return {"rows": json.loads(df.to_json(orient="records")), "selected": exp_id,
                "baseline_label": "baseline | " + predictor.cfg["models"].get("baseline", "bilstm")}

    @app.post("/predict")
    def predict(file: UploadFile = File(...), explain: bool = False):
        suffix = Path(file.filename or "").suffix.lower()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            limit = predictor.limits["max_upload_mb"] * 1024 * 1024
            tmp.write(file.file.read(limit + 1))              # one extra byte lets validation reject big files
            tmp_path = Path(tmp.name)
        try:
            out = predictor.predict(tmp_path)
            if explain:
                out["analysis"] = predictor.explain(tmp_path)
            return out
        except InputValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        finally:
            tmp_path.unlink(missing_ok=True)

    return app
