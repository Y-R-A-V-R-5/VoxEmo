"""Launch the web app + API.

  python deploy.py                      # model picked by `execute.py --stage compare`
  python deploy.py --export             # copy that model into deploy_bundle/ (for Docker / hosting)
  python deploy.py --bundle deploy_bundle
"""
import argparse
import shutil

import uvicorn

from src.deployment.api import create_app
from src.inference.predictor import Predictor
from src.utils.common import read_json, setup_logging
from src.utils.config import load_saved_config, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", help="experiment id (default: deployment.yaml -> selected model)")
    ap.add_argument("--host"); ap.add_argument("--port", type=int)
    ap.add_argument("--export", action="store_true", help="write deploy_bundle/ and exit")
    ap.add_argument("--bundle", help="serve from an exported folder")
    a = ap.parse_args()
    log = setup_logging("deploy")
    dcfg = load_saved_config(resolve("configs/deployment.yaml"))
    exp_id = a.experiment or dcfg["experiment"]
    if not a.bundle and exp_id == "selected":
        sel = resolve("artifacts/selected_model.json")
        if not sel.exists():
            raise SystemExit("No selected model. Run: python execute.py --stage compare   (or pass --experiment)")
        exp_id = read_json(sel)["exp_id"]
    if a.export:
        dest = resolve("deploy_bundle")
        dest.mkdir(exist_ok=True)
        src_dir = resolve("artifacts") / "experiments" / exp_id
        for name in ("config.yaml", "model_meta.json", "labels.json", "pipeline.joblib", "best.pt",
                     "metrics.json", "history.json", "reduction.json"):       # the last three feed the web pages
            if (src_dir / name).exists():
                shutil.copy(src_dir / name, dest / name)
        for name in ("comparison_table.csv", "architecture_profile.csv"):
            table = resolve("reports") / "model_comparison" / name
            if table.exists():
                shutil.copy(table, dest / name)
        log.info("Exported %s -> %s", exp_id, dest)
        return
    if a.bundle:
        exp_id = load_saved_config(resolve(a.bundle) / "config.yaml")["exp_id"]
        predictor = Predictor(resolve(a.bundle), dcfg["limits"], dcfg["device"])
    else:
        predictor = Predictor.from_experiment(exp_id, dcfg["limits"], dcfg["device"])
    log.info("Serving experiment %s", exp_id)
    uvicorn.run(create_app(predictor, exp_id), host=a.host or dcfg["host"], port=a.port or dcfg["port"])


if __name__ == "__main__":
    main()
