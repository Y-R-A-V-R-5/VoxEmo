"""Project entry point.

Examples
  python execute.py --stage download            # (add --login if Kaggle asks for credentials) fetch all corpora from Kaggle into data/raw/
  python execute.py --stage download --datasets TESS SAVEE
  python execute.py --stage manifest
  python execute.py --stage all --experiment configs/experiments/baseline.yaml
  python execute.py --stage all --model bigru --seeds 42 123 26
  python execute.py --stage profile             # parameters + latency per architecture
  python execute.py --stage train --features mfcc-0/13/40 chroma pitch --corr 0.95
  python execute.py --stage evaluate --exp-id <id>
  python execute.py --stage compare
"""
import argparse

from src.utils.common import setup_logging
from src.utils.config import deep_merge, load_config, resolve, validate_config

STAGES = ["download", "manifest", "features", "train", "evaluate", "profile", "compare", "all"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, default="all")
    ap.add_argument("--experiment", nargs="*", default=[None], help="experiment YAML file(s)")
    ap.add_argument("--exp-id", help="existing experiment id (evaluate stage)")
    ap.add_argument("--datasets", nargs="+", help="override training datasets")
    ap.add_argument("--unseen", nargs="+", help="override unseen (held-out) datasets")
    ap.add_argument("--features", nargs="+", help="override feature groups")
    ap.add_argument("--model", help="override model preset")
    ap.add_argument("--corr", type=float, help="drop features correlated above this (e.g. 0.95)")
    ap.add_argument("--pca", type=float, help="PCA components (int) or explained variance (0-1)")
    ap.add_argument("--login", action="store_true", help="download stage: interactive Kaggle login (no env vars)")
    ap.add_argument("--force", action="store_true", help="retrain even if this experiment is already finished")
    ap.add_argument("--seeds", nargs="+", type=int, help="run each experiment for several seeds")
    a = ap.parse_args()
    log = setup_logging(f"execute_{a.stage}")

    if a.stage == "download":
        from src.data.download import download_datasets, kaggle_login
        if a.login:
            kaggle_login()
        cfg = load_config(a.experiment[0])
        download_datasets(cfg, a.datasets)
        return

    from src import pipeline as P  # imported late so --help works without torch

    if a.stage == "compare":
        P.stage_compare()
        return
    if a.stage == "profile":
        print(P.stage_profile(load_config(a.experiment[0])).round(3).to_string(index=False))
        return

    for exp_file in a.experiment:
        cfg = load_config(exp_file)
        if a.datasets: cfg["datasets"] = a.datasets
        if a.unseen is not None: cfg["unseen_datasets"] = a.unseen
        if a.features: cfg["features"]["groups"] = a.features
        if a.model: cfg["model"] = a.model
        if a.corr: cfg["features"]["transform"]["corr_threshold"] = a.corr
        if a.pca: cfg["features"]["transform"]["pca_components"] = int(a.pca) if a.pca >= 1 else a.pca
        validate_config(cfg)
        if a.stage == "manifest":
            P.stage_manifest(cfg); continue
        if a.stage in ("features",):
            P.stage_features(cfg); continue
        if a.stage == "evaluate":
            if not a.exp_id:
                raise SystemExit("--exp-id is required for the evaluate stage")
            P.stage_evaluate(cfg, a.exp_id); continue
        if a.stage == "all" and not (resolve(cfg["data"]["metadata_dir"]) / "manifest.csv").exists():
            P.stage_manifest(cfg)
        for seed in (a.seeds or [cfg["seed"]]):
            run_cfg = deep_merge(cfg, {"seed": seed})
            if a.stage in ("train", "all"):
                exp_id = P.stage_train(run_cfg, force=a.force)
                log.info("Trained %s", exp_id)
            if a.stage == "all":
                P.stage_evaluate(run_cfg, exp_id, force=a.force)
    if a.stage == "all":
        P.stage_compare()


if __name__ == "__main__":
    main()
