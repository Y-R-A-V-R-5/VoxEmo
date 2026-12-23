"""Optuna hyper-parameter search for ONE architecture. Objective: validation macro-F1 (test is never touched).

  python tune.py --model bilstm --trials 30
Writes configs/experiments/tuned_<model>.yaml, ready for execute.py / benchmark.py.
"""
import argparse
import shutil

import optuna
import yaml

from src import pipeline as P
from src.utils.common import read_json, setup_logging
from src.utils.config import deep_merge, load_config, resolve, validate_config


def suggest(trial, model: str) -> dict:
    return {
        "training": {
            "optimizer": {"name": "adamw", "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
                          "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)},
            "scheduler": {"name": "plateau", "factor": 0.5, "patience": 5},
            "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
            "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.1),
            "augment": {"enabled": trial.suggest_categorical("augment", [True, False])},
        },
        "models": {"presets": {model: {
            "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256]),
            "num_layers": trial.suggest_int("num_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        }}},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--features", nargs="+", help="feature specs (default: the baseline features)")
    a = ap.parse_args()
    log = setup_logging("tune")
    base = load_config(overrides={"model": a.model, **({"features": {"groups": a.features}} if a.features else {})})
    if not (resolve(base["data"]["metadata_dir"]) / "manifest.csv").exists():
        P.stage_manifest(base)

    def objective(trial):
        cfg = deep_merge(base, suggest(trial, a.model))
        cfg.update(tag=f"trial{trial.number}", skip_analysis=True)
        validate_config(cfg)
        exp_id = P.stage_train(cfg)
        score = max(read_json(P.exp_dir(exp_id) / "history.json")["val_macro_f1"])
        shutil.rmtree(P.exp_dir(exp_id))                      # trials are not kept
        shutil.rmtree(resolve("reports") / "evaluation" / exp_id, ignore_errors=True)
        shutil.rmtree(resolve("reports") / "training" / exp_id, ignore_errors=True)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=a.trials)
    best = suggest(optuna.trial.FixedTrial(study.best_params), a.model)
    path = resolve("configs/experiments") / f"tuned_{a.model}.yaml"
    path.write_text(yaml.safe_dump({"name": f"tuned_{a.model}", "tag": "tuned", "model": a.model, **best}, sort_keys=False))
    out = resolve("reports/model_comparison")
    out.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out / f"tuning_{a.model}.csv", index=False)
    log.info("Best val macro-F1 %.4f -> %s", study.best_value, path)


if __name__ == "__main__":
    main()
