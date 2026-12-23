"""Run experiment suites. One fixed speaker-independent split for every run; each unique configuration is trained
once per seed and shared by all suites that contain it (see src/suites.py).

  python benchmark.py all --seeds 42 123 26
  python benchmark.py arch features --seeds 42
  python benchmark.py all --model bilstm        # architecture for features / coeffs / combine (default: baseline)
  python benchmark.py all --dry-run             # show what would run and what is already finished
  python benchmark.py all --force               # retrain even finished experiments
Finished experiments are skipped, so an interrupted run can simply be started again.
"""
import argparse

from src import pipeline as P
from src.suites import SUITES, suite_configs
from src.utils.common import setup_logging
from src.utils.config import deep_merge, load_config, resolve, validate_config
from src.utils.ids import label_of


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suites", nargs="+", choices=SUITES + ["all"])
    ap.add_argument("--model", help="architecture for suites that do not vary it (default: the baseline)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--experiment", help="base experiment YAML")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    log = setup_logging("benchmark")
    base = load_config(a.experiment)
    base["model"] = a.model or base["models"]["baseline"]

    plan: dict[str, dict] = {}                          # experiment id -> config (duplicates collapse here)
    planned = 0
    for suite in (SUITES if "all" in a.suites else a.suites):
        for _, cfg in suite_configs(base, suite):
            for seed in a.seeds:
                run = deep_merge(cfg, {"seed": seed})
                validate_config(run)
                planned += 1
                plan.setdefault(P.resolve_experiment_id(run), run)
    todo = [i for i in plan if a.force or not P.is_complete(P.exp_dir(i))]
    log.info("%d planned runs -> %d unique experiments, %d already finished, %d to run",
             planned, len(plan), len(plan) - len(todo), len(todo))
    if a.dry_run:
        for i in plan:
            print(("run   " if i in todo else "done  ") + f"{i:55s} {label_of(plan[i])}")
        return
    if not (resolve(base["data"]["metadata_dir"]) / "manifest.csv").exists():
        P.stage_manifest(base)
    failed = []
    for n, exp_id in enumerate(todo, 1):
        log.info("[%d/%d] %s", n, len(todo), exp_id)
        try:
            P.stage_evaluate(plan[exp_id], P.stage_train(plan[exp_id], force=a.force), force=a.force)
        except Exception:
            log.exception("FAILED: %s", exp_id)
            failed.append(exp_id)
    P.stage_profile(base)
    P.stage_compare()
    if failed:
        raise SystemExit(f"{len(failed)} run(s) failed: {failed}")


if __name__ == "__main__":
    main()
