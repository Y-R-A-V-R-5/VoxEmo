"""One-off migration of an existing artifacts/ folder to the new experiment layout.

  python migrate_experiments.py            # dry run: shows what would happen
  python migrate_experiments.py --apply    # does it

What it does
  1. Renames every experiment folder to the deterministic id (e.g. arch_bigru__bigru__s26__2026... -> bigru__s26).
  2. Keeps ONE copy of identical configurations (arch_rnn / baseline_rnn / features_mfcc / coeffs_mfcc were the same run).
  3. Keeps only runs that used the fixed split (split seed 42). Runs from other training seeds used a different
     speaker split (the old code seeded the split with the training seed), and runs from lodo / kfold / single
     protocols used other splits. Those are MOVED to artifacts/_legacy/, never deleted.
  4. Writes record.json for every kept run, so the comparison tables are rebuilt from the folders.
"""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

from src.evaluation.compare import make_record
from src.utils.common import write_json
from src.utils.config import load_config, load_saved_config, resolve, save_config
from src.utils.ids import DEFAULT_SPLIT_SEED, canonical_hash, config_key, experiment_id


def classify(cfg: dict, base_datasets: set) -> str | None:
    """None = compatible with the fixed split; otherwise the reason it is not."""
    split = cfg["data"]["split"]
    if cfg.get("protocol", "screen") != "screen" or cfg.get("unseen_datasets") or set(cfg["datasets"]) != base_datasets:
        return "other_protocol"
    if split["mode"] != "speaker_independent":
        return "other_protocol"
    if cfg["seed"] != DEFAULT_SPLIT_SEED:
        return "other_split_seed"          # old code: split seed == training seed
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    root = resolve("artifacts") / "experiments"
    legacy = resolve("artifacts") / "_legacy"
    base_ds = set(load_config()["datasets"])
    groups: dict[str, list[tuple[Path, dict]]] = defaultdict(list)
    moves: list[tuple[Path, str]] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (d / "config.yaml").exists():
            moves.append((d, "no_config")); continue
        cfg = load_saved_config(d / "config.yaml")
        if "split" not in cfg["data"] or cfg["data"]["split"].get("seed") is None:
            cfg["data"]["split"]["seed"] = cfg["seed"]                       # what the old code effectively used
        reason = classify(cfg, base_ds) if (d / "metrics.json").exists() else "unfinished"
        if reason:
            moves.append((d, reason)); continue
        groups[canonical_hash(cfg)].append((d, cfg))

    keep: list[tuple[Path, str, dict]] = []
    for runs in groups.values():
        runs.sort(key=lambda r: r[0].name)
        keep.append((runs[0][0], experiment_id(runs[0][1]), runs[0][1]))
        moves += [(d, "duplicate") for d, _ in runs[1:]]

    print(f"{'KEEP':6s}{'old folder':62s} -> new id")
    for d, new, _ in keep:
        print(f"{'keep':6s}{d.name:62s} -> {new}")
    for d, why in moves:
        print(f"{'move':6s}{d.name:62s} -> _legacy/{why}")
    print(f"\n{len(keep)} kept, {len(moves)} moved to _legacy. {'APPLIED' if a.apply else 'DRY RUN (use --apply)'}")
    if not a.apply:
        return

    renamed = {}
    for d, why in moves:
        dest = legacy / why / d.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dest))
    for d, new, cfg in keep:
        if d.name != new:
            if (root / new).exists():
                raise SystemExit(f"{new} already exists; resolve manually")
            d.rename(root / new)
            for kind in ("training", "evaluation", "feature_analysis"):
                old_r = resolve("reports") / kind / d.name
                if old_r.exists():
                    old_r.rename(old_r.parent / new)
        renamed[d.name] = new
        for k in ("name", "suite", "variant", "protocol"):
            cfg.pop(k, None)
        cfg.update(exp_id=new, config_key=config_key(cfg), config_hash=canonical_hash(cfg))
        save_config(cfg, root / new / "config.yaml")
        write_json(make_record(new), root / new / "record.json")
    sel = resolve("artifacts") / "selected_model.json"
    if sel.exists():
        old = json.loads(sel.read_text())["exp_id"]
        if old in renamed:
            write_json({"exp_id": renamed[old]}, sel)
        else:
            sel.unlink()
    reg = resolve("reports") / "experiment_summaries" / "registry.jsonl"
    if reg.exists():
        reg.rename(reg.with_suffix(".jsonl.bak"))
    print("Done. Now run: python benchmark.py all --seeds 42 123 26   (only the missing runs are trained)")


if __name__ == "__main__":
    main()
