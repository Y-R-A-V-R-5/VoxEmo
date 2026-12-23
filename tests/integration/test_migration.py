import pytest

pytest.importorskip("torch")

import shutil  # noqa: E402
import sys  # noqa: E402

from src import pipeline as P  # noqa: E402
from src.utils.config import load_saved_config, save_config, validate_config  # noqa: E402


def test_migration_renames_dedupes_and_quarantines(cfg, tmp_path, monkeypatch):
    import src.utils.config as C
    monkeypatch.setattr(C, "ROOT", tmp_path)
    cfg["model"] = "rnn"
    validate_config(cfg)
    P.stage_manifest(cfg)
    new = P.stage_train(cfg)
    P.stage_evaluate(cfg, new)
    root = P.exp_dir(new).parent
    # fabricate what the OLD code left behind: three copies of seed 42 (suites overlap) and a seed-123 run
    for name in ("arch_rnn__rnn__s42__20261222-164315", "baseline_rnn_mfcc40__rnn__s42__20261222-164007"):
        shutil.copytree(root / new, root / name)
    (root / new / "record.json").unlink()
    shutil.move(str(root / new), str(root / "features_mfcc-0-40-40__rnn__s42__20261222-171552"))
    other = {**cfg, "seed": 123}
    shutil.copytree(root / "arch_rnn__rnn__s42__20261222-164315", root / "arch_rnn__rnn__s123__20261222-164413")
    old = load_saved_config(root / "arch_rnn__rnn__s123__20261222-164413" / "config.yaml")
    old["seed"] = 123
    save_config(old, root / "arch_rnn__rnn__s123__20261222-164413" / "config.yaml")
    for d in root.iterdir():                                      # old runs had no record.json and no split seed
        (d / "record.json").unlink(missing_ok=True)
    import migrate_experiments as M
    monkeypatch.setattr(M, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(sys, "argv", ["migrate", "--apply"])
    M.main()
    assert sorted(p.name for p in root.iterdir()) == ["rnn__s42"]
    assert (root / "rnn__s42" / "record.json").exists() and P.is_complete(root / "rnn__s42")
    legacy = tmp_path / "artifacts" / "_legacy"
    assert len(list((legacy / "duplicate").iterdir())) == 2 and len(list((legacy / "other_split_seed").iterdir())) == 1
