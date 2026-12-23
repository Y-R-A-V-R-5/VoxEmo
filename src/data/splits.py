"""Speaker-independent splitting and leakage checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.utils.common import get_logger

log = get_logger("splits")


def _allocate_speakers(speakers: list[str], val_frac: float, test_frac: float, rng: np.random.Generator):
    spk = sorted(speakers)
    rng.shuffle(spk)
    n = len(spk)
    if n < 2:
        raise ValueError("Need at least 2 speakers per dataset for a speaker-independent split")
    if n == 2:                                   # e.g. TESS: no room for a validation speaker
        return spk[:1], [], spk[1:]
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    return spk[n_test + n_val:], spk[n_test:n_test + n_val], spk[:n_test]


def make_splits(manifest: pd.DataFrame, datasets: list[str], unseen: list[str], split_cfg: dict, seed: int) -> pd.DataFrame:
    """Return a copy of the relevant manifest rows with a `split` column.

    speaker_independent: within every training dataset, speakers are partitioned into
        train/val/test, so no speaker appears in more than one split.
    random: stratified utterance-level split (speaker-DEPENDENT; legacy baseline only).
    Datasets listed in `unseen` get split == 'unseen' and are never used for fitting or selection.
    """
    rng = np.random.default_rng(seed)
    df = manifest[manifest["dataset"].isin(datasets + unseen)].copy()
    df["split"] = ""
    df.loc[df["dataset"].isin(unseen), "split"] = "unseen"
    train_part = df[df["dataset"].isin(datasets)]

    if split_cfg["mode"] == "random":
        log.warning("Using RANDOM utterance split: speakers leak across splits. Results are optimistic.")
        strat = train_part["dataset"] + "_" + train_part["emotion"]
        tr, tmp = train_test_split(train_part.index, test_size=0.30, random_state=seed, stratify=strat)
        va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=strat.loc[tmp])
        df.loc[tr, "split"], df.loc[va, "split"], df.loc[te, "split"] = "train", "val", "test"
    elif split_cfg["mode"] == "kfold":
        k = min(split_cfg.get("folds", 5), train_part["speaker_id"].nunique())
        if k < 3:
            raise ValueError("kfold needs at least 3 speakers")
        fold = split_cfg.get("fold", 0)
        if not 0 <= fold < k:
            raise ValueError(f"fold must be in [0, {k})")
        strat = train_part["dataset"] + "_" + train_part["emotion"]
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        parts = [train_part.index[i] for _, i in sgkf.split(train_part, strat, train_part["speaker_id"])]
        df.loc[train_part.index, "split"] = "train"
        df.loc[parts[fold], "split"] = "test"
        df.loc[parts[(fold + 1) % k], "split"] = "val"
    else:
        for ds in datasets:
            sub = train_part[train_part["dataset"] == ds]
            tr_s, va_s, te_s = _allocate_speakers(sub["speaker_id"].unique().tolist(),
                                                  split_cfg["val_speaker_fraction"],
                                                  split_cfg["test_speaker_fraction"], rng)
            if not va_s:
                log.warning("%s has too few speakers for a validation split; it contributes to train/test only", ds)
            df.loc[sub.index[sub["speaker_id"].isin(tr_s)], "split"] = "train"
            df.loc[sub.index[sub["speaker_id"].isin(va_s)], "split"] = "val"
            df.loc[sub.index[sub["speaker_id"].isin(te_s)], "split"] = "test"
    mode = split_cfg["mode"]
    if (df["split"] == "val").sum() == 0:
        # e.g. training on TESS alone: hold out utterances of the training speakers for model selection only
        log.warning("No spare speaker for validation: using speaker-DEPENDENT validation (test stays unchanged)")
        tr = df.index[df["split"] == "train"]
        n_val = max(int(0.15 * len(tr)), df.loc[tr, "emotion"].nunique())
        _, va = train_test_split(tr, test_size=n_val, random_state=seed, stratify=df.loc[tr, "emotion"])
        df.loc[va, "split"] = "val"
        assert_no_leakage(df[df["split"] != "val"], "speaker_independent")
        mode = "dependent_val"
    assert_no_leakage(df, mode)
    for name, g in df.groupby("split"):
        log.info("split=%-6s n=%5d speakers=%3d", name, len(g), g["speaker_id"].nunique())
    return df.reset_index(drop=True)


def assert_no_leakage(df: pd.DataFrame, mode: str = "speaker_independent") -> None:
    """Hard failure if speakers or datasets cross split boundaries. Run on every split."""
    fit = df[df["split"].isin(["train", "val", "test"])]
    if mode in ("speaker_independent", "kfold"):
        sets = {s: set(g["speaker_id"]) for s, g in fit.groupby("split")}
        names = list(sets)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                shared = sets[names[i]] & sets[names[j]]
                if shared:
                    raise AssertionError(f"Speaker leakage between {names[i]} and {names[j]}: {sorted(shared)}")
    unseen_ds = set(df.loc[df["split"] == "unseen", "dataset"])
    if unseen_ds & set(fit["dataset"]):
        raise AssertionError(f"Dataset leakage: {unseen_ds & set(fit['dataset'])} are both unseen and used for training")
    if "md5" in df and df["md5"].notna().any() and df["md5"].duplicated().any():
        raise AssertionError("Identical audio files present in the split table")
