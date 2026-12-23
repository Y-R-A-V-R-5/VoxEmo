"""Feature analysis on TRAIN data only: mutual-information ranking and correlation heatmap."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.feature_engineering.extractors import functionals


def analyze_features(X_train: np.ndarray, y_train: np.ndarray, names: list[str], out_dir: Path, top: int = 30,
                     max_samples: int = 3000, seed: int = 0,
                     families: list[str] | None = None) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_train), min(len(X_train), max_samples), replace=False)
    F = functionals(np.asarray(X_train[idx]))
    fnames = [f"{s}:{n}" for s in ("mean", "std", "min", "max", "median") for n in names]
    mi = mutual_info_classif(F, y_train[idx], random_state=seed)
    rank = pd.DataFrame({"feature": fnames, "mutual_info": mi}).sort_values("mutual_info", ascending=False)
    rank.to_csv(out_dir / "mutual_info_ranking.csv", index=False)

    if families:
        fam = pd.DataFrame({"family": families * 5, "mutual_info": mi})
        agg = fam.groupby("family")["mutual_info"].agg(["mean", "max", "count"]).sort_values("mean", ascending=False)
        agg.to_csv(out_dir / "family_importance.csv")
        fig, ax = plt.subplots(figsize=(7, 3 + 0.4 * len(agg)))
        ax.barh(agg.index[::-1], agg["mean"][::-1])
        ax.set_xlabel("mean mutual information with emotion (train only)")
        ax.set_title("Which feature family is most informative on its own?")
        fig.tight_layout(); fig.savefig(out_dir / "family_importance.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    t = rank.head(top).iloc[::-1]
    ax.barh(t["feature"], t["mutual_info"])
    ax.set_xlabel("Mutual information with emotion label (train only)")
    ax.set_title(f"Top {top} utterance-level features")
    fig.tight_layout(); fig.savefig(out_dir / "mutual_info_top.png", dpi=130); plt.close(fig)

    keep = rank.head(40)["feature"].tolist()
    corr = pd.DataFrame(F, columns=fnames)[keep].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(keep))); ax.set_xticklabels(keep, rotation=90, fontsize=6)
    ax.set_yticks(range(len(keep))); ax.set_yticklabels(keep, fontsize=6)
    fig.colorbar(im); ax.set_title("Correlation among the 40 most informative features")
    fig.tight_layout(); fig.savefig(out_dir / "correlation_top40.png", dpi=130); plt.close(fig)
    return rank
