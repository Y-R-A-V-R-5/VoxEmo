"""Dataset-level plots and summaries written to reports/data_analysis/."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def dataset_report(full: pd.DataFrame, usable: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = usable.groupby("dataset").agg(files=("file_id", "count"), speakers=("speaker_id", "nunique"),
                                            mean_duration=("duration", "mean"),
                                            sample_rates=("sample_rate", lambda s: sorted(s.astype(int).unique().tolist())))
    summary.to_csv(out_dir / "dataset_summary.csv")
    usable.groupby(["dataset", "speaker_id"]).size().rename("files").reset_index().to_csv(
        out_dir / "speaker_counts.csv", index=False)

    ct = pd.crosstab(usable["dataset"], usable["emotion"])
    ax = ct.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("files"); ax.set_title("Emotion distribution per dataset (usable files)")
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(out_dir / "emotion_by_dataset.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for ds, g in usable.groupby("dataset"):
        ax.hist(g["duration"], bins=40, alpha=0.55, label=ds)
    ax.set_xlabel("duration (s)"); ax.set_ylabel("files"); ax.legend(); ax.set_title("Duration by dataset")
    fig.tight_layout(); fig.savefig(out_dir / "duration_hist.png", dpi=130); plt.close(fig)

    sr = pd.crosstab(usable["dataset"], usable["sample_rate"].astype(int))
    ax = sr.plot(kind="bar", figsize=(7, 4)); ax.set_title("Native sampling rates (all resampled in preprocessing)")
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(out_dir / "sampling_rates.png", dpi=130); plt.close()

    st = full.groupby(["dataset", "status"]).size().unstack(fill_value=0)
    st.to_csv(out_dir / "quality_status.csv")
