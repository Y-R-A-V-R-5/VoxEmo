
"""Helpers shared by the experiment notebooks:
load one suite, summarise seeds, and the standard plots.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.compare import load_profile, load_registry
from src.suites import suite_configs
from src.utils.config import load_config, resolve
from src.utils.ids import config_key, label_of


METRICS = [
    "val_macro_f1",
    "test_macro_f1",
    "test_uar",
    "test_accuracy",
    "test_mcc",
    "test_roc_auc",
    "test_ece",
]

TIMES = [
    "train_time_s",
    "time_to_best_s",
    "time_after_best_s",
    "mean_epoch_s",
    "best_epoch",
    "epochs_run",
]

PURPLE, PINK, CYAN, GREY = "#6d5efc", "#ec4899", "#06b6d4", "#94a3b8"


def _base(model: str | None = None) -> dict:
    cfg = load_config()
    cfg["model"] = model or cfg["models"]["baseline"]
    return cfg


# FIX 1: Support models as an alias for arch.
def _canonical_suite(suite: str) -> str:
    aliases = {
        "models": "arch",
    }
    return aliases.get(suite, suite)


def registry() -> pd.DataFrame:
    df = load_registry()

    for c in METRICS + TIMES + [
        "n_params",
        "feat_dim_in",
        "feat_dim_out",
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def suite_runs(
    suite: str,
    model: str | None = None,
) -> pd.DataFrame:
    """
    Every finished run (one row per seed) of every configuration
    in a suite, with variant and label columns.

    'models' is an alias for 'arch'.
    """
    suite = _canonical_suite(suite)

    reg = registry()
    rows = []

    for variant, cfg in suite_configs(_base(model), suite):
        key = config_key(cfg)

        sub = reg[reg["config_key"] == key].copy()

        if not sub.empty:
            sub["variant"] = variant
            sub["label"] = label_of(cfg)
            rows.append(sub)

    out = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame()
    )

    if out.empty:
        raise FileNotFoundError(
            f"No finished runs for suite '{suite}'. "
            f"Run: python benchmark.py {suite} --seeds 42 123 26"
        )

    return out


# FIX 2: Do not call suite_runs() here.
# Otherwise, missing() fails when zero experiments are completed.
def missing(
    suite: str,
    model: str | None = None,
) -> list[str]:
    """
    Return variants with no finished runs.

    Works even when none of the experiments have finished.
    """
    suite = _canonical_suite(suite)

    reg = registry()
    base = _base(model)

    completed_keys = set(reg["config_key"].dropna())

    missing_variants = []

    for variant, cfg in suite_configs(base, suite):
        key = config_key(cfg)

        if key not in completed_keys:
            missing_variants.append(variant)

    return missing_variants


def summarise(
    runs: pd.DataFrame,
    by: str = "variant",
) -> pd.DataFrame:
    """Mean and std over seeds."""

    g = runs.groupby(by, sort=False)

    out = g[METRICS + TIMES + [
        "feat_dim_out",
        "n_params",
    ]].mean()

    out["test_f1_std"] = g["test_macro_f1"].std()
    out["seeds"] = g["seed"].nunique()
    out["label"] = g["label"].first()
    out["features"] = g["features"].first()

    return out.reset_index()


def baseline_row(model: str | None = None) -> pd.Series:
    return summarise(
        suite_runs("baseline", model)
    ).iloc[0]


def with_delta(
    summ: pd.DataFrame,
    base: pd.Series,
) -> pd.DataFrame:
    s = summ.copy()

    s["Δ F1"] = s.test_macro_f1 - base.test_macro_f1

    noise = np.sqrt(
        s.test_f1_std.fillna(np.nan) ** 2
        + (
            0
            if np.isnan(base.test_f1_std)
            else base.test_f1_std
        ) ** 2
    )

    s["verdict"] = np.where(
        s.test_f1_std.isna() | np.isnan(base.test_f1_std),
        "need ≥2 seeds",
        np.where(
            s["Δ F1"].abs() <= noise,
            "within seed noise",
            np.where(
                s["Δ F1"] > 0,
                "better",
                "worse",
            ),
        ),
    )

    return s


# ------------------------------------------------------------------
# PLOTS
# ------------------------------------------------------------------

def metric_bars(
    summ: pd.DataFrame,
    base: pd.Series | None,
    cols=("test_macro_f1", "test_uar", "val_macro_f1"),
    title="",
):
    fig, axes = plt.subplots(
        1,
        len(cols),
        figsize=(4.4 * len(cols), 0.55 * len(summ) + 1.8),
        sharey=True,
    )

    for ax, c in zip(np.atleast_1d(axes), cols):
        d = summ.sort_values("test_macro_f1")

        ax.barh(
            d.variant,
            d[c],
            color=PURPLE,
            xerr=d.test_f1_std if c == "test_macro_f1" else None,
            capsize=3,
        )

        if base is not None:
            ax.axvline(
                base[c],
                color=PINK,
                ls="--",
                label="baseline",
            )
            ax.legend(loc="lower right")

        ax.set_title(c.replace("_", " "))
        ax.set_xlim(
            max(0, d[c].min() - 0.08),
            min(1, d[c].max() + 0.05),
        )

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def time_breakdown(summ: pd.DataFrame):
    d = summ.sort_values("time_to_best_s")

    fig, ax = plt.subplots(
        1,
        3,
        figsize=(16, 0.5 * len(d) + 2.6),
    )

    ax[0].barh(
        d.variant,
        d.time_to_best_s,
        color=PURPLE,
        label="until best epoch",
    )

    ax[0].barh(
        d.variant,
        d.time_after_best_s,
        left=d.time_to_best_s,
        color="#cbd5e1",
        label="early-stopping patience",
    )

    ax[0].set(
        title="Total training time = to best epoch + patience",
        xlabel="seconds",
    )
    ax[0].legend()

    ax[1].barh(
        d.variant,
        d.mean_epoch_s,
        color=CYAN,
    )
    ax[1].set(title="Mean seconds per epoch")

    ax[2].barh(
        d.variant,
        d.best_epoch,
        color=PINK,
        alpha=.85,
    )

    ax[2].barh(
        d.variant,
        d.epochs_run - d.best_epoch,
        left=d.best_epoch,
        color="#cbd5e1",
    )

    ax[2].set(
        title="Best epoch (colour) of epochs run (grey)"
    )

    for a in ax[1:]:
        a.set_yticklabels([])

    plt.tight_layout()
    plt.show()


def convergence(
    runs: pd.DataFrame,
    title: str = "",
):
    """Validation macro-F1 against wall-clock time."""

    fig, ax = plt.subplots(figsize=(9, 4.4))

    best = (
        runs.sort_values("val_macro_f1", ascending=False)
        .drop_duplicates("variant")
    )

    for _, r in best.iterrows():
        p = (
            resolve("artifacts")
            / "experiments"
            / r.exp_id
            / "history.json"
        )

        if not p.exists():
            continue

        h = json.loads(p.read_text())
        t = np.cumsum(h["epoch_time_sec"])

        ax.plot(
            t,
            h["val_macro_f1"],
            lw=1.4,
            label=r.variant,
        )

        ax.plot(
            t[h["best_epoch"] - 1],
            h["val_macro_f1"][h["best_epoch"] - 1],
            "k.",
            ms=7,
        )

    ax.set(
        xlabel="training time (s)",
        ylabel="validation macro-F1",
        title=title or "Learning curves (dot = checkpoint kept)",
    )

    ax.legend(fontsize=7, ncol=2)
    plt.show()


def per_class_f1(runs: pd.DataFrame) -> pd.DataFrame:
    rows = {}

    for _, r in runs.iterrows():
        m = json.loads(
            (
                resolve("artifacts")
                / "experiments"
                / r.exp_id
                / "metrics.json"
            ).read_text()
        )

        rows.setdefault(r.variant, []).append({
            k: v["f1"]
            for k, v in m["test"]["per_class"].items()
        })

    return pd.DataFrame({
        v: pd.DataFrame(x).mean()
        for v, x in rows.items()
    }).T


def per_class_heatmap(
    runs: pd.DataFrame,
    base_variant: str | None = None,
):
    pc = per_class_f1(runs)

    fig, ax = plt.subplots(
        1,
        2 if base_variant in pc.index else 1,
        figsize=(
            13 if base_variant in pc.index else 7,
            0.45 * len(pc) + 2,
        ),
    )

    ax = np.atleast_1d(ax)

    ax[0].imshow(
        pc.values,
        cmap="viridis",
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    ax[0].set_xticks(
        range(pc.shape[1]),
        pc.columns,
        rotation=30,
    )

    ax[0].set_yticks(
        range(len(pc)),
        pc.index,
    )

    ax[0].set_title("Test F1 per emotion")

    for i in range(pc.shape[0]):
        for j in range(pc.shape[1]):
            ax[0].text(
                j,
                i,
                f"{pc.values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="w" if pc.values[i, j] < .6 else "k",
            )

    if base_variant in pc.index:
        d = pc - pc.loc[base_variant]
        v = max(.05, np.abs(d.values).max())

        ax[1].imshow(
            d.values,
            cmap="RdBu",
            vmin=-v,
            vmax=v,
            aspect="auto",
        )

        ax[1].set_xticks(
            range(d.shape[1]),
            d.columns,
            rotation=30,
        )

        ax[1].set_yticks(
            range(len(d)),
            d.index,
        )

        ax[1].set_title(f"Change vs {base_variant}")

        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                ax[1].text(
                    j,
                    i,
                    f"{d.values[i, j]:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                )

    plt.tight_layout()
    plt.show()

    return pc


def architecture_profile() -> pd.DataFrame:
    prof = load_profile()

    if prof is None:
        raise FileNotFoundError(
            "Run: python execute.py --stage profile"
        )

    return prof


def family_of(column: str) -> str:
    for prefix, fam in (
        ("d_mfcc", "mfcc_delta"),
        ("dd_mfcc", "mfcc_delta2"),
        ("mfcc", "mfcc"),
        ("mel", "mel"),
        ("chroma", "chroma"),
        ("rms", "energy"),
        ("zcr", "energy"),
        ("log2_f0", "pitch"),
        ("voiced", "pitch"),
    ):
        if column.startswith(prefix):
            return fam

    return "spectral"


def dropped_by_family(exp_id: str) -> pd.Series:
    red = json.loads(
        (
            resolve("artifacts")
            / "experiments"
            / exp_id
            / "reduction.json"
        ).read_text()
    )

    return pd.Series(
        [family_of(c) for c in red["dropped"]],
        dtype="object",
    ).value_counts()


def coefficient_strip(spec: str, ax) -> None:
    """Draw which coefficient indices a specification keeps."""

    if "-" not in spec:
        ax.axis("off")
        return

    name, rng = spec.split("-", 1)
    lo, hi, n = (int(v) for v in rng.split("/"))

    ax.imshow(
        [[1 if lo <= i < hi else 0 for i in range(n)]],
        cmap="Purples",
        aspect="auto",
        vmin=0,
        vmax=1.3,
    )

    ax.set_yticks([])
    ax.set_xticks([0, n - 1])
    ax.set_title(spec, fontsize=8, loc="left")