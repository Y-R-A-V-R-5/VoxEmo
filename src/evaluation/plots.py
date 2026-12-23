"""Plots. Each one answers a specific question (noted in its title/axis)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def confusion_plot(cm, labels, path: Path, title: str, normalize: bool = True) -> None:
    cm = np.asarray(cm, dtype=float)
    show = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(show, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{show[i, j]:.2f}" if normalize else int(show[i, j]), ha="center", va="center",
                    fontsize=8, color="white" if show[i, j] > 0.5 * show.max() else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title + (" (row-normalised)" if normalize else ""))
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def per_class_plot(per_class: dict, path: Path, title: str) -> None:
    df = pd.DataFrame(per_class).T[["precision", "recall", "f1"]]
    ax = df.plot(kind="bar", figsize=(8, 4.5), ylim=(0, 1))
    ax.set_title(title); ax.set_ylabel("score"); plt.xticks(rotation=30)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def calibration_plot(y_true, proba, path: Path, title: str, bins: int = 10) -> None:
    conf, pred = proba.max(1), proba.argmax(1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean()); ys.append(correct[m].mean())
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot([0, 1], [0, 1], "k--", label="perfect"); ax[0].plot(xs, ys, "o-", label="model")
    ax[0].set_xlabel("mean confidence"); ax[0].set_ylabel("accuracy"); ax[0].set_title(title + " – reliability"); ax[0].legend()
    ax[1].hist(conf[correct == 1], bins=20, alpha=0.6, label="correct"); ax[1].hist(conf[correct == 0], bins=20, alpha=0.6, label="wrong")
    ax[1].set_xlabel("confidence"); ax[1].set_title("Confidence distribution"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def history_plot(h: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(h["train_loss"], label="train"); ax[0].plot(h["val_loss"], label="val"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(h["train_acc"], label="train acc"); ax[1].plot(h["val_acc"], label="val acc")
    ax[1].plot(h["val_macro_f1"], label="val macro-F1"); ax[1].set_title("Accuracy / macro-F1"); ax[1].legend()
    ax[2].plot(h["lr"]); ax[2].set_yscale("log"); ax[2].set_title("Learning rate")
    for a in ax:
        a.set_xlabel("epoch")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def bar_compare(df: pd.DataFrame, x: str, y: str, path: Path, title: str, err: str | None = None, log_y: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(df)), 4.5))
    ax.bar(df[x], df[y], yerr=df[err] if err and err in df else None, capsize=3)
    if log_y:
        ax.set_yscale("log")
    ax.set_title(title); ax.set_ylabel(y); plt.xticks(rotation=35, ha="right")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
