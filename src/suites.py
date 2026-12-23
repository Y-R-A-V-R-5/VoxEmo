
"""Experiment suites. Every suite changes ONE thing relative to the baseline
(rnn + mfcc-0/40/40), so any difference in the result can be attributed
to that change.

  baseline  the reference run
  arch      every architecture preset, baseline features
  models    alias for arch
  features  each of the 6 feature families on its own, baseline architecture
  coeffs    different MFCC / mel coefficient ranges, baseline architecture
  combine   all six families together, raw vs. redundancy-reduced, baseline architecture

Suites overlap on purpose. An overlapping configuration is one experiment,
trained once and shown in every suite that contains it.
"""

from __future__ import annotations

import re

from src.feature_engineering.spec import BASE_FEATURES, SIX_FAMILIES
from src.utils.config import deep_merge
from src.utils.ids import config_key

FAMILIES = SIX_FAMILIES
ALL_SIX = SIX_FAMILIES

COEFFS = [
    "mfcc-0/13/40",
    "mfcc-0/20/40",
    "mfcc-0/40/40",
    "mfcc-1/13/40",
    "mfcc-13/40/40",
    "mel-0/16/64",
    "mel-32/64/64",
    "mel-0/64/64",
]

SUITES = ["baseline", "arch", "models", "features", "coeffs", "combine"]


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


def _feat(groups: list[str], **transform) -> dict:
    return {
        "features": {
            "groups": groups,
            **({"transform": transform} if transform else {}),
        }
    }


def suite_runs(suite: str, cfg: dict) -> list[tuple[str, dict]]:
    """List of (variant_name, config_override)."""

    # Allow models as an alias for architecture comparisons.
    if suite == "models":
        suite = "arch"

    base = cfg["models"]["baseline"]
    model = cfg.get("model", base)

    if suite == "baseline":
        return [
            (f"{base}_mfcc40", {
                "model": base,
                **_feat(BASE_FEATURES),
            })
        ]

    if suite == "arch":
        return [
            (m, {
                "model": m,
                **_feat(BASE_FEATURES),
            })
            for m in cfg["models"]["presets"]
        ]

    if suite == "features":
        return [
            (slug(f), {
                "model": model,
                **_feat([f]),
            })
            for f in FAMILIES
        ]

    if suite == "coeffs":
        return [
            (slug(c), {
                "model": model,
                **_feat([c]),
            })
            for c in COEFFS
        ]

    if suite == "combine":
        return [
            ("all6_raw", {
                "model": model,
                **_feat(ALL_SIX),
            }),
            ("all6_corr0.90", {
                "model": model,
                **_feat(ALL_SIX, corr_threshold=0.90),
            }),
            ("all6_pca0.95", {
                "model": model,
                **_feat(ALL_SIX, pca_components=0.95),
            }),
            # MFCC is a DCT of the log-mel spectrum.
            # Drop mel and shrink MFCC by hand.
            ("all5_compact", {
                "model": model,
                **_feat([
                    "mfcc-0/13/40",
                    "chroma-0/12/12",
                    "spectral",
                    "energy",
                    "pitch",
                ]),
            }),
        ]

    raise KeyError(
        f"Unknown suite '{suite}'. Available suites: {SUITES}"
    )


def suite_configs(base: dict, suite: str) -> list[tuple[str, dict]]:
    """(variant, full config) for every run of a suite."""

    return [
        (variant, deep_merge(base, override))
        for variant, override in suite_runs(suite, base)
    ]


def suite_membership(base: dict) -> dict[str, list[tuple[str, str]]]:
    """config_key -> [(suite, variant)] for every unique configuration."""

    out: dict[str, list[tuple[str, str]]] = {}

    for suite in SUITES:
        # Avoid recording the same architecture suite twice.
        if suite == "models":
            continue

        for variant, cfg in suite_configs(base, suite):
            out.setdefault(config_key(cfg), []).append((suite, variant))

    return out