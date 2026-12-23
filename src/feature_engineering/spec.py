"""Feature specs.

A spec is a family name, optionally with a coefficient slice written ``name-x/y/N``:
compute N coefficients (or bands/bins) of the family and keep indices x .. y-1 (Python slice, 0-based).

    mfcc-0/13/40    classic MFCC-13: c0..c12 of 40 computed
    mfcc-1/13/40    same without c0 (the overall-loudness term)
    mfcc-13/40/40   only the fine, high-order coefficients
    mel-0/32/64     the 32 lowest mel bands of 64
    chroma          shorthand for chroma-0/12/12

Families without coefficients (spectral, energy, pitch, voice_quality) take no slice.
"""
from __future__ import annotations

from dataclasses import dataclass

SLICEABLE = ("mfcc", "mfcc_delta", "mfcc_delta2", "mel", "chroma")
FIXED = ("spectral", "energy", "pitch", "voice_quality")
FAMILIES = SLICEABLE + FIXED
SIX_FAMILIES = ["mfcc-0/40/40", "mel-0/64/64", "chroma-0/12/12", "spectral", "energy", "pitch"]
BASE_FEATURES = ["mfcc-0/40/40"]


def default_n(name: str, params: dict) -> int:
    return {"mel": params["n_mels"], "chroma": 12}.get(name, params["n_mfcc"])


@dataclass(frozen=True)
class Spec:
    name: str
    lo: int = 0
    hi: int = 0
    n: int = 0

    @property
    def sliced(self) -> bool:
        return self.name in SLICEABLE

    @property
    def label(self) -> str:
        return f"{self.name}-{self.lo}/{self.hi}/{self.n}" if self.sliced else self.name

    @property
    def unit(self) -> tuple[str, int]:
        """What is cached on disk: the full family at N coefficients."""
        return (self.name, self.n if self.sliced else 0)


def parse_spec(text: str, params: dict) -> Spec:
    name, _, rest = text.partition("-")
    if name not in FAMILIES:
        raise ValueError(f"unknown feature family '{name}'. Known: {list(FAMILIES)}")
    if name in FIXED:
        if rest:
            raise ValueError(f"'{name}' has no coefficients to slice (got '{text}')")
        return Spec(name)
    if not rest:
        n = default_n(name, params)
        return Spec(name, 0, n, n)
    try:
        lo, hi, n = (int(v) for v in rest.split("/"))
    except ValueError:
        raise ValueError(f"'{text}' must look like {name}-x/y/N, e.g. {name}-0/13/40") from None
    if name == "chroma" and n != 12:
        raise ValueError("chroma always has N=12 bins")
    if not 0 <= lo < hi <= n:
        raise ValueError(f"'{text}': need 0 <= x < y <= N")
    return Spec(name, lo, hi, n)


def specs_from_cfg(features_cfg: dict) -> list[Spec]:
    specs = [parse_spec(g, features_cfg["params"]) for g in features_cfg["groups"]]
    labels = [s.label for s in specs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate feature specs: {labels}")
    return specs
