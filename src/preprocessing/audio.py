"""Audio loading and standardisation. The SAME functions are used for training and inference."""
from __future__ import annotations

import librosa
import numpy as np


def standardize(y: np.ndarray, pp: dict) -> np.ndarray:
    """Trim -> normalise -> fix length. Input is already mono at pp['sample_rate']."""
    if pp["trim_silence"] and len(y):
        y, _ = librosa.effects.trim(y, top_db=pp["trim_top_db"])
    if pp["normalize"] == "peak" and len(y):
        peak = float(np.max(np.abs(y)))
        if peak > 0:
            y = y / peak
    target = int(round(pp["sample_rate"] * pp["duration"]["target_sec"]))
    if len(y) >= target:
        start = (len(y) - target) // 2 if pp["duration"]["crop"] == "center" else 0
        y = y[start:start + target]
    else:
        y = np.pad(y, (0, target - len(y)))
    return y.astype(np.float32)


def load_audio(path: str, pp: dict) -> np.ndarray:
    """Decode, mix to mono, resample to the target rate, then standardise."""
    y, _ = librosa.load(path, sr=pp["sample_rate"], mono=pp["mono"])
    return standardize(y, pp)
