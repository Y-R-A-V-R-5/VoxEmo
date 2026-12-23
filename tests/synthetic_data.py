"""Tiny fake corpora with the REAL naming conventions, for tests and smoke runs.

    python -m tests.synthetic_data --out data/raw_synthetic
The 'emotion' is encoded in pitch/loudness so a model can actually learn something.
Also plants one corrupt file, one silent file and one exact duplicate to exercise data QC.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

_PITCH = {"neutral": 120, "happy": 220, "sad": 90, "angry": 180, "fearful": 260, "disgust": 150}


def _clip(emotion: str, sr: int, dur: float, rng) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    f0 = _PITCH[emotion] * (1 + 0.05 * rng.standard_normal())
    sig = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in (1, 2, 3))
    amp = {"angry": 0.8, "happy": 0.6, "sad": 0.2}.get(emotion, 0.4)
    return (amp * sig / 3 + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def _write(path: Path, emotion: str, sr: int, rng, dur=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, _clip(emotion, sr, dur or rng.uniform(1.0, 2.0), rng), sr)


def make_synthetic_raw(root: Path, seed: int = 0, extras: bool = True) -> Path:
    rng = np.random.default_rng(seed)
    emos = list(_PITCH)
    r_code = {"neutral": 1, "happy": 3, "sad": 4, "angry": 5, "fearful": 6, "disgust": 7}
    for actor in range(1, 9):                                              # RAVDESS, 48 kHz
        for e in emos:
            for rep in (1, 2):
                _write(root / "RAVDESS" / f"Actor_{actor:02d}" / f"03-01-{r_code[e]:02d}-01-01-{rep:02d}-{actor:02d}.wav", e, 48000, rng)
    s_code = {"neutral": "n", "happy": "h", "sad": "sa", "angry": "a", "fearful": "f", "disgust": "d"}
    for spk in ("DC", "JE", "JK", "KL"):                                   # SAVEE, 44.1 kHz
        for e in emos:
            for i in (1, 2, 3):
                _write(root / "SAVEE" / "ALL" / f"{spk}_{s_code[e]}{i:02d}.wav", e, 44100, rng)
    t_name = {"neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry", "fearful": "fear", "disgust": "disgust"}
    for spk in ("OAF", "YAF"):                                             # TESS, 24.4 kHz, 2 speakers
        for e in emos:
            for w in ("back", "bar", "base"):
                _write(root / "TESS" / f"{spk}_{t_name[e]}" / f"{spk}_{w}_{t_name[e]}.wav", e, 24414, rng)
    c_code = {"neutral": "NEU", "happy": "HAP", "sad": "SAD", "angry": "ANG", "fearful": "FEA", "disgust": "DIS"}
    for actor in range(1001, 1007):                                        # CREMA-D, 16 kHz
        for e in emos:
            for sent in ("DFA", "IEO"):
                _write(root / "CREMA-D" / "AudioWAV" / f"{actor}_{sent}_{c_code[e]}_XX.wav", e, 16000, rng)
    if extras:
        bad = root / "CREMA-D" / "AudioWAV" / "1001_ITS_ANG_XX.wav"
        bad.write_bytes(b"RIFF....this is not audio")                       # corrupt
        sf.write(root / "CREMA-D" / "AudioWAV" / "1002_ITS_SAD_XX.wav", np.zeros(16000, dtype=np.float32), 16000)  # silent
        src = root / "CREMA-D" / "AudioWAV" / "1003_DFA_HAP_XX.wav"
        shutil.copy(src, root / "CREMA-D" / "AudioWAV" / "1003_IEO_HAP_XX.wav.bak")
        shutil.copy(src, root / "CREMA-D" / "AudioWAV" / "1003_TIE_HAP_XX.wav")  # exact duplicate bytes
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw_synthetic")
    a = ap.parse_args()
    print("written to", make_synthetic_raw(Path(a.out)))
