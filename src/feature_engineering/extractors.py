"""Frame-level acoustic feature groups and utterance-level functionals.

Every group returns (T, d) with the same T = 1 + n_samples // hop_length, so groups can be concatenated.
Reliability notes (see README): F0 (pyin) and voice-quality measures are noisy on short, emotional,
resampled speech; spectral/MFCC features are cheap and robust; pyin is the most expensive group.
"""
from __future__ import annotations

import librosa
import numpy as np

from src.feature_engineering.catalog import NOTES
from src.feature_engineering.spec import Spec, specs_from_cfg


def _fit_T(a: np.ndarray, T: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.shape[0] >= T:
        return a[:T]
    return np.pad(a, ((0, T - a.shape[0]), (0, 0)))


def _mfcc(y, sr, p, ctx):
    if "mfcc" not in ctx:
        ctx["mfcc"] = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=p["n_mfcc"], n_fft=p["n_fft"],
                                            hop_length=p["hop_length"], n_mels=p["n_mels"])
    return ctx["mfcc"].T


def _mfcc_delta(y, sr, p, ctx):
    _mfcc(y, sr, p, ctx)
    return librosa.feature.delta(ctx["mfcc"], order=1).T


def _mfcc_delta2(y, sr, p, ctx):
    _mfcc(y, sr, p, ctx)
    return librosa.feature.delta(ctx["mfcc"], order=2).T


def _mel(y, sr, p, ctx):
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=p["n_fft"], hop_length=p["hop_length"], n_mels=p["n_mels"])
    return librosa.power_to_db(m, ref=1.0, top_db=80.0).T


def _spectral(y, sr, p, ctx):
    kw = dict(y=y, sr=sr, n_fft=p["n_fft"], hop_length=p["hop_length"])
    cols = [librosa.feature.spectral_centroid(**kw), librosa.feature.spectral_bandwidth(**kw),
            librosa.feature.spectral_rolloff(**kw),
            librosa.feature.spectral_flatness(y=y, n_fft=p["n_fft"], hop_length=p["hop_length"]),
            librosa.feature.spectral_contrast(**kw, n_bands=p["contrast_bands"], fmin=p["contrast_fmin"])]
    return np.concatenate(cols, axis=0).T


def _energy(y, sr, p, ctx):
    rms = librosa.feature.rms(y=y, frame_length=p["n_fft"], hop_length=p["hop_length"])
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=p["n_fft"], hop_length=p["hop_length"])
    return np.concatenate([rms, zcr], axis=0).T


def _pitch(y, sr, p, ctx):
    f0, voiced, _ = librosa.pyin(y, fmin=p["f0_fmin"], fmax=p["f0_fmax"], sr=sr,
                                 frame_length=p["pyin_frame_length"], hop_length=p["hop_length"])
    f0 = np.nan_to_num(f0, nan=0.0)
    log_f0 = np.where(f0 > 0, np.log2(np.maximum(f0, 1e-6)), 0.0)   # 0 marks unvoiced frames
    return np.stack([log_f0, voiced.astype(np.float32)], axis=0).T


def _chroma(y, sr, p, ctx):
    return librosa.feature.chroma_stft(y=y, sr=sr, n_fft=p["n_fft"], hop_length=p["hop_length"], n_chroma=12).T


def voice_quality_vector(y: np.ndarray, sr: int) -> np.ndarray:
    """Utterance-level [jitter_local, shimmer_local, HNR_dB] via Praat (parselmouth). NaN -> 0."""
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    out = []
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
        out.append(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        out.append(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    except Exception:
        out += [0.0, 0.0]
    try:
        out.append(call(snd.to_harmonicity(), "Get mean", 0, 0))
    except Exception:
        out.append(0.0)
    return np.nan_to_num(np.array(out, dtype=np.float32), nan=0.0)


def _voice_quality(y, sr, p, ctx):
    T = 1 + len(y) // p["hop_length"]
    return np.tile(voice_quality_vector(y, sr)[None, :], (T, 1))      # broadcast across time


GROUPS = {"mfcc": _mfcc, "mfcc_delta": _mfcc_delta, "mfcc_delta2": _mfcc_delta2, "mel": _mel,
          "spectral": _spectral, "energy": _energy, "pitch": _pitch, "chroma": _chroma, "voice_quality": _voice_quality}


def family_sequence(y: np.ndarray, sr: int, p: dict, name: str, n: int, ctx: dict | None = None) -> np.ndarray:
    """Full (T, d) output of one family computed with N coefficients (N = 0 for fixed families)."""
    ctx = {} if ctx is None else ctx
    T = 1 + len(y) // p["hop_length"]
    if name.startswith("mfcc"):
        p = {**p, "n_mfcc": n}
        ctx = ctx.setdefault(("mfcc", n), {})
    elif name == "mel":
        p = {**p, "n_mels": n}
    return _fit_T(GROUPS[name](y, sr, p, ctx), T)


def extract_by_spec(y: np.ndarray, sr: int, features_cfg: dict) -> list[tuple[Spec, np.ndarray]]:
    """One (Spec, (T, d)) pair per requested feature, with coefficient slices applied."""
    ctx: dict = {}
    out = []
    for spec in specs_from_cfg(features_cfg):
        arr = family_sequence(y, sr, features_cfg["params"], spec.name, spec.n, ctx)
        out.append((spec, arr[:, spec.lo:spec.hi] if spec.sliced else arr))
    return out


def extract_sequence(y: np.ndarray, sr: int, features_cfg: dict) -> np.ndarray:
    """(T, D) float32 matrix for one standardised clip."""
    return np.concatenate([a for _, a in extract_by_spec(y, sr, features_cfg)], axis=1).astype(np.float32)


def column_names(spec: Spec, width: int, params: dict) -> list[str]:
    if spec.name in ("mfcc", "mfcc_delta", "mfcc_delta2"):
        prefix = {"mfcc": "", "mfcc_delta": "d_", "mfcc_delta2": "dd_"}[spec.name]
        return [f"{prefix}mfcc_c{i}" for i in range(spec.lo, spec.hi)]
    if spec.name == "mel":
        return [f"mel_b{i}" for i in range(spec.lo, spec.hi)]
    if spec.name == "chroma":
        return [f"chroma_{NOTES[i]}" for i in range(spec.lo, spec.hi)]
    fixed = {"spectral": ["centroid", "bandwidth", "rolloff", "flatness"]
                         + [f"contrast_{i}" for i in range(params["contrast_bands"] + 1)],
             "energy": ["rms", "zcr"], "pitch": ["log2_f0", "voiced"],
             "voice_quality": ["jitter", "shimmer", "hnr"]}[spec.name]
    assert len(fixed) == width, (spec.name, len(fixed), width)
    return fixed


def feature_names(features_cfg: dict, sr: int = 16000) -> list[str]:
    """Column names matching extract_sequence."""
    p = features_cfg["params"]
    dummy = (np.random.default_rng(0).standard_normal(sr) * 0.1).astype(np.float32)
    names: list[str] = []
    for spec, arr in extract_by_spec(dummy, sr, features_cfg):
        names += column_names(spec, arr.shape[1], p)
    return names


def feature_families(features_cfg: dict, sr: int = 16000) -> list[str]:
    """Spec label of every column (to aggregate analysis per family)."""
    dummy = (np.random.default_rng(0).standard_normal(sr) * 0.1).astype(np.float32)
    return [s.label for s, a in extract_by_spec(dummy, sr, features_cfg) for _ in range(a.shape[1])]


def functionals(seq: np.ndarray) -> np.ndarray:
    """(N, T, D) -> (N, 5*D): mean, std, min, max, median over time (for analysis / classical models)."""
    return np.concatenate([seq.mean(1), seq.std(1), seq.min(1), seq.max(1), np.median(seq, axis=1)], axis=1)
