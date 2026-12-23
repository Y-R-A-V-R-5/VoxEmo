"""File-level audio inspection, shared by dataset QC and inference-time input validation."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf


class InputValidationError(ValueError):
    """Raised when an audio file cannot be used. Message is safe to show to API clients."""


def inspect_audio(path: str | Path, silence_peak_threshold: float = 1e-4) -> dict:
    """Decode a file once and report basic properties. Never raises; errors go in `error`."""
    out = {"sample_rate": np.nan, "duration": np.nan, "channels": np.nan, "peak": np.nan, "md5": None, "error": None}
    try:
        raw = Path(path).read_bytes()
        out["md5"] = hashlib.md5(raw).hexdigest()
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        if data.size == 0:
            raise ValueError("file contains no samples")
        if not np.isfinite(data).all():
            raise ValueError("file contains NaN/inf samples")
        out.update(sample_rate=int(sr), duration=float(data.shape[0] / sr),
                   channels=int(data.shape[1]), peak=float(np.abs(data).max()))
    except Exception as exc:  # corrupted header, truncated file, unsupported codec, ...
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def validate_for_inference(path: str | Path, limits: dict) -> dict:
    """Validate an uploaded file against deployment limits. Returns the inspection dict."""
    path = Path(path)
    if not path.exists():
        raise InputValidationError("File not found")
    if path.suffix.lower() not in limits["allowed_extensions"]:
        raise InputValidationError(f"Unsupported file type '{path.suffix}'. Allowed: {limits['allowed_extensions']}")
    if path.stat().st_size > limits["max_upload_mb"] * 1024 * 1024:
        raise InputValidationError(f"File larger than {limits['max_upload_mb']} MB")
    info = inspect_audio(path)
    if info["error"]:
        raise InputValidationError("Audio could not be decoded (corrupt or unsupported file)")
    if info["duration"] < limits["min_duration_sec"]:
        raise InputValidationError(f"Audio shorter than {limits['min_duration_sec']} s")
    if info["duration"] > limits["max_duration_sec"]:
        raise InputValidationError(f"Audio longer than {limits['max_duration_sec']} s")
    if info["peak"] < 1e-4:
        raise InputValidationError("Audio is silent")
    return info
