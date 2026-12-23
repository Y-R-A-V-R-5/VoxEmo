"""Dataset-specific adapters.

Each adapter turns ONE file path into a dict of normalised metadata, or None when the
filename does not follow the corpus convention. Everything corpus-specific lives here
so the rest of the pipeline only ever sees the unified manifest schema.

Normalised raw emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised
(the common-label mapping is applied afterwards, driven by configs/data.yaml).
"""
from __future__ import annotations

import re
from pathlib import Path

from src.utils.common import get_logger

log = get_logger("adapters")

# ------------------------------------------------------------------ RAVDESS
# 03-01-06-01-02-01-12.wav = modality-vocal_channel-emotion-intensity-statement-repetition-actor
_RAVDESS_EMO = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}


def parse_ravdess(path: Path) -> dict | None:
    parts = path.stem.split("-")
    if len(parts) != 7 or not all(p.isdigit() for p in parts):
        return None
    modality, channel, emo, intensity, statement, repetition, actor = (int(p) for p in parts)
    if emo not in _RAVDESS_EMO:
        return None
    return {
        "speaker_local": f"{actor:02d}",
        "gender": "female" if actor % 2 == 0 else "male",
        "raw_emotion": _RAVDESS_EMO[emo],
        "intensity": {1: "normal", 2: "strong"}.get(intensity, "unknown"),
        "vocal_channel": channel,
        "statement": statement,
    }


# ------------------------------------------------------------------ SAVEE
# DC_a01.wav = speaker_emotion+index   (a anger, d disgust, f fear, h happiness, n neutral, sa sadness, su surprise)
_SAVEE_RE = re.compile(r"^(DC|JE|JK|KL)_(a|d|f|h|n|sa|su)(\d+)$", re.IGNORECASE)
_SAVEE_EMO = {"a": "angry", "d": "disgust", "f": "fearful", "h": "happy", "n": "neutral", "sa": "sad", "su": "surprised"}


def parse_savee(path: Path) -> dict | None:
    m = _SAVEE_RE.match(path.stem)
    if not m:
        return None
    spk, emo, _ = m.groups()
    return {"speaker_local": spk.upper(), "gender": "male", "raw_emotion": _SAVEE_EMO[emo.lower()],
            "intensity": "unknown"}


# ------------------------------------------------------------------ TESS
# OAF_back_angry.wav = speaker_word_emotion ; folder names are inconsistent across releases,
# so the FILENAME is the source of truth.  Only two speakers exist (OAF, YAF).
_TESS_EMO = {"angry": "angry", "disgust": "disgust", "fear": "fearful", "happy": "happy", "neutral": "neutral",
             "sad": "sad", "ps": "surprised", "surprise": "surprised", "surprised": "surprised"}


def parse_tess(path: Path) -> dict | None:
    parts = path.stem.split("_")
    if len(parts) < 3 or parts[0].upper() not in ("OAF", "YAF"):
        return None
    emo = _TESS_EMO.get(parts[-1].lower())
    if emo is None:
        return None
    return {"speaker_local": parts[0].upper(), "gender": "female", "raw_emotion": emo, "intensity": "unknown",
            "word": parts[1].lower()}


# ------------------------------------------------------------------ CREMA-D
# 1001_DFA_ANG_XX.wav = actor_sentence_emotion_intensity
_CREMA_RE = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})$")
_CREMA_EMO = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
_CREMA_INT = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}


def parse_cremad(path: Path) -> dict | None:
    m = _CREMA_RE.match(path.stem)
    if not m or m.group(3) not in _CREMA_EMO:
        return None
    actor, sentence, emo, inten = m.groups()
    return {"speaker_local": actor, "gender": "unknown", "raw_emotion": _CREMA_EMO[emo],
            "intensity": _CREMA_INT.get(inten, "unknown"), "statement": sentence}


ADAPTERS = {"RAVDESS": parse_ravdess, "SAVEE": parse_savee, "TESS": parse_tess, "CREMA-D": parse_cremad}


def discover(dataset: str, raw_root: Path, folder: str, ravdess_channels: list[int] | None = None) -> list[dict]:
    """Walk one corpus directory and return one record per recognised WAV file."""
    root = raw_root / folder
    if not root.exists():
        raise FileNotFoundError(f"{dataset}: directory not found: {root}")
    parser = ADAPTERS[dataset]
    records, skipped = [], 0
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".wav" or path.name.startswith("."):
            continue
        meta = parser(path)
        if meta is None:
            skipped += 1
            continue
        if dataset == "RAVDESS" and ravdess_channels and meta["vocal_channel"] not in ravdess_channels:
            continue
        spk = meta.pop("speaker_local")
        records.append({
            "file_id": f"{dataset}/{path.relative_to(root).as_posix()}",
            "dataset": dataset,
            "speaker_id": f"{dataset}_{spk}",
            "rel_path": path.relative_to(raw_root).as_posix(),
            **meta,
        })
    if skipped:
        log.warning("%s: %d WAV files did not match the naming convention and were skipped", dataset, skipped)
    if not records:
        raise ValueError(f"{dataset}: no recognisable audio files under {root}")
    return records
