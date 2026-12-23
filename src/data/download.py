"""Download the corpora from Kaggle (via kagglehub) straight into data/raw/<DATASET>/.

No environment variables needed. Public datasets usually download anonymously; if Kaggle asks for credentials,
run once:   python execute.py --stage download --login
(an interactive prompt asks for your Kaggle username and API key and stores them for you).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from src.utils.common import get_logger
from src.utils.config import resolve

log = get_logger("download")


AUDIO_EXTENSIONS = {".wav"}


def _has_audio(folder: Path) -> bool:
    """Check whether the destination already contains audio files."""
    return (
        folder.exists()
        and any(
            file.is_file() and file.suffix.lower() in AUDIO_EXTENSIONS
            for file in folder.rglob("*")
        )
    )


def kaggle_login() -> None:
    import kagglehub
    kagglehub.login()


def _kagglehub_download(slug: str, target: Path) -> None:
    """Download a Kaggle dataset into the specified destination."""

    cache = target.parent / ".kagglehub_cache"

    os.environ["KAGGLEHUB_CACHE"] = str(cache)

    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit(
            "Missing package. Run: pip install kagglehub"
        ) from exc

    # KaggleHub requires an empty output directory.
    # Create a temporary sibling directory for downloading.
    temp_target = target.parent / f".{target.name}_download_tmp"

    try:
        if temp_target.exists():
            shutil.rmtree(temp_target)

        temp_target.mkdir(parents=True, exist_ok=True)

        try:
            downloaded = kagglehub.dataset_download(
                slug,
                output_dir=str(temp_target)
            )

        except TypeError:
            # Compatibility with older KaggleHub versions.
            downloaded = kagglehub.dataset_download(slug)

            downloaded = Path(downloaded)

            if downloaded.resolve() != temp_target.resolve():
                shutil.copytree(
                    downloaded,
                    temp_target,
                    dirs_exist_ok=True
                )

        # Move downloaded contents into the permanent dataset folder.
        target.mkdir(parents=True, exist_ok=True)

        for item in temp_target.iterdir():
            destination = target / item.name

            if destination.exists():
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()

            shutil.move(str(item), str(destination))

        log.info("Dataset successfully saved to %s", target)

    except Exception as exc:
        msg = str(exc)
        hint = ""

        if any(
            key in msg.lower()
            for key in (
                "401",
                "403",
                "credential",
                "auth",
                "unauthor",
                "forbidden",
            )
        ):
            hint = (
                "\nKaggle needs credentials or terms acceptance. "
                "Run: python execute.py --stage download --login"
            )

        raise SystemExit(
            f"Download of '{slug}' failed: {msg}{hint}"
        ) from exc

    finally:
        shutil.rmtree(temp_target, ignore_errors=True)
        shutil.rmtree(cache, ignore_errors=True)


def download_datasets(
    cfg: dict,
    names: list[str] | None = None,
    downloader=None,
) -> dict[str, Path]:

    """Download requested datasets and retain them in data/raw/<DATASET>/."""

    d = cfg["data"]

    raw_root = resolve(d["raw_root"])
    raw_root.mkdir(parents=True, exist_ok=True)

    names = names or [
        name
        for name, spec in d["datasets"].items()
        if spec.get("enabled", True)
    ]

    unknown = [
        name for name in names
        if name not in d["datasets"]
    ]

    if unknown:
        raise SystemExit(
            f"Unknown datasets: {unknown}. "
            f"Known datasets: {list(d['datasets'])}"
        )

    downloader = downloader or _kagglehub_download

    out: dict[str, Path] = {}

    for name in names:

        spec = d["datasets"][name]
        target = raw_root / spec["dir"]

        # Skip only when actual audio files exist.
        if _has_audio(target):
            count = sum(
                1 for file in target.rglob("*")
                if file.is_file()
                and file.suffix.lower() in AUDIO_EXTENSIONS
            )

            log.info(
                "%s: %d audio files already present – skipping",
                name,
                count,
            )

            out[name] = target
            continue

        log.info(
            "%s: downloading %s -> %s",
            name,
            spec["kaggle"],
            target,
        )

        downloader(spec["kaggle"], target)

        count = sum(
            1 for file in target.rglob("*")
            if file.is_file()
            and file.suffix.lower() in AUDIO_EXTENSIONS
        )

        if count == 0:
            raise RuntimeError(
                f"{name}: download finished but no WAV files "
                f"were found in {target}"
            )

        log.info(
            "%s: %d WAV files ready in %s",
            name,
            count,
            target,
        )

        out[name] = target

    return out
