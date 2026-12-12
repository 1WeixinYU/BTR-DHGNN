"""Raw Elliptic++ file checks and single-attempt Google Drive download."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


OFFICIAL_DRIVE_FOLDER = (
    "https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l"
)


class RawDataError(RuntimeError):
    """Raised when required raw data are missing or invalid."""


@dataclass(frozen=True)
class FileStatus:
    name: str
    path: Path
    exists: bool
    size_bytes: int


def required_file_names(config: dict[str, Any]) -> list[str]:
    return [str(value) for value in config["files"].values()]


def check_raw_dataset(config: dict[str, Any]) -> list[FileStatus]:
    raw_dir = Path(config["raw_dir"])
    statuses: list[FileStatus] = []
    for name in required_file_names(config):
        path = raw_dir / name
        statuses.append(
            FileStatus(
                name=name,
                path=path,
                exists=path.is_file(),
                size_bytes=path.stat().st_size if path.is_file() else 0,
            )
        )
    return statuses


def missing_files(config: dict[str, Any]) -> list[str]:
    return [status.name for status in check_raw_dataset(config) if not status.exists]


def _collect_downloaded_files(download_root: Path, raw_dir: Path, names: list[str]) -> None:
    for name in names:
        destination = raw_dir / name
        if destination.exists():
            continue
        candidates = list(download_root.rglob(name))
        if candidates:
            shutil.copy2(candidates[0], destination)


def download_once(config: dict[str, Any], url: str = OFFICIAL_DRIVE_FOLDER) -> None:
    """Run exactly one gdown folder request, then validate required files."""

    raw_dir = Path(config["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not missing_files(config):
        return

    download_root = raw_dir / "_gdown_download"
    download_root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "gdown",
        "--folder",
        url,
        "--output",
        str(download_root),
    ]
    try:
        subprocess.run(command, check=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        raise RawDataError(
            "Elliptic++ automatic download failed after one attempt. "
            "Download the five Actors Dataset CSV files manually and place them in data/raw/."
        ) from exc

    _collect_downloaded_files(download_root, raw_dir, required_file_names(config))
    missing = missing_files(config)
    if missing:
        raise RawDataError(
            "Download completed but required files are still missing: " + ", ".join(missing)
        )

