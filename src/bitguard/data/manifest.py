"""Checksum manifest verification for raw data artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .raw import RawDataError


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_manifest(config: dict[str, Any]) -> dict[str, str]:
    """Verify the existing raw checksum manifest when one is available."""

    manifest_path = Path(config["splits_dir"]) / "raw_manifest.sha256"
    if not manifest_path.exists():
        return {}
    verified: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative_path = line.split(maxsplit=1)
        path = Path(relative_path.strip())
        if not path.exists():
            raise RawDataError(f"Raw manifest target is missing: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise RawDataError(f"Raw file checksum changed: {path}")
        verified[str(path)] = actual
    return verified
