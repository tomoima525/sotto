"""Pinned model files: download, verify and locate them.

Dictation never downloads. `locate` is offline and returns a path only for
files whose SHA-256 matches the manifest. Hashing gigabytes on every launch is
slow, so a large file that passed is remembered by size and mtime; if either
changes, or there is no record, it is hashed again.
"""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Callable

from .settings import SETTINGS_PATH

log = logging.getLogger(__name__)

NAMES = ("vad", "lid", "haas", "qwen")
VERIFIED_PATH = SETTINGS_PATH.with_name("verified-models.json")
ALWAYS_HASH_BELOW = 20_000_000  # bytes; cheap enough to check on every launch


class ModelNotReady(RuntimeError):
    pass


@lru_cache
def manifest() -> dict:
    return json.loads(Path(__file__).with_name("model_manifest.json").read_text())


def _snapshot(name: str, offline: bool, force: bool = False) -> Path:
    from huggingface_hub import snapshot_download

    entry = manifest()[name]
    return Path(snapshot_download(
        entry["repo"], revision=entry["revision"], allow_patterns=list(entry["files"]),
        local_files_only=offline, force_download=force,
    ))


def _verified() -> dict:
    try:
        data = json.loads(VERIFIED_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _remember(sha256: str, stamp: list[int]) -> None:
    try:
        VERIFIED_PATH.parent.mkdir(parents=True, exist_ok=True)
        VERIFIED_PATH.write_text(json.dumps(_verified() | {sha256: stamp}))
    except OSError:  # only costs a re-hash next time
        log.warning("Could not record model verification")


def _check(name: str, root: Path) -> Path:
    entry = manifest()[name]
    for rel, want in entry["files"].items():
        path = root / rel
        if not path.is_file() or path.stat().st_size != want["size"]:
            raise ModelNotReady(f"{name}: {rel} is missing or incomplete")
        stat = path.stat()
        stamp = [stat.st_size, stat.st_mtime_ns]
        large = stat.st_size >= ALWAYS_HASH_BELOW
        if large and _verified().get(want["sha256"]) == stamp:
            continue
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want["sha256"]:
                raise ModelNotReady(f"{name}: {rel} failed its checksum")
        if large:
            _remember(want["sha256"], stamp)
    return root / entry["subdir"]


def locate(name: str) -> Path:
    try:
        root = _snapshot(name, offline=True)
    except OSError as e:  # includes the hub's LocalEntryNotFoundError
        raise ModelNotReady(f"{name}: not downloaded; run `sotto-v2 download`") from e
    return _check(name, root)


def missing() -> list[str]:
    out = []
    for name in NAMES:
        try:
            locate(name)
        except ModelNotReady as e:
            log.info("%s", e)
            out.append(name)
    return out


def fetch(progress: Callable[[str], None] = lambda name: None) -> None:
    for name in NAMES:
        progress(name)
        try:
            _check(name, _snapshot(name, offline=False))
        except ModelNotReady:  # a damaged cached copy: replace it once
            _check(name, _snapshot(name, offline=False, force=True))
