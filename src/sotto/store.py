"""Pinned model files: download, verify and locate them.

Dictation never downloads. `locate` is offline and raises if a file is missing
or has the wrong size; `fetch` is the explicit setup step and also checks
SHA-256 for every file the hub publishes one for.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Callable

NAMES = ("vad", "lid", "haas", "qwen")


class ModelNotReady(RuntimeError):
    pass


@lru_cache
def manifest() -> dict:
    return json.loads(Path(__file__).with_name("model_manifest.json").read_text())


def _snapshot(name: str, offline: bool) -> Path:
    from huggingface_hub import snapshot_download

    entry = manifest()[name]
    return Path(snapshot_download(
        entry["repo"], revision=entry["revision"],
        allow_patterns=list(entry["files"]), local_files_only=offline,
    ))


def _check(name: str, root: Path, hashes: bool) -> Path:
    entry = manifest()[name]
    for rel, want in entry["files"].items():
        path = root / rel
        if not path.is_file() or path.stat().st_size != want["size"]:
            raise ModelNotReady(f"{name}: {rel} is missing or incomplete")
        if hashes and want["sha256"]:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != want["sha256"]:
                    raise ModelNotReady(f"{name}: {rel} failed its checksum")
    return root / entry["subdir"]


def locate(name: str, hashes: bool = False) -> Path:
    try:
        root = _snapshot(name, offline=True)
    except OSError as e:  # includes the hub's LocalEntryNotFoundError
        raise ModelNotReady(f"{name}: not downloaded; run `sotto download`") from e
    return _check(name, root, hashes)


def missing() -> list[str]:
    out = []
    for name in NAMES:
        try:
            locate(name)
        except ModelNotReady:
            out.append(name)
    return out


def fetch(progress: Callable[[str], None] = lambda name: None) -> None:
    for name in NAMES:
        progress(name)
        _check(name, _snapshot(name, offline=False), hashes=True)
