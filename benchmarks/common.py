"""Helpers shared by the v1 and v2 workers. Standard library + numpy only, so
the same file imports unchanged in both isolated environments."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import random
import resource
import time
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        if fmt != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: need 16 kHz mono PCM16, got {fmt}")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(path: Path, verify: bool = True) -> list[dict]:
    clips = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    seen: dict[str, str] = {}
    ids: set[str] = set()
    for c in clips:
        if c["id"] in ids:
            raise ValueError(f"duplicate clip id {c['id']}")
        ids.add(c["id"])
        if c["language"] != "none" and not (c.get("verbatim_ref") and c.get("intended_ref")):
            raise ValueError(f"{c['id']}: missing reference")
        if seen.setdefault(c["sha256"], c["split"]) != c["split"]:
            raise ValueError(f"{c['id']}: same audio appears in two splits")
        if verify:
            audio = path.parent / c["audio"]
            if sha256(audio) != c["sha256"]:
                raise ValueError(f"{c['id']}: audio hash mismatch")
            actual = len(load_wav(audio)) / SAMPLE_RATE
            if abs(actual - c["duration_s"]) > 0.02:
                raise ValueError(f"{c['id']}: duration mismatch ({actual:.2f}s)")
    return clips


def select(clips: list[dict], split: str, limit: int | None, seed: int = 0) -> list[dict]:
    """Clips of a split; `limit` keeps a fixed seeded sample per stratum."""
    strata: dict[str, list[dict]] = {}
    for c in clips:
        if split in (c["split"], "all"):
            strata.setdefault("mixed" if c["code_switch"] else c["language"], []).append(c)
    out = []
    for name in sorted(strata):
        rows = sorted(strata[name], key=lambda c: c["id"])
        random.Random(f"{seed}-{name}").shuffle(rows)
        out += rows[:limit]
    return out


# rusage_info_v4: a 16-byte uuid followed by 35 uint64 fields.
_RSS, _FOOTPRINT, _PEAK_FOOTPRINT = 6, 7, 28


class _RUsageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 35)]


_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def memory() -> dict:
    """Whole-process memory in MiB, from the OS (not MLX allocator counters)."""
    info = _RUsageV4()
    if _libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    mib = 1024 * 1024
    return {
        "rss_mib": info.v[_RSS] / mib,
        "footprint_mib": info.v[_FOOTPRINT] / mib,
        "peak_footprint_mib": info.v[_PEAK_FOOTPRINT] / mib,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / mib,
    }


class Timer:
    """`with Timer() as t: ...; t.ms`"""

    def __enter__(self):
        self._start = time.perf_counter_ns()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter_ns() - self._start) / 1e6


class Writer:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = path.open("w")

    def write(self, kind: str, **row) -> None:
        self._f.write(json.dumps({"kind": kind, **row}, ensure_ascii=False) + "\n")
        self._f.flush()
