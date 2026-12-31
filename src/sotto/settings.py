"""Settings, in the same file Sotto 1.x used.

A 1.x file keeps its hotkey, microphone, language and hold/toggle choices; its
other keys are ignored. It is copied to config-1.x.toml first, for anyone going
back. Previews of 2.0 used their own folder, which is moved here.
"""

from __future__ import annotations

import logging
import shutil
import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import tomli_w

from . import catalog

log = logging.getLogger(__name__)

_SUPPORT = Path.home() / "Library" / "Application Support"
SETTINGS_PATH = _SUPPORT / "sotto" / "config.toml"
PREVIEW_PATH = _SUPPORT / "sotto-v2" / "config.toml"

CHOICES = {
    "hotkey": ("alt_r", "alt_l", "cmd_r", "f13"),
    "language": ("auto", "ja", "en"),
    "input_mode": ("hold", "toggle"),
    "model_policy": ("warm", "lazy"),
    # "" means: no live text / no separate Japanese model
    "final_model": tuple(catalog.recognizers()),
    "draft_model": ("", *catalog.recognizers()),
    "japanese_model": ("", *catalog.recognizers()),
}


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        log.warning("Could not read %s (%s); using defaults", path, type(e).__name__)
        return {}


def _bring_forward(path: Path, preview: Path) -> None:
    """Back up a 1.x file, then move the preview's files here if there are any."""
    backup = path.with_name("config-1.x.toml")
    if path.exists() and not backup.exists() and "whisper_model" in _read(path):
        shutil.copy2(path, backup)
    if preview.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for old in (preview.with_name("verified-models.json"), preview):
            if old.exists():
                old.replace(path.with_name(old.name))


@dataclass
class Settings:
    hotkey: str = "alt_r"
    language: str = "auto"
    input_mode: str = "hold"
    input_device: str = "default"
    final_model: str = "qwen"
    draft_model: str = "qwen"
    japanese_model: str = ""
    model_policy: str = "warm"
    lid_min_speech_seconds: float = 2.0
    lid_window_seconds: float = 3.0
    lid_ja_min_probability: float = 0.85
    lid_ja_min_margin: float = 0.20

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        """Keep valid known values; warn and use the default for bad ones."""
        good = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            if isinstance(f.default, float):
                ok = type(value) in (int, float) and 0 <= value <= 60
                if "probability" in f.name or "margin" in f.name:
                    ok = ok and value <= 1
                ok = ok and not (f.name == "lid_window_seconds" and value < 1)
            else:
                ok = isinstance(value, str) and value in CHOICES.get(f.name, (value,))
            if ok:
                good[f.name] = value
            else:
                log.warning("Ignoring invalid setting %s; using the default", f.name)
        return cls(**good)

    @classmethod
    def load(cls, path: Path | None = None, preview: Path | None = None) -> "Settings":
        path, preview = path or SETTINGS_PATH, preview or PREVIEW_PATH
        try:
            _bring_forward(path, preview)
        except OSError as e:
            log.warning("Could not bring older settings forward (%s)", type(e).__name__)
        data = _read(path)
        if data.get("input_mode") == "streaming":  # 1.x; live text now always shows
            data["input_mode"] = "toggle"
        return cls.from_dict(data)

    def save(self, path: Path | None = None) -> None:
        path = path or SETTINGS_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(tomli_w.dumps(asdict(self)).encode())
        tmp.replace(path)
