"""v2 settings. Stored apart from v1 so both versions can be installed.

On first run, compatible v1 choices (hotkey, microphone, language, hold/toggle)
are copied in. v1's file is only read. Its cleanup, Whisper and streaming keys
have no meaning in v2 and are ignored, so they can never enable an LLM.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import tomli_w

from . import catalog

log = logging.getLogger(__name__)

_SUPPORT = Path.home() / "Library" / "Application Support"
SETTINGS_PATH = _SUPPORT / "sotto-v2" / "config.toml"
V1_PATH = _SUPPORT / "sotto" / "config.toml"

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
_FROM_V1 = ("hotkey", "language", "input_mode", "input_device")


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
    def load(cls, path: Path | None = None, v1_path: Path | None = None) -> "Settings":
        path, v1_path = path or SETTINGS_PATH, v1_path or V1_PATH
        source = path if path.exists() else v1_path
        try:
            data = tomllib.loads(source.read_text())
        except FileNotFoundError:
            return cls()
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
            log.warning("Could not read %s (%s); using defaults", source, type(e).__name__)
            return cls()
        if source == v1_path:
            data = {k: data[k] for k in _FROM_V1 if k in data}
            if data.get("input_mode") == "streaming":
                data["input_mode"] = "toggle"  # same gesture, without the preview
        return cls.from_dict(data)

    def save(self, path: Path | None = None) -> None:
        path = path or SETTINGS_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(tomli_w.dumps(asdict(self)).encode())
        tmp.replace(path)
