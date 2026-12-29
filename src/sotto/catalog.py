"""Which models exist. The data is in model_manifest.json.

An entry with a "recognizer" section can turn speech into text; its adapter names
the class in recognizers.py that runs it. The other entries ("vad", "lid") are
fixed helpers.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


@lru_cache
def manifest() -> dict:
    return json.loads(Path(__file__).with_name("model_manifest.json").read_text())


def recognizers() -> dict[str, str]:
    """Recognizer id -> label for menus."""
    return {k: v["recognizer"]["label"] for k, v in manifest().items() if "recognizer" in v}


def size(names) -> int:
    """Download size in bytes."""
    return sum(f["size"] for n in names for f in manifest()[n]["files"].values())
