"""Deterministic output policy. There is no generative cleanup in v2.

Only invisible or structural characters change here. Words, punctuation,
digits, case and interior spacing are left exactly as the recognizer wrote them.
"""

from __future__ import annotations

import re

# C0/C1 controls except tab and newline, plus zero-width space and BOM.
# ZWJ/ZWNJ are kept: they are meaningful in emoji and several scripts.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b\ufeff]")


def normalize_output(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _CONTROL_RE.sub("", text).strip()
