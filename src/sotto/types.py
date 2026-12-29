"""Shared value types passed between the v2 pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

BackendName = Literal["haas", "qwen"]


@dataclass(frozen=True)
class LanguagePrediction:
    """Full open-set LID distribution (label -> probability, not renormalized)."""

    probabilities: Mapping[str, float]
    speech_seconds: float


@dataclass(frozen=True)
class RouteDecision:
    backend: BackendName
    language: str | None  # None lets the backend detect the language itself
    reason: str


@dataclass(frozen=True)
class Transcription:
    text: str
    backend: str
    mode: str
    detected_language: str | None = None
