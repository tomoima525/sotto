"""Shared value types passed between the v2 pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class LanguagePrediction:
    """Full open-set LID distribution (label -> probability, not renormalized)."""

    probabilities: Mapping[str, float]
    speech_seconds: float


@dataclass(frozen=True)
class RouteDecision:
    model: str  # catalog id
    language: str | None  # None lets the model detect the language itself
    reason: str


@dataclass(frozen=True)
class Transcription:
    text: str
    detected_language: str | None = None
