"""Pure routing policy: which model writes the final text.

Without a Japanese model, the final model always does. With one, it takes only
confident Japanese: such a model may understand nothing else, so a wrong route to
it is much worse than a missed one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .types import LanguagePrediction, RouteDecision


@dataclass(frozen=True)
class RouterPolicy:
    min_speech_seconds: float = 2.0
    ja_min_probability: float = 0.85
    ja_min_margin: float = 0.20


def _valid(prediction: LanguagePrediction) -> bool:
    values = prediction.probabilities.values()
    return bool(values) and all(
        math.isfinite(p) and -1e-6 <= p <= 1 + 1e-6 for p in values
    )


def top_language(prediction: LanguagePrediction) -> str:
    return max(prediction.probabilities, key=prediction.probabilities.__getitem__)


def choose_route(
    preference: str,
    predictions: Sequence[LanguagePrediction] = (),
    speech_seconds: float = 0.0,
    policy: RouterPolicy = RouterPolicy(),
    *,
    final: str,
    japanese: str = "",
) -> RouteDecision:
    """Route one utterance.

    A manual `preference` ("ja"/"en") is authoritative and ignores LID.
    In "auto", every window in `predictions` must independently be confident
    Japanese for the Japanese model to be selected.
    """
    if preference == "ja":
        return RouteDecision(japanese or final, "ja", "manual_japanese")
    if preference == "en":
        return RouteDecision(final, "en", "manual_english")
    if preference != "auto":
        raise ValueError(f"Unknown language preference {preference!r}")
    if not japanese:
        return RouteDecision(final, None, "single_model")

    if not speech_seconds >= policy.min_speech_seconds:  # also catches NaN
        return RouteDecision(final, None, "short_speech")
    if not predictions:
        return RouteDecision(final, None, "no_prediction")
    if not all(_valid(p) for p in predictions):
        return RouteDecision(final, None, "invalid_prediction")
    if len({top_language(p) for p in predictions}) > 1:
        return RouteDecision(final, None, "conflicting_windows")
    if top_language(predictions[0]) != "ja":
        return RouteDecision(final, None, "not_japanese")

    for prediction in predictions:
        p_ja = prediction.probabilities["ja"]
        runner_up = max(
            (p for lang, p in prediction.probabilities.items() if lang != "ja"),
            default=0.0,
        )
        if p_ja < policy.ja_min_probability:
            return RouteDecision(final, None, "low_confidence")
        if p_ja - runner_up < policy.ja_min_margin:
            return RouteDecision(final, None, "low_margin")
    return RouteDecision(japanese, "ja", "confident_japanese")
