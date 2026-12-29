import math
from functools import partial

import pytest

from sotto import router
from sotto.router import RouterPolicy
from sotto.types import LanguagePrediction

choose_route = partial(router.choose_route, final="qwen", japanese="haas")


def pred(seconds=3.0, **probs):
    return LanguagePrediction(probs, seconds)


@pytest.mark.parametrize("pref,model,lang", [("ja", "haas", "ja"), ("en", "qwen", "en")])
def test_manual_choice_overrides_lid(pref, model, lang):
    contrary = pred(ja=0.0, en=1.0) if pref == "ja" else pred(ja=1.0, en=0.0)
    route = choose_route(pref, [contrary], 0.1)
    assert (route.model, route.language) == (model, lang)


def test_unknown_preference_is_an_error():
    with pytest.raises(ValueError):
        choose_route("fr")


@pytest.mark.parametrize(
    "predictions,seconds,model,reason",
    [
        ([pred(ja=0.99, en=0.01)], 3.0, "haas", "confident_japanese"),
        ([pred(ja=0.85, en=0.10)], 2.0, "haas", "confident_japanese"),  # exact limits
        ([pred(ja=0.8499, en=0.10)], 3.0, "qwen", "low_confidence"),
        ([pred(ja=0.99, en=0.01)], 1.999, "qwen", "short_speech"),
        ([pred(ja=0.99, en=0.01)], math.nan, "qwen", "short_speech"),
        ([pred(en=0.99, ja=0.01)], 3.0, "qwen", "not_japanese"),
        ([pred(ko=0.9, ja=0.05)], 3.0, "qwen", "not_japanese"),
        ([pred(en=0.6, ko=0.4)], 3.0, "qwen", "not_japanese"),  # no ja label
        ([pred(ja=0.9), pred(en=0.9, ja=0.1)], 5.0, "qwen", "conflicting_windows"),
        ([pred(ja=0.95), pred(ja=0.5, en=0.4)], 5.0, "qwen", "low_confidence"),
        ([pred(ja=math.nan, en=0.1)], 3.0, "qwen", "invalid_prediction"),
        ([pred(ja=1.7, en=0.1)], 3.0, "qwen", "invalid_prediction"),
        ([pred()], 3.0, "qwen", "invalid_prediction"),
        ([], 3.0, "qwen", "no_prediction"),
    ],
)
def test_auto_routing(predictions, seconds, model, reason):
    route = choose_route("auto", predictions, seconds)
    assert (route.model, route.reason) == (model, reason)


def test_margin_applies_independently_of_probability():
    policy = RouterPolicy(ja_min_probability=0.5, ja_min_margin=0.2)
    assert choose_route("auto", [pred(ja=0.55, en=0.45)], 3, policy).reason == "low_margin"


def test_uncertain_routes_leave_language_detection_to_qwen():
    assert choose_route("auto", [pred(en=0.99)], 3.0).language is None


@pytest.mark.parametrize("pref,lang", [("auto", None), ("ja", "ja"), ("en", "en")])
def test_without_a_japanese_model_the_final_model_does_everything(pref, lang):
    route = router.choose_route(pref, [pred(ja=0.99)], 3.0, final="other")
    assert (route.model, route.language) == ("other", lang)
