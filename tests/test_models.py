"""Opt-in checks with the real models: SOTTO_MODEL_TESTS=1 uv run pytest -m models

Needs `sotto-v2 download` and `python benchmarks/make_smoke.py` first.
"""

import os
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SMOKE = ROOT / "benchmarks" / "fixtures" / "smoke"
sys.path.insert(0, str(ROOT / "benchmarks"))

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not os.environ.get("SOTTO_MODEL_TESTS"), reason="opt-in"),
]


@pytest.fixture(scope="module")
def models():
    def blocked(*a, **k):
        raise AssertionError("network access attempted")

    patch = pytest.MonkeyPatch()
    patch.setattr(socket.socket, "connect", blocked)
    patch.setattr(socket, "getaddrinfo", blocked)
    from sotto.backends import ModelManager

    m = ModelManager(("haas", "qwen"), lid=True)
    m.load()
    yield m
    patch.undo()


def clip(name):
    from common import load_wav

    return load_wav(SMOKE / f"{name}.wav")


def test_language_probabilities_sum_to_one(models):
    p = models.identify(clip("ja-01")).probabilities
    assert len(p) == 107 and sum(p.values()) == pytest.approx(1, abs=1e-3)
    assert max(p, key=p.get) == "ja"
    en = models.identify(clip("en-01")).probabilities
    assert max(en, key=en.get) == "en"


def test_both_recognizers_offline_from_memory_without_writing_files(models, monkeypatch):
    import builtins

    writes, real = [], builtins.open

    def spy(file, mode="r", *a, **k):
        if set(mode) & set("wax+"):
            writes.append(str(file))
        return real(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    ja = models.recognizer("haas").transcribe(clip("ja-02")).text
    en = models.recognizer("qwen").transcribe(clip("en-01"), language="en").text
    assert "あの会社" in ja and "しないで" in ja
    assert "not merge" in en
    assert writes == []


def test_qwen_stops_between_tokens_and_still_works_after(models):
    """Fails if an mlx-audio upgrade breaks the hook in QwenRecognizer."""
    from sotto.recognizers import Stopped

    qwen, calls = models.recognizer("qwen"), []
    with pytest.raises(Stopped):
        qwen.transcribe(clip("en-01"), stop=lambda: calls.append(1) or len(calls) > 3)
    assert len(calls) == 4
    assert "not merge" in qwen.transcribe(clip("en-01")).text


def test_haas_modes_differ_on_fillers(models):
    haas = models.recognizer("haas")
    assert "えー" not in haas.transcribe(clip("ja-01"), mode="intended").text
    with pytest.raises(ValueError):
        haas.transcribe(clip("ja-01"), mode="polished")


@pytest.mark.parametrize("name", ["silence-01", "noise-01"])
def test_non_speech_is_rejected(models, name):
    assert models.speech_spans(clip(name)) == []


def test_quiet_speech_is_kept(models):
    assert models.speech_spans(clip("ja-02") * 0.02)


@pytest.mark.parametrize(
    "bad", [np.zeros((2, 100), np.float32), np.zeros(100), np.full(16000, np.nan, np.float32)]
)
def test_invalid_audio_is_refused(models, bad):
    with pytest.raises(ValueError):
        models.speech_spans(bad)


def test_empty_audio_has_no_speech(models):
    assert models.speech_spans(np.zeros(0, np.float32)) == []


def test_lazy_policy_keeps_one_recognizer():
    from sotto.backends import ModelManager

    m = ModelManager(("haas", "qwen"), policy="lazy")
    m.recognizer("haas"), m.recognizer("qwen")
    assert list(m._loaded) == ["qwen"]
