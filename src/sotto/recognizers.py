"""Speech recognizers behind one interface.

To add a model of a family listed in ADAPTERS, add a manifest entry (see
scripts/pin_model.py). For a new family, also write an adapter class here. The
engine, controller and settings need no change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from . import catalog, store
from .types import Transcription

SAMPLE_RATE = 16_000


class Stopped(Exception):
    """A read was abandoned because its result is no longer wanted."""


class Recognizer(Protocol):
    def __init__(self, path: Path, **options) -> None:
        """Load the model from a verified local folder. No network access."""

    def transcribe(
        self, audio: np.ndarray, language: str | None = None,
        stop: Callable[[], bool] = lambda: False,
    ) -> Transcription:
        """Read mono float32 audio at 16 kHz.

        language is what the user picked ("ja", "en"); None means either. Raise Stopped soon
        after stop() turns true. How soon decides the wait after the key is
        released, so check it as often as the model allows.
        """


def check_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio)
    if audio.ndim != 1 or audio.dtype != np.float32:
        raise ValueError(f"need 1-D float32 audio, got {audio.dtype} {audio.shape}")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinity")
    return audio


class HaasRecognizer:
    """Japanese only, on the CPU through ONNX Runtime. Reads are short, so stop()
    is checked only before one starts."""

    def __init__(self, path: Path, threads: int = 4) -> None:
        from ._vendor.haas.onnx.run import OnnxTranscriber

        self._model = OnnxTranscriber(path, provider="cpu", threads=threads)

    def transcribe(self, audio, language=None, stop=lambda: False, mode="intended") -> Transcription:
        audio = check_audio(audio)
        if stop():
            raise Stopped
        return Transcription(self._model.transcribe(audio, mode=mode), "ja")


class QwenRecognizer:
    """Multilingual, on the GPU through MLX.

    universal_hint is the language named to Qwen when the user picked none; None
    lets it detect. "en" does not stop it writing Japanese, and keeps English
    terms inside Japanese better (docs/v2-evaluation.md, "Language hint").
    """

    def __init__(self, path: Path, universal_hint: str | None = None) -> None:
        from mlx_audio.stt import load

        self.universal_hint = universal_hint
        self._model = load(str(path))
        self._stop: Callable[[], bool] = lambda: False
        # generate() has no way to stop early, but takes every token from
        # stream_generate(). mlx-audio wraps the real model, hence ._model.
        # tests/test_models.py fails if a new mlx-audio breaks this.
        inner = self._model._model
        tokens = inner.stream_generate

        def stoppable(*args, **kwargs):
            if self._stop():
                raise Stopped
            for item in tokens(*args, **kwargs):
                if self._stop():
                    raise Stopped
                yield item

        inner.stream_generate = stoppable

    def transcribe(self, audio, language=None, stop=lambda: False) -> Transcription:
        audio = check_audio(audio)
        # Far above real speech rates; only bounds a runaway generation.
        max_tokens = 64 + int(20 * len(audio) / SAMPLE_RATE)
        self._stop = stop
        try:
            # The string "auto" would be taken as a language name; None detects.
            out = self._model.generate(
                audio, language=language or self.universal_hint, max_tokens=max_tokens)
        finally:
            self._stop = lambda: False
        detected = next((s.get("language") for s in out.segments or []), None)
        return Transcription(out.text, detected)


ADAPTERS: dict[str, Callable[..., Recognizer]] = {
    "haas_onnx": HaasRecognizer,
    "qwen3_mlx": QwenRecognizer,
}


def load_recognizer(name: str) -> Recognizer:
    spec = catalog.manifest()[name]["recognizer"]
    model = ADAPTERS[spec["adapter"]](store.locate(name), **spec["options"])
    model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm up
    return model
