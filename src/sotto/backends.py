"""The helper models (speech detection, language detection) and the manager that
owns every loaded model. All take in-memory mono float32 audio at 16 kHz.

Heavy imports stay inside load(), so importing this module is cheap.
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np

from . import store
from .recognizers import Recognizer, check_audio, load_recognizer
from .types import LanguagePrediction, Transcription

SAMPLE_RATE = 16_000


class SileroGate:
    """Finds speech. Used for the no-speech check and for LID, never to crop
    what the recognizer hears."""

    THRESHOLD = 0.5
    MIN_SPEECH_MS = 100  # keeps one-word answers such as "はい"
    MIN_SILENCE_MS = 100
    PAD_MS = 30

    def load(self) -> None:
        from mlx_audio.vad import load

        self._model = load(str(store.locate("vad")))

    def spans(self, audio: np.ndarray) -> list[tuple[int, int]]:
        audio = check_audio(audio)
        if not len(audio):
            return []
        found = self._model.get_speech_timestamps(
            audio, sample_rate=SAMPLE_RATE, threshold=self.THRESHOLD,
            min_speech_duration_ms=self.MIN_SPEECH_MS,
            min_silence_duration_ms=self.MIN_SILENCE_MS, speech_pad_ms=self.PAD_MS,
        )
        return [(s["start"], s["end"]) for s in found]


class EcapaDetector:
    MAX_SECONDS = 30
    MIN_SAMPLES = SAMPLE_RATE // 10  # reflect padding needs a few frames

    def load(self) -> None:
        import mlx.core as mx

        from ._vendor.ecapa.mlx_model import LanguageIDModel

        root = store.locate("lid")
        labels = json.loads((root / "labels.json").read_text())
        self._codes = [l["code"] for l in sorted(labels, key=lambda l: l["id"])]
        model = LanguageIDModel(class_count=len(self._codes))
        model.load_weights(list(mx.load(str(root / "model.safetensors")).items()), strict=True)
        model.eval()  # otherwise BatchNorm uses batch statistics
        mx.eval(model.parameters())
        self._model = model

    def identify(self, audio: np.ndarray) -> LanguagePrediction:
        import mlx.core as mx

        from ._vendor.ecapa.frontend import compute_fbank

        audio = check_audio(audio)[: self.MAX_SECONDS * SAMPLE_RATE]
        if len(audio) < self.MIN_SAMPLES:
            raise ValueError("too little audio for language detection")
        features = mx.array(compute_fbank(audio, 60)[None])
        # The model returns log-probabilities; a second softmax would be wrong.
        probs = np.array(mx.exp(self._model(features))[0].astype(mx.float32))
        return LanguagePrediction(
            {c: float(p) for c, p in zip(self._codes, probs)}, len(audio) / SAMPLE_RATE
        )


class ModelManager:
    """Loads and runs the models an engine configuration needs. Use from one thread.

    warm: every configured recognizer stays loaded.
    lazy: only the last-used recognizer stays loaded.
    """

    def __init__(self, recognizers: Sequence[str], *, lid: bool = False, policy: str = "warm") -> None:
        if policy not in ("warm", "lazy"):
            raise ValueError(f"unknown model policy {policy!r}")
        self.policy = policy
        self._names = tuple(recognizers)
        self.gate = SileroGate()
        self.lid = EcapaDetector() if lid else None
        self._loaded: dict[str, Recognizer] = {}

    @classmethod
    def for_config(cls, config, policy: str = "warm") -> "ModelManager":
        return cls(config.recognizers, lid=bool(config.japanese_model), policy=policy)

    def load(self) -> None:
        for name in self._names:  # fail before loading anything if one is absent
            store.locate(name)
        self.gate.load()
        self.gate.spans(np.zeros(SAMPLE_RATE, dtype=np.float32))
        if self.lid:
            self.lid.load()
            self.lid.identify(np.zeros(3 * SAMPLE_RATE, dtype=np.float32))
        if self.policy == "warm":
            for name in self._names:
                self.recognizer(name)

    def recognizer(self, name: str) -> Recognizer:
        if name not in self._loaded:
            if self.policy == "lazy":
                self.close()
            self._loaded[name] = load_recognizer(name)
        return self._loaded[name]

    def close(self) -> None:
        """Free the recognizers' memory."""
        import gc

        import mlx.core as mx

        self._loaded.clear()
        gc.collect()
        mx.clear_cache()

    def speech_spans(self, audio):
        return self.gate.spans(audio)

    def identify(self, audio) -> LanguagePrediction:
        if self.lid is None:
            raise RuntimeError("language detection is not loaded")
        return self.lid.identify(audio)

    def transcribe(self, name, audio, language=None, stop=lambda: False) -> Transcription:
        return self.recognizer(name).transcribe(audio, language, stop)
