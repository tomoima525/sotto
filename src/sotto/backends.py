"""Local model adapters. All take in-memory mono float32 audio at 16 kHz.

Heavy imports stay inside load(), so importing this module is cheap.
"""

from __future__ import annotations

import json

import numpy as np

from . import store
from .types import LanguagePrediction, Transcription

SAMPLE_RATE = 16_000


def check_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio)
    if audio.ndim != 1 or audio.dtype != np.float32:
        raise ValueError(f"need 1-D float32 audio, got {audio.dtype} {audio.shape}")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinity")
    return audio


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


class HaasBackend:
    """Japanese recognizer, on the CPU through ONNX Runtime."""

    def __init__(self, threads: int = 4) -> None:
        self.threads = threads

    def load(self) -> None:
        from ._vendor.haas.onnx.run import OnnxTranscriber

        self._model = OnnxTranscriber(
            store.locate("haas"), provider="cpu", threads=self.threads
        )

    def transcribe(self, audio, language="ja", mode="intended") -> Transcription:
        text = self._model.transcribe(check_audio(audio), mode=mode)
        return Transcription(text, "haas", mode, "ja")


class QwenBackend:
    """Multilingual recognizer, on the GPU through MLX. It has no
    intended/verbatim switch: the output style is whatever the model produces."""

    def load(self) -> None:
        from mlx_audio.stt import load

        self._model = load(str(store.locate("qwen")))

    def transcribe(self, audio, language=None, mode="native") -> Transcription:
        audio = check_audio(audio)
        # Far above real speech rates; only bounds a runaway generation.
        max_tokens = 64 + int(20 * len(audio) / SAMPLE_RATE)
        # language=None means auto. The string "auto" would be sent as a language.
        out = self._model.generate(audio, language=language, max_tokens=max_tokens)
        detected = next((s.get("language") for s in out.segments or []), None)
        return Transcription(out.text, "qwen", mode, detected)


class ModelManager:
    """Owns the models. Call only from one thread.

    warm: both recognizers stay loaded.
    lazy: only the last-used recognizer stays loaded.
    """

    def __init__(self, policy: str = "warm", haas_threads: int = 4) -> None:
        if policy not in ("warm", "lazy"):
            raise ValueError(f"unknown model policy {policy!r}")
        self.policy = policy
        self.gate, self.lid = SileroGate(), EcapaDetector()
        self._make = {"haas": lambda: HaasBackend(haas_threads), "qwen": QwenBackend}
        self._asr: dict = {}

    def load(self) -> None:
        for name in store.NAMES:  # fail before loading anything if one is absent
            store.locate(name)
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        self.gate.load()
        self.gate.spans(silence)
        self.lid.load()
        self.lid.identify(np.zeros(3 * SAMPLE_RATE, dtype=np.float32))
        if self.policy == "warm":
            self.backend("haas")
            self.backend("qwen")

    def backend(self, name: str):
        if name not in self._asr:
            if self.policy == "lazy":
                self.evict()
            model = self._make[name]()
            model.load()
            model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm up
            self._asr[name] = model
        return self._asr[name]

    def evict(self) -> None:
        import gc

        import mlx.core as mx

        self._asr.clear()
        gc.collect()
        mx.clear_cache()

    def speech_spans(self, audio):
        return self.gate.spans(audio)

    def identify(self, audio) -> LanguagePrediction:
        return self.lid.identify(audio)

    def transcribe(self, audio, route) -> Transcription:
        return self.backend(route.backend).transcribe(audio, language=route.language)
