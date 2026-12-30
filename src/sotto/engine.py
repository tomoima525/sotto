"""The dictation engine: live text while speaking, final text on release.

It knows models only by catalog id and does not depend on which ones are
configured. All methods run on the controller's worker thread.

The recording is cut into parts at pauses. While a part is open, the draft model
re-reads it every quarter second; drafts are only ever shown. When a part ends,
the final model reads it once, and those reads joined are the result. Parts that
end while the user is still talking are read then, so release waits only for the
last one. A recording without a pause is one part, read whole.

Reading a long recording in one go is not safe: Qwen can drop or garble whole
passages when the language changes (docs/v2-evaluation.md, "Long recordings").
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np

from ._vendor.haas.common.live import PhraseConfig, PhraseSegmenter
from .output import normalize_output
from .recognizers import Stopped
from .router import RouterPolicy, choose_route
from .types import LanguagePrediction, RouteDecision, Transcription

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME = SAMPLE_RATE // 10  # the segmenter decides speech or silence per frame
Span = tuple[int, int]  # sample offsets of detected speech


@dataclass(frozen=True)
class EngineConfig:
    final_model: str = "qwen"
    draft_model: str = "qwen"  # "" turns live text off
    japanese_model: str = ""  # finalizes confident Japanese; "" uses final_model
    policy: RouterPolicy = field(default_factory=RouterPolicy)
    lid_window_seconds: float = 3.0
    min_speech_seconds: float = 0.1
    pause_seconds: float = 1.0  # ends a part
    max_part_seconds: float = 20.0  # cut at the quietest point before this
    draft_interval_seconds: float = 0.25

    @classmethod
    def from_settings(cls, s) -> "EngineConfig":
        return cls(
            s.final_model, s.draft_model, s.japanese_model,
            RouterPolicy(s.lid_min_speech_seconds, s.lid_ja_min_probability, s.lid_ja_min_margin),
            s.lid_window_seconds,
        )

    @property
    def recognizers(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(filter(None, (self.final_model, self.japanese_model, self.draft_model))))

    @property
    def assets(self) -> tuple[str, ...]:
        """Every model this configuration needs on disk."""
        return ("vad", *(["lid"] if self.japanese_model else []), *self.recognizers)


class Models(Protocol):
    def load(self) -> None: ...
    def close(self) -> None: ...
    def speech_spans(self, audio: np.ndarray) -> Sequence[Span]: ...
    def identify(self, audio: np.ndarray) -> LanguagePrediction: ...
    def transcribe(
        self, name: str, audio: np.ndarray, language: str | None, stop: Callable[[], bool]
    ) -> Transcription: ...


@dataclass(frozen=True)
class Final:
    """text is empty if nothing was said. route is the last part's, None if no model ran."""

    text: str
    speech_seconds: float
    route: RouteDecision | None = None


def select_speech(audio: np.ndarray, spans: Sequence[Span]) -> np.ndarray:
    if not spans:
        return audio[:0]
    return np.concatenate([audio[a:b] for a, b in spans])


def join_phrases(texts) -> str:
    out = ""
    for t in texts:
        out += " " * bool(out and t and out[-1].isascii() and t[0].isascii()) + t
    return out


class Engine:
    def __init__(self, models: Models, config: EngineConfig = EngineConfig()) -> None:
        self.models = models
        self.config = config  # a new value applies from the next dictation

    def begin(
        self, language: str = "auto", released: Callable[[], bool] = lambda: False,
        on_draft: Callable[[str], None] | None = None,
    ) -> "Dictation":
        return Dictation(self.models, self.config, language, released, on_draft)


class Dictation:
    """One recording. Call feed() while it runs, then finish() once."""

    def __init__(self, models, config, language, released, on_draft) -> None:
        self._models, self._config, self._language = models, config, language
        self._released = released
        self._on_draft = on_draft if config.draft_model else None
        self._segmenter = PhraseSegmenter(PhraseConfig(
            pause_seconds=config.pause_seconds, max_seconds=config.max_part_seconds))
        self._audio = np.zeros(0, np.float32)  # since the last cut
        self._framed = 0  # samples of _audio the segmenter has seen
        self._cut = 0  # position of _audio in the recording
        self._ended: deque[np.ndarray] = deque()  # parts waiting for their final read
        self._finals: list[Final] = []
        self._read_early = True
        self._drafted = 0  # samples of the open part at its last draft
        self._draft = self._shown = ""

    @property
    def received(self) -> int:
        """Samples taken so far."""
        return self._cut + len(self._audio)

    # -- while speaking --

    def feed(self, samples: np.ndarray) -> bool:
        """Take new audio and do at most one piece of model work. True if any was
        done, so the caller should come back soon."""
        self._push(samples)
        if self._released():
            return False
        try:
            if self._ended and self._read_early:
                self._read_part(self._released)
            elif not self._read_draft():
                return False
        except Stopped:
            return False
        except Exception:
            log.exception("Reading ahead failed; the final text is not affected")
            # finish() reads what is left, and reports it if that fails too.
            self._read_early, self._on_draft = False, None
            return False
        self._show()
        return True

    def _show(self) -> None:
        text = join_phrases([f.text for f in self._finals] + [self._draft])
        if self._on_draft and text != self._shown and not self._released():
            self._shown = text
            self._on_draft(text)

    def _read_draft(self) -> bool:
        audio = self._segmenter.audio
        fresh = len(audio) - self._drafted
        if (not self._on_draft or self._ended or not self._segmenter.readable()
                or fresh < self._config.draft_interval_seconds * SAMPLE_RATE):
            return False
        self._drafted = len(audio)
        if len(self._speech(audio)) < self._min_speech:
            return False
        language = None if self._language == "auto" else self._language
        self._draft = normalize_output(self._models.transcribe(
            self._config.draft_model, audio, language, self._released).text)
        return True

    # -- on release --

    def finish(self, audio: np.ndarray, stop: Callable[[], bool] = lambda: False) -> Final:
        """The final text of the whole recording. Raises Stopped if stop() turns true."""
        self._push(audio[self.received:])
        self._ended.append(self._audio)
        while self._ended:
            self._read_part(stop)
        return Final(
            join_phrases(f.text for f in self._finals),
            sum(f.speech_seconds for f in self._finals),
            next((f.route for f in reversed(self._finals) if f.route), None),
        )

    # -- parts --

    def _push(self, samples: np.ndarray) -> None:
        self._audio = np.concatenate([self._audio, samples])
        while len(self._audio) - self._framed >= FRAME:
            self._segmenter.push(self._audio[self._framed: self._framed + FRAME])
            self._framed += FRAME
            if self._segmenter.ended():
                self._end_part()
            elif (not self._segmenter.has_speech()
                  and self._framed >= self._config.max_part_seconds * SAMPLE_RATE):
                self._cut_at(self._framed - SAMPLE_RATE)  # do not pile up silence

    def _end_part(self) -> None:
        paused = self._segmenter.ended_by_pause()
        phrase = self._segmenter.take_phrase()
        at = round(phrase.speech_end_seconds * SAMPLE_RATE) - self._cut
        if paused:  # cut inside the pause, away from the words
            at += int(self._config.pause_seconds * SAMPLE_RATE / 2)
        self._cut_at(min(at, self._framed))

    def _cut_at(self, at: int) -> None:
        self._ended.append(self._audio[:at])
        self._audio = self._audio[at:]
        self._framed -= at
        self._cut += at
        self._drafted = 0

    def _read_part(self, stop: Callable[[], bool]) -> None:
        """Final read of the oldest ended part, which stays queued if this raises."""
        audio = self._ended[0]
        spans = self._models.speech_spans(audio)
        speech = select_speech(audio, spans)
        final = Final("", len(speech) / SAMPLE_RATE)
        if len(speech) >= self._min_speech:
            if self._finals:  # drop a long silence since the previous part
                audio = audio[max(0, spans[0][0] - SAMPLE_RATE):]
            route = self._route(speech)
            out = self._models.transcribe(route.model, audio, route.language, stop)
            final = Final(normalize_output(out.text), final.speech_seconds, route)
        self._ended.popleft()
        self._finals.append(final)
        self._draft = ""

    @property
    def _min_speech(self) -> int:
        return int(self._config.min_speech_seconds * SAMPLE_RATE)

    def _speech(self, audio: np.ndarray) -> np.ndarray:
        return select_speech(audio, self._models.speech_spans(audio))

    def _route(self, speech: np.ndarray) -> RouteDecision:
        c, seconds, windows = self._config, len(speech) / SAMPLE_RATE, []
        if c.japanese_model and self._language == "auto" and seconds >= c.policy.min_speech_seconds:
            window = int(c.lid_window_seconds * SAMPLE_RATE)
            try:
                windows = [self._models.identify(speech[-window:])]
                if len(speech) > window:
                    windows.append(self._models.identify(speech[:window]))
            except Exception:
                log.exception("Language detection failed; using the final model")
                windows = []
        return choose_route(self._language, windows, seconds, c.policy,
                            final=c.final_model, japanese=c.japanese_model)
