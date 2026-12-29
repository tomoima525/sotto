"""Dictation state machine for v2.

Threads: hotkey/menu callbacks only flip state under a lock and enqueue work.
One worker thread owns every model call, so MLX and ONNX work never overlaps.

Each recording is a Session. A press while busy is refused immediately rather
than queued, and a cancelled session can never reach the paste sink.
"""

from __future__ import annotations

import enum
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .engine import Dictation, Engine
from .recognizers import Stopped
from .types import RouteDecision

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000


class State(enum.Enum):
    LOADING = "loading"
    IDLE = "idle"
    RECORDING = "recording"
    PROCESSING = "processing"
    ERROR = "error"


class Outcome(enum.Enum):
    PASTED = "pasted"
    NO_SPEECH = "no_speech"
    EMPTY = "empty"
    CANCELLED = "cancelled"
    FOCUS_CHANGED = "focus_changed"
    FAILED = "failed"


class Recorder(Protocol):
    def start(self) -> None: ...
    def stop(self) -> np.ndarray: ...
    def read_from(self, start: int) -> np.ndarray: ...


class Sink(Protocol):
    def target(self) -> object: ...
    def paste(self, text: str) -> None: ...
    def keep(self, text: str) -> None: ...


@dataclass
class Session:
    id: int
    language: str
    cancelled: threading.Event = field(default_factory=threading.Event)
    released: threading.Event = field(default_factory=threading.Event)
    released_at: float = 0.0
    target: object = None
    dictation: Dictation | None = None


@dataclass(frozen=True)
class Result:
    """Safe to log: carries no transcript."""

    session_id: int
    outcome: Outcome
    audio_seconds: float = 0.0
    speech_seconds: float = 0.0
    route: RouteDecision | None = None
    release_to_text_ms: float | None = None
    error: str | None = None


class DictationController:
    def __init__(
        self,
        recorder: Recorder,
        engine: Engine,
        sink: Sink,
        *,
        language: str = "auto",
        poll_seconds: float = 0.05,
        on_state: Callable[[State], None] | None = None,
        on_result: Callable[[Result], None] | None = None,
        on_draft: Callable[[str], None] | None = None,
    ) -> None:
        self.recorder = recorder
        self.engine = engine
        self.sink = sink
        self.language = language
        self._poll = poll_seconds
        self._on_state = on_state
        self._on_result = on_result
        self._on_draft = on_draft
        self._lock = threading.Lock()
        self._state = State.LOADING
        self._session: Session | None = None
        self._next_id = 1
        self._queue: queue.Queue[tuple[str, Session | None]] = queue.Queue()
        self._worker = threading.Thread(target=self._run, daemon=True, name="dictation")

    # -- any thread; none of these block on audio or inference --

    @property
    def state(self) -> State:
        return self._state

    def open(self) -> None:
        self._worker.start()

    def close(self, timeout: float = 5.0) -> None:
        self.cancel()
        self._queue.put(("quit", None))
        if self._worker.is_alive():
            self._worker.join(timeout)

    def start(self) -> bool:
        with self._lock:
            if self._state is not State.IDLE:
                return False
            session = Session(self._next_id, self.language)
            self._next_id += 1
            self._session = session
            self._state = State.RECORDING
            self._queue.put(("start", session))
        self._notify_state()
        return True

    def stop(self) -> bool:
        with self._lock:
            session = self._session
            if self._state is not State.RECORDING or session is None:
                return False
            session.released_at = time.perf_counter()
            session.released.set()  # stops a running draft
            self._state = State.PROCESSING
        # Outside the lock: asking the OS for the focused app can be slow.
        try:
            session.target = self.sink.target()
        except Exception:
            log.exception("Could not read the focused app")
        self._queue.put(("stop", session))
        self._notify_state()
        return True

    def toggle(self) -> bool:
        return self.start() or self.stop()

    def cancel(self) -> bool:
        with self._lock:
            session = self._session
            if session is None or session.cancelled.is_set():
                return False
            session.cancelled.set()
            session.released.set()
            was_recording = self._state is State.RECORDING
            if was_recording:
                self._state = State.PROCESSING
                self._queue.put(("stop", session))
        if was_recording:
            self._notify_state()
        return True

    # -- worker thread --

    def _run(self) -> None:
        try:
            self.engine.models.load()
        except Exception:
            log.exception("Model setup failed")
            self._set_state(State.ERROR)
            return
        self._set_state(State.IDLE)
        recording: Session | None = None
        busy = False
        while True:
            try:
                command, session = self._queue.get(
                    timeout=(0 if busy else self._poll) if recording else None
                )
            except queue.Empty:
                busy = self._feed(recording)
                continue
            if command == "quit":
                self._stop_recorder()
                self.engine.models.close()
                return
            if command == "start":
                try:
                    session.dictation = self.engine.begin(
                        session.language, session.released.is_set, self._on_draft)
                    self.recorder.start()
                    recording = session
                except Exception as e:
                    log.exception("Could not start recording")
                    # Refuse the pending release for this session.
                    session.cancelled.set()
                    self._finish(session, Result(session.id, Outcome.FAILED, error=type(e).__name__))
            elif command == "stop" and recording is session:
                recording = None
                self._finish(session, self._process(session))

    def _stop_recorder(self) -> np.ndarray:
        try:
            return self.recorder.stop()
        except Exception:
            log.exception("Could not stop recording")
            return np.zeros(0, dtype=np.float32)

    def _feed(self, session: Session) -> bool:
        try:
            return session.dictation.feed(self.recorder.read_from(session.dictation.received))
        except Exception:  # must not end the worker; release still gives the text
            log.exception("Could not process audio while recording")
            return False

    def _process(self, session: Session) -> Result:
        audio = self._stop_recorder()
        total = len(audio) / SAMPLE_RATE
        if session.cancelled.is_set():
            return Result(session.id, Outcome.CANCELLED, total)
        try:
            final = session.dictation.finish(audio, session.cancelled.is_set)
            ready_ms = (time.perf_counter() - session.released_at) * 1000
            if final.route is None:
                return Result(session.id, Outcome.NO_SPEECH, total, final.speech_seconds)
            outcome = self._deliver(session, final.text)
            return Result(session.id, outcome, total, final.speech_seconds, final.route, ready_ms)
        except Stopped:
            return Result(session.id, Outcome.CANCELLED, total)
        except Exception as e:
            log.exception("Dictation failed")
            return Result(session.id, Outcome.FAILED, total, error=type(e).__name__)

    def _deliver(self, session: Session, text: str) -> Outcome:
        if not text:
            return Outcome.EMPTY
        moved = session.target is not None and self.sink.target() != session.target
        # The lock makes cancel() and the start of a paste mutually exclusive.
        with self._lock:
            if session.cancelled.is_set():
                return Outcome.CANCELLED
            self._session = None
        if moved:
            self.sink.keep(text)
            return Outcome.FOCUS_CHANGED
        self.sink.paste(text)
        return Outcome.PASTED

    def _finish(self, session: Session, result: Result) -> None:
        log.info("Dictation %d: %s", session.id, result)
        with self._lock:
            self._session = None
            self._state = State.IDLE
        if self._on_result:
            try:
                self._on_result(result)
            except Exception:
                log.exception("Result callback failed")
        self._notify_state()

    def _set_state(self, state: State) -> None:
        with self._lock:
            self._state = state
        self._notify_state()

    def _notify_state(self) -> None:
        # Reads the live state: a late call must not report one already left.
        if self._on_state:
            try:
                self._on_state(self._state)
            except Exception:
                log.exception("State callback failed")
