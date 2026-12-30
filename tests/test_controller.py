import queue
import threading
import time

import numpy as np
import pytest

from sotto.controller import DictationController, Outcome, SAMPLE_RATE, State
from sotto.engine import Engine, EngineConfig
from sotto.recognizers import Stopped
from sotto.types import LanguagePrediction, Transcription

JA = {"ja": 0.98, "en": 0.01}
EN = {"en": 0.98, "ja": 0.01}


class FakeRecorder:
    def __init__(self, seconds=4.0, fail=False):
        self.audio = np.ones(int(seconds * SAMPLE_RATE), dtype=np.float32)
        self.fail = fail
        self.started = threading.Event()

    def start(self):
        if self.fail:
            raise OSError("no microphone")
        self.started.set()

    def read_from(self, start):
        return self.audio[start:]

    def stop(self):
        return self.audio


class FakeModels:
    def __init__(self, langs=(JA,), text="こんにちは", speech=True):
        self.langs, self.text, self.speech = list(langs), text, speech
        self.routes, self.lengths, self.identified = [], [], threading.Event()
        self.entered, self.release = threading.Event(), threading.Event()
        self.release.set()
        self.error = self.load_error = self.lid_error = None

    def load(self):
        if self.load_error:
            raise self.load_error

    def close(self):
        pass

    def speech_spans(self, audio):
        return [(0, len(audio))] if self.speech else []

    def identify(self, audio):
        if self.lid_error:
            raise self.lid_error
        probs = self.langs.pop(0) if len(self.langs) > 1 else self.langs[0]
        self.identified.set()
        return LanguagePrediction(probs, len(audio) / SAMPLE_RATE)

    def transcribe(self, name, audio, language, stop):
        self.routes.append(name)
        self.lengths.append(len(audio))
        self.entered.set()
        while not self.release.wait(0.005):
            if stop():
                raise Stopped
        if self.error:
            raise self.error
        return Transcription(self.text)


class FakeSink:
    def __init__(self):
        self.pasted, self.kept, self.app = [], [], "editor"

    def target(self):
        return self.app

    def paste(self, text):
        self.pasted.append(text)

    def keep(self, text):
        self.kept.append(text)


@pytest.fixture
def make():
    opened = []

    def build(models=None, recorder=None, draft="", japanese="haas", **kw):
        results, idle = queue.Queue(), threading.Event()
        c = DictationController(
            recorder or FakeRecorder(), Engine(
                models or FakeModels(), EngineConfig("qwen", draft, japanese)), FakeSink(),
            poll_seconds=0.01, on_result=results.put,
            on_state=lambda s: idle.set() if s in (State.IDLE, State.ERROR) else None, **kw,
        )
        c.open()
        assert idle.wait(5)
        opened.append(c)
        return c, results

    yield build
    for c in opened:
        c.engine.models.release.set()
        c.close()


def dictate(c, results):
    assert c.start()
    assert c.stop()
    return results.get(timeout=5)


def test_japanese_goes_to_haas_with_full_audio(make):
    c, results = make()
    r = dictate(c, results)
    assert r.outcome is Outcome.PASTED and r.route.model == "haas"
    assert c.sink.pasted == ["こんにちは"]
    assert c.engine.models.lengths == [4 * SAMPLE_RATE]


def test_language_change_across_windows_goes_to_qwen(make):
    c, results = make(FakeModels([JA, EN]))
    assert dictate(c, results).route.reason == "conflicting_windows"


def test_short_speech_goes_to_qwen_without_lid(make):
    c, results = make(recorder=FakeRecorder(1.0))
    assert dictate(c, results).route.reason == "short_speech"
    assert not c.engine.models.identified.is_set()


def test_manual_language_skips_lid(make):
    c, results = make(FakeModels([EN]), language="ja")
    assert dictate(c, results).route.reason == "manual_japanese"
    assert not c.engine.models.identified.is_set()


def test_lid_failure_falls_back_to_qwen(make):
    m = FakeModels()
    m.lid_error = RuntimeError("x")
    c, results = make(m)
    r = dictate(c, results)
    assert r.outcome is Outcome.PASTED and r.route.reason == "no_prediction"


@pytest.mark.parametrize(
    "models,outcome",
    [(FakeModels(speech=False), Outcome.NO_SPEECH), (FakeModels(text=" \n"), Outcome.EMPTY)],
)
def test_nothing_to_paste(make, models, outcome):
    c, results = make(models)
    assert dictate(c, results).outcome is outcome
    assert c.sink.pasted == []


def test_cancel_while_recording(make):
    c, results = make()
    c.start()
    assert c.cancel()
    assert results.get(timeout=5).outcome is Outcome.CANCELLED
    assert c.engine.models.routes == [] and c.sink.pasted == []


def test_cancel_during_transcription_never_pastes(make):
    c, results = make()
    c.engine.models.release.clear()
    c.start(), c.stop()
    assert c.engine.models.entered.wait(5)
    assert c.cancel()
    c.engine.models.release.set()
    assert results.get(timeout=5).outcome is Outcome.CANCELLED
    assert c.sink.pasted == []


def test_press_while_busy_is_refused_not_queued(make):
    c, results = make()
    c.engine.models.release.clear()
    c.start(), c.stop()
    assert c.engine.models.entered.wait(5)
    assert not c.start() and not c.stop()
    c.engine.models.release.set()
    results.get(timeout=5)
    assert results.empty() and len(c.sink.pasted) == 1


def test_focus_change_keeps_text_instead_of_pasting(make):
    c, results = make()
    c.engine.models.release.clear()
    c.start(), c.stop()
    assert c.engine.models.entered.wait(5)
    c.sink.app = "chat"
    c.engine.models.release.set()
    assert results.get(timeout=5).outcome is Outcome.FOCUS_CHANGED
    assert c.sink.pasted == [] and c.sink.kept == ["こんにちは"]


def test_recovers_after_model_error(make):
    c, results = make()
    c.engine.models.error = RuntimeError("boom")
    assert dictate(c, results).outcome is Outcome.FAILED
    c.engine.models.error = None
    assert dictate(c, results).outcome is Outcome.PASTED


def test_microphone_failure_is_reported_and_recoverable(make):
    c, results = make(recorder=FakeRecorder(fail=True))
    c.start()
    assert results.get(timeout=5).outcome is Outcome.FAILED
    c.recorder.fail = False
    assert dictate(c, results).outcome is Outcome.PASTED


def test_load_failure_blocks_dictation(make):
    m = FakeModels()
    m.load_error = RuntimeError("missing weights")
    c, _ = make(m)
    assert c.state is State.ERROR and not c.start()


def test_rapid_dictations_do_not_mix(make):
    c, results = make()
    for i in range(50):
        c.engine.models.text = f"text {i}"
        assert dictate(c, results).session_id == i + 1
    assert c.sink.pasted == [f"text {i}" for i in range(50)]


def test_results_and_logs_hold_no_transcript(make, caplog):
    caplog.set_level("DEBUG")
    c, results = make()
    r = dictate(c, results)
    assert "こんにちは" not in repr(r) and "こんにちは" not in caplog.text


def test_late_idle_notice_cannot_hide_a_new_recording(make):
    c, results = make()
    seen = []
    c._on_state = seen.append
    c._on_result = lambda r: (c.start(), results.put(r))  # restart before the idle notice
    c.start(), c.stop()
    results.get(timeout=5)
    c.close()
    assert State.IDLE not in seen[seen.index(State.PROCESSING):seen.index(State.PROCESSING) + 3]


def test_live_text_is_shown_but_only_the_final_read_is_pasted(make):
    drafts = queue.Queue()
    c, results = make(draft="haas", japanese="", on_draft=drafts.put)
    c.engine.models.text = "draft"
    c.start()
    assert drafts.get(timeout=5) == "draft"
    c.engine.models.text = "final"
    c.stop()
    assert results.get(timeout=5).outcome is Outcome.PASTED
    assert c.sink.pasted == ["final"]
    assert c.engine.models.routes[-1] == "qwen" and c.engine.models.lengths[-1] == 4 * SAMPLE_RATE


@pytest.mark.parametrize("end, outcome", [("stop", Outcome.PASTED), ("cancel", Outcome.CANCELLED)])
def test_release_and_cancel_stop_a_running_draft(make, end, outcome):
    drafts = queue.Queue()
    c, results = make(draft="haas", japanese="", on_draft=drafts.put)
    m = c.engine.models
    m.release.clear()  # the draft now runs until it is told to stop
    c.start()
    assert m.entered.wait(5)
    real = m.transcribe
    m.transcribe = lambda *a: (m.release.set(), real(*a))[1]  # the next read is the final one
    getattr(c, end)()
    assert results.get(timeout=5).outcome is outcome
    assert drafts.empty() and m.routes == ["haas", "qwen"][: 2 if end == "stop" else 1]


def test_a_failing_draft_does_not_affect_the_final_text(make):
    c, results = make(draft="haas", japanese="", on_draft=lambda t: None)
    c.engine.models.error = RuntimeError("boom")
    c.start()
    assert c.engine.models.entered.wait(5)
    time.sleep(0.05)
    c.engine.models.error = None
    c.stop()
    assert results.get(timeout=5).outcome is Outcome.PASTED
    assert c.engine.models.routes == ["haas", "qwen"]  # not retried
