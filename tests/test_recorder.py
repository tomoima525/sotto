import threading

import numpy as np
import pytest

from sotto import recorder as rec


class FakeStream:
    """Delivers one block when asked; ends like PortAudio on CallbackStop."""

    hang_on_close = False
    deliver = True

    def __init__(self, callback, finished_callback, **_):
        self.callback, self.finished = callback, finished_callback
        self.closed = False

    def block(self, value):
        try:
            self.callback(np.full((4, 1), value, dtype=np.float32), 4, None, None)
        except rec.sd.CallbackStop:
            self.finished()

    def start(self):
        self.block(0.1)
        if self.deliver:
            self.timer = threading.Timer(0.05, self.block, (0.2,))
            self.timer.start()

    def stop(self):
        raise AssertionError("stream.stop() can deadlock and must not be called")

    def close(self):
        if self.hang_on_close:
            threading.Event().wait()
        self.closed = True


@pytest.fixture
def stream(monkeypatch):
    class Stream(FakeStream):
        pass

    monkeypatch.setattr(rec.sd, "InputStream", Stream)
    monkeypatch.setattr(rec, "STOP_TIMEOUT", 0.2)
    return Stream


def test_stop_keeps_the_last_block_and_closes(stream):
    r = rec.Recorder()
    r.start()
    s = r._stream
    assert r.stop().tolist() == pytest.approx([0.1] * 4 + [0.2] * 4)
    assert s.closed and not r.recording


@pytest.mark.parametrize("attr, value", [("hang_on_close", True), ("deliver", False)])
def test_stop_returns_audio_even_if_the_device_hangs(stream, attr, value):
    setattr(stream, attr, value)
    r = rec.Recorder()
    r.start()
    assert len(r.stop()) >= 4


def test_late_audio_does_not_reach_the_next_recording(stream):
    stream.deliver = False
    r = rec.Recorder()
    r.start()
    old = r._stream
    r.stop()
    r.start()
    old.block(0.9)
    assert 0.9 not in r.read_from(0).round(1)


def test_read_from_returns_only_newer_audio(stream):
    stream.deliver = False
    r = rec.Recorder()
    r.start()
    r._stream.block(0.2)
    assert r.read_from(4).tolist() == pytest.approx([0.2] * 4)
    assert r.read_from(3).tolist() == pytest.approx([0.1] + [0.2] * 4)
    assert len(r.read_from(8)) == len(r.read_from(99)) == 0
    assert len(r.stop()) == 8
