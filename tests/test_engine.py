import numpy as np
import pytest

from sotto import catalog
from sotto.engine import SAMPLE_RATE, Engine, EngineConfig, join_phrases
from sotto.recognizers import ADAPTERS, Stopped
from sotto.settings import Settings
from sotto.types import LanguagePrediction, Transcription


class Models:
    """Reads audio as its length in tenths of a second."""

    def __init__(self):
        self.calls, self.identified = [], 0

    def speech_spans(self, audio):
        return [(0, len(audio))] if np.abs(audio).max(initial=0) > 0.01 else []

    def identify(self, audio):
        self.identified += 1
        return LanguagePrediction({"ja": 0.99}, len(audio) / SAMPLE_RATE)

    def transcribe(self, name, audio, language, stop):
        if stop():
            raise Stopped
        self.calls.append((name, language))
        return Transcription(f"{name}{round(10 * len(audio) / SAMPLE_RATE)}")


def speech(seconds):
    return np.full(int(seconds * SAMPLE_RATE), 0.1, np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), np.float32)


@pytest.mark.parametrize("draft,final", [("a", "b"), ("b", "a"), ("a", "a")])
def test_any_pair_of_models_works(draft, final):
    m, shown = Models(), []
    d = Engine(m, EngineConfig(final, draft)).begin(on_draft=shown.append)
    assert d.feed(speech(1)) and d.feed(speech(1))
    assert shown == [f"{draft}10", f"{draft}20"]
    out = d.finish(speech(2.5))
    assert (out.text, out.route.model) == (f"{final}25", final)
    assert m.identified == 0  # nothing to route, so no language detection


def drive(d, *parts):
    for part in parts:
        while d.feed(part):
            part = part[:0]


def test_each_part_gets_its_final_read_during_the_pause():
    m, shown = Models(), []
    d = Engine(m, EngineConfig("b", "a")).begin(on_draft=shown.append)
    drive(d, speech(2), silence(1.2))
    assert shown[-1] == "b25" and m.calls[-1] == ("b", None)  # cut half a second into the pause
    drive(d, speech(1))
    assert shown[-1] == "b25 a10"  # settled text, then the draft of the open part
    before = len(m.calls)
    out = d.finish(np.concatenate([speech(2), silence(1.2), speech(1)]))
    assert out.text == "b25 b17" and len(m.calls) == before + 1


@pytest.mark.parametrize("step", [0.05, 0.37, 60])
def test_parts_cover_the_whole_recording_whatever_the_block_size(step):
    m = Models()
    audio = np.concatenate([speech(3), silence(1.5), speech(45), silence(1), speech(1)])
    lengths, real = [], m.transcribe
    m.transcribe = lambda n, a, *r: (lengths.append(len(a)), real(n, a, *r))[1]
    d = Engine(m, EngineConfig("b", "")).begin()
    size = int(step * SAMPLE_RATE)
    for i in range(0, len(audio), size):
        drive(d, audio[i:i + size])
    d.finish(audio)
    assert sum(lengths) == len(audio) and max(lengths) <= 21.5 * SAMPLE_RATE


def test_a_long_silence_between_parts_is_not_read():
    m = Models()
    m.speech_spans = lambda a: [(int(np.argmax(a > 0)), len(a))] if a.any() else []
    audio = np.concatenate([speech(2), silence(30), speech(2)])
    assert Engine(m, EngineConfig("b", "")).begin().finish(audio).text == "b25 b30"


def test_release_during_a_final_read_keeps_the_part_for_finish():
    m, state = Models(), {"released": False}
    d = Engine(m, EngineConfig("b", "")).begin(released=lambda: state["released"])
    real = m.transcribe

    def let_go(name, audio, language, stop):
        state["released"] = True
        return real(name, audio, language, stop)

    m.transcribe = let_go
    audio = np.concatenate([speech(2), silence(1.2)])
    drive(d, audio)
    assert m.calls == []
    assert d.finish(audio).text == "b25"


def test_a_failure_while_speaking_is_retried_on_release():
    m = Models()
    d = Engine(m, EngineConfig("b", "")).begin()
    real, m.transcribe = m.transcribe, lambda *a: 1 / 0
    audio = np.concatenate([speech(2), silence(1.2)])
    drive(d, audio)
    m.transcribe = real
    assert d.finish(audio).text == "b25"


def test_draft_can_be_off():
    m, shown = Models(), []
    d = Engine(m, EngineConfig("b", "")).begin(on_draft=shown.append)
    assert not d.feed(speech(2)) and shown == [] and m.calls == []
    assert d.finish(speech(2)).text == "b20"


def test_no_draft_starts_after_release():
    m = Models()
    d = Engine(m, EngineConfig("b", "a")).begin(released=lambda: True, on_draft=print)
    assert not d.feed(speech(2)) and m.calls == []


def test_cancel_stops_the_final_read():
    with pytest.raises(Stopped):
        Engine(Models(), EngineConfig("b", "a")).begin().finish(speech(2), stop=lambda: True)


def test_no_speech_runs_no_recognizer():
    m = Models()
    out = Engine(m, EngineConfig("b", "a")).begin().finish(silence(2))
    assert (out.text, out.route, m.calls) == ("", None, [])


def test_language_setting_reaches_both_reads():
    m = Models()
    d = Engine(m, EngineConfig("b", "a")).begin("en", on_draft=lambda t: None)
    d.feed(speech(1)), d.finish(speech(1))
    assert m.calls == [("a", "en"), ("b", "en")]


def test_optional_japanese_model_checks_both_ends():
    m = Models()
    assert Engine(m, EngineConfig("b", "", "j")).begin().finish(speech(4)).route.model == "j"
    assert m.identified == 2


def test_only_configured_models_are_needed():
    assert EngineConfig("q", "q").assets == ("vad", "q")
    assert EngineConfig("q", "").assets == ("vad", "q")
    assert EngineConfig("q", "d", "j").assets == ("vad", "lid", "q", "j", "d")


def test_default_settings_match_the_engine_and_catalog():
    assert EngineConfig.from_settings(Settings()) == EngineConfig()
    assert set(EngineConfig().assets) <= set(catalog.manifest())


def test_every_catalogued_recognizer_has_an_adapter():
    for name in catalog.recognizers():
        assert catalog.manifest()[name]["recognizer"]["adapter"] in ADAPTERS


@pytest.mark.parametrize("parts,text", [
    (["One.", "Two."], "One. Two."), (["今日は", "晴れ"], "今日は晴れ"), (["", "One"], "One")])
def test_phrases_join_with_spaces_only_between_latin_text(parts, text):
    assert join_phrases(parts) == text


def test_silence_does_not_pile_up():
    m = Models()
    m.speech_spans = lambda a: [(int(np.argmax(a > 0)), len(a))] if a.any() else []
    d = Engine(m, EngineConfig("b", "")).begin()
    drive(d, silence(300))
    assert len(d._audio) < 21 * SAMPLE_RATE and m.calls == []
    assert d.finish(np.concatenate([silence(300), speech(1)])).text == "b20"
