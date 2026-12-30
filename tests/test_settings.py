import pytest

from sotto.settings import Settings


def test_defaults_when_nothing_exists(tmp_path):
    assert Settings.load(tmp_path / "a", tmp_path / "b") == Settings()


def test_v1_choices_migrate_and_llm_keys_do_not(tmp_path):
    v1 = tmp_path / "v1.toml"
    v1.write_text(
        'hotkey="cmd_r"\nlanguage="ja"\ninput_mode="streaming"\ninput_device="USB Mic"\n'
        'cleanup_enabled=true\nllm_model="x"\nja_engine="reazonspeech"\n'
    )
    before = v1.read_bytes()
    s = Settings.load(tmp_path / "v2.toml", v1)
    assert (s.hotkey, s.language, s.input_mode, s.input_device) == ("cmd_r", "ja", "toggle", "USB Mic")
    assert not any("llm" in k or "cleanup" in k for k in vars(s))
    assert v1.read_bytes() == before


def test_v2_file_wins_and_round_trips(tmp_path):
    v1, v2 = tmp_path / "v1.toml", tmp_path / "d" / "v2.toml"
    v1.write_text('language="en"')
    Settings(language="ja", lid_ja_min_margin=0.3).save(v2)
    assert Settings.load(v2, v1) == Settings(language="ja", lid_ja_min_margin=0.3)


@pytest.mark.parametrize(
    "bad",
    [{"language": "fr"}, {"final_model": ""}, {"draft_model": "no-such-model"}, {"hotkey": 3}, {"lid_ja_min_probability": 1.5},
     {"lid_window_seconds": 0}, {"lid_ja_min_margin": True},
     {"lid_min_speech_seconds": float("nan")}],
)
def test_invalid_values_fall_back(bad):
    assert Settings.from_dict(bad) == Settings()


def test_corrupt_file_falls_back(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("not = = toml")
    assert Settings.load(p, tmp_path / "none") == Settings()


def test_live_text_can_be_turned_off():
    assert Settings.from_dict({"draft_model": ""}).draft_model == ""
