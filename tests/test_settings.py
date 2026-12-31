import pytest

from sotto.settings import Settings


def test_defaults_when_nothing_exists(tmp_path):
    assert Settings.load(tmp_path / "a", tmp_path / "b") == Settings()


OLD = (
    'hotkey="cmd_r"\nlanguage="ja"\ninput_mode="streaming"\ninput_device="USB Mic"\n'
    'cleanup_enabled=true\nwhisper_model="w"\nllm_model="x"\n'
)


def test_a_1x_file_keeps_its_choices_and_is_backed_up(tmp_path):
    path, backup = tmp_path / "config.toml", tmp_path / "config-1.x.toml"
    path.write_text(OLD)
    s = Settings.load(path, tmp_path / "none")
    assert (s.hotkey, s.language, s.input_mode, s.input_device) == ("cmd_r", "ja", "toggle", "USB Mic")
    s.save(path)
    assert Settings.load(path, tmp_path / "none") == s
    assert backup.read_text() == OLD


def test_preview_settings_move_and_win_over_a_1x_file(tmp_path):
    path, preview = tmp_path / "sotto" / "config.toml", tmp_path / "sotto-v2" / "config.toml"
    path.parent.mkdir()
    path.write_text(OLD)
    want = Settings(language="en", lid_ja_min_margin=0.3)
    want.save(preview)
    preview.with_name("verified-models.json").write_text("{}")
    assert Settings.load(path, preview) == want == Settings.load(path, preview)
    assert not preview.exists() and path.with_name("verified-models.json").exists()
    assert path.with_name("config-1.x.toml").read_text() == OLD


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
