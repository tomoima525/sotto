import pytest

from sotto import __version__
from sotto import app as app_module
from sotto.settings import Settings


@pytest.fixture
def app(monkeypatch):
    saved = []
    monkeypatch.setattr(app_module.store, "missing", lambda names: ["qwen"])  # never loads models
    monkeypatch.setattr(app_module, "list_input_devices", lambda: [])
    monkeypatch.setattr(app_module, "default_input_device", lambda: None)
    monkeypatch.setattr(Settings, "save", lambda self: saved.append(vars(self).copy()))
    a = app_module.DictationApp(Settings())
    a.saved = saved
    return a


def titles(menu):
    return [k for k in menu.keys() if not k.startswith("SeparatorMenuItem")]


def test_model_choices_are_only_under_advanced(app):
    assert titles(app.menu)[2:] == ["Input Mode", "Language", "Microphone", "Hotkey", "Advanced",
                                     f"Version {__version__}", "Quit"]
    assert titles(app.menu["Advanced"]) == ["Live Text", "Final Text", "Japanese Text"]


def test_a_nested_choice_is_saved_and_applied(app):
    live = app.menu["Advanced"]["Live Text"]
    live["Off"].callback(live["Off"])
    assert app.saved[-1]["draft_model"] == ""
    assert app.controller.engine.config.draft_model == ""
    assert [i.title for i in live.values() if i.state] == ["Off"]


def test_choosing_a_missing_model_offers_the_download(app):
    old, menu = app.controller, app.menu["Advanced"]["Japanese Text"]
    haas = menu["Haas v1.5 (Japanese only)"]
    haas.callback(haas)
    assert app.controller is not old and "haas" in app.controller.engine.config.assets
    assert app.download.callback is not None and "GB" in app.download.title


def test_left_option_can_be_chosen_as_the_hotkey(app):
    menu = app.menu["Hotkey"]
    menu["Left Option (⌥)"].callback(menu["Left Option (⌥)"])
    assert app.saved[-1]["hotkey"] == "alt_l"
    assert [i.title for i in menu.values() if i.state] == ["Left Option (⌥)"]
