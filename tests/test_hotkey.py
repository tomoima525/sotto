import pytest

from sotto import hotkey
from sotto.settings import Settings


@pytest.mark.parametrize("name, flags", [("alt_l", 0x80120), ("alt_r", 0x80140)])
def test_option_hotkeys_only_react_to_their_own_side(monkeypatch, name, flags):
    monkeypatch.setattr(hotkey.Quartz, "CGEventSourceFlagsState", lambda source: flags)
    down = {n for n in ("alt_l", "alt_r") if hotkey.key_is_down(*hotkey.KEY_MAP[n])}
    assert down == {name}


def test_left_option_is_a_valid_setting():
    assert Settings.from_dict({"hotkey": "alt_l"}).hotkey == "alt_l"
