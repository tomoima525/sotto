import plistlib
import sys
from pathlib import Path

import pytest

from sotto import bundle


@pytest.fixture
def commands(monkeypatch):
    ran = []
    monkeypatch.setattr(bundle, "_run", lambda *c: ran.append(Path(c[0]).name))
    monkeypatch.setattr(bundle, "python_library", lambda: Path("/lib/libpython.dylib"))
    return ran


def test_homebrew_paths_survive_an_upgrade():
    assert bundle.stable("/opt/homebrew/Cellar/sotto/2.0.0/libexec/bin/python") == Path(
        "/opt/homebrew/opt/sotto/libexec/bin/python")
    assert bundle.stable("/Users/me/sotto/.venv/bin/python") == Path("/Users/me/sotto/.venv/bin/python")


def test_an_unchanged_app_is_left_alone(tmp_path, commands):
    app = tmp_path / "Applications" / "Sotto.app"
    assert bundle.install(app)
    assert commands == ["cc", "codesign"]
    assert str(bundle.stable(sys.prefix)) in (app / "Contents/Resources/launcher.c").read_text()
    commands.clear()
    assert not bundle.install(app)
    assert commands == ["codesign"]  # verified only
    assert [p.name for p in app.parent.iterdir()] == ["Sotto.app"]


def test_a_moved_python_updates_the_app(tmp_path, commands, monkeypatch):
    app = tmp_path / "Sotto.app"
    bundle.install(app)
    monkeypatch.setattr(sys, "prefix", "/elsewhere")
    assert bundle.install(app)
    assert "/elsewhere/bin/python" in (app / "Contents/Resources/launcher.c").read_text()


def test_a_new_icon_updates_the_app(tmp_path, commands, monkeypatch):
    app, icon = tmp_path / "Sotto.app", tmp_path / "Sotto.icns"
    bundle.install(app)
    assert (app / "Contents/Resources/Sotto.icns").read_bytes() == bundle.ICON.read_bytes()
    icon.write_bytes(b"new")
    monkeypatch.setattr(bundle, "ICON", icon)
    assert bundle.install(app)
    assert (app / "Contents/Resources/Sotto.icns").read_bytes() == b"new"


def test_another_app_is_never_replaced(tmp_path, commands):
    info = tmp_path / "Sotto.app/Contents/Info.plist"
    info.parent.mkdir(parents=True)
    info.write_bytes(plistlib.dumps({"CFBundleIdentifier": "com.example.other"}))
    with pytest.raises(bundle.BundleError):
        bundle.install(tmp_path / "Sotto.app")
    assert commands == []
