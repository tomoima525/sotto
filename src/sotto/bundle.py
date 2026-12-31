"""Build Sotto.app: a small launcher around this Python install.

The launcher loads Python into its own process instead of starting another one,
so macOS shows "Sotto" in permission prompts and keeps the permissions with the
app, not with Python or a terminal. It is compiled and signed on this Mac, which
needs no Apple Developer ID; the app is therefore not portable to other Macs.

Without a Developer ID, macOS recognises an app by its exact contents, so replacing the
launcher makes macOS ask for permissions again. That is why nothing that changes
between releases goes in it, and why an unchanged app is left alone.
"""

from __future__ import annotations

import json
import plistlib
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

BUNDLE_ID = "io.github.tomoima525.sotto"
APP_PATH = Path.home() / "Applications" / "Sotto.app"
ICON = Path(__file__).with_name("Sotto.icns")
LOG_NAME = "Library/Logs/Sotto.log"

INFO = {
    "CFBundleIdentifier": BUNDLE_ID,
    "CFBundleName": "Sotto",
    "CFBundleExecutable": "Sotto",
    "CFBundleIconFile": "Sotto",
    "CFBundlePackageType": "APPL",
    "CFBundleShortVersionString": "1.0",  # of the launcher, not of Sotto
    "CFBundleVersion": "1",
    "LSUIElement": True,  # menu bar only, no Dock icon
    "NSHighResolutionCapable": True,
    "NSMicrophoneUsageDescription": "Sotto turns your speech into text on this Mac.",
}

# With the hardened runtime, macOS ignores DYLD_* variables, so another program
# can't inject code to borrow Sotto's permissions (python -I does the same for
# PYTHON* variables). Python and its packages are signed by others, hence the second.
ENTITLEMENTS = {
    "com.apple.security.device.audio-input": True,
    "com.apple.security.cs.disable-library-validation": True,
}

LAUNCHER = r"""
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static int fail(void) {
    CFUserNotificationDisplayAlert(0, kCFUserNotificationStopAlertLevel, NULL, NULL, NULL,
        CFSTR("Sotto can't start"),
        CFSTR("Its Python install was moved or removed. Run \"sotto-v2 install-app\" again."),
        NULL, NULL, NULL, NULL);
    return 1;
}

int main(void) {
    const char *home = getenv("HOME");
    char path[1024];
    if (home) {
        snprintf(path, sizeof path, "%s/@LOG@", home);
        int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
    }
    char *args[] = {@PYTHON@, "-I", "-m", "sotto", NULL};
    if (access(args[0], X_OK) != 0) return fail();
    void *lib = dlopen(@LIBRARY@, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return fail(); }
    int (*run)(int, char **) = (int (*)(int, char **))dlsym(lib, "Py_BytesMain");
    return run ? run(4, args) : fail();
}
"""


class BundleError(Exception):
    pass


def stable(path: str | Path) -> Path:
    """Homebrew's version-free path, so the app survives `brew upgrade`."""
    return Path(re.sub(r"/Cellar/([^/]+)/[^/]+/", r"/opt/\1/", str(path)))


def python_library() -> Path:
    name = sysconfig.get_config_var("LDLIBRARY") or ""
    folders = [Path(sys.base_prefix) / "lib", Path(sysconfig.get_config_var("LIBDIR") or "/")]
    prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
    if prefix:
        folders.insert(0, Path(prefix))
    for folder in folders:
        library = stable(folder / name)
        if library.suffix != ".a" and library.is_file():
            return library
    raise BundleError("This Python has no shared library. Use uv's or Homebrew's Python 3.12.")


def launcher_source(python: Path, library: Path) -> str:
    def quote(path):
        return json.dumps(str(path), ensure_ascii=False)

    return (LAUNCHER.replace("@LOG@", LOG_NAME)
            .replace("@PYTHON@", quote(python)).replace("@LIBRARY@", quote(library)))


def _run(*command) -> None:
    try:
        subprocess.run([str(c) for c in command], check=True, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise BundleError(f"{command[0]} not found. Run: xcode-select --install") from e
    except subprocess.CalledProcessError as e:
        raise BundleError(f"{command[0]} failed. If the command line tools are missing, "
                          f"run: xcode-select --install\n{e.stderr.strip()}") from e


def _info(app: Path) -> dict | None:
    try:
        return plistlib.loads((app / "Contents/Info.plist").read_bytes())
    except (OSError, plistlib.InvalidFileException):
        return None


def _is_current(app: Path, source: str) -> bool:
    try:
        resources = app / "Contents/Resources"
        if (_info(app) != INFO or (resources / "launcher.c").read_text() != source
                or (resources / ICON.name).read_bytes() != ICON.read_bytes()):
            return False
        _run("/usr/bin/codesign", "--verify", "--strict", app)
    except (OSError, BundleError):
        return False
    return True


def install(app: Path = APP_PATH) -> bool:
    """Create or update the app. False if it was already up to date."""
    source = launcher_source(stable(Path(sys.prefix) / "bin" / "python"), python_library())
    if app.exists():
        if (_info(app) or {}).get("CFBundleIdentifier") != BUNDLE_ID:
            raise BundleError(f"{app} is a different app; move it away first.")
        if _is_current(app, source):
            return False
    app.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=app.parent, prefix=".sotto-") as tmp:
        new = Path(tmp) / "Sotto.app"
        for folder in ("MacOS", "Resources"):
            (new / "Contents" / folder).mkdir(parents=True)
        (new / "Contents/Info.plist").write_bytes(plistlib.dumps(INFO))
        shutil.copyfile(ICON, new / "Contents/Resources" / ICON.name)
        code = new / "Contents/Resources/launcher.c"
        code.write_text(source)
        _run("/usr/bin/cc", "-O2", "-Wall", "-framework", "CoreFoundation",
             "-o", new / "Contents/MacOS/Sotto", code)
        entitlements = Path(tmp) / "entitlements.plist"
        entitlements.write_bytes(plistlib.dumps(ENTITLEMENTS))
        _run("/usr/bin/codesign", "--force", "--sign", "-", "--options", "runtime",
             "--entitlements", entitlements, new)
        if app.exists():
            shutil.move(app, Path(tmp) / "old.app")
        shutil.move(new, app)
    return True


def running_in_app() -> bool:
    from Foundation import NSBundle

    return NSBundle.mainBundle().bundleIdentifier() == BUNDLE_ID


def request_permissions() -> None:
    """Show macOS's prompts, which also list Sotto in Privacy & Security.
    The microphone prompt comes by itself with the first recording."""
    import Quartz
    from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

    if not Quartz.CGPreflightListenEventAccess():
        Quartz.CGRequestListenEventAccess()
    AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
