"""Menu bar app. AppKit is main-thread-only, so every UI change coming from
another thread is dispatched onto the main queue."""

from __future__ import annotations

import logging
import threading
from collections import deque

import rumps
from libdispatch import dispatch_async, dispatch_get_main_queue

from . import __version__, bundle, catalog, store
from .backends import ModelManager
from .controller import DictationController, Outcome, Result, State
from .engine import Engine, EngineConfig
from .hotkey import HotkeyListener, make_listener
from .hud import LiveTextWindow
from .recorder import DEFAULT_DEVICE, Recorder, default_input_device, list_input_devices
from .settings import Settings
from .sink import PasteSink

log = logging.getLogger(__name__)

DETAILS = "see ~/Library/Logs/Sotto.log" if bundle.running_in_app() else "restart with --debug"

# state -> (menu bar title, status line)
DISPLAY = {
    State.LOADING: ("⏳", "Loading models…"),
    State.IDLE: ("🎤", "Ready"),
    State.RECORDING: ("🔴", "Recording (Esc cancels)"),
    State.PROCESSING: ("✍️", "Transcribing…"),
    State.ERROR: ("⚠️", f"Models failed to load; {DETAILS}"),
}
LABELS = {
    "hotkey": {"alt_r": "Right Option (⌥)", "alt_l": "Left Option (⌥)",
               "cmd_r": "Right Command (⌘)", "f13": "F13"},
    "language": {"auto": "Universal (detect)", "ja": "Japanese (日本語)", "en": "English"},
    "input_mode": {"hold": "Hold to talk", "toggle": "Toggle (press to start / stop)"},
    "draft_model": {**catalog.recognizers(), "": "Off"},
    "final_model": catalog.recognizers(),
    "japanese_model": {"": "Same as Final Text", **catalog.recognizers()},
}
# Outcomes the user must hear about: nothing was pasted, though they spoke.
NOTICES = {
    Outcome.FOCUS_CHANGED: "You switched apps, so the text was copied instead. Press ⌘V to paste it.",
    Outcome.FAILED: f"Dictation failed; {DETAILS}.",
}
NO_ACCESS = "Allow Sotto under Privacy & Security > Accessibility. The text was copied; press ⌘V."

# Scrolling input meter: a flat line while speaking means the mic is not heard.
WAVE_BARS = "▁▂▃▄▅▆▇█"
WAVE_WIDTH = 7
WAVE_FLOOR, WAVE_CEIL = 0.004, 0.18


def level_to_bar(level: float) -> str:
    span = max(0.0, level - WAVE_FLOOR) / (WAVE_CEIL - WAVE_FLOOR)
    return WAVE_BARS[round(min(1.0, span) ** 0.5 * (len(WAVE_BARS) - 1))]


def on_main(work) -> None:
    dispatch_async(dispatch_get_main_queue(), work)


def build_controller(settings: Settings, **callbacks) -> DictationController:
    config = EngineConfig.from_settings(settings)
    return DictationController(
        Recorder(settings.input_device),
        Engine(ModelManager.for_config(config, settings.model_policy), config),
        PasteSink(),
        language=settings.language,
        **callbacks,
    )


class DictationApp(rumps.App):
    def __init__(self, settings: Settings) -> None:
        super().__init__("⏳", quit_button=None)
        self.settings = settings
        self.controller = self._build_controller()
        self.hud = LiveTextWindow()
        self.status = rumps.MenuItem("Starting…")
        self.download = rumps.MenuItem("Download Models")
        self.mics = rumps.MenuItem("Microphone")
        self._fill_mics()
        advanced = rumps.MenuItem("Advanced")
        for title, field in (("Live Text", "draft_model"), ("Final Text", "final_model"),
                             ("Japanese Text", "japanese_model")):
            advanced.add(self._choices(title, field))
        self.menu = [
            self.status, self.download, None,
            self._choices("Input Mode", "input_mode"),
            self._choices("Language", "language"),
            self.mics,
            self._choices("Hotkey", "hotkey"),
            advanced,
            None,
            rumps.MenuItem(f"Version {__version__}"),  # no callback: greyed out
            rumps.MenuItem("Quit", callback=self._quit),
        ]
        self._make_listeners()
        self._wave: deque[str] = deque(maxlen=WAVE_WIDTH)
        self._meter = rumps.Timer(self._animate, 0.07)
        self._start()

    # -- startup --

    def _build_controller(self) -> DictationController:
        return build_controller(
            self.settings, on_state=self._state_changed, on_result=self._finished,
            on_draft=lambda text: on_main(lambda: self.hud.set_text(text)),
        )

    def _make_listeners(self) -> None:
        self._listener = make_listener(
            self.settings.hotkey, self.settings.input_mode, self.controller
        )
        self._escape = HotkeyListener("esc", on_press=self.controller.cancel)

    def _start(self) -> None:
        absent = store.missing(self.controller.engine.config.assets)
        self.download.set_callback(self._download if absent else None)
        self.download.title = "Download Models" + (
            f" ({catalog.size(absent) / 1e9:.1f} GB)" if absent else "")
        if absent:
            self._show("⬇️", "Models are not downloaded yet")
        else:
            self._open()

    def _change_models(self) -> None:
        """Use the new models, reloading only if the set of models changed."""
        config, old = EngineConfig.from_settings(self.settings), self.controller.engine.config
        if set(config.assets) == set(old.assets):
            self.controller.engine.config = config
            return
        self._listener.stop()
        self._escape.stop()
        self.controller.close()
        self.controller = self._build_controller()
        self._make_listeners()
        self._show(*DISPLAY[State.LOADING])
        self._start()

    def _open(self) -> None:
        self.controller.open()
        self._listener.start()
        self._escape.start()

    def _download(self, _) -> None:
        self.download.set_callback(None)  # greyed out while running
        controller = self.controller

        def work():
            try:
                store.fetch(controller.engine.config.assets, lambda n: on_main(lambda: self._show("⬇️", f"Downloading {n}…")))
            except Exception as e:
                log.exception("Model download failed")
                reason = type(e).__name__
                if controller is not self.controller:
                    return

                def failed():
                    self._show("⚠️", f"Download failed ({reason}); try again")
                    self.download.set_callback(self._download)

                on_main(failed)
            else:
                # The models may have been changed in the menu meanwhile.
                on_main(lambda: controller is self.controller and self._start())

        threading.Thread(target=work, daemon=True, name="download").start()

    # -- display --

    def _show(self, title: str, status: str) -> None:
        self.title, self.status.title = title, status

    def _state_changed(self, _state: State) -> None:
        def update():
            state = self.controller.state  # the latest, not the one that fired
            self._show(*DISPLAY[state])
            if state is State.RECORDING and self.controller.engine.config.draft_model:
                self.hud.show()
            elif state is not State.PROCESSING:
                self.hud.hide()
            if state is State.RECORDING:
                self._wave.extend(WAVE_BARS[0] * WAVE_WIDTH)
                if not self._meter.is_alive():
                    self._meter.start()
            elif self._meter.is_alive():
                self._meter.stop()

        on_main(update)

    def _animate(self, _) -> None:
        self._wave.append(level_to_bar(self.controller.recorder.current_level()))
        self.title = "".join(self._wave)

    def _finished(self, result: Result) -> None:
        text = NOTICES.get(result.outcome)
        if result.error == "PastePermissionError":
            text = NO_ACCESS
        if text:
            on_main(lambda: self._notify(text))

    @staticmethod
    def _notify(text: str) -> None:
        try:
            rumps.notification("Sotto v2", "", text)
        except RuntimeError:  # no bundle identifier when run from a terminal
            log.warning(text)

    # -- settings --

    def _choices(self, title: str, field: str) -> rumps.MenuItem:
        menu = rumps.MenuItem(title)

        def pick(sender):
            for item in menu.values():
                item.state = item is sender
            setattr(self.settings, field, sender.value)
            self.settings.save()
            self._apply(field)

        for value, label in LABELS[field].items():
            item = rumps.MenuItem(label, callback=pick)
            item.value = value
            item.state = value == getattr(self.settings, field)
            menu.add(item)
        return menu

    def _apply(self, field: str) -> None:
        if field == "language":
            self.controller.language = self.settings.language  # from the next dictation
            return
        if field.endswith("_model"):
            self._change_models()
            return
        running = self._listener.running
        self.controller.cancel()  # its release edge would otherwise be lost
        self._listener.stop()
        self._listener = make_listener(
            self.settings.hotkey, self.settings.input_mode, self.controller
        )
        if running:
            self._listener.start()

    def _fill_mics(self, _=None) -> None:
        for key in list(self.mics.keys()):
            del self.mics[key]
        default = default_input_device()
        options = [(DEFAULT_DEVICE, f"System Default ({default})" if default else "System Default")]
        options += [(name, name) for name in list_input_devices()]
        for value, label in options:
            item = rumps.MenuItem(label, callback=self._pick_mic)
            item.value = value
            item.state = value == self.settings.input_device
            self.mics.add(item)
        self.mics.add(None)
        self.mics.add(rumps.MenuItem("Refresh Devices", callback=self._fill_mics))

    def _pick_mic(self, sender) -> None:
        self.settings.input_device = sender.value
        self.settings.save()
        self.controller.recorder.device_name = sender.value
        self._fill_mics()

    def _quit(self, _) -> None:
        self._listener.stop()
        self._escape.stop()
        self.controller.close()
        rumps.quit_application()


def run_app(settings: Settings) -> None:
    if bundle.running_in_app():
        bundle.request_permissions()
    DictationApp(settings).run()
