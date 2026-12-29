"""Command line entry point. Transcripts go to your terminal only; nothing here
writes audio or text to disk."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time

from .settings import CHOICES, SETTINGS_PATH, Settings


def _load_or_record(args, settings: Settings):
    """Audio from --wav, or from the microphone."""
    import numpy as np

    from .recorder import SAMPLE_RATE, Recorder

    if args.wav:
        import wave

        with wave.open(args.wav, "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                sys.exit("Need a 16 kHz mono 16-bit WAV file.")
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return pcm.astype(np.float32) / 32768
    recorder = Recorder(settings.input_device)
    recorder.start()
    print(f"Recording for {args.seconds:.0f}s. Speak now…")
    time.sleep(args.seconds)
    return recorder.stop()


def cmd_download(args, settings) -> None:
    from . import store

    store.fetch(lambda name: print(f"{name}: {store.manifest()[name]['repo']}"))
    print("All models downloaded and verified.")


def cmd_status(args, settings) -> None:
    from . import store
    from .injector import accessibility_trusted

    absent = store.missing()
    for name, entry in store.manifest().items():
        size = sum(f["size"] for f in entry["files"].values()) / 1e6
        state = "MISSING" if name in absent else "ready"
        print(f"{name:5} {state:8} {size:6.0f} MB  {entry['repo']}@{entry['revision'][:8]}  {entry['license']}")
    print(f"Accessibility permission: {'granted' if accessibility_trusted() else 'MISSING'}")
    print(f"Settings: {SETTINGS_PATH}")
    if absent:
        sys.exit(1)


def cmd_devices(args, settings) -> None:
    from .recorder import default_input_device, list_input_devices

    default = default_input_device()
    for name in list_input_devices():
        print(name + ("  (system default)" if name == default else ""))
    print(f"Selected: {settings.input_device}")


def cmd_record(args, settings) -> None:
    import numpy as np

    audio = _load_or_record(args, settings)
    rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    print(f"{len(audio) / 16000:.2f}s  rms={rms:.5f}  peak={float(np.max(np.abs(audio), initial=0)):.3f}")
    if rms < 0.001:
        print("Very low level: check the microphone and its permission.")


def cmd_lid(args, settings) -> None:
    from .backends import EcapaDetector

    detector = EcapaDetector()
    detector.load()
    probs = detector.identify(_load_or_record(args, settings)).probabilities
    for code in sorted(probs, key=probs.get, reverse=True)[:5]:
        print(f"{code}  {probs[code]:.4f}")


def cmd_transcribe(args, settings) -> None:
    """The full pipeline, printing the text instead of pasting it."""
    from .backends import ModelManager
    from .controller import SAMPLE_RATE, select_speech
    from .output import normalize_output
    from .router import choose_route

    models = ModelManager("lazy")
    models.load()
    audio = _load_or_record(args, settings)
    speech = select_speech(audio, models.speech_spans(audio))
    if len(speech) < SAMPLE_RATE // 10:
        print("No speech detected.")
        return
    language = args.language or settings.language
    seconds = len(speech) / SAMPLE_RATE
    window = int(settings.lid_window_seconds * SAMPLE_RATE)
    windows = [models.identify(speech[:window]), models.identify(speech[-window:])] if language == "auto" else []
    route = choose_route(language, windows, seconds)
    models.backend(route.backend)  # load before timing
    t = time.perf_counter()
    text = normalize_output(models.transcribe(audio, route).text)
    print(f"[{route.backend}: {route.reason}, {(time.perf_counter() - t) * 1000:.0f} ms]\n{text}")


def cmd_inject(args, settings) -> None:
    from .sink import PasteSink

    print(f"Pasting in {args.delay:.0f}s. Focus a text field…")
    time.sleep(args.delay)
    PasteSink().paste(args.text)


def cmd_hotkey_test(args, settings) -> None:
    from .hotkey import HotkeyListener

    print(f"Press {settings.hotkey!r}; Ctrl+C to exit. If nothing prints, allow your\n"
          "terminal under Privacy & Security > Input Monitoring, then restart it.")
    listener = HotkeyListener(
        settings.hotkey, on_press=lambda: print("DOWN"), on_release=lambda: print("UP")
    )
    listener.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        listener.stop()


def cmd_run(args, settings) -> None:
    if args.language:
        settings.language = args.language
    from .app import run_app

    run_app(settings)


def main() -> None:
    from . import __version__

    parser = argparse.ArgumentParser(prog="sotto-v2", description="Fully local dictation for macOS")
    parser.add_argument("--version", action="version", version=f"sotto-v2 {__version__}")
    parser.add_argument("--debug", action="store_true", help="verbose logs (never transcripts)")
    parser.set_defaults(func=cmd_run, language=None)
    sub = parser.add_subparsers(dest="command")

    def add(name, func, help, audio=False, language=False):
        p = sub.add_parser(name, help=help)
        p.set_defaults(func=func)
        if audio:
            p.add_argument("--wav", help="16 kHz mono 16-bit WAV instead of the microphone")
            p.add_argument("--seconds", type=float, default=5)
        if language:
            p.add_argument("--language", choices=CHOICES["language"])
        return p

    add("run", cmd_run, "run the menu bar app (default)", language=True)
    add("download", cmd_download, "download and verify the models (3.2 GB)")
    add("status", cmd_status, "show model and permission readiness")
    add("devices", cmd_devices, "list microphones")
    add("record", cmd_record, "check the microphone level", audio=True)
    add("lid", cmd_lid, "language detection only", audio=True)
    add("transcribe", cmd_transcribe, "print a transcript without pasting", audio=True, language=True)
    p = add("inject", cmd_inject, "paste a test string into the focused app")
    p.add_argument("text")
    p.add_argument("--delay", type=float, default=3)
    add("hotkey-test", cmd_hotkey_test, "check hotkey detection")

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    # tqdm's default multiprocessing lock leaks a semaphore warning on exit.
    from tqdm import tqdm

    tqdm.set_lock(threading.RLock())
    args.func(args, Settings.load())


if __name__ == "__main__":
    main()
