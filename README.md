# Sotto v2

Fully local dictation for macOS on Apple Silicon. Hold a hotkey, speak, and the
text is pasted at your cursor.

> v2 is an evaluation branch. It installs as `sotto-v2` with its own settings, so
> it can sit beside v1 (`sotto`). See [the evaluation](docs/v2-evaluation.md)
> before replacing v1.

## How it works

1. Silero VAD checks that you actually spoke.
2. In Universal mode, an ECAPA language classifier listens to the speech.
3. Confident Japanese goes to Haas-ja-v1.5, which leaves out fillers itself.
   Everything else goes to Qwen3-ASR-1.7B.
4. Whitespace and control characters are tidied, then the text is pasted.

v2 has no cleanup LLM. Details are in [the architecture notes](docs/v2-architecture.md).

## Setup

Needs Apple Silicon, Python 3.12 and [uv](https://docs.astral.sh/uv/). Tested on macOS 26.

```sh
uv sync
uv run sotto-v2 download   # 3.2 GB, once; every file is checked against a pinned SHA-256
uv run sotto-v2 status     # models and permissions
uv run sotto-v2            # menu bar app
```

macOS asks for three permissions for the app that launches Sotto (such as your
terminal): **Microphone**, **Input Monitoring** (hotkey) and **Accessibility**
(paste). Restart that app after granting them.

Don't run v1 and v2 at the same time with the same hotkey: both would record.

## Use

- **Hold to talk**: hold Right Option, speak, release.
- **Toggle**: press to start, press again to stop.
- **Esc** cancels while recording or transcribing. The app in front also receives the key.
- If you switch apps before the text is ready, it is copied, not pasted into the wrong app.

| Language | Recognizer | Use it when |
|---|---|---|
| Universal (default) | chosen per dictation | you switch languages |
| Japanese | Haas | you speak only Japanese |
| English | Qwen, told to expect English | you speak only English |

**Known weakness:** Japanese with English technical terms usually counts as
confident Japanese and goes to Haas, which can turn those terms into katakana or
misspell them.

## Settings

`~/Library/Application Support/sotto-v2/config.toml`. On first run v2 copies your
v1 hotkey, language, microphone and input mode; v1's file is never changed. v1's
cleanup, Whisper and streaming settings are ignored, and v1's Streaming mode
becomes Toggle.

| Key | Default | Meaning |
|---|---|---|
| `model_policy` | `"warm"` | `"lazy"` keeps one recognizer loaded: less memory, slower language switches |
| `lid_min_speech_seconds` | `2.0` | shorter speech always goes to Qwen |
| `lid_ja_min_probability` | `0.85` | needed to choose Haas |
| `lid_ja_min_margin` | `0.20` | needed lead over the next language |
| `lid_window_seconds` | `3.0` | audio per language check |

## Check each stage

```sh
uv run sotto-v2 devices
uv run sotto-v2 record --seconds 3
uv run sotto-v2 lid --seconds 4
uv run sotto-v2 transcribe --seconds 5 --language auto
uv run sotto-v2 transcribe --wav clip.wav    # 16 kHz mono 16-bit
uv run sotto-v2 inject "テスト"
uv run sotto-v2 hotkey-test
```

## Tests and benchmarks

```sh
uv run pytest                                        # no models or network needed
uv run python benchmarks/make_smoke.py
SOTTO_MODEL_TESTS=1 uv run pytest -m models          # real models, network blocked
```

See [benchmarks/README.md](benchmarks/README.md) for the v1/v2 comparison.

## Privacy

Audio and transcripts stay in memory and are never written to disk or logged,
including with `--debug`. The network is used only by `download`.

## Limitations

- No live preview. v1's Streaming mode has no v2 equivalent yet.
- Secure input fields (passwords) don't accept pasted text; macOS blocks this.
- After a paste, only plain text is restored to the clipboard, not images or files.
- `fn` can't be the hotkey.
- `packaging/homebrew` still describes v1.

## Licences

Sotto is MIT. Bundled code and models are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
