# Sotto

> _sotto voce_ — in a quiet voice · **そっと** — softly, unobtrusively

Fully-local dictation for macOS (Apple Silicon). Hold a hotkey, speak in English, Japanese or a mix of both, and see your words live as you speak. Release, and the final text is pasted at the cursor of whatever app you're in.

Everything runs on-device via [MLX](https://github.com/ml-explore/mlx). No audio or text ever leaves your Mac, and nothing is persisted — audio and transcripts live only in RAM.

- **ASR**: `mlx-community/Qwen3-ASR-1.7B-8bit` for both live and final text ([replaceable](#models))
- **Download**: 2.5 GB, once; every file is checked against a pinned SHA-256
- **Latency**: about 0.8 s from release to text on a fanless M2 MacBook Air (median of 40 real dictations), against 2.6 s for Sotto 1.x

See [the evaluation](docs/v2-evaluation.md) for how 2.0 compares with 1.x, and [the architecture notes](docs/architecture.md) for how it works.

## Setup

### From Homebrew

```sh
brew install tomoima525/sotto/sotto
sotto download      # one-time model fetch (2.5 GB)
sotto install-app   # adds Sotto.app to ~/Applications
```

Tap repo: https://github.com/tomoima525/homebrew-sotto

> Until 2.0.0 is released there, Homebrew installs 1.1.0, which has no `install-app`. Use the source install below.

### From source

Requires [uv](https://docs.astral.sh/uv/) and an Apple Silicon Mac. Tested on macOS 26.

```sh
uv sync
uv run sotto download
uv run sotto install-app
```

`install-app` needs Apple's command line tools. If they are missing, run `xcode-select --install` first.

### Open the app

Open **Sotto** from Spotlight (⌘Space) or `~/Applications`. It has no Dock icon; look for ⏳, then 🎤, in the menu bar. To start it when you log in, add it under **System Settings → General → Login Items**.

### macOS permissions

Allow Sotto all three in **System Settings → Privacy & Security**:

| Permission           | Used for                            | Symptom if missing                    |
| -------------------- | ----------------------------------- | ------------------------------------- |
| **Microphone**       | recording your voice                | the menu bar waveform stays flat      |
| **Input Monitoring** | the global hold-to-talk hotkey      | hotkey silently does nothing          |
| **Accessibility**    | simulated ⌘V to paste at the cursor | text is copied, but never pasted      |

macOS asks for the microphone on your first recording, so try that one again. **Quit and reopen Sotto after granting the other two.**

### Updating, moving and removing the app

- After `brew upgrade`, or `git pull && uv sync`, quit and reopen Sotto.
- If you move the source folder, run `uv run sotto install-app` again.
- If macOS lists Sotto as allowed but it doesn't work, for example after `install-app` replaced it, remove it from the list with **−** and add it back.
- The app works only on the Mac that built it. Don't copy it to another one.
- To remove it, quit Sotto and move `~/Applications/Sotto.app` to the Trash.
- If something goes wrong, look in `~/Library/Logs/Sotto.log`. It covers the latest launch and never contains your transcripts.

### Upgrading from 1.x

Your hotkey, language, microphone and input mode are kept; Streaming becomes Toggle, since live text now always shows. The old settings are saved as `config-1.x.toml` next to the new ones. The Whisper and cleanup models are no longer used, and Sotto doesn't delete them: see the [2.0.0 release notes](docs/release-notes-2.0.0.md).

## Usage

Hold **Right Option (⌥)**, speak, release. The text is pasted into the focused text field and your previous clipboard is restored. (Prefer not to hold the key? Switch **Input Mode** to **Toggle** and press once to start, again to stop.)

While you speak, a small window shows live text. At each pause of a second or more, that part is read again for the final text. Live drafts are never pasted.

- **Esc** cancels while recording or transcribing. The app in front also receives the key.
- If you switch apps before the text is ready, it is copied, not pasted into the wrong app.
- Run only one Sotto at a time; two would both record.

Menu bar: ⏳ loading · 🎤 idle · live waveform while recording · ✍️ transcribing. The waveform is driven by your mic level, so a flat line while you speak means the wrong input device is selected. Virtual devices from Loom/Zoom/etc. can silently become the system default; the **Microphone** submenu shows which one is in use.

### Hotkey

Right Option (default), Left Option, Right Command or F13. The key keeps its normal use, so with Left Option, shortcuts like ⌥← also start recording.

### Language

| Language            | Use it when                                                     |
| ------------------- | --------------------------------------------------------------- |
| Universal (default) | you switch languages, or use English terms in Japanese          |
| Japanese            | you speak Japanese; keeps fewer English terms in our small test |
| English             | you speak only English                                          |

Universal writes some katakana words in Latin letters ("cross-country ski"). The other settings avoid that.

### Models

The defaults suit most people. The **Advanced** menu picks the model for each job. Changes apply at once; a new model may need a download first.

| Advanced menu | Setting          | Default  | Job                                                             |
| ------------- | ---------------- | -------- | --------------------------------------------------------------- |
| Live Text     | `draft_model`    | `"qwen"` | text shown while you speak; `""` turns it off                   |
| Final Text    | `final_model`    | `"qwen"` | the text that is pasted                                         |
| Japanese Text | `japanese_model` | `""`     | optional: writes the final text when speech is clearly Japanese |

`"haas"` (Haas-ja-v1.5) is the other built-in model. It is the most accurate on plain Japanese and leaves out fillers, but it understands only Japanese and loses English terms. To add a model, see [the architecture notes](docs/architecture.md#replacing-a-model).

### Settings

Settings live at `~/Library/Application Support/sotto/config.toml`. Most are in the menu; these are only in the file:

| Key                      | Default  | Meaning                                                                    |
| ------------------------ | -------- | -------------------------------------------------------------------------- |
| `model_policy`           | `"warm"` | `"lazy"` keeps one recognizer loaded: less memory, slower language switches |
| `lid_min_speech_seconds` | `2.0`    | with a Japanese model: shorter speech goes to the final model              |
| `lid_ja_min_probability` | `0.85`   | needed to choose the Japanese model                                        |
| `lid_ja_min_margin`      | `0.20`   | needed lead over the next language                                         |
| `lid_window_seconds`     | `3.0`    | audio per language check                                                   |

### Testing each stage

Run from a terminal, these use the terminal's permissions, not the app's. With Homebrew, leave out `uv run`.

```sh
uv run sotto status                 # models and permissions
uv run sotto devices                # list input devices, show selected
uv run sotto record --seconds 3     # mic level check
uv run sotto hotkey-test            # prints DOWN/UP when you press the hotkey
uv run sotto lid --seconds 4        # language detection (sotto download --all)
uv run sotto transcribe --seconds 5 --language auto   # record + transcribe (auto/en/ja)
uv run sotto transcribe --wav clip.wav                # 16 kHz mono 16-bit
uv run sotto inject "テスト ✅" --delay 3  # focus a text field within 3s
uv run sotto                        # the menu bar app, without installing it
```

## Development

```sh
uv run pytest                                        # no models or network needed
uv run python benchmarks/make_smoke.py
SOTTO_MODEL_TESTS=1 uv run pytest -m models          # real models, network blocked
```

See [benchmarks/README.md](benchmarks/README.md) for measuring speed and accuracy.

## Limitations

- Live text is about half a second behind and can change until the part is final.
- Live text is visible to anyone who can see your screen, including in screen sharing.
- Doesn't work in secure input fields (passwords) — macOS blocks synthetic events there by design.
- Non-text clipboard contents (images, files) are not restored after pasting.
- The `fn` key can't be used as the hotkey.

## Licences

Sotto is MIT. Bundled code and models are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
