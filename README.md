# Sotto v2

Fully local dictation for macOS on Apple Silicon. Hold a hotkey, speak, and the
text is pasted at your cursor.

> v2 is an evaluation branch. It installs as `sotto-v2` with its own settings, so
> it can sit beside v1 (`sotto`). See [the evaluation](docs/v2-evaluation.md)
> before replacing v1.

## How it works

1. While you speak, a small window shows live text from Qwen3-ASR-1.7B.
2. At each pause of a second or more, that part is read once more for the final text.
3. When you release the key, the last part is read and the text is pasted. Live
   drafts are never pasted.

The models are replaceable: see [Models](#models).

v2 has no cleanup LLM. Details are in [the architecture notes](docs/v2-architecture.md).

## Setup

Needs Apple Silicon, Python 3.12 and [uv](https://docs.astral.sh/uv/). Tested on macOS 26.

```sh
uv sync
uv run sotto-v2 download   # 2.5 GB, once; every file is checked against a pinned SHA-256
uv run sotto-v2 install-app   # adds Sotto.app to ~/Applications
```

`install-app` needs Apple's command line tools. If they are missing, run
`xcode-select --install` first.

Then, once:

1. Open **Sotto** from Spotlight (⌘Space) or `~/Applications`. It has no Dock
   icon; look for ⏳, then 🎤, in the menu bar.
2. In **System Settings > Privacy & Security**, turn on Sotto under **Input
   Monitoring** (hotkey) and **Accessibility** (paste).
3. Choose **Quit** in Sotto's menu and open it again.
4. Hold Right Option and speak. Allow the **Microphone** when macOS asks, then
   try again.

To start Sotto when you log in, add it under **System Settings > General >
Login Items**.

### Updating, moving and removing the app

- The app runs the code in this folder, so after `git pull && uv sync` just quit
  and reopen it.
- If you move this folder, run `uv run sotto-v2 install-app` again. macOS may then
  need the permissions again; if Sotto is already listed but doesn't work, remove
  it from the list with **−** and add it back.
- The app works only on the Mac that built it. Don't copy it to another one.
- To remove it, quit Sotto and move `~/Applications/Sotto.app` to the Trash.
- If something goes wrong, look in `~/Library/Logs/Sotto.log`. It covers the latest
  launch and never contains your transcripts.

### Homebrew

The Homebrew package is still v1, which has no `install-app`. Once v2 is released
there, the same command will work after `brew install`, and the app will keep
working after `brew upgrade`.

### Running from a terminal

`uv run sotto-v2` runs the same menu bar app without installing it. The three
permissions then belong to your terminal, which you must restart after granting
them. `uv run sotto-v2 status` shows the models and permissions.

Run only one Sotto at a time (the app, a terminal or v1): with the same hotkey, all
of them would record.

## Use

- **Hold to talk**: hold Right Option, speak, release.
- **Hotkey** in the menu: Right Option (default), Left Option, Right Command or F13.
  The key keeps its normal use, so with Left Option, shortcuts like ⌥← also start recording.
- **Toggle**: press to start, press again to stop.
- **Esc** cancels while recording or transcribing. The app in front also receives the key.
- If you switch apps before the text is ready, it is copied, not pasted into the wrong app.

| Language | Use it when |
|---|---|
| Universal (default) | you switch languages, or use English terms in Japanese |
| Japanese | you speak Japanese; keeps fewer English terms in our small test |
| English | you speak only English |

Universal writes some katakana words in Latin letters ("cross-country ski"). The
other settings avoid that.

## Models

The defaults suit most people. The **Advanced** menu picks the model for each job.
Changes apply at once; a new model may need a download first.

| Advanced menu | Setting | Default | Job |
|---|---|---|---|
| Live Text | `draft_model` | `"qwen"` | text shown while you speak; `""` turns it off |
| Final Text | `final_model` | `"qwen"` | the text that is pasted |
| Japanese Text | `japanese_model` | `""` | optional: writes the final text when speech is clearly Japanese |

`"haas"` (Haas-ja-v1.5) is the other built-in model. It is the most accurate on plain
Japanese and leaves out fillers, but it understands only Japanese and loses English
terms. To add a model, see [the architecture notes](docs/v2-architecture.md#replacing-a-model).

## Settings

`~/Library/Application Support/sotto-v2/config.toml`. On first run v2 copies your
v1 hotkey, language, microphone and input mode; v1's file is never changed. v1's
cleanup, Whisper and streaming settings are ignored, and v1's Streaming mode
becomes Toggle.

| Key | Default | Meaning |
|---|---|---|
| `model_policy` | `"warm"` | `"lazy"` keeps one recognizer loaded: less memory, slower language switches |
| `draft_model`, `final_model`, `japanese_model` | see [Models](#models) | |
| `lid_min_speech_seconds` | `2.0` | with a Japanese model: shorter speech goes to the final model |
| `lid_ja_min_probability` | `0.85` | needed to choose the Japanese model |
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

- Live text is about half a second behind and can change until the part is final.
- Live text is visible to anyone who can see your screen, including in screen sharing.
- Secure input fields (passwords) don't accept pasted text; macOS blocks this.
- After a paste, only plain text is restored to the clipboard, not images or files.
- `fn` can't be the hotkey.
- `packaging/homebrew` still describes v1.

## Licences

Sotto is MIT. Bundled code and models are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
