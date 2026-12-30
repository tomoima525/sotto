# v2 architecture

```mermaid
flowchart TD
  K[Hotkey] --> R[Recorder: mono float32, 16 kHz, in memory]
  R --> S[Engine cuts the recording into parts at pauses]
  S -->|part still open, every 0.25 s| D[Draft model]
  D --> W[Live text window]
  S -->|part ended, or key released| V{Silero: speech?}
  V -->|no| X[Nothing for this part]
  V -->|yes| F[Final model, one read]
  F --> W
  F --> N[Join parts, tidy control characters]
  N --> A{Same app in front?}
  A -->|yes| P[Paste]
  A -->|no| C[Copy and notify]
```

| Module | Job |
|---|---|
| `engine.py` | Drafts while you speak, final text on release. Knows models only by id |
| `recognizers.py` | The `Recognizer` interface and one adapter per model family |
| `catalog.py`, `model_manifest.json` | Which models exist, their pinned files and their adapter |
| `settings.py` | Which model drafts and which finalizes; one-way import from v1 |
| `backends.py` | Silero, ECAPA, and the manager that owns loaded models |
| `router.py` | Which model writes the final text of a part |
| `controller.py` | State machine, sessions, cancellation, worker thread |
| `hud.py` | Live text window |
| `store.py` | Pinned downloads and checksums |
| `output.py`, `sink.py`, `injector.py` | Tidying, focus check, paste, clipboard restore |

## Replacing a model

Each layer only knows the one below it by name:

```
settings (draft_model = "qwen")  ->  engine  ->  catalog id  ->  adapter
```

**Switch between known models:** use the **Advanced** menu, or edit `final_model`,
`draft_model` and `japanese_model` in the settings. The draft and final models can
differ. Only configured models are downloaded and loaded.

**Add a model of a known family** (a new Qwen3-ASR size, say). No code:

```sh
uv run python scripts/pin_model.py mlx-community/Qwen3-ASR-0.6B-8bit \
    --id qwen-small --adapter qwen3_mlx --label "Qwen3-ASR 0.6B"
```

Paste the output into `model_manifest.json`. The model then appears under **Advanced**
and is a valid setting. `options` in the entry are passed to the adapter.

**Add a new family:** write a class with `__init__(path, **options)` and
`transcribe(audio, language, stop)` in `recognizers.py`, add it to `ADAPTERS`, and
pin the model as above. Then:

- Check `stop()` as often as the model allows and raise `Stopped`. That decides
  how long a running draft delays the final text.
- Run `SOTTO_MODEL_TESTS=1 uv run pytest -m models`, and the benchmark, before
  making it a default. Scores for one model say nothing about another.

## Decisions

- **Drafts are never pasted.** Final text always comes from the final model.
- **Each part gets one final read, during the pause after it.** Release waits only
  for the last part. A recording without a one-second pause is a single part and is
  read whole. Speech without a pause is cut near 20 seconds at its quietest point.
- **Long recordings are not read in one go.** Qwen dropped or garbled passages when
  the language changed; see "Long recordings" in the [evaluation](v2-evaluation.md).
- **Release and Esc stop the running read.** Qwen stops between tokens. It cannot
  stop before its first token (up to about 0.3 s in the benchmark).
- **If reading ahead fails, live text stops** for that dictation and the part is
  read again on release.
- **One worker thread owns every model.** MLX and ONNX work never overlaps.
- **A press while busy is refused, not queued.** v1 queued it, so a press during
  processing could start a recording later.
- **Cancel and paste exclude each other** through one lock, so a cancelled
  session cannot paste.
- **Paste is tied to the app in front at release**, not to the window or field.
- **Language detection runs only if `japanese_model` is set.** It checks the first
  and last 3 seconds of speech in a part. If they disagree, the final model is used.
- **ECAPA is a closed set of 107 languages** with no "unknown" class, and its
  probabilities are not calibrated.
- **Universal mode names English to Qwen** (`universal_hint`). It keeps English terms
  in Japanese sentences but writes some katakana words in Latin letters. Remove the
  option from the catalog entry to let Qwen detect the language instead.
- **`"auto"` is never passed to Qwen.** mlx-audio would treat it as a language name.

## Differences from the specification

| Specification | v2 | Why |
|---|---|---|
| Haas for confident Japanese | Optional, off by default | Haas loses English terms in mixed speech, and language detection cannot tell mixed speech from plain Japanese |
| Warn on clipping | Not included | The level meter shows input, but clipping is not flagged |
| Command `sotto` | `sotto-v2` | Lets both versions be installed |
