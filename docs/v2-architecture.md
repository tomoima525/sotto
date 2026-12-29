# v2 architecture

```mermaid
flowchart TD
  K[Hotkey] --> R[Recorder: mono float32, 16 kHz, in memory]
  R --> V{Silero: speech?}
  V -->|no| X[Nothing pasted]
  V -->|yes| M{Language setting}
  M -->|Japanese| H[Haas intended, CPU]
  M -->|English| Q[Qwen, GPU]
  M -->|Universal| L[ECAPA on up to two windows]
  L -->|both confidently Japanese| H
  L -->|anything else| Q
  H --> N[Tidy whitespace and control characters]
  Q --> N
  N --> F{Same app in front?}
  F -->|yes| P[Paste]
  F -->|no| C[Copy and notify]
```

| Module | Job |
|---|---|
| `controller.py` | State machine, sessions, cancellation, worker thread |
| `router.py` | Pure routing decision |
| `backends.py` | Silero, ECAPA, Haas and Qwen adapters; warm and lazy policies |
| `store.py` | Pinned downloads and checksums |
| `output.py` | Deterministic tidying |
| `sink.py`, `injector.py` | Focus check, paste, clipboard restore |
| `settings.py` | v2 settings and one-way import from v1 |

## Decisions

- **One worker thread owns every model.** MLX and ONNX work never overlaps.
- **A press while busy is refused, not queued.** v1 queued it, so a press during
  processing could start a recording later.
- **Cancel and paste exclude each other** through one lock, so a cancelled
  session cannot paste.
- **Paste is tied to the app in front at release.** It is not tied to the exact
  window or text field.
- **LID uses up to two 3-second windows of detected speech**: the first, normally
  scored while you are still talking, and the last, scored at release. If they
  disagree, Qwen is used.
- **The recognizer gets the whole recording.** VAD only decides whether there was
  speech and which audio LID sees.
- **ECAPA is a closed set of 107 languages** with no "unknown" class, and its
  probabilities are not calibrated.
- **`"auto"` is never passed to Qwen.** mlx-audio would treat it as a language
  name; `None` requests detection.

## Differences from the specification

| Specification | v2 | Why |
|---|---|---|
| Live preview optional | Not included | Hold and Toggle came first. Haas can stream incrementally; Qwen in mlx-audio only streams tokens of a finished clip |
| Warn on clipping | Not included | The level meter shows input, but clipping is not flagged |
| Command `sotto` | `sotto-v2` | Lets both versions be installed |
