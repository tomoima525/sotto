# Third-party notices

## Code included in this repository

| Path | Source | Commit | Licence |
|---|---|---|---|
| `src/sotto/_vendor/haas` | [third-intelligence/Haas-ASR](https://github.com/third-intelligence/Haas-ASR), `ondevice/common` and `ondevice/onnx` | `e8764a8b01a3db66b1260eb43b424c3a3536828a` | Apache-2.0 |
| `src/sotto/_vendor/ecapa` | [aufklarer/SpeechBrain-ECAPA-VoxLingua107-21M-MLX](https://huggingface.co/aufklarer/SpeechBrain-ECAPA-VoxLingua107-21M-MLX) | `2b65295d67cc71d1e7244ca85dc6ff4bddbd79cf` | Apache-2.0 |

Changes: Haas import paths were rewritten to `sotto._vendor.haas`. Nothing else
was modified. Licence texts sit next to the code.

## Models downloaded by `sotto-v2 download`

Revisions and checksums are in `src/sotto/model_manifest.json`.

| Model | Licence |
|---|---|
| aufklarer/SpeechBrain-ECAPA-VoxLingua107-21M-MLX (from speechbrain/lang-id-voxlingua107-ecapa) | Apache-2.0 |
| third-intelligence/Haas-ja-v1.5-ONNX | Apache-2.0 |
| mlx-community/Qwen3-ASR-1.7B-8bit | Apache-2.0 |
| mlx-community/silero-vad (from snakers4/silero-vad) | MIT upstream; the MLX conversion states no licence of its own |

## Evaluation data

[FLEURS](https://huggingface.co/datasets/google/fleurs), Google, CC-BY-4.0. Used
only by `benchmarks/`; no audio is included here.
