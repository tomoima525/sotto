# Benchmarks

Compares pinned v1 and v2 on the same audio. The harness measures release to
**text-ready**. It does not measure paste.

## Run it

```sh
git worktree add --detach .claude/worktrees/v1-baseline b2bbde271fff414256b1c1781f872af690548395
(cd .claude/worktrees/v1-baseline && uv sync --frozen && uv run sotto download)
uv run sotto-v2 download
uv run python benchmarks/make_eval.py                      # about 1.1 GB of FLEURS, needs ffmpeg
uv run python benchmarks/run.py my-run                     # keep the Mac otherwise idle
uv run --group eval python benchmarks/report.py benchmarks/results/my-run
```

If uv cannot resolve MLX, set `MACOSX_DEPLOYMENT_TARGET=26.0`.

## Data

| Stratum | Test clips | Source |
|---|---:|---|
| ja, en | 60 + 60 | FLEURS: real people reading, no fillers |
| mixed | 40 | synthetic voices |
| none | 20 | synthetic silence, noise, hum, key clicks |

Real dictation is the test that matters. `prompts.dictation.jsonl` has 40 prompts:
20 mixed, 9 Japanese, 8 English and 3 without speech. 18 are for tuning (`dev`)
and 22 are held out (`test`). Do not tune on the `test` clips.

```sh
uv run python benchmarks/record.py benchmarks/prompts.dictation.jsonl --speaker me
uv run python benchmarks/run.py my-dictation --manifest "$PWD/benchmarks/fixtures/personal/manifest.jsonl"
```

Recordings are git-ignored and stay on this Mac.

## Method

- Each worker calls that version's real classes with shipped defaults. v1's
  source is unmodified.
- `V1-NO-LLM` accuracy uses V1-DEFAULT's text from before cleanup. `V2-ORACLE`
  combines the Haas and Qwen outputs using the true language.
- `V2-QWEN` names English to Qwen; `V2-QWEN-DETECT` lets it detect the language.
  `V2-LIVE-ENGINE` runs the app's own engine with its default models.
- v2 timings include all LID work, though the app usually does part of it while
  you speak.
- Memory is the macOS physical footprint of the process.
- Errors count as empty output, so they add deletions rather than disappearing.
- Japanese CER uses [jacer](https://github.com/third-intelligence/jacer).
  English WER lowercases and drops punctuation. Mixed MER counts each Japanese
  character and each English word as one token.
