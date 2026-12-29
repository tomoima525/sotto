# Sotto v2 evaluation

Measured 28 December 2026 on one MacBook Air (M2, 24 GB, macOS 26.7.3, AC power).

## Recommendation: iterate, and keep v1 as the default for now

v2 is much faster, makes fewer Japanese errors, and does not invent text from
noise. But it missed two targets, both on Japanese mixed with English technical
terms, and it has not been tested on real dictation or through a real paste.

Next: record 30 to 50 real dictations, including mixed-language ones, with
`benchmarks/record.py`. Use them to decide how mixed speech should be routed.

## Main comparison

Level-matched audio (run B, below). "Text-ready" is the time from the end of
speech to finished text. Pasting is not included.

| Metric | V1-DEFAULT | V1-NO-LLM | V2-AUTO | V2-AUTO vs V1-DEFAULT |
|---|---:|---:|---:|---|
| Text-ready p50 | 2314 ms | 2134 ms | 453 ms | -80% (95% CI -86 to -62) |
| Text-ready p90 | 3942 ms | 2442 ms | 1497 ms | -62% |
| Text-ready p95 | 4189 ms | 2526 ms | 1687 ms | -60% (95% CI -69 to -40) |
| Text-ready max | 4367 ms | 2902 ms | 2420 ms | |
| Japanese CER, strict | 4.8% | 4.1% | 2.7% | -2.1 pp (95% CI -3.4 to -0.9) |
| English WER | 6.1% | 6.0% | 4.8% | -1.3 pp (95% CI -2.9 to +0.2) |
| Mixed MER (synthetic) | 22.1% | 22.2% | 26.0% | +3.9 pp (95% CI -1.8 to +10.4) |
| Exact technical terms (synthetic) | 11/54 | 10/54 | 6/54 | -9.3 pp |
| Text from non-speech (synthetic) | 16/20 | 16/20 | 0/20 | |
| Cleanup LLM calls on speech | 64/160 | 0 | 0 | |
| Memory after the run | 5134 MiB | 3156 MiB | 3512 MiB | -32% |
| Peak memory | 5690 MiB | 3157 MiB | 4760 MiB | -16% |
| Model load | 14.1 s | 4.0 s | 5.3 s | one launch each |
| Failures | 0/180 | derived | 0/180 | |
| Release-to-paste | NOT RUN | NOT RUN | NOT RUN | |
| Cold first dictation | NOT RUN | NOT RUN | NOT RUN | |

Median text-ready time by type of speech:

| | V1-DEFAULT | V1-NO-LLM | V2-AUTO | V2-QWEN |
|---|---:|---:|---:|---:|
| Japanese | 3729 ms | 2272 ms | 407 ms | 1437 ms |
| English | 2063 ms | 2107 ms | 1246 ms | 1170 ms |
| Mixed (2 to 8 s clips) | 2041 ms | 2072 ms | 173 ms | 649 ms |

## Why there are two runs

- **Run A** (`heldout-1`) used FLEURS as published.
- **Run B** (`heldout-2-levelled`) used the same ja/en clips, each scaled by one
  constant gain to RMS 0.05.

v1 discards recordings with RMS below 0.003 before recognizing them. In run A
that covered 41 of 60 English and 5 of 60 Japanese clips, and v1 returned nothing
for every one. **Run B was added after seeing run A.** No model, threshold or
setting changed between them, and the app code is identical.

| Run A | V1-DEFAULT | V2-AUTO |
|---|---:|---:|
| Japanese CER, strict | 12.9% | 2.7% |
| English WER | 70.9% | 4.7% |

Run B is the fair comparison of recognition. Run A still shows a real difference:
v2 handles very quiet recordings that v1 drops. How often that happens with your
microphone is unknown.

## Targets

Results are from run B unless noted.

| Area | Target | Result | Status |
|---|---|---|---|
| Cleanup | no LLM | not a dependency, not called | Met |
| Offline | works with network blocked | real-model tests pass | Met for recognition; full app not tested offline |
| Haas routing precision | at least 98% | 60/60 on clear ja/en | Met on this sample; the 95% lower bound is about 94% |
| Japanese CER | at most 1 pp worse | 2.1 pp better | Met on read speech |
| English WER | at most 1 pp worse | 1.3 pp better | Met on read speech |
| Mixed MER | at most 1 pp worse | 3.9 pp worse | **Missed** (synthetic; interval includes zero) |
| Technical terms | at most 3 pp worse | 9.3 pp worse | **Missed** (synthetic) |
| Non-speech | no output | 0/20 | Met on synthetic noise |
| Latency p50 and p95 | at least 20% lower | 80% and 60% lower | Met to text-ready; paste NOT RUN |
| LID p95 | at most 50 ms | 15 ms for the final window | Met |
| Memory | at most v1 | 32% lower after the run, 16% lower at peak | Met |
| Reliability | no stale pastes | 50 rapid dictations pass with fake models | Partly met; real app stress NOT RUN |

## Findings

**Routing is reliable for clear speech.** All 60 Japanese clips went to Haas and
no English clip did. Eight English clips had windows that disagreed; they went to
Qwen anyway. Every clip was at least 4 seconds long, so this says nothing about
short phrases.

**Mixed speech looks Japanese to the classifier.** 28 of 40 mixed clips went to
Haas, often with near-certain probability, so a higher threshold will not fix it.
Sending them all to Qwen is not a clear win either:

| Mixed clips | V1-DEFAULT | V2-AUTO | V2-QWEN | V2-HAAS |
|---|---:|---:|---:|---:|
| MER | 22.1% | 26.0% | 30.2% | 23.4% |
| Exact terms | 11/54 | 6/54 | 14/54 | 1/54 |
| Terms, ignoring case | 19/54 | 17/54 | 22/54 | 13/54 |

**Haas changes how things are written.** It tends to lowercase Latin text (`TMZ`
became `tmz`, `APIの` became `apiの`) and sometimes writes digits as kanji (`19人`
became `十九人`). CER ignores case, so the scores hide the first problem.

**Qwen can translate instead of transcribing.** In run A, forced Qwen turned one
very quiet Japanese clip into English; at normal volume (run B) it transcribed the
same clip in Japanese. Even at normal volume, Qwen alone scored 7.8% CER on
Japanese against 2.7% for Haas. V2-AUTO sent these clips to Haas, but Japanese
under 2 seconds goes to Qwen by design, and that case is untested beyond one
synthetic "はい".

**v1 invents text from noise.** It returned "Thank you." or "You" for 16 of 20
non-speech clips. Silero rejected all 20 in v2.

**v1's cleanup did not help read Japanese.** It ran on 53 of 60 clips and raised
CER from 4.1% to 4.8%. Of the 53 it changed, 6 ended up with more errors. FLEURS has no fillers, which are what
cleanup is for, so this is not a verdict on cleanup in real dictation.

**English gains least.** Accuracy is not clearly different, and Qwen takes most
of the 1.2 s median.

### Examples

| Case | Reference | v1 | v2 |
|---|---|---|---|
| v2 better | 徹底的かつ完全な書き直し | 徹底的かつ完全な見直し | 徹底的かつ完全な書き直し |
| v2 better | 警察の検問 | 警察の見聞 | 警察の検問 |
| v2 worse | 知事室の報道 | 知事室の報道 | 地理室の報道 |
| v2 worse | 当時としては最大の進歩 (run A) | 当時としては | 統治としては |
| v2 worse | GitHub Actions | GitHub Actions | gid hove actions |

## Memory policy

| Policy | After load | End of run | Peak | Text-ready p50 / p95 |
|---|---:|---:|---:|---:|
| Warm (default) | 3230 MiB | 3508 MiB | 4757 MiB | 471 / 1703 ms |
| Lazy | 295 MiB | 1185 MiB | 4206 MiB | 968 / 2550 ms |

These are run A figures. Lazy ran once over 36 speech clips in shuffled languages;
its slowest took 4.4 s. Warm stays the default because it is faster and still
uses less memory than v1. It uses more than v1 with cleanup turned off.

## Not run

| What | Why | How to finish |
|---|---|---|
| Real hotkey, microphone and paste | no Accessibility permission in the test session | grant it, run `uv run sotto-v2`, dictate into TextEdit |
| Fillers, self-corrections, semantic review | no spontaneous recordings | `benchmarks/record.py` |
| Short phrases, accented English, 30 to 120 s dictations | not in the test set | same |
| Cold first dictation, language-switch cost alone, idle CPU | not measured | needs separate harness runs |
| Raw recognition against verbatim references | FLEURS has no fillers to tell modes apart | needs spontaneous recordings |
| Live preview | not built in v2 | see [architecture](v2-architecture.md) |
| ReazonSpeech | on an unmerged branch, not part of v1 | add as another variant |

## Method and limits

- 180 held-out clips: 60 Japanese and 60 English from FLEURS (4 to 22 s, read
  aloud), 40 mixed from two synthetic voices, 20 synthetic non-speech.
- The synthetic voices read English terms with Japanese pronunciation, so the
  mixed scores are harsh on every variant. Use them to compare, not as rates.
- Haas's authors include FLEURS in their own benchmark, so its Japanese score here
  is not independent evidence.
- Accuracy is one pass over all clips. Latency is 12 speech clips per type, 3
  passes each, one process at a time. Outputs were identical across passes.
- v2 times include all language detection, some of which the app does while you
  speak.
- Thresholds were checked on 70 separate dev clips and kept at their starting
  values before either held-out run.
- Confidence intervals resample clips. They do not cover other speakers or Macs.
- macOS reported no thermal or performance warnings before or between jobs in
  either run. The Mac was not otherwise isolated.

| | v1 | v2 |
|---|---|---|
| Commit | `b2bbde2` | run A `533afc2`, run B `f68fd81` |
| Key packages | mlx 0.31.2, mlx-whisper 0.4.3, mlx-lm 0.31.3 | mlx 0.33.0, mlx-audio 0.6.13, onnxruntime 1.32.0 |
| Models | whisper-large-v3-turbo, Qwen3.5-4B-4bit | pinned in `src/sotto/model_manifest.json` |

To reproduce, follow [benchmarks/README.md](../benchmarks/README.md). For run B:

```sh
uv run python benchmarks/make_levelled.py
uv run python benchmarks/run.py my-run-b --manifest "$PWD/benchmarks/fixtures/eval-levelled/manifest.jsonl" --phases quality latency
```

Raw outputs stay in the git-ignored `benchmarks/results/`.
