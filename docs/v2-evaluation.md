# Sotto v2 evaluation

Measured 28 December 2026 on one MacBook Air (M2, 24 GB, macOS 26.7.3, AC power).

> **Since then:** v2 became Sotto 2.0 and v1 was removed. This page is kept as it was
> measured. To rerun the comparison with v1, or to rebuild its report, check out
> `0f2e20e`, the last commit with the v1 benchmark code, and follow
> `benchmarks/README.md` there.

## Recommendation: try v2 with live text, and keep v1 as the default for now

The app now drafts and finalizes with Qwen (run G). On 40 real dictations it kept
17 of 32 English terms against v1's 10, and was ready 0.77 s after release against
2.6 s. The accuracy differences from v1 could be chance. It has not been used for
real dictation with a microphone yet, which is the next test.

**Correction, 29 December 2026.** Every `V2-QWEN` and `V2-LIVE-QWEN` result in runs
A to F told Qwen to expect English. The worker meant to let it detect the language,
but a name check matched "QW**EN**" by mistake. The figures are correct for that
setting, and the report did not say so. V1, V2-AUTO and V2-HAAS are not affected.
See "Language hint".

## The app's engine (run G)

Run G drove the app's own engine on the 40 recordings at speaking speed (commit
`ff68f45`). Exploratory, like runs D to F.

| All 40 clips | Mixed MER | Exact terms | ja CER | en WER | Text-ready p50 / p95 / max |
|---|---:|---:|---:|---:|---:|
| V1-DEFAULT (run D) | 27.9% | 10/32 | 10.1% | 11.2% | 2645 / 3024 / 3732 ms |
| **App engine** | 24.9% | 17/32 | 11.3% | 15.0% | 770 / 1450 / 1624 ms |
| V2-QWEN, English hint, no live text | 24.0% | 17/32 | 11.3% | 15.0% | 730 / 1473 / 1655 ms |
| V2-QWEN-DETECT, no hint, no live text | 28.6% | 14/32 | 11.3% | 15.0% | 780 / 1512 / 1581 ms |

First text appeared after 1054 ms and updated every 516 ms (p50). The text matched
V2-QWEN on 37 of 40 clips. The other three differ in one word or name each.

### Language hint

In Universal mode the app names English to Qwen (`universal_hint` in
`model_manifest.json`). It still writes Japanese. The hint makes it write foreign
words in Latin letters, which helps technical terms and hurts katakana words.

| Qwen, no live text | English hint | No hint | Japanese hint |
|---|---:|---:|---:|
| Mixed MER, real dictation (20) | 24.0% | 28.6% | 24.7% |
| Exact terms, real dictation | 17/32 | 14/32 | 13/32 |
| Japanese CER, real dictation (9) | 11.3% | 11.3% | 11.3% |
| Japanese CER, FLEURS, run B clips (60) | 7.8% | 4.3% | 4.2% |
| Mixed MER, synthetic, run B clips (40) | 30.2% | 32.2% | 32.3% |

- No hint against English hint: FLEURS Japanese -3.5 pp (95% CI -6.3 to -1.0),
  real mixed +4.6 pp (0.0 to +11.0).
- In the worst FLEURS clips the English hint wrote "cross-country ski" for
  クロスカントリースキー and "Kundalini yoga" for クンダリニヨガ. No content was lost.
- Haas scored 2.7% on the same FLEURS clips, still the best on plain Japanese.
- Choosing Japanese or English in the menu names that language instead.

### Long recordings

All clips above are under 15 seconds. Seven recordings of 48 to 61 seconds were made
by joining clips with 1.5 s pauses. MER on each:

| Joined clips | Read in one go, English hint | No hint | App engine, one read per part |
|---|---:|---:|---:|
| Japanese, English, mixed, Japanese | **41.0%** | 2.9% | 2.3% |
| Japanese and English alternating | **91.2%** | **91.2%** | 10.9% |
| Japanese, then mixed | 1.7% | 1.7% | 1.7% |
| English, then Japanese | 2.4% | 2.4% | 1.8% |
| Japanese only | 9.1% | 9.1% | 8.6% |
| English only | 11.7% | 11.7% | 13.3% |
| Mixed only | 9.3% | 9.3% | 18.0% |

**Reading a long recording in one go can lose whole passages when the language
changes.** In the first row the opening 14 seconds were missing. The engine
therefore reads each part between pauses separately. It can be a little less
accurate when the language does not change, because each read sees less context.
Most reads also happen during the pauses: text-ready after the first recording fell
from 4.4 s to 1.6 s. These are spot checks, one recording each, without a natural
flow of speech.

## Real dictation (run C)

One speaker, 40 clips on the MacBook Air microphone: 38 scripted prompts and 2 in
the speaker's own words. No clip was under v1's volume cutoff. 18 clips are `dev`
and 22 are `test`. No setting was tuned on either, so the pooled numbers are
shown too. This is a small sample, and every accuracy interval includes zero.

| All 40 clips | V1-DEFAULT | V2-AUTO | V2-QWEN | V2-AUTO vs V1-DEFAULT |
|---|---:|---:|---:|---|
| Mixed MER (20 clips) | 27.9% | 36.3% | 24.0% | +8.4 pp (95% CI -1.1 to +19.2) |
| Exact technical terms | 10/32 | 3/32 | 17/32 | -21.9 pp |
| Japanese CER, strict (9) | 10.1% | 8.5% | 11.3% | -1.6 pp (95% CI -5.1 to +3.4) |
| English WER (8) | 11.2% | 15.0% | 15.0% | +3.8 pp (95% CI -5.4 to +18.9) |
| Text from non-speech (3) | 1 | 1 | 1 | |

| `test` clips only | V1-DEFAULT | V2-AUTO | V2-QWEN |
|---|---:|---:|---:|
| Mixed MER (10) | 24.5% | 27.3% | 22.2% |
| Exact technical terms | 6/16 | 1/16 | 7/16 |
| Japanese CER, strict (5) | 14.8% | 12.0% | 15.5% |
| English WER (5) | 8.1% | 11.3% | 11.3% |
| Text-ready p50 | 2706 ms | 273 ms | 746 ms |
| Text-ready p95 | 3182 ms | 956 ms | 1500 ms |

V2-AUTO's p50 is 90% lower than v1's (95% CI -92 to -82) and its p95 is 70% lower
(95% CI -78 to -47). Stopping the microphone adds about 0.1 s in v2 that these
times leave out.

What the clips show:

- **The language detector cannot separate mixed from plain Japanese.** On the 18
  mixed clips sent to Haas, its Japanese probability was 0.88 to 1.00. Plain
  Japanese scored 0.95 to 1.00. No threshold separates them.
- **Qwen has its own failures.** It turned このコンポーネントをリファクタして into
  "This component. Refactor it." and Claude Code into QRコード.
- **Neither version applied the self-corrections** (three prompts such as "50万円、
  じゃなくて、80万円"). v1 rewrote that one as "50万円ではなく80万円".
- **v1 removes more fillers.** v2 left "um", "uh" and "you know" in English, and
  その and あの in Japanese. That accounts for most of v2's English errors.
- **v1's cleanup can change meaning.** It turned "ラストで書き直したい" (Rust,
  misheard) into "最後に書き直したい".
- **Noise can still produce text.** On the clip with breathing, coughing or chair
  noise, v2 wrote "嘘。" from 0.22 s of sound that passed the speech check. v1
  wrote "zich zich".
- **Two references are doubtful.** One Japanese reference seems to contain typing
  mistakes, and one English clean version keeps a filler. They were scored as
  typed. Correcting them changes the rates but not which version is ahead.

## Live text while speaking (run D)

Haas's `LiveSession` with `method="draft"`, tested on the same 40 clips
(29 December 2026, commit `34b0176`). Each clip was played to the session at
speaking speed. The upstream file is unmodified, with its default settings:
re-read every 0.25 s, end a phrase after 1 s of silence. No vocabulary list was
used. These clips had already been inspected, so treat the result as exploratory.

**Draft provides live text but does not lower error rates.** Its final text comes
from the same kind of offline read that v2 already does.

| All 40 clips | Mixed MER | Exact terms | ja CER | en WER | Text-ready p50 / p95 |
|---|---:|---:|---:|---:|---:|
| V1-DEFAULT | 27.9% | 10/32 | 10.1% | 11.2% | 2645 / 3024 ms |
| V2-AUTO, no live text | 36.3% | 3/32 | 8.5% | 15.0% | 248 / 851 ms |
| V2-AUTO, draft | 37.0% | 3/32 | 8.5% | 13.8% | 244 / 1458 ms |
| V2-QWEN, no live text | 24.0% | 17/32 | 11.3% | 15.0% | 729 / 1432 ms |
| V2-QWEN, draft | 26.5% | 14/32 | 11.3% | 13.8% | 1004 / 1796 ms |
| V2-HAAS, no live text | 35.3% | 0/32 | 8.5% | 96.2% | 182 / 344 ms |
| V2-HAAS, draft | 37.2% | 0/32 | 8.5% | 93.8% | 157 / 310 ms |
| V2-HAAS, `stream` | 40.7% | 0/32 | 8.5% | 97.5% | 151 / 241 ms |

Change in mixed MER against the same recognizer without live text: AUTO +0.7 pp
(95% CI -0.5 to +2.0), Qwen +2.6 pp (-1.1 to +7.2), Haas +1.9 pp (-0.2 to +4.5),
Haas `stream` +5.3 pp (+1.0 to +10.9). Only the `stream` interval excludes zero.

| While speaking | First text p50 | Between updates p50 / p95 | One read p50 | Characters rewritten, % of final text | CPU, % of one core |
|---|---:|---:|---:|---:|---:|
| V2-HAAS, draft | 805 ms | 308 / 620 ms | 119 ms | 413% | 108% |
| V2-AUTO, draft | 1133 ms | 324 / 1134 ms | 205 ms | 164% | 82% |
| V2-QWEN, draft | 1030 ms | 505 / 1194 ms | 446 ms | 110% | 40% (plus GPU) |
| V2-HAAS, `stream` | 1200 ms | 207 / 518 ms | 77 ms | 0% | 161% |

- First text is counted from the start of detected speech. All 37 speech clips
  showed draft text before the end; `stream` showed none on one English clip.
- "Rewritten" counts everything after the first changed character, so one early
  change counts the whole line. Drafts often add and then remove a final 。.
- **Automatic routing changes recognizer mid-sentence.** 27 of 40 clips used both.
  One draft went from "PostgreSQL のインデックス。" to "ポスグレイスキューの…", and
  that clip briefly showed Korean text.
- **Qwen drafts can flip language too.** One alternated between
  "このコンポーネントをリファクタして" and "This component. Refactor it."
- **LiveSession trims silence and splits at pauses, which changes some words.**
  Only one clip was split, so the effect of longer pauses is untested. On that clip
  Qwen heard 昨日 as 機能.
- Releasing the key during a draft read means waiting for that read: up to 891 ms
  with Qwen, 304 ms with Haas.

### Qwen drafts, then a full re-read on release (run E)

Run E tested this design on the same 40 clips (29 December 2026, commit
`9363276`): Qwen drafts while speaking, then one Qwen read of the whole recording
on release. It reran plain V2-QWEN as a check; the other rows are from run D. Also
exploratory.

| All 40 clips | Mixed MER | Exact terms | ja CER | en WER | Text-ready p50 / p95 / max |
|---|---:|---:|---:|---:|---:|
| V1-DEFAULT (run D) | 27.9% | 10/32 | 10.1% | 11.2% | 2645 / 3024 / 3732 ms |
| V2-QWEN, no live text | 24.0% | 17/32 | 11.3% | 15.0% | 731 / 1450 / 1479 ms |
| V2-QWEN, draft only (run D) | 26.5% | 14/32 | 11.3% | 13.8% | 1004 / 1796 / 2334 ms |
| V2-QWEN, draft + re-read | 24.0% | 17/32 | 11.3% | 15.0% | 1006 / 2468 / 2895 ms |

- **Final text was identical to V2-QWEN on all 40 clips.** Live text does not
  change the result.
- **The slow cases are slower than estimated:** p95 is 2.5 s, not 1.8 s. The
  re-read itself takes the usual time (737 ms p50, 1478 ms p95). The rest is
  waiting for a draft read that was still running at release: 353 ms p50, 964 ms
  p95, 1350 ms max. That wait depends on when the key is released, so it varies
  between runs. The slowest clips were 11 to 15 s long.
- Live text was like run D: first text after 1053 ms, updates every 538 ms (p50).
- The last draft already matched the final text on 28 of 37 speech clips. Where
  they differed, the re-read was not always better: it fixed "アップルーター" to
  "App Router", but turned "Cloud Code" into "QRコード". Against draft only, the
  mixed MER change is -2.5 pp (95% CI -7.2 to +1.1).
- Against V2-AUTO, mixed MER is 12.3 pp lower (CI -21.5 to -3.7), but Japanese CER
  is 2.8 pp higher (CI +0.5 to +7.0, 9 clips). Against V1-DEFAULT, every accuracy
  interval includes zero.

### Stopping the draft on release (run F)

Run F repeats run E's design, but abandons a running draft between two tokens once
the key is released (29 December 2026, commit `75d6706`, same 40 clips, also
exploratory). Accuracy is unchanged: the final text was again identical to V2-QWEN
on all 40 clips.

| Speech clips, after release | p50 | p95 | max |
|---|---:|---:|---:|
| V2-QWEN, no live text (same run) | 766 ms | 1517 ms | 1597 ms |
| Draft + re-read, draft runs to its end (run E) | 1006 ms | 2468 ms | 2895 ms |
| **Draft + re-read, draft stopped** | **833 ms** | **1486 ms** | **1815 ms** |
| of which waiting for the draft, run E | 353 ms | 964 ms | 1350 ms |
| of which waiting for the draft, stopped | 21 ms | 292 ms | 313 ms |

- **The long waits are gone.** Text-ready was faster on 34 of 37 clips, with a
  median change of -253 ms (95% CI -384 to -178). The p95 is level with V2-QWEN
  without live text.
- The remaining wait is the first step of a read, before any token exists. It is
  one block of GPU work and cannot be interrupted between tokens.
- Live text was unchanged in practice: first text after 1073 ms, updates every
  525 ms (p50).
- E and F are separate runs of one pass each. V2-QWEN was 731 ms p50 in run E and
  766 ms in run F, so differences of a few tens of ms are noise.
- The stop was a hook in the benchmark worker. The app now has it (run G).

Runs A and B below used public read speech and synthetic voices.

## Main comparison on public and synthetic audio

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

Results are from run B unless noted. Run C is real dictation.

| Area | Target | Result | Status |
|---|---|---|---|
| Cleanup | no LLM | not a dependency, not called | Met |
| Offline | works with network blocked | real-model tests pass | Met for recognition; full app not tested offline |
| Haas routing precision | at least 98% | 60/60 on clear ja/en | Met on this sample; the 95% lower bound is about 94% |
| Japanese CER | at most 1 pp worse | 2.1 pp better; run C 1.6 pp better | Met on read speech; run C is too small to confirm |
| English WER | at most 1 pp worse | 1.3 pp better; run C 3.8 pp worse | Met on read speech, **missed** in run C (8 clips) |
| Mixed MER | at most 1 pp worse | 3.9 pp worse; run C 8.4 pp worse | **Missed** in both (intervals include zero) |
| Technical terms | at most 3 pp worse | 9.3 pp worse; run C 21.9 pp worse | **Missed** in both |
| Non-speech | no output | 0/20; run C 1/3 | **Missed** in run C |
| Latency p50 and p95 | at least 20% lower | 80% and 60% lower; run C 90% and 70% | Met to text-ready; paste NOT RUN |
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

**Qwen can translate instead of transcribing.** In run A, Qwen with the English hint turned one
very quiet Japanese clip into English; at normal volume (run B) it transcribed the
same clip in Japanese. Even at normal volume, Qwen with the English
hint scored 7.8% CER on Japanese against 2.7% for Haas (4.3% without the hint). V2-AUTO sent these clips to Haas, but Japanese
under 2 seconds goes to Qwen by design. Run C has two such clips, and both came out right.

**v1 invents text from synthetic noise.** It returned "Thank you." or "You" for 16 of 20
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
| Blinded review of meaning errors | needs a second reader | compare outputs without version labels |
| Other speakers, 30 to 120 s dictations, unscripted speech beyond two clips | not in the test set | `benchmarks/record.py` |
| Cold first dictation, language-switch cost alone, idle CPU | not measured | needs separate harness runs |
| Raw recognition against verbatim references | FLEURS has no fillers to tell modes apart | score run C against its verbatim references |
| Live preview in the app: overlay, microphone, battery and heat | built; runs D to G replayed files, and a scripted run checked the window, cancel and model switching | dictate for several minutes |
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
  runs A or B. The Mac was not otherwise isolated.

| | v1 | v2 |
|---|---|---|
| Commit | `b2bbde2` | run A `533afc2`, run B `f68fd81`, run C `6c1dd79`, run D `34b0176`, run E `9363276`, run F `75d6706`, run G `ff68f45` |
| Key packages | mlx 0.31.2, mlx-whisper 0.4.3, mlx-lm 0.31.3 | mlx 0.33.0, mlx-audio 0.6.13, onnxruntime 1.32.0 |
| Models | whisper-large-v3-turbo, Qwen3.5-4B-4bit | pinned in `src/sotto/model_manifest.json` |

To reproduce, check out `0f2e20e` and follow `benchmarks/README.md`. For run B:

```sh
uv run python benchmarks/make_levelled.py
uv run python benchmarks/run.py my-run-b --manifest "$PWD/benchmarks/fixtures/eval-levelled/manifest.jsonl" --phases quality latency
```

For run D:

```sh
uv run python benchmarks/run.py my-run-d --split all --manifest "$PWD/benchmarks/fixtures/personal/manifest.jsonl" --phases quality live
```

For run E:

```sh
uv run python benchmarks/run.py my-run-e --split all --manifest "$PWD/benchmarks/fixtures/personal/manifest.jsonl" --phases quality live --variants V2-QWEN V2-LIVE-QWEN-REREAD
```

For run F, check out `75d6706` and use
`V2-LIVE-QWEN-REREAD-STOP`; run G replaced that variant with the app's engine:

```sh
uv run python benchmarks/run.py my-run-g --split all --manifest "$PWD/benchmarks/fixtures/personal/manifest.jsonl" --phases quality live --variants V2-QWEN V2-QWEN-DETECT V2-LIVE-ENGINE
```

Raw outputs stay in the git-ignored `benchmarks/results/`.
