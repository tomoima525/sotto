"""Replay fixtures through v2's real gate, LID, router, recognizers and output
policy, up to text-ready. Paste latency is NOT measured here.

A replayed clip is available all at once, so every LID window is timed after
release. In the app the first window normally runs during recording; the
`lid_early_ms` field is the part that would then be hidden.

LIVE variants instead feed each clip at speaking speed to Haas's LiveSession on
one thread, and time text-ready from the end of the clip. Their reads go through
the same gate, router and recognizers as the matching offline variant. REREAD
uses the session only for the live text: on release it reads the whole clip once.
REREAD-STOP also abandons a draft still running at release, between tokens.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np

from common import SAMPLE_RATE, Timer, Writer, load_manifest, load_wav, memory, select

VARIANTS = ("V2-AUTO", "V2-HAAS", "V2-HAAS-VERBATIM", "V2-QWEN", "V2-QWEN-EN", "V2-ORACLE",
            "V2-LIVE-HAAS", "V2-LIVE-AUTO", "V2-LIVE-QWEN", "V2-LIVE-HAAS-STREAM",
            "V2-LIVE-QWEN-REREAD", "V2-LIVE-QWEN-REREAD-STOP")
BLOCK = SAMPLE_RATE // 50  # 20 ms, like a microphone callback


class Released(Exception):
    """The user let go while a draft was being read."""


def stop_when(model, released) -> None:
    """Make Qwen's token loop raise Released once released() is true. The audio
    encoder and prompt run as one step each, so they cannot be interrupted."""
    generate = model.stream_generate

    def stream_generate(*args, **kwargs):
        if released():
            raise Released
        for item in generate(*args, **kwargs):
            if released():
                raise Released
            yield item

    model.stream_generate = stream_generate


def join(texts) -> str:
    """LiveSession adds nothing between phrases; English needs a space there."""
    out = ""
    for t in texts:
        out += " " * bool(out and t and out[-1].isascii() and t[0].isascii()) + t
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--policy", choices=("warm", "lazy"), default="warm")
    p.add_argument("--haas-threads", type=int, default=4)
    p.add_argument("--limit", type=int, help="clips per stratum")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    base = args.variant.replace("LIVE-", "").removesuffix("-STOP").removesuffix("-STREAM").removesuffix("-REREAD")
    from sotto._vendor.haas.common.live import LiveSession
    from sotto.backends import ModelManager
    from sotto.controller import select_speech
    from sotto.output import normalize_output
    from sotto.router import RouterPolicy, choose_route, top_language
    from sotto.types import RouteDecision

    window = 3 * SAMPLE_RATE
    policy = RouterPolicy()
    clips = select(load_manifest(args.manifest), args.split, args.limit)
    audio = {c["id"]: load_wav(args.manifest.parent / c["audio"]) for c in clips}
    out = Writer(args.out)
    models = ModelManager(args.policy, args.haas_threads)
    with Timer() as t:
        models.load()
        if args.variant.endswith("STREAM"):  # its encoder otherwise loads mid-clip
            models.backend("haas")._model.transcribe_streaming(np.zeros(2 * SAMPLE_RATE, np.float32))
    release_at = [None]  # perf_counter time after which drafts stop
    if args.variant.endswith("STOP"):
        stop_when(models.backend("qwen")._model._model,  # mlx-audio wraps the real model
                  lambda: release_at[0] is not None and time.perf_counter() >= release_at[0])
    out.write("load", variant=args.variant, policy=args.policy, load_ms=t.ms, **memory())

    def run(clip, samples) -> dict:
        row = dict(raw="", text="", route=None, reason=None, lid_top=None, p_ja=None,
                   gate_ms=0.0, lid_ms=0.0, lid_early_ms=0.0, asr_ms=0.0, speech_s=0.0)
        with Timer() as t:
            speech = select_speech(samples, models.speech_spans(samples))
        row["gate_ms"], row["speech_s"] = t.ms, len(speech) / SAMPLE_RATE
        if row["speech_s"] < 0.1:
            return row | {"reason": "no_speech"}
        mode = {}
        if base == "V2-AUTO":
            windows = []
            if row["speech_s"] >= policy.min_speech_seconds:
                if len(speech) >= window:
                    with Timer() as t:
                        windows.append(models.identify(speech[:window]))
                    row["lid_early_ms"] = t.ms
                with Timer() as t:
                    windows.append(models.identify(speech[-window:]))
                row["lid_ms"] = t.ms
                row["lid_top"] = top_language(windows[-1])
                row["p_ja"] = min(w.probabilities["ja"] for w in windows)
                route = choose_route("auto", windows, row["speech_s"], policy)
            else:
                route = RouteDecision("qwen", None, "short_speech")
        elif base == "V2-ORACLE":
            ja = clip["language"] == "ja" and not clip["code_switch"]
            route = RouteDecision("haas", "ja", "oracle") if ja else RouteDecision("qwen", None, "oracle")
        elif base.startswith("V2-HAAS"):
            route = RouteDecision("haas", "ja", "forced")
            if base.endswith("VERBATIM"):
                mode = {"mode": "verbatim"}
        else:
            route = RouteDecision("qwen", "en" if base.endswith("EN") else None, "forced")
        with Timer() as t:
            row["raw"] = models.backend(route.backend).transcribe(
                samples, language=route.language, **mode).text
        row["asr_ms"] = t.ms
        return row | {"text": normalize_output(row["raw"]), "route": route.backend,
                      "reason": route.reason}

    def run_live(clip, samples) -> dict:
        reads, updates, work = [], [], []

        def read(phrase) -> str:
            row = run(clip, phrase)
            reads.append({k: row[k] for k in ("route", "reason", "asr_ms")} | {"audio_s": len(phrase) / SAMPLE_RATE})
            return row["text"]

        if args.variant.endswith("STREAM"):
            haas = models.backend("haas")._model
            live = LiveSession(read, method="stream", open_stream=lambda: haas.make_stream_session(mode="intended"))
        else:
            live = LiveSession(read, method="draft")
        spans = models.speech_spans(samples)
        pushed, cpu, start = 0, time.process_time(), time.perf_counter()

        def now() -> float:
            return 1000 * (time.perf_counter() - start)

        end_ms = 1000 * len(samples) / SAMPLE_RATE
        release_at[0], stopped = start + end_ms / 1000, False
        while (t := now()) < end_ms:
            ready = int(t / 1000 * SAMPLE_RATE) // BLOCK * BLOCK
            if ready > pushed:
                live.push(samples[pushed:ready])
                pushed = ready
            with Timer() as step:
                try:
                    worked = live.step()
                except Released:
                    stopped = True
                    break
            if not worked:
                time.sleep(0.005)
                continue
            work.append(step.ms)
            shown = join([p.text for p in live.phrases] + [live.open_text])
            if shown != (updates[-1]["text"] if updates else ""):
                updates.append({"at_ms": now(), "text": shown})
        overrun = now() - end_ms  # a read still running when the user let go
        release_at[0] = None  # the final read must finish
        if "REREAD" in args.variant:
            final = run(clip, samples)
            raw, text = final["raw"], final["text"]
        else:
            if pushed < len(samples):
                live.push(samples[pushed:])
            raw = live.flush()
            text = normalize_output(join(p.text for p in live.phrases))
        ready_ms = now() - end_ms
        return dict(raw=raw, text=text, live_ready_ms=ready_ms, asr_ms=ready_ms - overrun, overrun_ms=overrun, stopped=stopped, cpu_ms=1000 * (time.process_time() - cpu),
                    speech_start_ms=1000 * spans[0][0] / SAMPLE_RATE if spans else None,
                    phrases=len(live.phrases), updates=updates, work_ms=work, reads=reads)

    for repeat in range(args.repeats):
        order = clips[:]
        random.Random(args.seed + repeat).shuffle(order)
        for clip in order:
            samples, row, error = audio[clip["id"]], {"raw": "", "text": ""}, None
            with Timer() as total:
                try:
                    row = (run_live if "LIVE" in args.variant else run)(clip, samples)
                except Exception as e:  # recorded as a failure, never dropped
                    error = repr(e)
            out.write("clip", variant=args.variant, policy=args.policy, repeat=repeat,
                      id=clip["id"], duration_s=len(samples) / SAMPLE_RATE,
                      text_ready_ms=row.pop("live_ready_ms", total.ms), llm_ran=False, error=error, **row, **memory())
    out.write("end", variant=args.variant, **memory())


if __name__ == "__main__":
    main()
