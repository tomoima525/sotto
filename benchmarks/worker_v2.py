"""Replay fixtures through v2's real gate, LID, router, recognizers and output
policy, up to text-ready. Paste latency is NOT measured here.

A replayed clip is available all at once, so every LID window is timed after
release. In the app the first window normally runs during recording; the
`lid_early_ms` field is the part that would then be hidden.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from common import SAMPLE_RATE, Timer, Writer, load_manifest, load_wav, memory, select

VARIANTS = ("V2-AUTO", "V2-HAAS", "V2-HAAS-VERBATIM", "V2-QWEN", "V2-QWEN-EN", "V2-ORACLE")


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
        if args.variant == "V2-AUTO":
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
        elif args.variant == "V2-ORACLE":
            ja = clip["language"] == "ja" and not clip["code_switch"]
            route = RouteDecision("haas", "ja", "oracle") if ja else RouteDecision("qwen", None, "oracle")
        elif args.variant.startswith("V2-HAAS"):
            route = RouteDecision("haas", "ja", "forced")
            if args.variant.endswith("VERBATIM"):
                mode = {"mode": "verbatim"}
        else:
            route = RouteDecision("qwen", "en" if args.variant.endswith("EN") else None, "forced")
        with Timer() as t:
            row["raw"] = models.backend(route.backend).transcribe(
                samples, language=route.language, **mode).text
        row["asr_ms"] = t.ms
        return row | {"text": normalize_output(row["raw"]), "route": route.backend,
                      "reason": route.reason}

    for repeat in range(args.repeats):
        order = clips[:]
        random.Random(args.seed + repeat).shuffle(order)
        for clip in order:
            samples, row, error = audio[clip["id"]], {"raw": "", "text": ""}, None
            with Timer() as total:
                try:
                    row = run(clip, samples)
                except Exception as e:  # recorded as a failure, never dropped
                    error = repr(e)
            out.write("clip", variant=args.variant, policy=args.policy, repeat=repeat,
                      id=clip["id"], duration_s=len(samples) / SAMPLE_RATE,
                      text_ready_ms=total.ms, llm_ran=False, error=error, **row, **memory())
    out.write("end", variant=args.variant, **memory())


if __name__ == "__main__":
    main()
