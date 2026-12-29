"""Replay fixtures through v1's own Transcriber + Cleaner, in the v1 venv.

Mirrors Pipeline._process (transcribe -> optional clean) up to text-ready.
v1 source is not modified. The gate is evaluated once more, outside the timed
region, only to record its decision. Paste latency is NOT measured here.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from common import SAMPLE_RATE, Timer, Writer, load_manifest, load_wav, memory, select

VARIANTS = {
    "V1-DEFAULT": dict(cleanup=True, gate=True),
    "V1-NO-LLM": dict(cleanup=False, gate=True),
    "V1-FORCED-CLEAN": dict(cleanup=True, gate=False),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--limit", type=int, help="clips per stratum")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from sotto.cleaner import Cleaner, needs_cleanup
    from sotto.config import Config
    from sotto.transcriber import Transcriber

    settings = VARIANTS[args.variant]
    config = Config()  # shipped defaults, never the user's saved settings
    clips = select(load_manifest(args.manifest), args.split, args.limit)
    audio = {c["id"]: load_wav(args.manifest.parent / c["audio"]) for c in clips}
    out = Writer(args.out)

    transcriber = Transcriber(config.whisper_model, config.language)
    cleaner = Cleaner(config.llm_model, gate_enabled=settings["gate"])
    with Timer() as t_asr:
        transcriber.warmup()
    with Timer() as t_llm:
        if settings["cleanup"]:
            cleaner.warmup()
    out.write("load", variant=args.variant, asr_ms=t_asr.ms, llm_ms=t_llm.ms, **memory())

    for repeat in range(args.repeats):
        order = clips[:]
        random.Random(args.seed + repeat).shuffle(order)
        for clip in order:
            samples = audio[clip["id"]]
            raw = text = ""
            asr_ms = clean_ms = 0.0
            error = None
            with Timer() as total:
                try:
                    with Timer() as t:
                        raw = text = transcriber.transcribe(samples)
                    asr_ms = t.ms
                    if raw and settings["cleanup"]:
                        with Timer() as t:
                            text = cleaner.clean(raw)
                        clean_ms = t.ms
                except Exception as e:  # recorded as a failure, never dropped
                    raw = text = ""
                    error = repr(e)
            llm_ran = bool(
                raw and settings["cleanup"]
                and (not settings["gate"] or needs_cleanup(raw)[0])
            )
            out.write(
                "clip", variant=args.variant, repeat=repeat, id=clip["id"],
                duration_s=len(samples) / SAMPLE_RATE, raw=raw, text=text,
                text_ready_ms=total.ms, asr_ms=asr_ms, cleanup_ms=clean_ms,
                llm_ran=llm_ran, error=error, **memory(),
            )
    out.write("end", variant=args.variant, **memory())


if __name__ == "__main__":
    main()
