"""Turn one run directory into summary.json and comparison.md.

    uv run --group eval python benchmarks/report.py benchmarks/results/<run-id>

Contains aggregates only: no transcripts. Unmeasured values print NOT RUN.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import jacer

import metrics as m
from common import load_manifest

NR = "NOT RUN"
STRATA = ("ja", "en", "mixed", "none")


def stratum(clip: dict) -> str:
    return "mixed" if clip["code_switch"] else clip["language"]


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def pair(clip: dict, text: str) -> tuple[int, int]:
    """(edits, reference length) in the stratum's own unit."""
    ref = clip["intended_ref"]
    if stratum(clip) == "ja":
        c = jacer.error_counts(ref, text, "cer_strict")
        return c.errors, c.reference_chars
    return m.score(m.metric_for(clip), ref, text)


def flex(clip: dict, text: str) -> tuple[int, int]:
    c = jacer.error_counts(clip["intended_ref"], text, "cer_flex")
    return c.errors, c.reference_chars


def rate(pairs) -> float | None:
    total = sum(n for _, n in pairs)
    return 100 * sum(e for e, _ in pairs) / total if total else None


def quality(run: Path, clips: dict) -> dict:
    texts: dict[str, dict[str, str]] = {}
    rows_by: dict[str, list[dict]] = {}
    for path in sorted([*run.glob("quality-*.jsonl"), *run.glob("live-*.jsonl")]):
        rows = [r for r in read(path) if r["kind"] == "clip"]
        if {r["id"] for r in rows} != set(clips):
            raise SystemExit(f"{path.name} does not cover every clip of the split")
        rows_by[rows[0]["variant"]] = rows
        texts[rows[0]["variant"]] = {r["id"]: r["text"] for r in rows}
    if "V1-DEFAULT" in rows_by:  # same recognizer output, before the LLM
        texts["V1-NO-LLM"] = {r["id"]: r["raw"] for r in rows_by["V1-DEFAULT"]}
    if {"V2-HAAS", "V2-QWEN"} <= set(texts):
        texts["V2-ORACLE"] = {
            i: texts["V2-HAAS" if stratum(c) == "ja" else "V2-QWEN"][i] for i, c in clips.items()}

    out = {}
    base = texts.get("V1-DEFAULT")
    for variant, t in texts.items():
        r: dict = {}
        for s in ("ja", "en", "mixed"):
            sel = [c for c in clips.values() if stratum(c) == s]
            pairs = [pair(c, t[c["id"]]) for c in sel]
            r[s] = {"n": len(sel), "error_pct": rate(pairs),
                    "edits": sum(e for e, _ in pairs), "ref_units": sum(n for _, n in pairs)}
            if base and variant != "V1-DEFAULT":
                lo, hi = m.bootstrap_delta([pair(c, base[c["id"]]) for c in sel], pairs)
                r[s]["delta_ci_pp"] = [100 * lo, 100 * hi]
        r["ja"]["flex_pct"] = rate([flex(c, t[c["id"]]) for c in clips.values() if stratum(c) == "ja"])
        terms = [c for c in clips.values() if c["terms"]]
        r["terms"] = {"hit": sum(m.term_hits(c["terms"], t[c["id"]]) for c in terms),
                      "hit_any_case": sum(m.term_hits([x.lower() for x in c["terms"]], t[c["id"]].lower()) for c in terms),
                      "total": sum(len(c["terms"]) for c in terms)}
        quiet = [c["id"] for c in clips.values() if stratum(c) == "none"]
        r["non_speech"] = {"unwanted": sum(bool(t[i]) for i in quiet), "total": len(quiet)}
        rows = rows_by.get(variant, [])
        r["failures"] = sum(bool(x["error"]) for x in rows) if rows else None
        r["empty_on_speech"] = sum(not t[c["id"]] for c in clips.values() if stratum(c) != "none")
        if variant == "V1-DEFAULT":
            spoken = [x for x in rows if stratum(clips[x["id"]]) != "none"]
            r["llm_rate"] = {s: [sum(x["llm_ran"] for x in spoken if stratum(clips[x["id"]]) == s),
                                 sum(stratum(clips[x["id"]]) == s for x in spoken)] for s in ("ja", "en", "mixed")}
        if variant == "V2-AUTO":
            r["routing"] = {s: dict(Counter(f"{x['route']}: {x['reason']}" for x in rows
                                            if stratum(clips[x["id"]]) == s)) for s in STRATA}
            lid = [x for x in rows if x.get("lid_top") and stratum(clips[x["id"]]) in ("ja", "en")]
            r["lid_top1"] = [sum(x["lid_top"] == clips[x["id"]]["language"] for x in lid), len(lid)]
        out[variant] = r
    return out


def dist(values) -> dict:
    return {"n": len(values), "p50": m.percentile(values, 50), "p90": m.percentile(values, 90),
            "p95": m.percentile(values, 95), "max": max(values)} if values else {}


def latency(run: Path, clips: dict, phase: str) -> dict:
    out = {}
    for path in sorted(run.glob(f"{phase}-*.jsonl")):
        rows = read(path)
        spoken = [r for r in rows if r["kind"] == "clip" and stratum(clips[r["id"]]) != "none"]
        ok = [r for r in spoken if not r["error"]]
        r = {"failures": len(spoken) - len(ok)}
        for s in ("all", "ja", "en", "mixed"):
            sel = [x for x in ok if s in ("all", stratum(clips[x["id"]]))]
            r[s] = dist([x["text_ready_ms"] for x in sel])
            r[s]["asr_p50"] = m.percentile([x["asr_ms"] for x in sel], 50)
        if any("cleanup_ms" in x for x in ok):
            r["llm_calls"] = dist([x["cleanup_ms"] for x in ok if x["llm_ran"]])
        lid = [x["lid_ms"] for x in ok if x.get("lid_ms")]
        r["lid"], r["gate"] = dist(lid), dist([x["gate_ms"] for x in ok if x.get("gate_ms")])
        load, end = rows[0], rows[-1]
        r["load_ms"] = load.get("load_ms") or load["asr_ms"] + load["llm_ms"]
        r["memory"] = {"after_load": load["footprint_mib"], "end": end["footprint_mib"],
                       "peak": max(x["peak_footprint_mib"] for x in rows)}
        out[rows[0]["variant"]] = r
    return out


def live(run: Path, clips: dict) -> dict:
    """What the user sees while speaking, from real-time replays."""
    out = {}
    for path in sorted(run.glob("live-*.jsonl")):
        rows = [r for r in read(path) if r["kind"] == "clip"]
        ok = [r for r in rows if stratum(clips[r["id"]]) != "none" and not r["error"]]
        shown = [[x for x in r["updates"] if x["at_ms"] <= 1000 * r["duration_s"]] for r in ok]
        gaps = [b["at_ms"] - a["at_ms"] for u in shown for a, b in zip(u, u[1:])]
        out[rows[0]["variant"]] = {
            "clips": len(ok), "with_preview": sum(bool(u) for u in shown),
            "first_text": dist([u[0]["at_ms"] - r["speech_start_ms"] for r, u in zip(ok, shown) if u]),
            "gap": dist(gaps),
            "read": dist([ms for r in ok for ms in r["work_ms"]]),
            "rewritten_pct": rate([(m.rewritten([x["text"] for x in r["updates"]] + [r["text"]]),
                                    len(r["text"])) for r in ok]),
            "overrun": dist([r["overrun_ms"] for r in ok]),
            "phrases": sum(r["phrases"] for r in ok),
            "split_clips": sum(r["phrases"] > 1 for r in ok),
            "cpu_pct": 100 * sum(r["cpu_ms"] for r in rows) / sum(1000 * r["duration_s"] for r in rows),
        }
    return out


def table(head: list[str], rows: list[list]) -> str:
    def cell(v):
        return NR if v is None else f"{v:.1f}" if isinstance(v, float) else str(v)

    lines = [head, ["---"] + ["---:"] * (len(head) - 1)] + [[cell(v) for v in r] for r in rows]
    return "\n".join("| " + " | ".join(l) + " |" for l in lines)


def dig(d, *keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    meta = json.loads((args.run / "run_metadata.json").read_text())
    manifest = Path(meta["args"]["manifest"])
    clips = {c["id"]: c for c in load_manifest(manifest) if meta["args"]["split"] in (c["split"], "all")}
    q, lat, lazy = quality(args.run, clips), latency(args.run, clips, "latency"), latency(args.run, clips, "lazy")
    lv = live(args.run, clips)
    one = {**latency(args.run, clips, "quality"), **latency(args.run, clips, "live")}
    (args.run / "summary.json").write_text(json.dumps(
        {"meta": meta, "quality": q, "latency": lat, "lazy": lazy, "live": lv, "one_pass": one}, indent=2, ensure_ascii=False))

    order = [v for v in ("V1-DEFAULT", "V1-NO-LLM", "V2-AUTO", "V2-QWEN", "V2-QWEN-DETECT", "V2-HAAS", "V2-ORACLE", "V2-LIVE-AUTO",
                         "V2-LIVE-QWEN", "V2-LIVE-QWEN-REREAD", "V2-LIVE-ENGINE", "V2-LIVE-HAAS", "V2-LIVE-HAAS-STREAM") if v in q]

    def ci(v, s):
        c = dig(q, v, s, "delta_ci_pp")
        return f"{c[0]:+.1f} to {c[1]:+.1f}" if c else "baseline"

    parts = [f"# Run {meta['run_id']}", "",
             f"v1 `{meta['v1_commit'][:10]}`, v2 `{meta['v2_commit'][:10]}`"
             f"{' (DIRTY)' if meta['v1_dirty'] or meta['v2_dirty'] else ''}, "
             f"{meta['chip']}, {meta['ram_gib']:.0f} GB, macOS {meta['macos']}. Text-ready, not paste.", "",
             "## Accuracy", "",
             table(["Variant", "ja CER strict %", "ja CER flex %", "en WER %", "mixed MER %", "terms", "terms, any case", "non-speech output", "empty on speech", "failures"],
                   [[v, q[v]["ja"]["error_pct"], q[v]["ja"]["flex_pct"], q[v]["en"]["error_pct"], q[v]["mixed"]["error_pct"],
                     f"{q[v]['terms']['hit']}/{q[v]['terms']['total']}", f"{q[v]['terms']['hit_any_case']}/{q[v]['terms']['total']}",
                     f"{q[v]['non_speech']['unwanted']}/{q[v]['non_speech']['total']}", q[v]["empty_on_speech"],
                     "derived" if q[v]["failures"] is None else q[v]["failures"]] for v in order]), "",
             "Change from V1-DEFAULT in percentage points, 95% paired bootstrap interval:", "",
             table(["Variant", "ja CER strict", "en WER", "mixed MER"], [[v] + [ci(v, s) for s in ("ja", "en", "mixed")] for v in order]), "",
             "## Latency to text-ready, warm (ms)", "",
             table(["Variant", "n", "p50", "p90", "p95", "max", "ja p50", "en p50", "mixed p50", "failures"],
                   [[v, r["all"]["n"], r["all"]["p50"], r["all"]["p90"], r["all"]["p95"], r["all"]["max"],
                     dig(r, "ja", "p50"), dig(r, "en", "p50"), dig(r, "mixed", "p50"), r["failures"]] for v, r in lat.items()]), "",
             "## Memory and load", "",
             table(["Variant", "footprint after load MiB", "at end MiB", "peak MiB", "model load ms"],
                   [[v, r["memory"]["after_load"], r["memory"]["end"], r["memory"]["peak"], r["load_ms"]]
                    for v, r in list(lat.items()) + [(f"{k} (lazy)", x) for k, x in lazy.items()]]), ""]
    if "V2-AUTO" in q:
        parts += ["## Routing", "", table(["Stratum", "Decisions"], [[s, "; ".join(f"{k} = {n}" for k, n in c.items())] for s, c in q["V2-AUTO"]["routing"].items()]), ""]
    if lv:
        parts += ["## Live preview (real-time replay)", "",
                  table(["Variant", "clips with preview", "first text p50 ms", "p95", "between updates p50 ms", "p95", "one read p50 ms", "p95", "rewritten % of final", "clips split", "CPU % of one core"],
                        [[v, f"{r['with_preview']}/{r['clips']}", dig(r, "first_text", "p50"), dig(r, "first_text", "p95"), dig(r, "gap", "p50"), dig(r, "gap", "p95"),
                          dig(r, "read", "p50"), dig(r, "read", "p95"), r["rewritten_pct"], r["split_clips"], r["cpu_pct"]] for v, r in lv.items()]), "",
                  "## Text-ready after release, one pass over every speech clip (ms)", "",
                  table(["Variant", "n", "p50", "p95", "max", "peak MiB"],
                        [[v, one[v]["all"]["n"], one[v]["all"]["p50"], one[v]["all"]["p95"], one[v]["all"]["max"], one[v]["memory"]["peak"]] for v in order if v in one]), ""]
    (args.run / "comparison.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
