"""Run the benchmark matrix, strictly one process at a time.

quality  one pass over every clip of the split, per variant
live     each clip replayed in real time through Haas's LiveSession
latency  3 warm repeats over a fixed per-stratum sample
lazy     the evicting model policy, same sample, one repeat

Results go to benchmarks/results/<run-id>/ and are git-ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
MANIFEST = HERE / "fixtures" / "eval" / "manifest.jsonl"


def sh(*cmd) -> str:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def packages() -> dict:
    return {n: version(n) for n in ("mlx", "mlx-audio", "onnxruntime", "transformers", "numpy")}


def plan(args) -> list[tuple[str, str, list[str]]]:
    sample = ["--limit", str(args.limit)]
    rep = sample + ["--repeats", str(args.repeats)]
    jobs = [("quality", v, []) for v in ("V2-AUTO", "V2-QWEN", "V2-QWEN-DETECT", "V2-HAAS")]
    jobs += [("latency", v, rep) for v in ("V2-AUTO", "V2-QWEN")]
    jobs += [("live", v, []) for v in ("V2-LIVE-HAAS", "V2-LIVE-AUTO", "V2-LIVE-QWEN", "V2-LIVE-QWEN-REREAD",
                                   "V2-LIVE-ENGINE",
                                   "V2-LIVE-HAAS-STREAM")]
    jobs += [("lazy", "V2-AUTO", sample + ["--policy", "lazy"])]
    return [j for j in jobs if j[0] in args.phases and (not args.variants or j[1] in args.variants)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument("--split", default="test")
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--phases", nargs="+", default=["quality", "latency", "lazy"])
    p.add_argument("--variants", nargs="+", help="run only these variants")
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    out = HERE / "results" / args.run_id
    out.mkdir(parents=True)  # refuse to overwrite an earlier run
    meta = {
        "run_id": args.run_id, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": sh("git", "rev-parse", "HEAD"),
        "dirty": bool(sh("git", "status", "--porcelain")),
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "ram_gib": int(sh("sysctl", "-n", "hw.memsize")) / 2**30,
        "macos": platform.mac_ver()[0], "python": platform.python_version(),
        "power": sh("pmset", "-g", "batt").splitlines()[0],
        "packages": packages(),
        "args": {k: str(v) for k, v in vars(args).items()}, "jobs": [],
    }
    env = os.environ | {"HF_HUB_OFFLINE": "1", "TQDM_DISABLE": "1"}
    for phase, variant, extra in plan(args):
        cmd = [sys.executable, str(HERE / "worker.py"),
               "--manifest", str(args.manifest), "--split", args.split, "--variant", variant,
               "--out", str(out / f"{phase}-{variant}.jsonl"), *extra]
        load, start = os.getloadavg()[0], time.time()
        with (out / f"{phase}-{variant}.log").open("w") as log:
            code = subprocess.run(cmd, env=env, stdout=log, stderr=log, cwd=HERE).returncode
        meta["jobs"].append({"phase": phase, "variant": variant, "exit": code,
                             "seconds": round(time.time() - start), "load_before": load,
                             "thermal": sh("pmset", "-g", "therm")})
        (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))
        print(phase, variant, f"exit={code}", f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
