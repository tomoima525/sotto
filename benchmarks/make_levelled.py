"""Copy the test split with ja/en clips scaled to one normal speaking level.

Many FLEURS clips are far quieter than a close microphone. Sotto 1.x rejected
any recording with RMS under 0.003, so the comparison with it needed this set to
separate recognition quality from volume. Each clip gets one constant gain;
mixed and non-speech clips are copied unchanged.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from common import SAMPLE_RATE, load_manifest, load_wav, sha256
from make_eval import OUT as SRC, write_wav

OUT = SRC.with_name("eval-levelled")
TARGET_RMS, PEAK = 0.05, 0.99


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in load_manifest(SRC / "manifest.jsonl"):
        if c["split"] != "test":
            continue
        src, dst = SRC / c["audio"], OUT / c["audio"]
        if c["language"] == "none" or c["code_switch"]:
            shutil.copyfile(src, dst)
        else:
            x = load_wav(src)
            gain = min(TARGET_RMS / float(np.sqrt(np.mean(x**2))), PEAK / float(np.abs(x).max()))
            write_wav(dst, x * gain)
            c["gain_db"] = round(20 * float(np.log10(gain)), 2)
        rows.append(c | {"sha256": sha256(dst), "duration_s": len(load_wav(dst)) / SAMPLE_RATE})
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    low = [r["id"] for r in rows if r["language"] != "none"
           and float(np.sqrt(np.mean(load_wav(OUT / r["audio"]) ** 2))) < 0.003]
    print(f"{len(rows)} clips; speech clips still under RMS 0.003: {len(low)}")


if __name__ == "__main__":
    main()
