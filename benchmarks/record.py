"""Record your own dictation fixtures. Opt-in; nothing leaves this Mac.

    uv run python benchmarks/record.py prompts.jsonl --split test --speaker me

Each prompt line: {"id": "ja-01", "language": "ja", "code_switch": false,
"prompt": "what to say", "terms": []}. After each take, type what you ACTUALLY
said (verbatim), then the paste-ready version. Files go to the git-ignored
benchmarks/fixtures/personal/. Delete that folder to remove everything.
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from common import SAMPLE_RATE, sha256

OUT = Path(__file__).parent / "fixtures" / "personal"


def main() -> None:
    from sotto.recorder import Recorder

    p = argparse.ArgumentParser()
    p.add_argument("prompts", type=Path)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--speaker", required=True, help="a pseudonym, not a real name")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.jsonl"
    done = {json.loads(l)["id"] for l in manifest.read_text().splitlines()} if manifest.exists() else set()
    for line in args.prompts.read_text().splitlines():
        if not line.strip() or (item := json.loads(line))["id"] in done:
            continue
        print(f"\n[{item['id']}] {item['prompt']}")
        if input("Enter to record, s to skip: ").strip() == "s":
            continue
        recorder = Recorder()
        recorder.start()
        input("Recording… Enter to stop.")
        audio = recorder.stop()
        path = OUT / f"{item['id']}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        silent = item["language"] == "none"
        verbatim = "" if silent else input("Actually said: ").strip()
        intended = "" if silent else input("Paste-ready (Enter if same): ").strip() or verbatim
        row = {"id": item["id"], "split": args.split, "audio": path.name, "sha256": sha256(path),
               "duration_s": len(audio) / SAMPLE_RATE, "speaker_id": args.speaker,
               "language": item["language"], "code_switch": item.get("code_switch", False),
               "expected_route": item.get("expected_route", "ambiguous"), "source": "personal",
               "noise": "as-recorded", "verbatim_ref": verbatim, "intended_ref": intended,
               "terms": item.get("terms", [])}
        with manifest.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
