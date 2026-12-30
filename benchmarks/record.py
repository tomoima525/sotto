"""Record your own dictation fixtures. Opt-in; nothing leaves this Mac.

    uv run python benchmarks/record.py benchmarks/prompts.dictation.jsonl --speaker me

Prompt fields: id, language (ja, en or none), prompt, and optionally split,
code_switch, terms, intended (the paste-ready text, if it differs from the
prompt) and free (you choose the words, so you must type them).

After each take, press Enter if you said the prompt exactly, or type what you
ACTUALLY said and then the paste-ready version. Finished prompts are skipped, so
you can stop with Ctrl-C and rerun. Files go to the git-ignored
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


def ask_reference(item: dict) -> tuple[str, str]:
    """(verbatim, paste-ready). Enter accepts the prompt as spoken."""
    if item.get("free"):
        while not (said := input("Type what you said, fillers included: ").strip()):
            pass
    elif not (said := input("Enter if you said it exactly, or type what you said: ").strip()):
        return item["prompt"], item.get("intended", item["prompt"])
    return said, input("Paste-ready (Enter if same): ").strip() or said


def main() -> None:
    from sotto.recorder import Recorder

    p = argparse.ArgumentParser()
    p.add_argument("prompts", type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="test", help="for prompts without their own split")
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
        while True:
            recorder = Recorder()
            recorder.start()
            input("Recording… Enter to stop.")
            audio = recorder.stop()
            print(f"{len(audio) / SAMPLE_RATE:.1f} s recorded.")
            if not np.any(audio):
                print("No sound was captured. Allow the microphone for this terminal app in "
                      "System Settings > Privacy & Security > Microphone, then try again.")
                raise SystemExit(1)
            if input("Enter to keep, r to record again: ").strip() != "r":
                break
        path = OUT / f"{item['id']}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        silent = item["language"] == "none"
        verbatim, intended = ("", "") if silent else ask_reference(item)
        row = {"id": item["id"], "split": item.get("split", args.split), "audio": path.name, "sha256": sha256(path),
               "duration_s": len(audio) / SAMPLE_RATE, "speaker_id": args.speaker,
               "language": item["language"], "code_switch": item.get("code_switch", False),
               "expected_route": item.get("expected_route", "ambiguous"), "source": "personal",
               "noise": "as-recorded", "verbatim_ref": verbatim, "intended_ref": intended,
               "terms": [t for t in item.get("terms", []) if t in intended]}
        with manifest.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
