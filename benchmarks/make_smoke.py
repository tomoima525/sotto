"""Generate SYNTHETIC smoke fixtures with macOS `say`.

These check that the harness works. They are text-to-speech, so they say
nothing about accuracy on real dictation and must not be reported as such.
"""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from common import SAMPLE_RATE, load_wav, sha256

OUT = Path(__file__).parent / "fixtures" / "smoke"
# id, voice, language, code_switch, route, spoken text, intended text, terms
CLIPS = [
    ("ja-01", "Kyoko", "ja", False, "haas_preferred", "えー、明日のミーティングは10時からでお願いします。", "明日のミーティングは10時からでお願いします。", ["10時"]),
    ("ja-02", "Kyoko", "ja", False, "haas_preferred", "あの会社には、まだ連絡しないでください。", None, ["あの会社"]),
    ("ja-03", "Kyoko", "ja", False, "haas_preferred", "確認しました。ありがとうございます。", None, []),
    ("mix-01", "Kyoko", "ja", True, "ambiguous", "Next.jsのApp Routerで実装してください。", None, ["Next.js", "App Router"]),
    ("en-01", "Samantha", "en", False, "qwen_preferred", "Please review the pull request and do not merge it yet.", None, ["pull request"]),
    ("en-02", "Daniel", "en", False, "qwen_preferred", "Um, set the timeout to thirty seconds and retry once.", "Set the timeout to thirty seconds and retry once.", []),
    ("short-01", "Kyoko", "ja", False, "ambiguous", "はい", None, []),
]


def record(clip_id, language, switch, route, spoken, intended, terms) -> dict:
    path = OUT / f"{clip_id}.wav"
    return {
        "id": clip_id, "split": "smoke", "audio": path.name, "sha256": sha256(path),
        "speaker_id": "synthetic", "language": language, "code_switch": switch,
        "expected_route": route, "duration_s": len(load_wav(path)) / SAMPLE_RATE,
        "noise": "synthetic", "verbatim_ref": spoken,
        "intended_ref": intended or spoken, "terms": terms,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip_id, voice, lang, switch, route, spoken, intended, terms in CLIPS:
        subprocess.run(
            ["say", "-v", voice, "-o", str(OUT / f"{clip_id}.wav"),
             "--file-format=WAVE", "--data-format=LEI16@16000", spoken],
            check=True,
        )
        rows.append(record(clip_id, lang, switch, route, spoken, intended, terms))
    rng = np.random.default_rng(0)
    for clip_id, level in (("silence-01", 0.0), ("noise-01", 0.01)):
        pcm = (rng.normal(0, 1, 3 * SAMPLE_RATE) * level * 32767).astype("<i2")
        with wave.open(str(OUT / f"{clip_id}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm.tobytes())
        rows.append(record(clip_id, "none", False, "none", "", "", []))
    manifest = OUT / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} synthetic clips -> {manifest}")


if __name__ == "__main__":
    main()
