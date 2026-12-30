"""Build the dev/test manifests.

ja, en   FLEURS read speech (CC-BY-4.0): real speakers, but read, filler-free.
mixed    SYNTHETIC macOS `say` voices reading Japanese with English terms.
none     SYNTHETIC silence, hum, noise and key clicks (fixed seed).

Synthetic strata are diagnostics. Replace them with consented recordings
(benchmarks/record.py) before drawing conclusions about real dictation.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import io
import json
import random
import subprocess
import tarfile
import wave
from pathlib import Path

import numpy as np

from common import SAMPLE_RATE, load_wav, sha256

OUT = Path(__file__).parent / "fixtures" / "eval"
FLEURS = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
SEED = 20261228
COUNTS = {"dev": 30, "test": 60}

MIXED = [  # (text, expected terms); the first 5 are dev, the rest test
    ("Next.jsのApp Routerで実装してください。", ["Next.js", "App Router"]),
    ("Dockerのimageを更新しました。", ["Docker"]),
    ("Slackのチャンネルに投稿してください。", ["Slack"]),
    ("この関数はasyncにしてください。", ["async"]),
    ("Figmaのデザインを確認しました。", ["Figma"]),
    ("LambdaからSQSにメッセージを送る設計に変更します。", ["Lambda", "SQS"]),
    ("このPull Requestをレビューして、問題がなければマージしてください。", ["Pull Request"]),
    ("APIのtimeoutを30秒にしてください。", ["API", "timeout"]),
    ("GitHub Actionsのワークフローが失敗しています。", ["GitHub Actions"]),
    ("TypeScriptの型エラーを直してください。", ["TypeScript"]),
    ("useEffectの依存配列を確認してください。", ["useEffect"]),
    ("S3のバケットにファイルをアップロードします。", ["S3"]),
    ("Kubernetesのクラスターを再起動しないでください。", ["Kubernetes"]),
    ("PostgreSQLのインデックスを追加しました。", ["PostgreSQL"]),
    ("ReactのコンポーネントをServer Componentに変更します。", ["React", "Server Component"]),
    ("CloudWatchのログを見てください。", ["CloudWatch"]),
    ("このバグはLinearにチケットを作ってください。", ["Linear"]),
    ("JSONのレスポンスにuser IDを追加してください。", ["JSON", "user ID"]),
    ("PythonのスクリプトをRustで書き直しました。", ["Python", "Rust"]),
    ("main branchにはまだpushしないでください。", ["main", "push"]),
    ("OAuthのトークンが期限切れです。", ["OAuth"]),
    ("Redisのキャッシュを削除してください。", ["Redis"]),
    ("今日のstandupは10時半からです。", ["standup"]),
    ("gRPCのエンドポイントをテストしました。", ["gRPC"]),
    ("Terraformの設定をstagingに適用します。", ["Terraform", "staging"]),
]
VOICES = ("Kyoko", "Eddy (Japanese (Japan))")


def row(path: Path, split: str, **kw) -> dict:
    return {
        "id": path.stem, "split": split, "audio": path.name, "sha256": sha256(path),
        "duration_s": len(load_wav(path)) / SAMPLE_RATE, "code_switch": False,
        "terms": [], "verbatim_ref": "", "intended_ref": "", **kw,
    }


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def fleurs(lang: str, code: str, split: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    def get(name):
        return hf_hub_download("google/fleurs", f"data/{code}/{name}",
                               repo_type="dataset", revision=FLEURS)

    with open(get(f"{split}.tsv"), newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    random.Random(SEED).shuffle(rows)
    chosen, sentences = {}, set()
    for r in rows:  # one clip per sentence
        if r[0] not in sentences and len(chosen) < COUNTS[split]:
            sentences.add(r[0])
            chosen[r[1]] = r
    out = []
    with tarfile.open(get(f"audio/{split}.tar.gz")) as tar:
        for member in tar:
            r = chosen.get(Path(member.name).name)
            if r is None:
                continue
            path = OUT / f"{lang}-{split}-{Path(r[1]).stem}.wav"
            path.write_bytes(convert(tar.extractfile(member).read()))
            out.append(row(path, split, language=lang, source=f"fleurs/{code}/{split}",
                           speaker_id=f"fleurs-{r[-1].lower()}", noise="as-recorded",
                           expected_route="haas_preferred" if lang == "ja" else "qwen_preferred",
                           verbatim_ref=r[2], intended_ref=r[2]))
    assert len(out) == COUNTS[split], (lang, split, len(out))
    return out


def convert(data: bytes) -> bytes:
    """PCM16 passes through untouched; anything else goes through ffmpeg pipes."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SAMPLE_RATE, 1, 2):
                return data
    except wave.Error:
        pass
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "pipe:1"], input=data, capture_output=True, check=True).stdout
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SAMPLE_RATE)
        w.writeframes(raw)
    return buf.getvalue()


def mixed() -> list[dict]:
    out = []
    for i, (text, terms) in enumerate(MIXED):
        for v, voice in enumerate(VOICES):
            path = OUT / f"mix-{i:02}-{v}.wav"
            subprocess.run(["say", "-v", voice, "-o", str(path), "--file-format=WAVE",
                            "--data-format=LEI16@16000", text], check=True)
            out.append(row(path, "dev" if i < 5 else "test", language="ja", code_switch=True,
                           source="synthetic-tts", speaker_id=f"tts-{v}", noise="synthetic",
                           expected_route="ambiguous", verbatim_ref=text, intended_ref=text,
                           terms=terms))
    return out


def non_speech() -> list[dict]:
    rng, out = np.random.default_rng(SEED), []
    for i in range(20):
        n = int(rng.uniform(1, 8) * SAMPLE_RATE)
        t, kind = np.arange(n) / SAMPLE_RATE, ("silence", "white", "brown", "hum", "keys")[i % 5]
        level = float(rng.uniform(0.004, 0.03))
        x = rng.normal(0, 1, n) * 1e-4
        if kind == "white":
            x += rng.normal(0, level, n)
        elif kind == "brown":
            b = np.cumsum(rng.normal(0, 1, n))
            b -= np.linspace(b[0], b[-1], n)
            x += b / b.std() * level
        elif kind == "hum":
            x += level * (np.sin(2 * np.pi * 100 * t) + 0.4 * np.sin(2 * np.pi * 200 * t))
        elif kind == "keys":
            for at in rng.integers(0, n - 800, int(n / SAMPLE_RATE * 6)):
                x[at:at + 800] += rng.normal(0, 0.15, 800) * np.exp(-np.arange(800) / 90)
        path = OUT / f"none-{i:02}-{kind}.wav"
        write_wav(path, x)
        out.append(row(path, "test", language="none", source="synthetic", speaker_id="none",
                       noise=kind, expected_route="none"))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(l, c, s) for l, c in (("ja", "ja_jp"), ("en", "en_us")) for s in COUNTS]
    with cf.ThreadPoolExecutor(3) as ex:
        parts = [ex.submit(fleurs, *j) for j in jobs] + [ex.submit(mixed), ex.submit(non_speech)]
        rows = [r for p in parts for r in p.result()]
    (OUT / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for split in COUNTS:
        for name in ("ja", "en", "mixed", "none"):
            sel = [r["duration_s"] for r in rows if r["split"] == split and
                   (("mixed" if r["code_switch"] else r["language"]) == name)]
            if sel:
                print(f"{split:4} {name:5} n={len(sel):3} {min(sel):4.1f}-{max(sel):4.1f}s total {sum(sel)/60:4.1f} min")


if __name__ == "__main__":
    main()
