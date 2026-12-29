"""Print a model_manifest.json entry for a recognizer on Hugging Face.

    uv run python scripts/pin_model.py mlx-community/Qwen3-ASR-0.6B-8bit \\
        --id qwen-small --adapter qwen3_mlx --label "Qwen3-ASR 0.6B"

Downloads the model to the Hugging Face cache, hashes every file and pins the
revision. Review the output and the licence before adding it.
"""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from sotto.recognizers import ADAPTERS

p = argparse.ArgumentParser()
p.add_argument("repo")
p.add_argument("--id", required=True)
p.add_argument("--adapter", choices=ADAPTERS, required=True)
p.add_argument("--label", required=True)
p.add_argument("--revision", default="main")
p.add_argument("--subdir", default="", help="folder in the repo that holds the model")
args = p.parse_args()

info = HfApi().model_info(args.repo, revision=args.revision)
names = [f.rfilename for f in info.siblings
         if f.rfilename.startswith(args.subdir and args.subdir + "/")
         and not f.rfilename.endswith((".py", ".md", ".gitattributes"))]
root = Path(snapshot_download(args.repo, revision=info.sha, allow_patterns=names))
files = {}
for name in names:
    with (root / name).open("rb") as f:
        files[name] = {"size": (root / name).stat().st_size,
                       "sha256": hashlib.file_digest(f, "sha256").hexdigest()}
licence = info.card_data.license if info.card_data else None
print(json.dumps({args.id: {
    "repo": args.repo, "revision": info.sha, "license": licence or "UNKNOWN", "subdir": args.subdir,
    "recognizer": {"adapter": args.adapter, "label": args.label, "options": {}}, "files": files,
}}, indent=2))
