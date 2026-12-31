"""Print the full Homebrew formula: sotto.rb plus a resource for every package in
uv.lock, so users get the versions that were tested.

uv run --with packaging python packaging/homebrew/make_formula.py <sha256 of the tag's tarball>
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.markers import Marker
from packaging.tags import compatible_tags, cpython_tags, mac_platforms
from packaging.utils import parse_wheel_filename

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
OLDEST, NEWEST = 15, 26  # macOS; MLX ships a separate build for each
MAC = {"sys_platform": "darwin", "platform_machine": "arm64", "platform_system": "Darwin",
       "os_name": "posix", "implementation_name": "cpython",
       "platform_python_implementation": "CPython",
       "python_version": "3.12", "python_full_version": "3.12.0"}


def closure() -> list[tuple[str, str]]:
    lines = subprocess.run(
        ["uv", "export", "-q", "--frozen", "--no-dev", "--no-emit-project", "--no-hashes", "--no-annotate"],
        cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
    out = []
    for line in lines:
        if not line or line.startswith("#"):
            continue
        pin, _, marker = line.partition(" ; ")
        if not marker or Marker(marker).evaluate(MAC):
            name, version = pin.strip().split("==")
            out.append((re.sub(r"\[.*\]", "", name), version))
    return out


def best(package: dict, macos: int) -> dict:
    platforms = list(mac_platforms((macos, 0), "arm64"))
    tags = [*cpython_tags((3, 12), platforms=platforms),
            *compatible_tags((3, 12), "cp312", platforms)]
    rank = {tag: i for i, tag in enumerate(tags)}
    found = []
    for wheel in package.get("wheels", []):
        fits = [rank[t] for t in parse_wheel_filename(wheel["url"].rsplit("/", 1)[1])[3] if t in rank]
        if fits:
            found.append((min(fits), wheel["url"], wheel))
    return min(found)[2] if found else package["sdist"]


def resource(name: str, file: dict, indent: str = "  ") -> str:
    lines = [f'resource "{name}" do', f'  url "{file["url"]}"',
             f'  sha256 "{file["hash"].removeprefix("sha256:")}"', "end"]
    return "\n".join(indent + line for line in lines)


def main() -> None:
    lock = {(p["name"], p.get("version")): p
            for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    shared, old, new = [], [], []
    for key in closure():
        a, b = best(lock[key], OLDEST), best(lock[key], NEWEST)
        if a == b:
            shared.append(resource(key[0], a))
        else:
            old.append(resource(key[0], a, "    "))
            new.append(resource(key[0], b, "    "))
    blocks = "\n\n".join([
        "  on_sequoia do\n" + "\n\n".join(old) + "\n  end",
        "  on_tahoe :or_newer do\n" + "\n\n".join(new) + "\n  end", *shared])
    text = (HERE / "sotto.rb").read_text()
    text = text[text.index("class Sotto"):]
    text, n = re.subn(r"  # >>> resource blocks.*?(?=\n\n  def install)", lambda _: blocks, text, flags=re.S)
    text, m = re.subn(r'sha256 "0{64}".*', f'sha256 "{sys.argv[1]}"', text)
    assert (n, m) == (1, 1), "sotto.rb no longer has the expected placeholders"
    print(text, end="")


if __name__ == "__main__":
    main()
