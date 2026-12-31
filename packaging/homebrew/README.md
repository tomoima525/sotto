# Homebrew distribution

Sotto ships via a **Homebrew tap** (a separate repo, `tomoima525/homebrew-sotto`).
Two delivery formats are possible:

- **Formula** (this doc) — installs the `sotto` CLI/menu-bar app into a Python
  virtualenv. No code signing required. Install with
  `brew install tomoima525/sotto/sotto`, then `sotto download` and
  `sotto install-app`.
- **Cask** (future) — a notarized, self-contained `Sotto.app`. Requires an Apple
  Developer ID for signing + notarization.

The published formula is still 1.1.0. `sotto.rb` here is the skeleton for 2.0.0:
its `sha256` is a placeholder until that tag exists, and every `resource` block
must be regenerated, because the dependencies changed.

Apple Silicon only — MLX has no Intel build (`depends_on arch: :arm64`).
`sounddevice` bundles its own PortAudio, so there is no system audio dependency.
The 2.5 GB of models are **not** bundled; they download on first run (`sotto download`).

> The notes below are not the textbook Homebrew-Python flow — they're what
> actually works for this MLX/ML dependency tree, after the textbook flow
> (`brew update-python-resources` + `virtualenv_install_with_resources`) failed.
> Both pitfalls and their fixes are documented so the next bump is mechanical.

## Releasing a version the formula can point at

The formula's `url` is a tagged GitHub source tarball, so each formula update
needs a matching tag.

1. Bump `version` in `pyproject.toml`. `sotto.__version__` is derived from the
   installed package metadata, so it follows automatically.
2. Merge to `main`, then tag and release:
   ```sh
   git tag 2.0.0 && git push origin 2.0.0
   gh release create 2.0.0 --generate-notes
   ```
3. Get the tarball sha256. The reliable trick: put 64 zeros in the formula's
   `sha256`, run `brew fetch`, and read the "checksum of downloaded file" it
   reports:
   ```sh
   brew fetch tomoima525/sotto/sotto   # prints the real sha256 on mismatch
   ```

## Generating the dependency resources

`brew update-python-resources` **does not work here** — it pins resolution with
`--uploaded-prior-to` and fails to resolve this tree. Generate the resources
from a plain pip dry-run report instead:

```sh
python3.12 -m pip install --dry-run --ignore-installed \
  --report /tmp/pipreport.json \
  "https://github.com/tomoima525/sotto/archive/refs/tags/2.0.0.tar.gz"
```

Then emit one `resource` block per entry in `/tmp/pipreport.json`
(`download_info.url` + `archive_info.hashes.sha256`), with these rules:

- **Exclude `sotto` itself** (it's the main package, not a resource).
- **Hyphenate resource names** to the PyPI-canonical form
  (`huggingface_hub` → `huggingface-hub`, `tomli_w` → `tomli-w`,
  `typing_extensions` → `typing-extensions`), or `brew audit` rejects them.

The result is wheels plus the `rumps` sdist. 1.x needed ~55; 2.0 no longer pulls in
`torch`, so nothing has to be left out.

## Install method: pip-install cached downloads (not resource staging)

The standard `virtualenv_install_with_resources` **fails** on this tree:
Homebrew's resource staging unzips binary wheels (`cp312-*-arm64.whl`) into a
directory with no `setup.py`/`pyproject.toml`, so `pip install <dir>` errors
with *"is not installable"*. `using: :nounzip` does **not** prevent this, and
`r.cached_download` alone fails too — its cache filename drops the `.whl`
extension, so pip rejects it as an *"invalid wheel filename"*.

The working approach copies each cached download to its real filename and
pip-installs the file, sidestepping staging entirely:

```ruby
def install
  venv = virtualenv_create(libexec, "python3.12")
  resources.each do |r|
    r.fetch
    wheel = buildpath/File.basename(r.url)
    cp r.cached_download, wheel
    venv.pip_install wheel
  end
  venv.pip_install_and_link buildpath
end
```

`venv.pip_install` passes `--no-deps`, so the resource set must be the complete
closure.

## Creating / updating the tap

```sh
# one time
gh repo create tomoima525/homebrew-sotto --public --description "Homebrew tap for Sotto"
brew tap tomoima525/sotto
```

Put the assembled formula at `Formula/sotto.rb` in the tap, then commit + push.

## Testing the formula locally

```sh
brew install --build-from-source tomoima525/sotto/sotto
sotto --help          # also part of the formula's `test do` block
sotto --version       # asserts the formula version
sotto download        # one-time model fetch (2.5 GB)
sotto install-app     # adds ~/Applications/Sotto.app
brew audit --tap=tomoima525/sotto --formula sotto
brew test tomoima525/sotto/sotto
```

## Sotto.app from the formula

`sotto install-app` builds a small launcher in `~/Applications` that runs the
formula's Python. Homebrew can't do this during `brew install`, because its
sandbox blocks writing to the home folder, so the formula has a caveat that tells
users to run it.

The launcher uses `/opt/homebrew/opt/...` paths, not versioned `Cellar` ones, so
it keeps working, with its permissions, after `brew upgrade`. Users only need to
quit and reopen it. It must be run again if the formula moves to another Python
minor version, because the path to Python changes.

## Permissions

A formula install runs `sotto` as a CLI, so macOS attributes TCC permissions to
the **terminal** that launches it (Microphone, Input Monitoring, Accessibility) —
same as development. `Sotto.app` has its own permissions instead, so steer users
to `install-app`.

## Updating for new releases

If dependencies are **unchanged**, only `url` + `sha256` change — re-run
`brew fetch` for the new sha and bump those two lines. If dependencies
changed, regenerate the resources via the pip-report method above.
