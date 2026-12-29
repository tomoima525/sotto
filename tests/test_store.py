import hashlib
import os

import pytest

from sotto import store


@pytest.fixture
def fake(tmp_path, monkeypatch):
    good = b"weights" * 10
    path = tmp_path / "snap" / "w.bin"
    path.parent.mkdir()
    path.write_bytes(good)
    entry = {"repo": "r", "revision": "x", "subdir": "",
             "files": {"w.bin": {"size": len(good), "sha256": hashlib.sha256(good).hexdigest()}}}
    calls = []

    def snapshot(name, offline, force=False):
        calls.append(force)
        if force:
            path.write_bytes(good)
        return path.parent

    monkeypatch.setattr(store, "NAMES", ("m",))
    monkeypatch.setattr(store, "manifest", lambda: {"m": entry})
    monkeypatch.setattr(store, "_snapshot", snapshot)
    monkeypatch.setattr(store, "VERIFIED_PATH", tmp_path / "verified.json")
    return path, calls


@pytest.mark.parametrize("large", [False, True])
def test_corrupt_file_is_never_accepted_even_on_retry(fake, monkeypatch, large):
    path, _ = fake
    monkeypatch.setattr(store, "ALWAYS_HASH_BELOW", 0 if large else 10**9)
    path.write_bytes(b"WEIGHTS" * 10)  # same size
    for _ in range(2):
        with pytest.raises(store.ModelNotReady):
            store.locate("m")
    assert store.missing() == ["m"]


def test_large_file_changed_after_verification_is_rehashed(fake, monkeypatch):
    path, _ = fake
    monkeypatch.setattr(store, "ALWAYS_HASH_BELOW", 0)
    store.locate("m")
    path.write_bytes(b"WEIGHTS" * 10)
    os.utime(path, ns=(1, 1))
    with pytest.raises(store.ModelNotReady):
        store.locate("m")


def test_truncated_or_missing_file(fake):
    path, _ = fake
    path.write_bytes(b"w")
    assert store.missing() == ["m"]
    path.unlink()
    assert store.missing() == ["m"]


def test_fetch_replaces_a_damaged_copy_once(fake):
    path, calls = fake
    path.write_bytes(b"WEIGHTS" * 10)
    store.fetch()
    assert calls == [False, True] and store.missing() == []


def test_every_shipped_file_has_a_hash_and_no_code():
    store.manifest.cache_clear()
    for entry in store.manifest().values():
        assert len(entry["revision"]) == 40
        for name, f in entry["files"].items():
            assert len(f["sha256"]) == 64 and not name.endswith(".py")
