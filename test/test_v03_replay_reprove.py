#!/usr/bin/env python3
"""Tests for v0.3 Extension 1: setup-checkers, golden bundle replay, and reprove."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
GOLDEN_PAIR = REPO / "verification" / "golden_bundles" / "pair_ascii16_swar"

sys.path.insert(0, str(REPO))
from pulse_opt.checker_setup import setup_checkers  # noqa: E402


def _make_tar_gz(path: Path, entries: list[tuple[str, bytes, str]]) -> str:
    """Create a .tar.gz with (name, data, kind='file'|'symlink') and return sha256."""
    with tarfile.open(path, "w:gz") as tf:
        for name, data, kind in entries:
            ti = tarfile.TarInfo(name=name)
            if kind == "symlink":
                ti.type = tarfile.SYMTYPE
                ti.linkname = "/etc/passwd"
                tf.addfile(ti)
            else:
                ti.size = len(data)
                ti.mode = 0o755 if name.endswith("pequiv") else 0o644
                tf.addfile(ti, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    # 1. Golden bundle solver-free replay
    assert GOLDEN_PAIR.is_dir() and (GOLDEN_PAIR / "manifest.json").is_file()
    r_rep = subprocess.run(
        [sys.executable, str(BIN), "replay", "--bundle", str(GOLDEN_PAIR)],
        capture_output=True,
        text=True,
        env=env_nosolver,
        check=False,
    )
    assert r_rep.returncode == 0 and "Equal (replayed)" in r_rep.stdout, f"golden replay failed: {r_rep.stdout} {r_rep.stderr}"
    print("OK   golden/pair_replay: solver-free replay of verification/golden_bundles/pair_ascii16_swar")

    with tempfile.TemporaryDirectory(prefix="popt-v03-e1-") as tmp_str:
        tmp = Path(tmp_str)

        # 2. Tampered golden bundle MUST be rejected
        tampered = tmp / "tampered_bundle"
        shutil.copytree(GOLDEN_PAIR, tampered)
        with (tampered / "b.ll").open("a", encoding="utf-8") as fh:
            fh.write("\n; tampered\n")
        r_bad = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", str(tampered)],
            capture_output=True,
            text=True,
            env=env_nosolver,
            check=False,
        )
        assert r_bad.returncode != 0, "tampered golden bundle must be rejected"
        print("OK   golden/tamper_rej : 1-byte tampered bundle rejected solver-free")

        # 3. `pulse-opt reprove` re-proves directly from a.ll/b.ll without searching
        reproved_dir = tmp / "reproved_pair"
        r_rp = subprocess.run(
            [sys.executable, str(BIN), "reprove", "--bundle", str(GOLDEN_PAIR), "--out", str(reproved_dir), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        rp_data = json.loads(r_rp.stdout)
        assert rp_data["replayed"] is True and rp_data["bundle_schema"] == "pequiv-bundle-v1"
        assert (reproved_dir / "manifest.json").is_file()
        r_rp_rep = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", str(reproved_dir)],
            capture_output=True,
            text=True,
            env=env_nosolver,
            check=False,
        )
        assert r_rp_rep.returncode == 0 and "Equal (replayed)" in r_rp_rep.stdout
        print(f"OK   reprove/pair      : re-proved & replayed without search (digest={rp_data['new_bundle_digest'][:16]}...)")

        # 4. setup-checkers security & functionality tests (offline local archive)
        good_tar = tmp / "good.tar.gz"
        good_sha = _make_tar_gz(
            good_tar,
            [
                ("pe-v0.5.0/bin/pequiv", b"#!/bin/sh\necho pequiv\n", "file"),
                ("pe-v0.5.0/tools/pequiv-bundle.py", b"# stub\n", "file"),
            ],
        )
        dest_ok = tmp / "installed_pe"
        info = setup_checkers(dest_dir=dest_ok, archive_path=good_tar, expected_sha256=good_sha)
        assert info["status"] == "installed"
        assert (dest_ok / "build" / "pequiv").is_file()
        assert info["pequiv_sha256"] is not None

        # 4b. SHA-256 mismatch MUST fail closed
        try:
            setup_checkers(dest_dir=tmp / "bad_sha", archive_path=good_tar, expected_sha256="0" * 64)
            raise AssertionError("SHA-256 mismatch should have failed")
        except ValueError as exc:
            assert "SHA-256 mismatch" in str(exc)

        # 4c. Path traversal & symlink tar entries MUST fail closed
        trav_tar = tmp / "trav.tar.gz"
        trav_sha = _make_tar_gz(trav_tar, [("../escape.txt", b"boom", "file")])
        try:
            setup_checkers(dest_dir=tmp / "bad_trav", archive_path=trav_tar, expected_sha256=trav_sha)
            raise AssertionError("path traversal tar should have failed")
        except ValueError as exc:
            assert "traversal" in str(exc).lower() or "escape" in str(exc).lower()

        sym_tar = tmp / "sym.tar.gz"
        sym_sha = _make_tar_gz(sym_tar, [("pe/link", b"", "symlink")])
        try:
            setup_checkers(dest_dir=tmp / "bad_sym", archive_path=sym_tar, expected_sha256=sym_sha)
            raise AssertionError("symlink tar should have failed")
        except ValueError as exc:
            assert "link" in str(exc).lower()
        print("OK   setup-checkers    : SHA-256 pin, safe extract, traversal/symlink rejection verified")

    print("PASS test_v03_replay_reprove: all Extension 1 tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
