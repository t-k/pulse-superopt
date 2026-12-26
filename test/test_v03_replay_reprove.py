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
    assert r_rep.returncode == 0 and "Equal (replayed" in r_rep.stdout, f"golden replay failed: {r_rep.stdout} {r_rep.stderr}"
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
        original = tmp / "with-mode"
        shutil.copytree(GOLDEN_PAIR, original)
        mode = b'{"lhs_ir_mode":"scalar_no_vectorize"}\n'
        (original / "lhs_ir_mode.json").write_bytes(mode)
        from unittest.mock import patch
        from pulse_opt import cli
        run = subprocess.run

        reproved_dir = tmp / "reproved_pair"
        r_rp = subprocess.run(
            [sys.executable, str(BIN), "reprove", "--bundle", str(original), "--out", str(reproved_dir), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        rp_data = json.loads(r_rp.stdout)
        assert rp_data["replayed"] is True and rp_data["bundle_schema"] == "pequiv-bundle-v1"
        assert (reproved_dir / "lhs_ir_mode.json").read_bytes() == mode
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
                ("pe-v0.5.0/bin/pair-checker", b"#!/bin/sh\necho pair-checker\n", "file"),
                ("pe-v0.5.0/bin/span-checker", b"#!/bin/sh\necho span-checker\n", "file"),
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

        # 5. Relative paths & sanitized source_filename in suggest --out + caller_guidance
        src_hdr = tmp / "ascii16.h"
        src_hdr.write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t any_hi16(const uint8_t *p) {\n"
            "  for (unsigned i = 0; i < 16U; i++) if (p[i] >= 0x80U) return 1U;\n"
            "  return 0U;\n"
            "}\n",
            encoding="utf-8",
        )
        sug_out = tmp / "sug_out"
        r_sug = subprocess.run(
            [
                sys.executable,
                str(BIN),
                "suggest",
                str(src_hdr),
                "--fn",
                "any_hi16",
                "--use-site",
                "none",
                "--evidence",
                "user-asserted",
                "--out",
                str(sug_out),
                "--force",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_sug.returncode == 0, f"suggest failed: {r_sug.stdout}{r_sug.stderr}"
        disk_res = json.loads((sug_out / "result.json").read_text(encoding="utf-8"))
        assert not Path(disk_res["source"]).is_absolute(), f"result.json source must be relative: {disk_res['source']}"
        assert not Path(disk_res["compiler"]).is_absolute(), f"result.json compiler must not leak abs path: {disk_res['compiler']}"
        assert disk_res.get("caller_guidance") and "--reduction first" in disk_res["caller_guidance"]
        assert disk_res["verified_candidates"]
        bnd_dir = sug_out / disk_res["verified_candidates"][0]["bundle_dir"]
        for dw in disk_res["verified_candidates"]:
            assert not Path(dw["bundle_dir"]).is_absolute(), f"bundle_dir must be relative: {dw['bundle_dir']}"
            assert not Path(dw["patch_file"]).is_absolute(), f"patch_file must be relative: {dw['patch_file']}"
            for ll_name in ("a.ll", "b.ll"):
                ll_txt = (sug_out / dw["bundle_dir"] / ll_name).read_text(encoding="utf-8")
                assert 'source_filename = "pulse_opt_target.c"' in ll_txt
                assert "/var/folders/" not in ll_txt and "/Users/" not in ll_txt

        changing = tmp / "changing"
        shutil.copytree(bnd_dir, changing)
        sidecar = changing / "lhs_ir_mode.json"
        if not sidecar.exists():
            sidecar.write_text('{"lhs_ir_mode":"o3"}')
        saved_mode = sidecar.read_bytes()

        def replay_snapshot(cmd, **kwargs):
            if "replay-pair" in cmd:
                snap = Path(cmd[cmd.index("--bundle") + 1])
                assert snap.resolve() != changing.resolve()
                assert (snap / sidecar.name).read_bytes() == saved_mode
                sidecar.write_bytes(b"invalid")
                (changing / "a.ll").write_bytes(b"changed")
            return run(cmd, **kwargs)

        with patch.object(subprocess, "run", replay_snapshot):
            assert cli.main(["replay", "--bundle", str(changing), "--source", str(src_hdr),
                             "--fn", "any_hi16", "--bind-side", "lhs"]) == 0
        assert sidecar.read_bytes() == b"invalid"

        # 6. replay --source --prove-drift: semantically equivalent refactor passes, broken refactor still fails
        equiv_hdr = tmp / "equiv_refactor.h"
        equiv_hdr.write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t _helper_hi(const uint8_t *p) {\n"
            "  uint32_t acc = 0U;\n"
            "  for (unsigned i = 0; i < 16U; i++) acc |= (uint32_t)(p[i] >> 7U);\n"
            "  return acc;\n"
            "}\n"
            "static inline uint32_t pulse_opt_cand(const uint8_t *p) { return _helper_hi(p) != 0U; }\n",
            encoding="utf-8",
        )
        # Without --prove-drift: exit 3 + hint mentioning --prove-drift
        r_d0 = subprocess.run(
            [
                sys.executable,
                str(BIN),
                "replay",
                "--bundle",
                str(bnd_dir),
                "--source",
                str(equiv_hdr),
                "--fn",
                "pulse_opt_cand",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_d0.returncode == 3, f"expected SOURCE DRIFT exit 3 without --prove-drift: {r_d0.stdout}{r_d0.stderr}"
        d0_json = json.loads(r_d0.stdout)
        assert "--prove-drift" in d0_json.get("hint", "")

        # With --prove-drift: semantically equivalent helper refactor passes via F* LRAT
        r_d1 = subprocess.run(
            [
                sys.executable,
                str(BIN),
                "replay",
                "--bundle",
                str(bnd_dir),
                "--source",
                str(equiv_hdr),
                "--fn",
                "pulse_opt_cand",
                "--prove-drift",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_d1.returncode == 0, f"expected --prove-drift pass: {r_d1.stdout}{r_d1.stderr}"
        d1_json = json.loads(r_d1.stdout)
        assert d1_json["source_bound"] is True and d1_json["source_bound_mode"] == "semantic_lrat"

        # Genuinely non-equivalent edit MUST still be rejected even with --prove-drift
        bad_hdr = tmp / "bad_refactor.h"
        bad_hdr.write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t pulse_opt_cand(const uint8_t *p) { return (uint32_t)(p[0] >= 0x40U); }\n",
            encoding="utf-8",
        )
        r_d2 = subprocess.run(
            [
                sys.executable,
                str(BIN),
                "replay",
                "--bundle",
                str(bnd_dir),
                "--source",
                str(bad_hdr),
                "--fn",
                "pulse_opt_cand",
                "--prove-drift",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_d2.returncode == 3, f"expected non-equivalent --prove-drift to fail closed: {r_d2.stdout}{r_d2.stderr}"

        # 7. P1 regression: `build --require-perf` MUST not crash with KeyError('scan_lhs_body') on cold or cached runs
        app_c = tmp / "perf_app.c"
        app_c.write_text(
            "#include <stdint.h>\n"
            "static uint32_t any_non_ascii16(const uint8_t *p) {\n"
            "  for (unsigned i = 0; i < 16U; i++) if (p[i] >= 0x80U) return 1U;\n"
            "  return 0U;\n"
            "}\n"
            "int main(void) {\n"
            "  uint8_t buf[16] = {0};\n"
            "  return (int)any_non_ascii16(buf);\n"
            "}\n",
            encoding="utf-8",
        )
        from pulse_opt.toolchain import load_toolchain

        tc_local = load_toolchain()
        clang_path = str(tc_local.clang)
        sdk_flags = ["-isysroot", tc_local.sdk_path] if tc_local.sdk_path else []
        cache_dir = tmp / "perf_cache"
        out_obj = tmp / "perf_app.o"
        for run_lbl in ("cold", "warm_cache"):
            r_bp = subprocess.run(
                [
                    sys.executable,
                    str(BIN),
                    "build",
                    "--budget",
                    "20s",
                    "--evidence",
                    "user-asserted",
                    "--target-fn",
                    "any_non_ascii16",
                    "--require-perf",
                    "--cache-dir",
                    str(cache_dir),
                    "--",
                    clang_path,
                    *sdk_flags,
                    "-O3",
                    "-c",
                    str(app_c),
                    "-o",
                    str(out_obj),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_bp.returncode == 0, f"build --require-perf ({run_lbl}) failed: {r_bp.stdout}{r_bp.stderr}"
            assert "KeyError" not in (r_bp.stdout + r_bp.stderr)

        # 8. P1 regression: `suggest-span-count` defaults to BLOCK-VERIFIED ONLY (not unqualified VERIFIED)
        cnt_h = tmp / "sat_cnt.h"
        cnt_h.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline size_t sat_count_hi(const uint8_t *p, size_t len) {\n"
            "  size_t n = 0;\n"
            "  for (size_t i = 0; i < len; i++) if (p[i] >= 0x80U && n < 32U) n++;\n"
            "  return n;\n"
            "}\n",
            encoding="utf-8",
        )
        r_sc = subprocess.run(
            [sys.executable, str(BIN), "suggest-span-count", str(cnt_h), "--fn", "sat_count_hi", "--bytes", "16"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_sc.returncode == 3, f"suggest-span-count expected BLOCK-ONLY rc=3, got {r_sc.returncode}: {r_sc.stdout}{r_sc.stderr}"
        assert "BLOCK-ONLY" in r_sc.stdout and "UNPROVED" in r_sc.stdout and "VERIFIED" not in r_sc.stdout
        r_sc_j = subprocess.run(
            [sys.executable, str(BIN), "suggest-span-count", str(cnt_h), "--fn", "sat_count_hi", "--bytes", "16", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_sc_j.returncode == 3
        sc_data = json.loads(r_sc_j.stdout)
        assert sc_data["verdict"] == "BLOCK-ONLY" and sc_data["verified_candidates"] == []
        assert sc_data["guarantee_scope"] == "block_only" and sc_data["full_length_verified"] is False
        assert "block_only" in sc_data["assurance"]["scope"]
        assert any("UNPROVED" in a for a in sc_data["assurance"]["assumptions"])
        print("OK   issues/2026-12-17 : relative result.json, sanitized source_filename, caller_guidance, --prove-drift, build --require-perf, and span-count scope verified")

    print("PASS test_v03_replay_reprove: all Extension 1 tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
