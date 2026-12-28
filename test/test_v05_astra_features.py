#!/usr/bin/env python3
"""End-to-end tests for v0.5.0 Astra Top-4 extensions:

1. Final-artifact Translation Validation (`tv-validate` + `build --validate-tu`)
2. Runtime-guarded conditional optimization (`guarded-opt`)
3. Proved multi-scan fusion (`fuse-scans` on Apple M5 Max NEON & Zen 5 AVX-512)
4. Compiler-upgrade cache maintenance (`maintain`: KEEP / REPROVE / RETIRE / INVALID)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase, mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pulse_opt.build_driver import ProofCache, run_build_driver
from pulse_opt.fuse_scans import fuse_byte_scans
from pulse_opt.guarded_opt import synthesize_guarded_opt
from pulse_opt.maintain import maintain_cache
from pulse_opt.toolchain import load_toolchain
from pulse_opt.tv_validate import validate_tu_patch


def test_tv_validate_and_build() -> None:
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-test-tv-") as tmp_str:
        tmp = Path(tmp_str)
        app_c = tmp / "app.c"
        app_c.write_text(
            """\
#include <stdint.h>
#include <stdio.h>

static int helper_checksum(int x) {
  return (x * 3) + 7;
}

static int scan_ascii16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) {
    if (p[i] >= 0x80) return 1;
  }
  return 0;
}

int main(void) {
  uint8_t a[16] = "0123456789abcdef";
  uint8_t b[16] = "0123456789abcde\\x80";
  if (scan_ascii16(a) != 0 || scan_ascii16(b) != 1) return 1;
  if (helper_checksum(4) != 19) return 2;
  return 0;
}
""",
            encoding="utf-8",
        )
        out_bin = tmp / "app_bin"
        cache_dir = tmp / "cache"
        sdk_flags = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
        rc, rep = run_build_driver(
            compiler_cmd=[str(tc.clang), *sdk_flags, "-O3", "-fno-strict-aliasing", "-funsigned-char", str(app_c), "-o", str(out_bin)],
            tc=tc,
            budget_sec=20.0,
            require_proof=True,
            validate_tu=True,
            evidence="user-asserted",
            target_specs=["scan_ascii16"],
            cache_dir=cache_dir,
            passthrough_io=False,
        )
        assert rc == 0, f"build failed: {rep}"
        assert rep["tv_verified"] is True, f"expected tv_verified=True, got {rep}"
        assert rep["output_sha256"] and len(rep["output_sha256"]) == 64
        assert rep["tv_reports"] and rep["tv_reports"][0]["unchanged_symbols_preserved"] is True
        run_r = subprocess.run([str(out_bin)], check=False)
        assert run_r.returncode == 0

        # Negative test 1: unintended modification to non-target function must be caught
        bad_unchanged = tmp / "bad_unchanged.c"
        bad_unchanged.write_text(
            app_c.read_text(encoding="utf-8").replace("return (x * 3) + 7;", "return (x * 3) + 8;"),
            encoding="utf-8",
        )
        # Keep helper_checksum non-inlined by making it non-static for symbol-level drift check
        orig_ext = tmp / "orig_ext.c"
        bad_ext = tmp / "bad_ext.c"
        orig_ext.write_text(
            "int g_magic = 42;\n" + app_c.read_text(encoding="utf-8").replace("static int helper_checksum", "int helper_checksum"),
            encoding="utf-8",
        )
        bad_ext.write_text(
            "int g_magic = 42;\n" + bad_unchanged.read_text(encoding="utf-8").replace("static int helper_checksum", "int helper_checksum"),
            encoding="utf-8",
        )
        tv_bad_u = validate_tu_patch(
            orig_ext, bad_ext, ["scan_ascii16"], [str(tc.clang), "-O3", "-fno-strict-aliasing", str(orig_ext)], tc, width_bytes=16, fp_mode="window"
        )
        assert tv_bad_u["unchanged_symbols_preserved"] is False
        assert "helper_checksum" in tv_bad_u["unexpected_symbol_diffs"]
        assert tv_bad_u["verified"] is False

        # Negative test 1b: unintended modification to module-level global must be caught
        bad_glob = tmp / "bad_glob.c"
        bad_glob.write_text(
            orig_ext.read_text(encoding="utf-8").replace("int g_magic = 42;", "int g_magic = 99;"),
            encoding="utf-8",
        )
        tv_bad_g = validate_tu_patch(
            orig_ext, bad_glob, ["scan_ascii16"], [str(tc.clang), "-O3", "-fno-strict-aliasing", str(orig_ext)], tc, width_bytes=16, fp_mode="window"
        )
        assert tv_bad_g["unchanged_symbols_preserved"] is False
        assert "global:g_magic" in tv_bad_g["unexpected_symbol_diffs"]
        assert tv_bad_g["verified"] is False

        # Negative test 1c: unintended change to private string literal (`@.str`) in non-target function must be caught
        orig_str = tmp / "orig_str.c"
        bad_str = tmp / "bad_str.c"
        orig_str.write_text(
            orig_ext.read_text(encoding="utf-8") + '\nconst char *greet(void) { return "hello"; }\n',
            encoding="utf-8",
        )
        bad_str.write_text(
            orig_ext.read_text(encoding="utf-8") + '\nconst char *greet(void) { return "HACKED"; }\n',
            encoding="utf-8",
        )
        tv_bad_str = validate_tu_patch(
            orig_str, bad_str, ["scan_ascii16"], [str(tc.clang), "-O3", "-fno-strict-aliasing", str(orig_str)], tc, width_bytes=16, fp_mode="window"
        )
        assert tv_bad_str["unchanged_symbols_preserved"] is False, f"expected @.str drift caught: {tv_bad_str}"
        assert tv_bad_str["verified"] is False

        # Negative test 2: semantically wrong target patch must be rejected by F* LRAT
        bad_sem = tmp / "bad_sem.c"
        bad_sem.write_text(
            orig_ext.read_text(encoding="utf-8").replace("if (p[i] >= 0x80) return 1;", "if (p[i] >= 0x81) return 1;"),
            encoding="utf-8",
        )
        tv_bad_s = validate_tu_patch(
            orig_ext, bad_sem, ["scan_ascii16"], [str(tc.clang), "-O3", "-fno-strict-aliasing", str(orig_ext)], tc, width_bytes=16, fp_mode="window"
        )
        assert tv_bad_s["verified"] is False
        assert tv_bad_s["functions"][0]["verified"] is False
    print("OK   tv-validate       : build --validate-tu + output_sha256 + symbol-drift & semantic-bug rejection")


def test_guarded_opt() -> None:
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-test-guarded-") as tmp_str:
        tmp = Path(tmp_str)
        # Mode 1: narrow-div shortcut (x / 10 with guard x <= 65535)
        out1 = tmp / "ndiv"
        r1 = synthesize_guarded_opt(
            divisor=10,
            max_val=65535,
            fn_name="div10_fast",
            tc=tc,
            out_dir=out1,
        )
        assert r1["verified"] is True, f"narrow-div guarded-opt failed: {r1}"
        assert r1["proof_scope"] == "unconditional_full_domain"
        assert (out1 / "div10_fast.h").is_file()
        assert (out1 / "bundle_div10_fast" / "manifest.json").is_file()
        assert "50%" in r1["cost_model"]["expected_insns_by_hit_rate"]

        assert json.loads((out1 / "guarded_report.json").read_text()) == r1
        marker = out1 / "bundle_div10_fast" / "previous"
        marker.touch()
        with mock.patch("pulse_opt.guarded_opt.json.dump", side_effect=OSError), TestCase().assertRaises(OSError):
            synthesize_guarded_opt(divisor=10, max_val=65535, fn_name="div10_fast", tc=tc, out_dir=out1, force=True)
        assert marker.exists() and (out1 / "div10_fast.h").read_text() == r1["header_c"]
        keep = out1 / "keep.txt"
        keep.write_text("keep")
        with TestCase().assertRaises(ValueError):
            synthesize_guarded_opt(divisor=10, max_val=65535, fn_name="div10_fast", tc=tc, out_dir=out1, force=True)
        assert keep.read_text() == "keep" and marker.exists()
        keep.unlink()
        from pulse_opt.guarded_opt import _publish_generation
        stage = tmp / "stage"
        stage.mkdir()
        for nested in (False, True):
            if nested:
                marker.unlink()
                marker.mkdir()
                (marker / "notes").touch()
            with TestCase().assertRaises(ValueError):
                _publish_generation(stage, out1, True)
            assert marker.exists() and stage.exists()
        (marker / "notes").unlink()
        marker.rmdir()
        import ctypes
        import fcntl
        load = ctypes.CDLL

        def add_late_file(*args, **kwargs):
            (out1 / "bundle_div10_fast" / "late.txt").write_text("keep")
            return load(*args, **kwargs)

        with mock.patch.object(ctypes, "CDLL", add_late_file), mock.patch.object(fcntl, "flock", wraps=fcntl.flock) as lock:
            replacement = synthesize_guarded_opt(divisor=10, max_val=65535, fn_name="div10_fast", tc=tc, out_dir=out1, force=True)
            lock.assert_any_call(mock.ANY, fcntl.LOCK_EX)
        assert [f.read_text() for f in tmp.rglob("late.txt")] == ["keep"]
        assert not marker.exists() and json.loads((out1 / "guarded_report.json").read_text()) == replacement
        with TestCase().assertRaises(ValueError):
            synthesize_guarded_opt(divisor=10, max_val=65535, tc=tc, out_dir=Path.cwd(), force=True)

        # Mode 2: K2 conditional bitvector rule with runtime guard
        out2 = tmp / "mask"
        r2 = synthesize_guarded_opt(
            orig_expr="(x & 255)",
            fast_expr="x",
            guard_expr="x <= 255",
            params=["x"],
            width=32,
            fn_name="mask255_guarded",
            tc=tc,
            out_dir=out2,
        )
        assert r2["verified"] is True, f"expr guarded-opt failed: {r2}"

        # Negative test: off-by-one unsound guard `x <= 256` must be rejected by F* LRAT
        r_bad = synthesize_guarded_opt(
            orig_expr="(x & 255)",
            fast_expr="x",
            guard_expr="x <= 256",
            params=["x"],
            width=32,
            fn_name="bad_guarded",
            tc=tc,
        )
        assert r_bad["verified"] is False, f"expected unsound guard x<=256 to fail, got {r_bad}"
    print("OK   guarded-opt       : div10 + mask255 unconditionally F* LRAT proved, unsound guard x<=256 rejected")


def test_fuse_scans() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-test-fuse-") as tmp_str:
        tmp = Path(tmp_str)
        src16 = tmp / "scans16.h"
        src16.write_text(
            """\
#include <stdint.h>
static inline int any_non_ascii16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) if (p[i] >= 0x80) return 1;
  return 0;
}
static inline int any_quote16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) if (p[i] == '"') return 1;
  return 0;
}
static inline int any_newline16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) if (p[i] == '\\n') return 1;
  return 0;
}
""",
            encoding="utf-8",
        )
        tc_m5 = load_toolchain(cpu_override="apple-m5")
        out_m5 = tmp / "fused_m5"
        r_m5 = fuse_byte_scans(
            src16,
            ["any_non_ascii16", "any_quote16", "any_newline16"],
            tc_m5,
            width_bytes=16,
            evidence="user-asserted",
            out_dir=out_m5,
        )
        assert r_m5["verified"] is True, f"M5 fuse-scans failed: {r_m5}"
        assert len(r_m5["projections"]) == 3
        assert all(p["verified"] for p in r_m5["projections"])
        assert r_m5["fused_insns"] < r_m5["separate_total_insns"], (
            f"expected fused insns < separate sum: {r_m5['fused_insns']} vs {r_m5['separate_total_insns']}"
        )
        assert (out_m5 / "popt_fused_scan.h").is_file()
        # Compile and run generated `_span` wrapper on tail lengths (0, 3, 19) to verify scalar tail
        span_drv = tmp / "span_drv.c"
        span_drv.write_text(
            f'#include "{out_m5 / "popt_fused_scan.h"}"\n'
            'int main(void) {\n'
            '  const uint8_t b0[1] = {0};\n'
            '  if (popt_fused_scan_span(b0, 0) != 0U) return 1;\n'
            '  const uint8_t b3[3] = {\'a\', \'"\', \'b\'};\n'
            '  if (popt_fused_scan_span(b3, 3) != (1U << 1U)) return 2;\n'
            '  const uint8_t b19[19] = "0123456789abcdef\\n\\x80x";\n'
            '  if (popt_fused_scan_span(b19, 19) != ((1U << 0U) | (1U << 2U))) return 3;\n'
            '  return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        span_bin = tmp / "span_drv"
        c_span = subprocess.run(tc_m5.clang_base_flags() + [str(span_drv), "-o", str(span_bin)], check=False)
        assert c_span.returncode == 0
        r_span = subprocess.run([str(span_bin)], check=False)
        assert r_span.returncode == 0, f"generated _span tail check failed: rc={r_span.returncode}"

        # Also verify Zen 5 64B AVX-512 fusion!
        src64 = tmp / "scans64.h"
        src64.write_text(
            """\
#include <stdint.h>
static inline int any_non_ascii64(const uint8_t *p) {
  for (int i = 0; i < 64; i++) if (p[i] >= 0x80) return 1;
  return 0;
}
static inline int any_quote64(const uint8_t *p) {
  for (int i = 0; i < 64; i++) if (p[i] == '"') return 1;
  return 0;
}
""",
            encoding="utf-8",
        )
        tc_z5 = load_toolchain(cpu_override="znver5")
        r_z5 = fuse_byte_scans(
            src64,
            ["any_non_ascii64", "any_quote64"],
            tc_z5,
            width_bytes=64,
            evidence="user-asserted",
        )
        assert r_z5["verified"] is True, f"Zen 5 64B fuse-scans failed: {r_z5}"
        assert r_z5["variant"] == "avx512_zmm64_fused"
        assert r_z5["fused_insns"] < r_z5["separate_total_insns"]
        print(
            f"OK   fuse-scans        : M5 16B 3-scan insns={r_m5['separate_total_insns']}->{r_m5['fused_insns']}, "
            f"Zen5 64B 2-scan insns={r_z5['separate_total_insns']}->{r_z5['fused_insns']}"
        )


def test_maintain() -> None:
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-test-maintain-") as tmp_str:
        tmp = Path(tmp_str)
        app_c = tmp / "app.c"
        app_c.write_text(
            """\
#include <stdint.h>
static int scan_ascii16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) if (p[i] >= 0x80) return 1;
  return 0;
}
int main(void) {
  uint8_t a[16] = "0123456789abcdef";
  return scan_ascii16(a);
}
""",
            encoding="utf-8",
        )
        cache_dir = tmp / "cache"
        out_bin = tmp / "app_bin"
        sdk_flags = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
        rc, rep = run_build_driver(
            compiler_cmd=[str(tc.clang), *sdk_flags, "-O3", str(app_c), "-o", str(out_bin)],
            tc=tc,
            budget_sec=20.0,
            require_proof=True,
            evidence="user-asserted",
            target_specs=["scan_ascii16"],
            cache_dir=cache_dir,
            passthrough_io=False,
        )
        assert rc == 0

        # 1. Fresh cache -> KEEP
        m1 = maintain_cache(cache_dir, tc)
        assert m1["summary"]["KEEP"] == 1, f"expected KEEP=1, got {m1}"
        key = m1["entries"][0]["cache_key"]
        cache = ProofCache(cache_dir)
        entry_k = cache.lookup(key)
        assert entry_k is not None
        b_dir = cache.bundle_for_entry(key, entry_k)

        manifest = b_dir / "manifest.json"
        original = manifest.read_bytes()
        for field, value in (("schema", "other"), ("fn_a", "other"), ("fn_b", "other"),
                             ("bytes", 32), ("footprint", "lhs-implied")):
            manifest.write_text(json.dumps({**json.loads(original), field: value}))
            with mock.patch("pulse_opt.maintain.reprove_bundle") as prove:
                assert maintain_cache(cache_dir, tc, apply_reprove=True)["summary"]["INVALID"] == 1
                prove.assert_not_called()
        manifest.write_bytes(original)

        index = cache.index_path.read_bytes()
        modified = json.loads(index)
        modified["entries"][key].update(evidence="lhs-implied", footprint_mode="window")
        cache.index_path.write_text(json.dumps(modified))
        assert maintain_cache(cache_dir, tc, apply_reprove=True)["summary"]["INVALID"] == 1
        cache.index_path.write_bytes(index)

        def mismatched(src, dst, *args, **kwargs):
            shutil.copytree(src, dst)
            (dst / "manifest.json").write_text(json.dumps({**json.loads(original), "bytes": 32}))
            return {"replayed": True, "old_checker_id": "same", "new_checker_id": "same"}

        with mock.patch("pulse_opt.maintain._replay_bundle_nosolver", return_value=(False, "failed")), mock.patch(
            "pulse_opt.maintain.reprove_bundle", mismatched
        ):
            invalid = maintain_cache(cache_dir, tc, apply_reprove=True)
            assert invalid["summary"]["INVALID"] == 1 and "manifest does not match" in invalid["entries"][0]["reason"], invalid
            entry_k2 = cache.lookup(key)
        assert entry_k2 is not None
        assert cache.bundle_for_entry(key, entry_k2) == b_dir

        for name in ("a.ll", "b.ll"):
            ir = b_dir / name
            saved = ir.read_bytes()
            ir.write_bytes(saved + b"\n; altered\n")
            with mock.patch("pulse_opt.maintain.reprove_bundle") as prove:
                assert maintain_cache(cache_dir, tc, apply_reprove=True)["summary"]["INVALID"] == 1
                prove.assert_not_called()
            ir.write_bytes(saved)
        modified = json.loads(index)
        modified["entries"][key]["lhs_ir_sha256"] = "0" * 64
        cache.index_path.write_text(json.dumps(modified))
        assert maintain_cache(cache_dir, tc)["summary"]["INVALID"] == 1
        cache.index_path.write_bytes(index)

        # 2. Corrupt proof.lrat -> maintain --apply classifies REPROVE and heals it
        lrat_p = b_dir / "proof.lrat"
        assert lrat_p.is_file()
        lrat_p.write_text("corrupted lrat\n", encoding="utf-8")
        m2 = maintain_cache(cache_dir, tc, apply_reprove=True)
        assert m2["summary"]["REPROVE"] == 1, f"expected REPROVE=1, got {m2}"
        assert m2["entries"][0]["action_taken"] == "reproved_and_updated"

        # 3. After healing -> back to KEEP
        m3 = maintain_cache(cache_dir, tc)
        assert m3["summary"]["KEEP"] == 1, f"expected KEEP=1 after reprove, got {m3}"

        # 4. Simulate Backend-Undo (a.ll == b.ll, no c_code improvement) -> RETIRE & prune
        cache = ProofCache(cache_dir)
        idx = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
        retired_key = "000000000000000000000001"
        ret_b = cache.bundle_path_for_key(retired_key)
        entry_k = cache.lookup(key)
        assert entry_k is not None
        b_dir = cache.bundle_for_entry(key, entry_k)
        shutil.copytree(b_dir, ret_b)
        # Make a.ll identical to b.ll and re-prove so replay succeeds with identical machine code
        shutil.copyfile(ret_b / "b.ll", ret_b / "a.ll")
        from pulse_opt.reprove import reprove_bundle
        identical = tmp / "identical"
        reprove_bundle(ret_b, identical, tc)
        shutil.copytree(identical, ret_b, dirs_exist_ok=True)
        if not (identical / "proof.lrat").exists():
            (ret_b / "proof.lrat").unlink(missing_ok=True)
        idx["entries"][retired_key] = {
            "fn_name": "already_optimal",
            "width_bytes": 16,
            "evidence": "user-asserted",
            "use_site": "none",
            "candidate": "noop_same",
            "insn_delta": 0,
            "bytes_delta": 0,
            "cache_key": retired_key,
        }
        # Also add an INVALID entry with missing bundle
        bad_key = "000000000000000000000002"
        idx["entries"][bad_key] = {
            "fn_name": "broken_entry",
            "use_site": "none",
            "candidate": "missing",
            "cache_key": bad_key,
        }
        (cache_dir / "index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")

        previous = cache_dir / "retired" / retired_key
        previous.mkdir(parents=True)
        (previous / "marker").touch()
        copytree = shutil.copytree

        def fail_archive(src, dst, *args, **kwargs):
            if previous.parent.resolve() in Path(dst).resolve().parents:
                raise OSError("archive failed")
            return copytree(src, dst, *args, **kwargs)

        with mock.patch("pulse_opt.maintain.shutil.copytree", fail_archive), TestCase().assertRaises(OSError):
            maintain_cache(cache_dir, tc, prune_retired=True)
        assert cache.lookup(retired_key) and ret_b.exists()
        m4 = maintain_cache(cache_dir, tc, prune_retired=True)
        assert m4["summary"]["KEEP"] == 1, f"unexpected summary: {m4}"
        assert m4["summary"]["RETIRE"] == 1, f"unexpected summary: {m4}"
        assert m4["summary"]["INVALID"] == 1, f"unexpected summary: {m4}"
        assert (previous / "marker").exists()
        assert len(list(previous.parent.glob(retired_key + ".gen-*/manifest.json"))) == 1
        idx_after = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
        assert retired_key not in idx_after["entries"]

        # Simulate an older checker identity while retaining valid IR.
        manifest = b_dir / "manifest.json"
        data = json.loads(manifest.read_text())
        data["checker_id"]["pair_checker_sha256"] = "0" * 64
        data.pop("bundle_digest")
        data["bundle_digest"] = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        manifest.write_text(json.dumps(data))
        legacy = maintain_cache(cache_dir, tc, apply_reprove=True)
        assert any(e.get("action_taken") == "needs_rebuild" for e in legacy["entries"]), legacy
        entry_k2 = cache.lookup(key)
        assert entry_k2 is not None
        assert cache.bundle_for_entry(key, entry_k2) == b_dir
        entry = idx_after["entries"][key]
        entry.update(pp_sha256="a" * 64, tv_verified=True, tv_reason="old", perf_verified=True)
        cache.index_path.write_text(json.dumps(idx_after))
        with mock.patch("pulse_opt.maintain._toolchain_fingerprint", return_value="changed-compiler"):
            changed = maintain_cache(cache_dir, tc, apply_reprove=True)
        assert any(e.get("action_taken") == "needs_rebuild" for e in changed["entries"]), changed
        assert cache.lookup(key) == entry and cache.bundle_for_entry(key, entry) == b_dir
    print("OK   maintain          : KEEP -> REPROVE(--apply) -> KEEP, RETIRE(--prune-retired), INVALID all verified")


def main() -> int:
    test_tv_validate_and_build()
    test_guarded_opt()
    test_fuse_scans()
    test_maintain()
    print("PASS test_v05_astra_features: all 4 Astra v0.5 extensions verified end-to-end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
