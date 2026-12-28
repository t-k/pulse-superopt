#!/usr/bin/env python3
"""Regression tests for v2.7 span_opt and rust_frontend fixes.

Covers:
1. `_sanitize_rustc_ll`:
   - Strips `!range` metadata ONLY on `@llvm.cttz.*` / `@llvm.ctlz.*` calls.
   - Negative tests: preserves `!range` on `load`, arbitrary user calls, and comment decoys.
   - Rewrites `@llvm.aarch64.neon.{umaxv,uaddv}.i8.v16i8` (calls & declares) to
     `@llvm.vector.reduce.{umax,add}.v16i8` without duplicate declarations.
   - Materializes `@pulse_opt_target = ... alias ...` into a real definition and rejects cyclic aliases.
2. `_detect_rust_sig` / `_rust_call_expr`:
   - Lifetimes (`fn f<'a>(s: &'a [u8]) -> bool`, multiple lifetimes).
   - Fixed array references (`&[u8; 16]`, length mismatch rejection).
   - Raw pointer (`*const u8`).
   - Rejects `&str` (avoids UB from `from_utf8_unchecked` on arbitrary bytes) and `self` methods cleanly.
   - End-to-end `suggest-rust` for `extern "C"` alias target, lifetime `&'a [u8]`, and `&[u8; 16]`.
3. `span_opt.py`:
   - `_build_scalar_byte_cond` avoids redundant outer parens on single-byte equality (`b == 10U`).
   - `_build_scalar_1loop_ref_c` / `_build_scalar_2loop_ref_c` / `build_span_candidate_c` guard
     1-byte loops with `if (pos < len)` for LLVM 22 `span-synth.py` compatibility.
   - `suggest-span-transform --out` with 0 proofs does not raise `FileNotFoundError`.
   - `_emit_span_ll` failure raises `ValueError` (mapped to CLI exit code 4, no raw Traceback).
   - End-to-end `suggest-span` 1-loop proof succeeds.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
sys.path.insert(0, str(REPO))

from pulse_opt.g1_synth import CandidateSpec  # noqa: E402
from pulse_opt.rust_frontend import (  # noqa: E402
    _detect_rust_sig,
    _rust_call_expr,
    _sanitize_rustc_ll,
)
from pulse_opt.span_opt import (  # noqa: E402
    _build_scalar_1loop_ref_c,
    _build_scalar_2loop_ref_c,
    _build_scalar_byte_cond,
    _emit_span_ll,
    build_span_candidate_c,
    suggest_span_transform,
)
from pulse_opt.toolchain import load_toolchain  # noqa: E402


def test_sanitize_rustc_ll() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-v27-san-") as td:
        tmp = Path(td)

        # 1. Selective !range stripping (positive & negative cases) + NEON reduction rewrite
        ll1 = tmp / "neon_range.ll"
        ll1.write_text(
            "; ModuleID = 'k.cgu.0'\n"
            'source_filename = "k.cgu.0"\n'
            "declare i8 @llvm.aarch64.neon.umaxv.i8.v16i8(<16 x i8>)\n"
            "declare i8 @llvm.aarch64.neon.uaddv.i8.v16i8(<16 x i8>)\n"
            "declare i64 @llvm.cttz.i64(i64, i1 immarg)\n"
            "declare i32 @llvm.ctlz.i32(i32, i1 immarg)\n"
            "declare i8 @user_fn(ptr)\n"
            "define i32 @pulse_opt_target(ptr %p) {\n"
            "start:\n"
            "  %ld = load i8, ptr %p, align 1, !range !0\n"
            "  %u = call i8 @user_fn(ptr %p), !range !0\n"
            "  %decoy = call i8 @user_fn(ptr %p), !range !0 ; @llvm.cttz.i64(\n"
            "  %tz = tail call i64 @llvm.cttz.i64(i64 1, i1 true), !range !1\n"
            "  %lz = call i32 @llvm.ctlz.i32(i32 1, i1 false), !range !2\n"
            "  %lz_narrow = call i32 @llvm.ctlz.i32(i32 1, i1 true), !range !3\n"
            "  %tz_narrow0 = call i32 @llvm.cttz.i32(i32 1, i1 false), !range !4\n"
            "  %tz_unres = call i32 @llvm.cttz.i32(i32 1, i1 true), !range !99\n"
            "  %m = call i8 @llvm.aarch64.neon.umaxv.i8.v16i8(<16 x i8> zeroinitializer)\n"
            "  %s = call i8 @llvm.aarch64.neon.uaddv.i8.v16i8(<16 x i8> zeroinitializer)\n"
            "  ret i32 0\n"
            "}\n"
            "!0 = !{i8 0, i8 2}\n"
            "!1 = !{i64 0, i64 65}\n"
            "!2 = !{i32 0, i32 33}\n"
            "!3 = !{i32 0, i32 8}\n"
            "!4 = !{i32 0, i32 32}\n",
            encoding="utf-8",
        )
        _, _, applied = _sanitize_rustc_ll(ll1)
        out = ll1.read_text(encoding="utf-8")
        assert "strip_cttz_ctlz_range_md" in applied, applied
        assert "rewrite_neon_umaxv" in applied, applied
        assert "rewrite_neon_uaddv" in applied, applied

        # Positive checks
        assert "%tz = tail call i64 @llvm.cttz.i64(i64 1, i1 true)" in out and "!range !1" not in out, out
        assert "%lz = call i32 @llvm.ctlz.i32(i32 1, i1 false)" in out and "!range !2" not in out, out
        assert "declare i8 @llvm.vector.reduce.umax.v16i8(<16 x i8>)" in out, out
        assert "call i8 @llvm.vector.reduce.umax.v16i8(" in out, out
        assert "declare i8 @llvm.vector.reduce.add.v16i8(<16 x i8>)" in out, out
        assert "call i8 @llvm.vector.reduce.add.v16i8(" in out, out
        assert "aarch64.neon.umaxv" not in out and "aarch64.neon.uaddv" not in out, out

        # Negative checks: !range MUST be preserved on load, arbitrary calls, comment decoys,
        # narrower-than-natural cttz/ctlz ranges, and unresolved metadata IDs.
        assert "%ld = load i8, ptr %p, align 1, !range !0" in out, out
        assert "%u = call i8 @user_fn(ptr %p), !range !0" in out, out
        assert "%decoy = call i8 @user_fn(ptr %p), !range !0" in out, out
        assert "%lz_narrow = call i32 @llvm.ctlz.i32(i32 1, i1 true), !range !3" in out, out
        assert "%tz_narrow0 = call i32 @llvm.cttz.i32(i32 1, i1 false), !range !4" in out, out
        assert "%tz_unres = call i32 @llvm.cttz.i32(i32 1, i1 true), !range !99" in out, out

        # 2. Avoid duplicate declare when vector.reduce.umax already declared
        ll_dup = tmp / "dup_decl.ll"
        ll_dup.write_text(
            "declare i8 @llvm.aarch64.neon.umaxv.i8.v16i8(<16 x i8>)\n"
            "declare i8 @llvm.vector.reduce.umax.v16i8(<16 x i8>)\n"
            "define i8 @pulse_opt_target(<16 x i8> %v) {\n"
            "start:\n"
            "  %m = call i8 @llvm.aarch64.neon.umaxv.i8.v16i8(<16 x i8> %v)\n"
            "  ret i8 %m\n"
            "}\n",
            encoding="utf-8",
        )
        _sanitize_rustc_ll(ll_dup)
        dup_out = ll_dup.read_text(encoding="utf-8")
        assert dup_out.count("declare i8 @llvm.vector.reduce.umax.v16i8") == 1, dup_out

        # 3. Alias materialization for MergeFunctions
        ll_alias = tmp / "alias.ll"
        ll_alias.write_text(
            "@pulse_opt_target = unnamed_addr alias i32 (ptr), ptr @ptr_extern\n\n"
            "define noundef i32 @ptr_extern(ptr noundef %p) unnamed_addr {\n"
            "start:\n"
            "  ret i32 0\n"
            "}\n",
            encoding="utf-8",
        )
        _, _, a_applied = _sanitize_rustc_ll(ll_alias)
        alias_out = ll_alias.read_text(encoding="utf-8")
        assert "resolve_target_alias" in a_applied, a_applied
        assert "alias i32 (ptr)" not in alias_out, alias_out
        assert "define noundef i32 @pulse_opt_target(ptr noundef %p)" in alias_out, alias_out
        assert "start:" not in alias_out, alias_out

        # 4. Cyclic alias must fail closed with ValueError
        ll_cyc = tmp / "cyc.ll"
        ll_cyc.write_text(
            "@pulse_opt_target = unnamed_addr alias i32 (ptr), ptr @b\n"
            "@b = unnamed_addr alias i32 (ptr), ptr @pulse_opt_target\n",
            encoding="utf-8",
        )
        try:
            _sanitize_rustc_ll(ll_cyc)
            raise AssertionError("cyclic alias must raise ValueError")
        except ValueError as exc:
            assert "cyclic" in str(exc).lower(), exc

    print("OK   rust_frontend/_sanitize_rustc_ll")


def test_rust_signatures_and_e2e() -> None:
    assert _detect_rust_sig("pub fn f<'a>(s: &'a [u8]) -> bool { false }", "f") == ("slice", "bool")
    assert _detect_rust_sig("pub fn f<'a, 'b>(s: &'a [u8]) -> Option<usize> { None }", "f") == (
        "slice",
        "option_usize",
    )
    assert _detect_rust_sig("pub fn f(s: &[u8; 16]) -> bool { false }", "f", width_bytes=16) == (
        "array_ref",
        "bool",
    )
    assert _detect_rust_sig("pub unsafe extern \"C\" fn f(p: *const u8) -> u32 { 0 }", "f") == ("ptr", "u32")
    array = _rust_call_expr("f", "array_ref", "bool", 16)
    assert "fn(&[::core::primitive::u8; 16]) -> ::core::primitive::bool = super::f;" in array
    assert "if __popt_fn(&*(p as *const [::core::primitive::u8; 16]))" in array
    assert "fn(*const ::core::primitive::u8) -> ::core::primitive::u32 = super::f; __popt_fn(p)" in _rust_call_expr("f", "ptr", "u32", 16)

    for src, fn, msg_hint in [
        ("pub fn f(s: &str) -> bool { false }", "f", "from_utf8_unchecked"),
        ("pub fn f<'a>(s: &'a str) -> bool { false }", "f", "from_utf8_unchecked"),
        ("pub fn f(s: &[u8; 32]) -> bool { false }", "f", "32"),
        ("impl Foo { pub fn f(&mut self) -> bool { false } }", "f", "self"),
    ]:
        try:
            _detect_rust_sig(src, fn, width_bytes=16)
            raise AssertionError(f"expected ValueError for {src}")
        except ValueError as exc:
            assert msg_hint in str(exc), f"missing {msg_hint!r} in {exc!r}"

    # End-to-end suggest-rust using host rustc (extern "C" alias, lifetime, &[u8; 16])
    with tempfile.TemporaryDirectory(prefix="popt-v27-rs-") as td:
        tmp = Path(td)
        rs = tmp / "sigs.rs"
        rs.write_text(
            "#[no_mangle]\n"
            'pub unsafe extern "C" fn ptr_extern(p: *const u8) -> u32 {\n'
            "    let lo = core::ptr::read_unaligned(p as *const u64);\n"
            "    let hi = core::ptr::read_unaligned(p.add(8) as *const u64);\n"
            "    if ((lo | hi) & 0x8080_8080_8080_8080u64) != 0 { 1 } else { 0 }\n"
            "}\n"
            "pub fn life_non_ascii<'a>(s: &'a [u8]) -> bool {\n"
            "    s.iter().any(|&b| b >= 0x80)\n"
            "}\n"
            "pub fn arr_non_ascii(s: &[u8; 16]) -> bool {\n"
            "    s.iter().any(|&b| b >= 0x80)\n"
            "}\n"
            "pub fn str_non_ascii(s: &str) -> bool {\n"
            "    s.bytes().any(|b| b >= 0x80)\n"
            "}\n",
            encoding="utf-8",
        )
        for fn in ("ptr_extern", "life_non_ascii", "arr_non_ascii"):
            r = subprocess.run(
                [sys.executable, str(BIN), "experimental", "suggest-rust", str(rs), "--fn", fn, "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r.returncode == 0, f"suggest-rust {fn} failed: rc={r.returncode}\n{r.stdout}\n{r.stderr}"
            data = json.loads(r.stdout)
            assert data.get("verified_candidates"), f"no verified candidate for {fn}: {data}"
        r_str = subprocess.run(
            [sys.executable, str(BIN), "experimental", "suggest-rust", str(rs), "--fn", "str_non_ascii"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_str.returncode == 4 and "from_utf8_unchecked" in r_str.stderr, (
            f"expected rc=4 clear &str error, got rc={r_str.returncode}: {r_str.stderr}"
        )

    print("OK   rust_frontend/signatures_and_e2e")


def test_span_opt_fixes() -> None:
    # 1. Single-byte condition emits no redundant double parens
    assert _build_scalar_byte_cond({10}) == "b == 10U"
    assert _build_scalar_byte_cond({10, 13}) == "(b == 10U) || (b == 13U)"

    # 2. Generated 1-loop & 2-loop templates guard 1B loop entry with `if (pos < len)`
    s1 = _build_scalar_1loop_ref_c(0, {10})
    s2 = _build_scalar_2loop_ref_c(0, {10}, width_bytes=16)
    dummy_cand = CandidateSpec(
        name="dummy",
        template="dummy",
        reduction="any_true",
        c_code="static inline uint32_t pulse_opt_cand(const uint8_t *p) { return p[0] == 10U; }",
    )
    sc = build_span_candidate_c(dummy_cand, 0, {10}, width_bytes=16)
    for label, code in (("1loop", s1), ("2loop", s2), ("cand", sc)):
        assert "if (pos < len)" in code and "do {" in code, f"missing guarded do-while in {label}:\n{code}"
        assert "if ((b == 10U))" not in code, f"double-paren equality in {label}:\n{code}"

    # 3. suggest-span-transform --out with 0 verified candidates does NOT raise FileNotFoundError
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-v27-span-") as td:
        tmp = Path(td)
        sep_fail = tmp / "sep_fail.h"
        sep_fail.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline void xf_bad(const uint8_t *in, uint8_t *out, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) {\n"
            "    uint8_t c = in[i];\n"
            "    out[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32U) : c;\n"
            "  }\n"
            "  if (len == 32U && in[0] == 'A' && in[16] == 'B') out[0] = 99U;\n"
            "}\n",
            encoding="utf-8",
        )
        out_d = tmp / "xf_out"
        res = suggest_span_transform(sep_fail, "xf_bad", tc, width_bytes=16, out_dir=out_d, force=True)
        assert res["verdict"] == "UNPROVED"
        assert (out_d / "result.json").is_file(), "result.json must be written even when 0 candidates verified"

        # 4. _emit_span_ll raises ValueError (not raw CalledProcessError) on compiler failure
        src_h = tmp / "bad.h"
        src_h.write_text("#include <missing_nonexistent_header_xyz.h>\n", encoding="utf-8")
        try:
            _emit_span_ll(src_h, "missing_fn", tmp / "bad.ll", tc)
            raise AssertionError("_emit_span_ll must raise ValueError on compile error")
        except ValueError as exc:
            assert "cannot verify target symbol missing_fn" in str(exc) and "missing_nonexistent_header_xyz.h" in str(exc), exc

        # Simulated missing cross-target libc header error message
        fake_proc = subprocess.CompletedProcess(
            args=["clang"],
            returncode=1,
            stdout="",
            stderr="/usr/include/features.h: fatal error: 'bits/libc-header-start.h' file not found\n",
        )
        ok_h = tmp / "ok.h"
        ok_h.write_text(
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "static inline bool ok_fn(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return false;\n"
            "  return true;\n"
            "}\n",
            encoding="utf-8",
        )
        real_run = subprocess.run

        def missing_headers(cmd, **kwargs):
            if "-emit-llvm" in cmd:
                return fake_proc
            return real_run(cmd, **kwargs)

        with mock.patch("pulse_opt.span_opt.subprocess.run", side_effect=missing_headers):
            try:
                _emit_span_ll(ok_h, "ok_fn", tmp / "ok.ll", tc)
                raise AssertionError("_emit_span_ll must raise ValueError on missing cross headers")
            except ValueError as exc:
                assert "cross-target headers missing" in str(exc), exc

        # 5. End-to-end CLI returns rc=4 (no raw Traceback) when compile/cross-compile fails
        r_err = subprocess.run(
            [sys.executable, str(BIN), "suggest-span", str(src_h), "--fn", "missing_fn"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_err.returncode == 4 and "Traceback" not in r_err.stderr, (
            f"expected rc=4 without traceback on compile failure, got rc={r_err.returncode}: {r_err.stderr}"
        )
        # Also verify _emit_span_ll cross-compile ValueError maps to rc=4 via cmd_suggest_span
        import argparse
        import io
        from contextlib import redirect_stderr
        from pulse_opt import cli as popt_cli

        fake_args = argparse.Namespace(
            source=str(ok_h),
            fn="ok_fn",
            cpu=None,
            include=[],
            pgs_cert=None,
            pgs_key_file=None,
            out=None,
            max_verify=1,
            force=False,
            bytes=16,
            json=False,
        )
        err_buf = io.StringIO()
        with (
            mock.patch.object(popt_cli, "load_toolchain", return_value=tc),
            mock.patch("pulse_opt.span_opt.subprocess.run", side_effect=missing_headers),
            mock.patch("pulse_opt.span_opt.extract_span_loop_truth_table", return_value=(1, set(range(0x80, 0x100)))),
            redirect_stderr(err_buf),
        ):
            rc_cross = popt_cli.cmd_suggest_span(fake_args)
        assert rc_cross == 4 and "cross-target headers missing" in err_buf.getvalue() and "Traceback" not in err_buf.getvalue(), (
            f"expected rc=4 cross-target error, got rc={rc_cross}: {err_buf.getvalue()}"
        )

        # 6. End-to-end 1-loop suggest-span proof succeeds (explicitly using tc.clang / LLVM 22)
        out_sp = tmp / "sp_out"
        r_sp = subprocess.run(
            [
                sys.executable, str(BIN), "suggest-span", str(ok_h),
                "--fn", "ok_fn", "--max-verify", "1", "--out", str(out_sp), "--json",
            ],
            env={**os.environ, "PEQUIV_CC": str(tc.clang)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_sp.returncode == 0, f"suggest-span failed: rc={r_sp.returncode}\n{r_sp.stdout}\n{r_sp.stderr}"
        d_sp = json.loads(r_sp.stdout)
        assert len(d_sp["verified_candidates"]) == 1, d_sp

        # 7. Non-bool integer return values (including `int` with 1/2, `size_t` with `i + 1`, and `int` with 0/1)
        #    MUST be rejected at compile time by _Generic(_Bool) with rc=4.
        nonbool_h = tmp / "nonbool.h"
        nonbool_h.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline int ret_12(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return i == 0 ? 1 : 2;\n"
            "  return 0;\n"
            "}\n"
            "static inline size_t ret_i_plus_1(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return i + 1;\n"
            "  return 0;\n"
            "}\n"
            "static inline int ret_01_int(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        for bad_fn in ("ret_12", "ret_i_plus_1", "ret_01_int"):
            r_nb = subprocess.run(
                [sys.executable, str(BIN), "suggest-span", str(nonbool_h), "--fn", bad_fn],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_nb.returncode == 4 and "bool-returning" in r_nb.stderr and "Traceback" not in r_nb.stderr, (
                f"expected rc=4 bool-only rejection for {bad_fn}, got rc={r_nb.returncode}: {r_nb.stderr}"
            )

        def timeout_target_check(cmd, **kwargs):
            if "-ast-dump=json" in cmd:
                raise subprocess.TimeoutExpired("clang", 30)
            return real_run(cmd, **kwargs)

        for command in (popt_cli.cmd_suggest_span_index, popt_cli.cmd_suggest_span_transform, popt_cli.cmd_suggest_span_count):
            err_buf = io.StringIO()
            with (
                mock.patch.object(popt_cli, "load_toolchain", return_value=tc),
                mock.patch("pulse_opt.ir_pipeline.subprocess.run", side_effect=timeout_target_check),
                redirect_stderr(err_buf),
            ):
                assert command(fake_args) == 4
            assert "cannot verify target symbol ok_fn" in err_buf.getvalue() and "Traceback" not in err_buf.getvalue(), err_buf.getvalue()

        # 8. _emit_span_ll prepends head feature-test macros before standard headers and rejects non-bool
        posix_h = tmp / "posix_span.h"
        posix_h.write_text(
            "#define _POSIX_C_SOURCE 200809L\n"
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n"
            "static inline bool posix_non_ascii(const uint8_t *p, size_t cap) {\n"
            "  size_t n = strnlen((const char *)p, cap);\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return true;\n"
            "  return false;\n"
            "}\n"
            "#define _GNU_SOURCE 1\n",
            encoding="utf-8",
        )
        captured_srcs: list[str] = []
        real_run = subprocess.run

        def _spy_run(cmd, *args, **kwargs):
            if "-fsyntax-only" in cmd and (cmd[-1] == "-" or "-ast-dump=json" in cmd):
                return real_run(cmd, *args, **kwargs)
            assert kwargs.get("input") is None
            wrapper = next(Path(arg) for arg in cmd if Path(arg).name == "probe.c")
            assert [cmd[i+1] for i, arg in enumerate(cmd) if arg == "-include"] == [str(posix_h.resolve())]
            assert cmd.index("-include") < cmd.index(str(wrapper))
            assert "-emit-llvm" in cmd
            captured_srcs.append(wrapper.read_text())
            return real_run(cmd, *args, **kwargs)

        with mock.patch("pulse_opt.span_opt.subprocess.run", side_effect=_spy_run):
            _emit_span_ll(posix_h, "posix_non_ascii", tmp / "posix.ll", tc)
        assert len(captured_srcs) == 2 and captured_srcs[0] == captured_srcs[1]
        emitted_src = captured_srcs[0]
        assert "#include <stdbool.h>" in emitted_src and "posix_non_ascii(p, n)" in emitted_src
        assert "_POSIX_C_SOURCE" not in emitted_src and "_GNU_SOURCE" not in emitted_src
        assert "!= 0" not in emitted_src.split("pequiv_entry", 1)[1], emitted_src

        # 9. Conditional feature-test macro (#ifdef ENABLE_GNU / #define _GNU_SOURCE 1 / #endif)
        #    MUST NOT be hoisted unconditionally, and a span function branching on `#ifndef _GNU_SOURCE`
        #    MUST NOT be falsely VERIFIED.
        from pulse_opt.repo_scan import _extract_feature_test_macros
        from pulse_opt.span_opt import _extract_head_ftm_block, suggest_span_loop

        cond_gnu_h = tmp / "cond_gnu_span.h"
        cond_gnu_text = (
            "#ifdef ENABLE_GNU\n"
            "#define _GNU_SOURCE 1\n"
            "#endif\n"
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "static inline bool cond_gnu_non_ascii(const uint8_t *p, size_t n) {\n"
            "#ifndef _GNU_SOURCE\n"
            "  if (n == 7) return false;\n"
            "#endif\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return false;\n"
            "  return true;\n"
            "}\n"
        )
        cond_gnu_h.write_text(cond_gnu_text, encoding="utf-8")
        assert _extract_feature_test_macros(cond_gnu_text) == [], (
            f"conditional _GNU_SOURCE must not be extracted: {_extract_feature_test_macros(cond_gnu_text)}"
        )
        assert _extract_head_ftm_block(cond_gnu_text, "cond_gnu_non_ascii") == ""
        cond_res = suggest_span_loop(cond_gnu_h, "cond_gnu_non_ascii", tc, max_verify=1)
        assert cond_res["verified_candidates"] == [], (
            f"conditional _GNU_SOURCE must not yield a false VERIFIED span proof: {cond_res}"
        )

        # 10. Round-4 P0: `#ifndef _GNU_SOURCE / #define SPECIAL_CASE 1 / #endif` BEFORE `#define _GNU_SOURCE 1`
        #     must preserve exact source macro evaluation order in `_emit_span_ll` (no premature FTM hoisting).
        order_gnu_h = tmp / "order_gnu_span.h"
        order_gnu_h.write_text(
            "#ifndef _GNU_SOURCE\n"
            "#define SPECIAL_CASE 1\n"
            "#endif\n"
            "#define _GNU_SOURCE 1\n"
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "static inline bool order_gnu_non_ascii(const uint8_t *p, size_t n) {\n"
            "#ifdef SPECIAL_CASE\n"
            "  if (n == 7) return false;\n"
            "#endif\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return false;\n"
            "  return true;\n"
            "}\n",
            encoding="utf-8",
        )
        order_res = suggest_span_loop(order_gnu_h, "order_gnu_non_ascii", tc, max_verify=1)
        assert order_res["verified_candidates"] == [], (
            f"pre-define #ifndef _GNU_SOURCE order must not yield a false VERIFIED span proof: {order_res}"
        )

    print("OK   span_opt/fixes")


def test_source_changed_before_publication() -> None:
    import hashlib
    from unittest import TestCase
    from pulse_opt.assurance import verify_original_lhs_binding
    from pulse_opt.outbuf_opt import suggest_transform
    from pulse_opt.rust_frontend import suggest_rust_kernel
    from pulse_opt.span_opt import suggest_span_loop

    tc = load_toolchain()
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "proof"
        for filename, code, suggest, args in (
            ("scan.rs", "fn f(s: &[u8]) -> bool { s.iter().any(|&b| b >= 128) }", suggest_rust_kernel, (tc,)),
            ("scan.c", "#include <stddef.h>\n#include <stdint.h>\n"
             "static inline _Bool f(const uint8_t *p, size_t n) {"
             "for (size_t i = 0; i < n; i++) if (p[i] >= 128) return 0; return 1; }", suggest_span_loop, (tc,)),
            ("transform.c", "#include <stdint.h>\n"
             "static inline void f(const uint8_t *p, uint8_t *q) {"
             "for (int i = 0; i < 16; ++i) q[i] = p[i] ^ 32; }", suggest_transform, (16, tc)),
        ):
            src = Path(directory) / filename
            src.write_text(code)

            def edit_then_bind(*params, **kwargs):
                src.write_text(code + "\n")
                binding = verify_original_lhs_binding(*params, **kwargs)
                if kwargs.get("source_path"):
                    assert binding["source_sha256"] == hashlib.sha256(code.encode()).hexdigest()
                return binding

            from typing import Any, cast
            suggest_fn = cast(Any, suggest)
            with (
                mock.patch.dict(os.environ, {"PEQUIV_CC": str(tc.clang)}),
                mock.patch("pulse_opt.assurance.verify_original_lhs_binding", side_effect=edit_then_bind),
            ):
                try:
                    res = suggest_fn(src, "f", *args, out_dir=out)
                except RuntimeError as exc:
                    assert "source changed" in str(exc), f"{filename}: {exc}"
                else:
                    raise AssertionError(f"{filename} did not raise RuntimeError: {res}")
            assert not out.exists(), filename

            if src.suffix == ".rs":
                module = src.with_name("params.rs")
                src.write_text(f'#[path="{module}"] mod params;\n' + code.replace("128", "params::LIMIT"))

                def change_module(*params, **kwargs):
                    module.write_text("pub const LIMIT: u8 = 127;")
                    return verify_original_lhs_binding(*params, **kwargs)

                for dest in (None, out):
                    module.write_text("pub const LIMIT: u8 = 128;")
                    with mock.patch("pulse_opt.assurance.verify_original_lhs_binding", side_effect=change_module):
                        with TestCase().assertRaisesRegex(RuntimeError, "dependency changed"):
                            suggest_fn(src, "f", *args, out_dir=dest)
                    assert not out.exists()
            if src.suffix == ".c":
                for prefix in ("const char *stamp = __DATE__;", "#define JOIN(a,b) a##b\n"
                               "#if JOIN(__INCLUDE_,LEVEL__)\nint included;\n#endif"):
                    src.write_text(prefix + "\n" + code)
                    with TestCase().assertRaisesRegex(ValueError, "__DATE__|context"):
                        suggest_fn(src, "f", *args, out_dir=out)
                dep = src.with_suffix(".h")
                dep.write_text("#define VERSION 1\n")
                src.write_text(f'#include "{dep.name}"\n' + code)

                def edit_header(*params, **kwargs):
                    dep.write_text("#define VERSION 2\n")
                    return verify_original_lhs_binding(*params, **kwargs)

                with (
                    mock.patch.dict(os.environ, {"PEQUIV_CC": str(tc.clang)}),
                    mock.patch("pulse_opt.assurance.verify_original_lhs_binding", side_effect=edit_header),
                ):
                    with TestCase().assertRaisesRegex(RuntimeError, "dependency changed"):
                        suggest_fn(src, "f", *args, out_dir=out)
                assert not out.exists(), filename


def test_rust_proof_inputs() -> None:
    from pulse_opt import rust_frontend as rust
    from unittest import TestCase

    checks = TestCase()
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "f.rs"
        tc = load_toolchain(cpu_override="x86-64-v3")
        for name in ("line", "column", "file", "module_path", "include", "include_str", "include_bytes", "env", "option_env"):
            src.write_text(f"pub fn f(s: &[u8]) -> bool {{ let _ = {name} /* gap */ !(); true }}")
            with checks.assertRaisesRegex(ValueError, name):
                rust.suggest_rust_kernel(src, "f", tc)
        for token in ("std::panic::Location /* gap */ ::caller().file()", "track_caller", "CARGO_MANIFEST_DIR", "OUT_DIR"):
            src.write_text(f"pub fn f(s: &[u8]) -> bool {{ let _ = {token}; true }}")
            with checks.assertRaisesRegex(ValueError, "location-dependent"):
                rust.suggest_rust_kernel(src, "f", tc)
        src.write_text("type usize = i64; fn f(_: &[u8]) -> Option<usize> { Some(-4294967296i64) }")
        with checks.assertRaisesRegex(ValueError, "overlap"):
            rust.suggest_rust_kernel(src, "f", tc, out_dir=src.parent, force=True)
        with checks.assertRaisesRegex(ValueError, "failed to compile Rust probe"):
            rust.suggest_rust_kernel(src, "f", tc)
        src.write_text("type Option<T> = ::core::option::Option<<T as Item>::Value>; "
                       "trait Item { type Value; } impl Item for usize { type Value = i64; } "
                       "fn f(_: &[u8]) -> Option<usize> { Some(-4294967296i64) }")
        with checks.assertRaisesRegex(ValueError, "mismatched types"):
            rust.suggest_rust_kernel(src, "f", tc)
        expr = _rust_call_expr("f", "slice", "option_usize", 16)
        assert "::core::option::Option::Some" in expr
        flags = rust._rust_target_flags("rustc", tc)
        assert flags[flags.index("--target") + 1].startswith("x86_64-")
        assert "target-cpu=x86-64-v3" in flags
        with checks.assertRaisesRegex(ValueError, "CPU"):
            rust._rust_target_flags("rustc", load_toolchain(cpu_override="x86-invalid"))
        for triple in ("", 'target triple = "arm64-apple-macosx14.0"'):
            src.write_text(triple)
            with checks.assertRaisesRegex(ValueError, "triple"):
                rust._check_rust_triple(src, tc.arch)
        rust._check_rust_triple(src, "aarch64")

        out = src.parent / "external modules"
        out.mkdir()
        module = out / "params.rs"
        module.write_text("pub const LIMIT: u8 = 128;")
        for condition in ("", '#[cfg(panic = "abort")]'):
            src.write_text(f'{condition} #[path="{module}"] mod params; pub fn f(s: &[u8]) -> bool {{ s.iter().any(|&b| b >= 128) }}')
            with checks.assertRaisesRegex(ValueError, "overlap"):
                rust.suggest_rust_kernel(src, "f", load_toolchain(), out_dir=out, force=True)
            assert module.is_file()

        original = ('macro_rules! loc { ($m:ident) => { $m!() } } '
                    f'const _: () = assert!(loc!(file).len() == {len(bytes(src))}); '
                    "mod core {} pub fn f(s: &[u8]) -> bool { s.iter().any(|&b| b >= 128) }")
        src.write_text(original)
        run = rust._run_bounded
        emitted = []

        def check_compile(cmd, **kwargs):
            if "-o" in cmd:
                source = Path(cmd[-3])
                assert source.name == src.name
                assert f"--remap-path-prefix={source.parent}={src.parent}" in cmd
                assert "__popt_fn(::core::slice::from_raw_parts" in source.read_text()
            if "--emit=llvm-ir" in cmd:
                emitted.append(Path(cmd[-3]).name)
                assert cmd[1:1 + len(flags)] == flags
                if emitted[-1] == src.name:
                    assert Path(cmd[-3]).read_text().startswith(original)
                    return subprocess.CompletedProcess(cmd, 1, "", "target unavailable")
            res = run(cmd, **kwargs)
            dep_arg = next((a for a in cmd if a.startswith("--emit=dep-info=")), None)
            if dep_arg and res.returncode != 0 and "E0463" in res.stderr:
                from types import SimpleNamespace
                Path(dep_arg.split("=", 2)[2]).write_text(f"out: {cmd[-1]}\n", encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="", timed_out=False)
            return res

        with mock.patch.object(rust, "_run_bounded", side_effect=check_compile):
            with checks.assertRaisesRegex(RuntimeError, "target unavailable"):
                rust.suggest_rust_kernel(src, "f", tc)
        assert emitted == [src.name]


def main() -> int:
    test_rust_proof_inputs()
    test_source_changed_before_publication()
    test_sanitize_rustc_ll()
    test_rust_signatures_and_e2e()
    test_span_opt_fixes()
    print("PASS test_v27_span_rust: all v2.7 span_opt and rust_frontend regression tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
