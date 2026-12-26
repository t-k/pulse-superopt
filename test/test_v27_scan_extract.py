#!/usr/bin/env python3
"""Regression tests for W2 fixes: scan (POSIX, typedef, bool reduction, C++, Rust, perf, output) & extract-kernel."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BIN = ROOT / "bin" / "pulse-opt"

from pulse_opt.cargo_subcommand import main as cargo_main
from pulse_opt.kernel_workflow import extract_standalone_kernel
from pulse_opt.repo_scan import format_scan_text, scan_repository


def test_posix_c_source_strnlen() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-v27-posix-") as td:
        tmp = Path(td)
        src = tmp / "posix_scan.c"
        src.write_text(
            "#define _POSIX_C_SOURCE 200809L\n"
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            "#include <string.h>\n"
            "bool has_non_ascii_posix(const char *p, size_t cap) {\n"
            "  size_t n = strnlen(p, cap);\n"
            "  for (size_t i = 0; i < n; i++) {\n"
            "    if ((unsigned char)p[i] >= 0x80U) return true;\n"
            "  }\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        res = scan_repository(tmp, min_score=0, use_ast=True, verify_compile=True)
        names = {f["fn_name"]: f for f in res["findings"]}
        assert "has_non_ascii_posix" in names, f"missing POSIX/strnlen function: {res}"
        assert names["has_non_ascii_posix"]["compile_verified"] is True
        print("OK   scan/posix        : _POSIX_C_SOURCE + strnlen detected and compile-verified")


def test_typedef_byte_ptr_and_bool_reduction() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-v27-typedef-") as td:
        tmp = Path(td)
        hdr = tmp / "typedef_scans.h"
        hdr.write_text(
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            "typedef char my_c;\n"
            "typedef unsigned char MD_CHAR;\n"
            "typedef unsigned int MD_SIZE;\n"
            "static inline size_t td_find_delim(const my_c *p, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) {\n"
            "    if (p[i] == '\\r' || p[i] == '\\n' || p[i] == '\\t') return i;\n"
            "  }\n"
            "  return len;\n"
            "}\n"
            "static inline int is_delim_fixed(const MD_CHAR *p) {\n"
            "  for (int i = 0; i < 16; i++) {\n"
            "    if (p[i] == '\\r' || p[i] == '\\n' || p[i] == ':') return 1;\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
            "static inline int is_delim_span(const MD_CHAR *p, MD_SIZE len) {\n"
            "  for (MD_SIZE i = 0; i < len; i++) {\n"
            "    if (p[i] == '\\r' || p[i] == '\\n' || p[i] == ':') return 1;\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
            "static inline int is_delim_span64(const MD_CHAR *p, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) {\n"
            "    if (p[i] == '\\r' || p[i] == '\\n' || p[i] == ':') return 1;\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
            "static inline bool is_delim_span_bool(const MD_CHAR *p, size_t len) {\n"
            "  size_t pos = 0U;\n"
            "  while (len - pos >= 16U) {\n"
            "    for (size_t k = 0U; k < 16U; k++) {\n"
            "      if ((uint8_t)p[pos + k] >= 0x80U) return true;\n"
            "    }\n"
            "    pos += 16U;\n"
            "  }\n"
            "  while (pos < len) {\n"
            "    if ((uint8_t)p[pos] >= 0x80U) return true;\n"
            "    pos++;\n"
            "  }\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        res = scan_repository(tmp, min_score=0, use_ast=True, verify_compile=True)
        names = {f["fn_name"]: f for f in res["findings"]}
        assert "td_find_delim" in names, f"missing typedef my_c* fn: {res}"
        assert names["td_find_delim"]["signature_kind"] == "span_index", names["td_find_delim"]
        assert "is_delim_fixed" in names, f"missing MD_CHAR* fixed fn: {res}"
        assert "--reduction" in names["is_delim_fixed"]["recommended_argv"], names["is_delim_fixed"]
        red_idx = names["is_delim_fixed"]["recommended_argv"].index("--reduction") + 1
        assert names["is_delim_fixed"]["recommended_argv"][red_idx] != "first", (
            f"0/1 predicate must not recommend --reduction first: {names['is_delim_fixed']}"
        )
        # Non-bool 0/1 predicates (int return) MUST require bool wrapper extraction and MUST NOT
        # directly recommend a failing `pulse-opt suggest-span` command.
        for nonbool_fn in ("is_delim_span", "is_delim_span64"):
            assert nonbool_fn in names, f"missing {nonbool_fn}: {res}"
            f_nb = names[nonbool_fn]
            assert f_nb["signature_kind"] == "span_bool", f_nb
            assert f_nb["extraction_needed"] is True, f"non-bool span predicate must set extraction_needed=True: {f_nb}"
            assert f_nb["recommended_argv"] == [] and f_nb["recommended_cmd"] == "", (
                f"non-bool span predicate must not directly recommend failing suggest-span: {f_nb}"
            )
            assert "bool" in f_nb["note"], f"missing bool wrapper note for {nonbool_fn}: {f_nb}"

        # bool-returning 2-arg span function recommends `suggest-span` and proves end-to-end (rc=0).
        assert "is_delim_span_bool" in names, f"missing is_delim_span_bool: {res}"
        f_bool = names["is_delim_span_bool"]
        assert f_bool["signature_kind"] == "span_bool", f_bool
        assert f_bool["extraction_needed"] is False, f_bool
        cmd_argv_bool = f_bool["recommended_argv"]
        assert cmd_argv_bool[:2] == ["pulse-opt", "suggest-span"], cmd_argv_bool
        r_span_bool = subprocess.run(
            [sys.executable, str(BIN), *cmd_argv_bool[1:], "--json"],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_span_bool.returncode == 0, (
            f"recommended command for is_delim_span_bool failed: rc={r_span_bool.returncode}\n"
            f"{r_span_bool.stdout}\n{r_span_bool.stderr}"
        )
        span_data_bool = json.loads(r_span_bool.stdout)
        assert span_data_bool.get("verified_candidates"), span_data_bool
        print("OK   scan/typedef+bool : typedef byte ptrs resolved, non-bool span requires bool wrapper, is_delim_span_bool verified")


def test_cpp_extensions_header_and_extraction_flag() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-v27-cpp-") as td:
        tmp = Path(td)
        # `.h` header containing C++ syntax and `const char *`
        (tmp / "cpp_hdr.h").write_text(
            "#pragma once\n"
            "#include <cstddef>\n"
            "#include <cctype>\n"
            "namespace ns {\n"
            "struct Scanner {\n"
            "  bool has_ctrl(const char *s, size_t n) const {\n"
            "    for (size_t i = 0; i < n; i++) if ((unsigned char)s[i] < 0x20U) return true;\n"
            "    return false;\n"
            "  }\n"
            "  static inline bool static_has_non_ascii(const char *s, size_t n) {\n"
            "    for (size_t i = 0; i < n; i++) if ((unsigned char)s[i] >= 0x80U) return true;\n"
            "    return false;\n"
            "  }\n"
            "};\n"
            "template <typename T>\n"
            "inline bool tmpl_has_zero(const char *s, size_t n) {\n"
            "  (void)sizeof(T);\n"
            "  for (size_t i = 0; i < n; i++) if (s[i] == 0) return true;\n"
            "  return false;\n"
            "}\n"
            "}\n",
            encoding="utf-8",
        )
        # `.cxx` extension
        (tmp / "util.cxx").write_text(
            "#include <cstddef>\n"
            "bool cxx_has_non_ascii(const char *s, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if ((unsigned char)s[i] >= 0x80U) return true;\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        res = scan_repository(tmp, min_score=0, use_ast=True, verify_compile=True)
        names = {f["fn_name"]: f for f in res["findings"]}
        assert "cxx_has_non_ascii" in names, f"missing .cxx fn: {res}"
        assert "ns::Scanner::has_ctrl" in names, f"missing C++ method: {res}"
        assert "ns::Scanner::static_has_non_ascii" in names, f"missing C++ static method: {res}"
        assert "ns::tmpl_has_zero" in names, f"missing C++ template: {res}"
        for k in ("cxx_has_non_ascii", "ns::Scanner::static_has_non_ascii"):
            f = names[k]
            assert f["extraction_needed"] is True, f"C++ fn must set extraction_needed=True: {f}"
            assert f["recommended_argv"][1] == "extract-kernel", f"C++ fn must not suggest C suggest*: {f}"
        for k in ("ns::Scanner::has_ctrl", "ns::tmpl_has_zero"):
            f = names[k]
            assert f["extraction_needed"] is True, f"non-callable C++ decl must set extraction_needed=True: {f}"
            assert f["compile_verified"] is False, f"non-callable C++ decl must be compile_verified=False: {f}"
            assert f["recommended_argv"] == [] and f["recommended_cmd"] == "", (
                f"non-callable C++ decl must leave recommended cmd empty: {f}"
            )
        print("OK   scan/cpp          : .h/.cxx C++ classes, methods, templates detected with extraction_needed=True")


def test_prefilter_perf_include_only_huge_header() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-v27-perf-") as td:
        tmp = Path(td)
        # Create a large header with thousands of typedefs/declarations to mimic heavy system/library headers.
        big_lines = ["#include <stdint.h>\n"]
        for i in range(4000):
            big_lines.append(f"typedef struct _big_s_{i} {{ int a{i}; int b{i}; }} big_s_{i}_t;\n")
        (tmp / "huge.h").write_text("".join(big_lines), encoding="utf-8")
        # 10 tiny 5-line test files with no loops/non-main functions.
        for i in range(10):
            (tmp / f"t{i}.c").write_text(
                '#include "huge.h"\n'
                "#include <stdio.h>\n"
                "int main(void) {\n"
                "  char buf[4] = {0};\n"
                "  return buf[0];\n"
                "}\n",
                encoding="utf-8",
            )
        t0 = time.monotonic()
        res = scan_repository(tmp, min_score=0, use_ast=True, verify_compile=True)
        elapsed = time.monotonic() - t0
        assert res["files_scanned"] == 11, res
        assert res["total_matches"] == 0, res
        assert elapsed < 3.0, f"include-only scan took too long: {elapsed:.2f}s"
        print(f"OK   scan/perf         : 10 include-only files + huge header scanned in {elapsed:.3f}s")


def test_rust_filters_chars_and_cargo_subcommand() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-v27-rust-") as td:
        tmp = Path(td)
        (tmp / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
        src_dir = tmp / "src"
        src_dir.mkdir()
        (src_dir / "lib.rs").write_text(
            "pub fn ok_ascii(s: &[u8]) -> bool {\n"
            "    s.iter().any(|&b| b >= 0x80)\n"
            "}\n"
            "pub fn ok_arr16(s: &[u8; 16]) -> bool {\n"
            "    s.iter().any(|&b| b >= 0x80)\n"
            "}\n"
            "pub fn chars_all_ascii(s: &str) -> bool {\n"
            "    s.chars().all(|c| c.is_ascii())\n"
            "}\n"
            "pub fn ret_string(s: &[u8]) -> String {\n"
            "    s.iter().map(|&b| b as char).fold(String::new(), |mut acc, c| { acc.push(c); acc })\n"
            "}\n"
            "pub fn ret_result(s: &[u8]) -> Result<usize, ()> {\n"
            "    s.iter().position(|&b| b == b'\\n').ok_or(())\n"
            "}\n"
            "pub fn generic_scan<T>(s: &[u8]) -> bool {\n"
            "    let _ = core::mem::size_of::<T>();\n"
            "    s.iter().any(|&b| b >= 0x80)\n"
            "}\n"
            "impl Foo {\n"
            "    pub fn method_scan(&self, s: &[u8]) -> bool {\n"
            "        s.iter().any(|&b| b >= 0x80)\n"
            "    }\n"
            "}\n"
            "#[test]\n"
            "fn test_only_scan() {\n"
            "    let s: &[u8] = b\"abc\";\n"
            "    assert!(s.iter().all(|&b| b < 0x80));\n"
            "}\n",
            encoding="utf-8",
        )
        res = scan_repository(tmp, lang="rust", min_score=0)
        names = {f["fn_name"]: f for f in res["findings"]}
        assert "ok_ascii" in names, names
        assert names["ok_ascii"]["extraction_needed"] is False
        assert "experimental suggest-rust" in names["ok_ascii"]["recommended_cmd"], names["ok_ascii"]
        assert "ok_arr16" in names, f"&[u8; 16] Rust function must be detected: {names}"
        assert names["ok_arr16"]["extraction_needed"] is False
        assert "experimental suggest-rust" in names["ok_arr16"]["recommended_cmd"], names["ok_arr16"]
        assert "chars_all_ascii" in names, f".chars().all must be detected: {names}"
        assert "chars_iter" in names["chars_all_ascii"]["signals"]
        assert names["chars_all_ascii"]["extraction_needed"] is True
        assert "suggest-rust" not in names["chars_all_ascii"]["recommended_cmd"]
        for bad in ("ret_string", "ret_result", "generic_scan", "method_scan"):
            assert bad in names, f"missing {bad}: {names}"
            assert names[bad]["extraction_needed"] is True, names[bad]
            assert "suggest-rust" not in names[bad]["recommended_cmd"], f"must not suggest-rust for {bad}: {names[bad]}"
        assert "test_only_scan" not in names, f"#[test] must be excluded: {names}"
        assert res["filtered_reasons"], "expected filtered_reasons for excluded/unsupported Rust functions"

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cargo_main(["pulse-opt", "scan", "--manifest-path", str(tmp / "Cargo.toml"), "--min-score", "0"])
        assert rc == 0
        out = buf.getvalue()
        assert "None:" not in out and " None " not in out and "(None)" not in out, f"None leaked in output:\n{out}"
        assert "src/lib.rs" in out and "ok_ascii" in out, out
        assert "experimental suggest-rust" in out, out
        print("OK   scan/rust+cargo   : return/method/generic/#[test] filtered, .chars().all found, cargo output fixed")


def test_format_scan_text_min_score_zero_and_details() -> None:
    res = {
        "target": "/tmp/empty",
        "cwd": "/tmp/empty",
        "min_score": 0,
        "ast_enabled": True,
        "compile_check_enabled": True,
        "files_scanned": 2,
        "skipped_files": 0,
        "ast_failed_files": 1,
        "ast_failed_details": [{"path": "broken.c", "error": "fatal error: missing.h file not found"}],
        "compile_checked": 1,
        "filtered_uncompilable": 1,
        "filtered_reasons": [{"path": "bad.c", "fn_name": "foo", "reason": "undeclared identifier 'bar'"}],
        "total_matches": 0,
        "findings": [],
    }
    txt = format_scan_text(res)
    assert "--min-score 20" not in txt, f"must not suggest --min-score 20 when min_score=0:\n{txt}"
    assert "broken.c" in txt and "missing.h" in txt, txt
    assert "bad.c:foo" in txt and "undeclared identifier" in txt, txt
    print("OK   scan/format       : min_score=0 hides --min-score 20 hint; ast_failed/filtered reasons displayed")


def test_extract_kernel_macro_qualifiers_preamble_and_validation() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-v27-extract-") as td:
        tmp = Path(td)
        # 1. Macro-qualified function with `#if` conditional macro + typedefs + extra `#include`
        hdr = tmp / "utf8_like.h"
        hdr.write_text(
            "#ifndef UTF8_LIKE_H_INCLUDED\n"
            "#define UTF8_LIKE_H_INCLUDED\n"
            "#include <stdlib.h>\n"
            "#if defined(_MSC_VER)\n"
            "typedef signed char utf8_int8_t;\n"
            "#else\n"
            "typedef char utf8_int8_t;\n"
            "#endif\n"
            "typedef size_t my_size_t;\n"
            "#if defined(__cplusplus) && __cplusplus >= 201402L\n"
            "#define utf8_constexpr14_impl constexpr\n"
            "#else\n"
            "#define utf8_constexpr14_impl\n"
            "#endif\n"
            "utf8_constexpr14_impl my_size_t my_utf8len(const utf8_int8_t *str, my_size_t max_len) {\n"
            "  my_size_t length = 0;\n"
            "  for (my_size_t i = 0; i < max_len && str[i] != '\\0'; i++) {\n"
            "    if ((str[i] & 0xc0) != 0x80) length++;\n"
            "  }\n"
            "  return length;\n"
            "}\n"
            "#endif\n",
            encoding="utf-8",
        )
        out_h = tmp / "build" / "extracted.h"
        res = extract_standalone_kernel(hdr, "my_utf8len", out_path=out_h, fixed_width=16, force=True)
        assert out_h.is_file()
        assert "utf8_constexpr14_impl" in res["code"]
        assert "typedef char utf8_int8_t;" in res["code"]
        assert "typedef size_t my_size_t;" in res["code"]
        assert "#include <stdlib.h>" in res["code"]
        assert res["wrapper_fn"] == "my_utf8len_blk16"
        from pulse_opt.toolchain import load_toolchain

        tc = load_toolchain()
        chk_cmd = [str(tc.clang)]
        if tc.sdk_path:
            chk_cmd.extend(["-isysroot", tc.sdk_path])
        chk_cmd.extend(["-x", "c", "-std=gnu11", "-fsyntax-only", str(out_h)])
        chk = subprocess.run(chk_cmd, capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"extracted header failed clang -fsyntax-only: {chk.stdout}{chk.stderr}"

        # 2. Uncompilable extraction (references undeclared external struct/helper) MUST fail non-zero and not write output.
        bad_c = tmp / "bad_ext.c"
        bad_c.write_text(
            "int my_bad_fn(const uint8_t *p, size_t n) {\n"
            "  unknown_ctx_t ctx = {0};\n"
            "  for (size_t i = 0; i < n; i++) if (missing_helper(ctx, p[i])) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        bad_out = tmp / "should_not_exist.h"
        try:
            extract_standalone_kernel(bad_c, "my_bad_fn", out_path=bad_out)
            raise AssertionError("uncompilable extract-kernel must raise ValueError")
        except ValueError as exc:
            assert "clang -fsyntax-only" in str(exc) or "unknown_ctx_t" in str(exc), str(exc)
        assert not bad_out.exists(), "failed extract-kernel must not write broken output file"

        r_cli = subprocess.run(
            [sys.executable, str(BIN), "extract-kernel", str(bad_c), "--fn", "my_bad_fn", "--out", str(bad_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_cli.returncode != 0, f"CLI extract-kernel must exit non-zero on uncompilable output: {r_cli.stdout}{r_cli.stderr}"
        assert "unknown_ctx_t" in r_cli.stderr or "missing_helper" in r_cli.stderr, r_cli.stderr
        assert not bad_out.exists()
        print("OK   extract-kernel    : macro qualifiers, preamble/typedef carryover, --fixed-width, and syntax gate verified")


def test_bool_predicate_strictness() -> None:
    from pulse_opt.repo_scan import _is_bool_or_01_predicate

    # Negative cases: shift, arrow, arithmetic, bitwise, or non-bool top-level ops
    for bad in (
        "return (p[0] >> 4);",
        "return p[0] << 1;",
        "return s->count;",
        "return n + (a < b);",
        "return (a < b) + 1;",
        "return (a < b) - 1;",
        "return (a < b) * 2;",
        "return (a < b) / 2;",
        "return (a < b) % 2;",
        "return (a < b) & 1;",
        "return (a < b) | c;",
        "return (a < b) ^ 1;",
        "return (p[0] & 0x80);",
        "return foo(a < b);",
        "return (a == b) ? 2 : 0;",
        "return(2);",
    ):
        assert _is_bool_or_01_predicate(f"{{ {bad} }}", "int") is False, f"must reject non-bool expr: {bad}"

    # Mixed `return(2);` and `return 0;` MUST NOT be treated as a 0/1 predicate
    assert _is_bool_or_01_predicate("{ if (p[i] == 10) return(2); return 0; }", "int") is False
    assert _is_bool_or_01_predicate("{ if (p[i] == 10) return(1); return(0); }", "int") is True

    # Positive cases: constants, pure comparisons, logical combinations, 0/1 ternary
    for good in (
        "return 0;",
        "return 1U;",
        "return true;",
        "return false;",
        "return p[i] == '\\r' || p[i] == '\\n';",
        "return (unsigned char)p[i] >= 0x80U;",
        "return (p[i] & 0xC0) == 0x80;",
        "return (p[0] >> 4) == 0x0A;",
        "return (p[i] == 'a') && (p[j] != 'b');",
        "return !p[i];",
        "return p[i] == 0 ? 1 : 0;",
    ):
        assert _is_bool_or_01_predicate(f"{{ {good} }}", "int") is True, f"must accept bool/0-1 expr: {good}"
    print("OK   scan/bool_pred    : strict rejection of shift/arrow/arith/bitwise non-bool expressions")


def test_extract_kernel_macro_scope_and_includes() -> None:
    with tempfile.TemporaryDirectory(prefix="popt-v27-ext-scope-") as td:
        tmp = Path(td)
        # 1. #undef between helper and target MUST fail closed with ValueError
        undef_src = tmp / "undef_between.c"
        undef_src.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#define MARK 0x80U\n"
            "static inline int h_mark(uint8_t b) { return b >= MARK; }\n"
            "#undef MARK\n"
            "#define MARK 0x40U\n"
            "int target_undef(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (h_mark(p[i]) || p[i] == MARK) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(undef_src, "target_undef")
            raise AssertionError("#undef between extracted functions must raise ValueError")
        except ValueError as exc:
            assert "undef" in str(exc).lower() or "redefin" in str(exc).lower(), str(exc)

        # 2. Macro redefinition between helper and target (without #undef) MUST fail closed
        redef_src = tmp / "redef_between.c"
        redef_src.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#define MARK 0x80U\n"
            "static inline int h_mark(uint8_t b) { return b >= MARK; }\n"
            "#define MARK 0x40U\n"
            "int target_redef(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (h_mark(p[i]) || p[i] == MARK) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(redef_src, "target_redef")
            raise AssertionError("macro redefinition between extracted functions must raise ValueError")
        except ValueError as exc:
            assert "redefin" in str(exc).lower(), str(exc)

        # 3. Unconditional macro redefinition in preamble rejected by -Werror=macro-redefined
        pre_redef = tmp / "pre_redef.c"
        pre_redef.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#define VAL 1\n"
            "#define VAL 2\n"
            "int target_pre_redef(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == VAL) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(pre_redef, "target_pre_redef")
            raise AssertionError("preamble macro redefinition must fail -Werror=macro-redefined")
        except ValueError as exc:
            assert "redefin" in str(exc).lower(), str(exc)

        # 4. #define / #undef after target function MUST NOT be hoisted into preamble
        late_def = tmp / "late_def.c"
        late_def.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#define EARLY_MARK 0x80U\n"
            "int target_early(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= EARLY_MARK) return 1;\n"
            "  return 0;\n"
            "}\n"
            "#undef EARLY_MARK\n"
            "#define LATE_ONLY 99U\n",
            encoding="utf-8",
        )
        res_late = extract_standalone_kernel(late_def, "target_early")
        assert "EARLY_MARK" in res_late["code"]
        assert "LATE_ONLY" not in res_late["code"], res_late["code"]
        assert "#undef EARLY_MARK" not in res_late["code"], res_late["code"]

        # 5. Same-length quoted includes ("foo.h" and "bar.h") BOTH preserved, and
        #    uncreated nested out_path.parent resolves relative includes cleanly.
        src_dir = tmp / "src"
        src_dir.mkdir()
        (src_dir / "foo.h").write_text("#define FOO_BYTE 0x0AU\n", encoding="utf-8")
        (src_dir / "bar.h").write_text("#define BAR_BYTE 0x0DU\n", encoding="utf-8")
        inc_src = src_dir / "both.c"
        inc_src.write_text(
            '#include "foo.h"\n'
            '#include "bar.h"\n'
            '#include "foo.h"\n'
            "#include <stddef.h>\n#include <stdint.h>\n"
            "int has_crlf(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == FOO_BYTE || p[i] == BAR_BYTE) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        nested_out = tmp / "not_yet_created" / "deep" / "both_ext.h"
        assert not nested_out.parent.exists()
        res_inc = extract_standalone_kernel(inc_src, "has_crlf", out_path=nested_out, force=True)
        assert nested_out.is_file()
        assert "foo.h" in res_inc["code"] and "bar.h" in res_inc["code"], res_inc["code"]
        assert res_inc["code"].count("foo.h") == 1, f"duplicate foo.h should be deduplicated:\n{res_inc['code']}"

        # 6. Fresh #define STRICT_CTRL 1 between helper and target MUST fail closed
        fresh_def = tmp / "fresh_between.c"
        fresh_def.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline int h_ctrl(uint8_t b) { return b < 0x20U; }\n"
            "#define STRICT_CTRL 1\n"
            "int target_fresh(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (h_ctrl(p[i]) || (STRICT_CTRL && p[i] == 0x7FU)) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(fresh_def, "target_fresh")
            raise AssertionError("fresh #define between extracted functions must raise ValueError")
        except ValueError as exc:
            assert "STRICT_CTRL" in str(exc), str(exc)

        # 7. #include "override.h" between helper and target MUST fail closed
        (tmp / "override.h").write_text("#define OVR_BYTE 0x7FU\n", encoding="utf-8")
        inc_between = tmp / "inc_between.c"
        inc_between.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline int h_ok(uint8_t b) { return b == 0x0AU; }\n"
            '#include "override.h"\n'
            "int target_inc_between(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (h_ok(p[i]) || p[i] == OVR_BYTE) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(inc_between, "target_inc_between")
            raise AssertionError("#include between extracted functions must raise ValueError")
        except ValueError as exc:
            assert "#include" in str(exc), str(exc)

        # 8. #include "late.h" after last target function MUST NOT be hoisted into preamble
        (tmp / "late.h").write_text("#define LATE_HDR_MACRO 77U\n", encoding="utf-8")
        late_inc = tmp / "late_inc.c"
        late_inc.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "int target_no_late_inc(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == 0x0AU) return 1;\n"
            "  return 0;\n"
            "}\n"
            '#include "late.h"\n'
            "#define _GNU_SOURCE 1\n",
            encoding="utf-8",
        )
        res_late_inc = extract_standalone_kernel(late_inc, "target_no_late_inc")
        assert "late.h" not in res_late_inc["code"], res_late_inc["code"]
        assert "_GNU_SOURCE" not in res_late_inc["code"], res_late_inc["code"]

        # 9. #define STACK_GUARD 1 MUST NOT be dropped, and #pragma pack(push, 1) MUST be preserved
        guard_pack = tmp / "guard_pack.h"
        guard_pack.write_text(
            "#ifndef GP_HDR_H\n"
            "#define GP_HDR_H\n"
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#define STACK_GUARD 1\n"
            "#pragma pack(push, 1)\n"
            "typedef struct { uint8_t tag; uint32_t val; } gp_rec_t;\n"
            "#pragma pack(pop)\n"
            "int target_gp(const uint8_t *p, size_t n) {\n"
            "  (void)sizeof(gp_rec_t);\n"
            "  for (size_t i = 0; i < n; i++) if (STACK_GUARD && p[i] == 0x0AU) return 1;\n"
            "  return 0;\n"
            "}\n"
            "#endif\n",
            encoding="utf-8",
        )
        res_gp = extract_standalone_kernel(guard_pack, "target_gp")
        assert "#define STACK_GUARD 1" in res_gp["code"], res_gp["code"]
        assert "#pragma pack(push, 1)" in res_gp["code"], res_gp["code"]
        assert "#pragma pack(pop)" in res_gp["code"], res_gp["code"]

        # 10. #pragma pack between helper and target MUST fail closed
        pack_between = tmp / "pack_between.c"
        pack_between.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline int h_p(uint8_t b) { return b == 0x0AU; }\n"
            "#pragma pack(push, 1)\n"
            "int target_pack_between(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (h_p(p[i])) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(pack_between, "target_pack_between")
            raise AssertionError("#pragma pack between extracted functions must raise ValueError")
        except ValueError as exc:
            assert "pragma pack" in str(exc), str(exc)

        # 11. Missing clang during syntax check MUST fail closed with ValueError
        from unittest import mock

        with mock.patch("pulse_opt.kernel_workflow._find_clang_for_syntax_check", return_value=None):
            try:
                extract_standalone_kernel(guard_pack, "target_gp")
                raise AssertionError("missing clang must raise ValueError (fail-closed)")
            except ValueError as exc:
                assert "clang" in str(exc).lower(), str(exc)

        # 12. Round-3 regressions:
        # 12a. #define / #undef inside a NON-target function body (both before target and between helper & target) MUST fail closed
        for label, bad_body in [
            (
                "undef_in_prior_fn",
                "#include <stddef.h>\n#include <stdint.h>\n"
                "#define M 0x80U\n"
                "static inline void unrelated_before(void) {\n"
                "#undef M\n"
                "}\n"
                "int target_fn(const uint8_t *p, size_t n) {\n"
                "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return 1;\n"
                "  return 0;\n"
                "}\n",
            ),
            (
                "define_in_between_fn",
                "#include <stddef.h>\n#include <stdint.h>\n"
                "static inline int h_b(uint8_t b) { return b == 0x0AU; }\n"
                "static inline void unrelated_between(void) {\n"
                "#define B 0x0DU\n"
                "}\n"
                "int target_fn(const uint8_t *p, size_t n) {\n"
                "  for (size_t i = 0; i < n; i++) if (h_b(p[i]) || p[i] == B) return 1;\n"
                "  return 0;\n"
                "}\n",
            ),
            (
                "undef_in_between_fn",
                "#include <stddef.h>\n#include <stdint.h>\n"
                "#define B 0x0DU\n"
                "static inline int h_b(uint8_t b) { return b == B; }\n"
                "static inline void unrelated_between(void) {\n"
                "#undef B\n"
                "}\n"
                "int target_fn(const uint8_t *p, size_t n) {\n"
                "  for (size_t i = 0; i < n; i++) if (h_b(p[i])) return 1;\n"
                "  return 0;\n"
                "}\n",
            ),
            (
                "pragma_in_prior_fn",
                "#include <stddef.h>\n#include <stdint.h>\n"
                "static inline void unrelated_before(void) {\n"
                "#pragma pack(push, 1)\n"
                "}\n"
                "int target_fn(const uint8_t *p, size_t n) {\n"
                "  for (size_t i = 0; i < n; i++) if (p[i] == 0x0AU) return 1;\n"
                "  return 0;\n"
                "}\n",
            ),
            (
                "pragma_op_before_target",
                "#include <stddef.h>\n#include <stdint.h>\n"
                '_Pragma("pack(push, 1)")\n'
                "int target_fn(const uint8_t *p, size_t n) {\n"
                "  for (size_t i = 0; i < n; i++) if (p[i] == 0x0AU) return 1;\n"
                "  return 0;\n"
                "}\n",
            ),
        ]:
            fp = tmp / f"{label}.c"
            fp.write_text(bad_body, encoding="utf-8")
            try:
                extract_standalone_kernel(fp, "target_fn")
                raise AssertionError(f"{label} must raise ValueError")
            except ValueError:
                pass

        # 12b. #pragma push_macro / pop_macro before target MUST be preserved in order and match expanded value
        pm_src = tmp / "push_pop_macro.c"
        pm_src.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#define TARGET_BYTE 0x41U\n"
            '#pragma push_macro("TARGET_BYTE")\n'
            "#undef TARGET_BYTE\n"
            "#define TARGET_BYTE 0x42U\n"
            '#pragma pop_macro("TARGET_BYTE")\n'
            "int target_pm(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == TARGET_BYTE) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        res_pm = extract_standalone_kernel(pm_src, "target_pm")
        assert '#pragma push_macro("TARGET_BYTE")' in res_pm["code"], res_pm["code"]
        assert '#pragma pop_macro("TARGET_BYTE")' in res_pm["code"], res_pm["code"]
        assert (
            res_pm["code"].index('#pragma push_macro("TARGET_BYTE")')
            < res_pm["code"].index("#define TARGET_BYTE 0x42U")
            < res_pm["code"].index('#pragma pop_macro("TARGET_BYTE")')
        ), res_pm["code"]
        from pulse_opt.toolchain import load_toolchain

        tc = load_toolchain()
        ext_pm_h = tmp / "ext_pm.h"
        ext_pm_h.write_text(res_pm["code"], encoding="utf-8")
        probe_pm = tmp / "probe_pm.c"
        probe_pm.write_text(
            '#include "ext_pm.h"\n'
            "#include <stdio.h>\n"
            "int main(void) {\n"
            "  uint8_t a[1] = {0x41U}, b[1] = {0x42U};\n"
            '  printf("%d %d %u\\n", target_pm(a, 1), target_pm(b, 1), (unsigned)TARGET_BYTE);\n'
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        probe_pm_bin = tmp / "probe_pm"
        pm_cmd = tc.clang_host_flags() + ["-std=gnu11", f"-I{tmp}", str(probe_pm), "-o", str(probe_pm_bin)]
        pm_comp = subprocess.run(pm_cmd, capture_output=True, text=True, check=False)
        assert pm_comp.returncode == 0, f"push_macro/pop_macro probe compile failed: {pm_comp.stderr}"
        pm_run = subprocess.run([str(probe_pm_bin)], capture_output=True, text=True, check=False)
        assert pm_run.returncode == 0 and pm_run.stdout.strip() == f"1 0 {0x41}", pm_run.stdout

        # 12c. #pragma push_macro between extracted functions MUST fail closed
        pm_between = tmp / "pm_between.c"
        pm_between.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#define TARGET_BYTE 0x41U\n"
            "static inline int h_pm(uint8_t b) { return b == TARGET_BYTE; }\n"
            '#pragma push_macro("TARGET_BYTE")\n'
            "int target_pm_between(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (h_pm(p[i])) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(pm_between, "target_pm_between")
            raise AssertionError("#pragma push_macro between functions must raise ValueError")
        except ValueError as exc:
            assert "push_macro" in str(exc), str(exc)

        # 12d. Unbalanced #pragma pack(push, 1) spanning target function to trailing pop MUST fail closed
        unbal_pack = tmp / "unbal_pack.h"
        unbal_pack.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#pragma pack(push, 1)\n"
            "typedef struct { uint8_t tag; uint32_t val; } up_rec_t;\n"
            "int target_unbal_pack(const uint8_t *p, size_t n) {\n"
            "  (void)sizeof(up_rec_t);\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == 0x0AU) return 1;\n"
            "  return 0;\n"
            "}\n"
            "#pragma pack(pop)\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(unbal_pack, "target_unbal_pack")
            raise AssertionError("unbalanced #pragma pack spanning target function must raise ValueError")
        except ValueError as exc:
            assert "pragma pack" in str(exc).lower(), str(exc)

        # 12e. Leading value-less feature flag (#ifndef ENABLE_NON_ASCII / #define ENABLE_NON_ASCII / #endif)
        #      not spanning to EOF MUST be preserved intact.
        feat_flag = tmp / "feat_flag.h"
        feat_flag.write_text(
            "#ifndef ENABLE_NON_ASCII\n"
            "#define ENABLE_NON_ASCII\n"
            "#endif\n"
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "bool target_feat(const uint8_t *p, size_t n) {\n"
            "#ifdef ENABLE_NON_ASCII\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return true;\n"
            "#endif\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        res_feat = extract_standalone_kernel(feat_flag, "target_feat")
        assert "#ifndef ENABLE_NON_ASCII\n#define ENABLE_NON_ASCII\n#endif" in res_feat["code"], res_feat["code"]

        # 12f. Leading `#pragma once` + outer include guard spanning to EOF strips cleanly,
        #      while late typedef after min_fn_start is NOT hoisted.
        po_guard = tmp / "po_guard.h"
        po_guard.write_text(
            "#pragma once\n"
            "#ifndef PO_GUARD_H\n"
            "#define PO_GUARD_H\n"
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "bool target_po(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return true;\n"
            "  return false;\n"
            "}\n"
            "typedef uint32_t late_only_td;\n"
            "#endif\n",
            encoding="utf-8",
        )
        res_po = extract_standalone_kernel(po_guard, "target_po")
        assert "PO_GUARD_H" not in res_po["code"], res_po["code"]
        assert "late_only_td" not in res_po["code"], res_po["code"]

        # 12g. 0-parameter function with --fixed-width raises ValueError (never IndexError)
        zero_arg = tmp / "zero_arg.c"
        zero_arg.write_text(
            "#include <stdint.h>\n"
            "int target_zero(void) { return 0; }\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(zero_arg, "target_zero", fixed_width=16)
            raise AssertionError("0-arg function with --fixed-width must raise ValueError")
        except ValueError as exc:
            assert "0 parameter" in str(exc), str(exc)

        # 12h. Conditional feature-test macro MUST NOT be hoisted by repo_scan._extract_feature_test_macros
        from pulse_opt.repo_scan import _extract_feature_test_macros

        assert _extract_feature_test_macros("#ifdef ENABLE_GNU\n#define _GNU_SOURCE 1\n#endif\n") == []
        assert _extract_feature_test_macros(
            "#define _POSIX_C_SOURCE 200809L\n#ifdef ENABLE_GNU\n#define _GNU_SOURCE 1\n#endif\n"
        ) == [("_POSIX_C_SOURCE", "200809L")]

        # 13. Round-4 regressions:
        # 13a. `_strip_if0_lines` and `_mask_if0_blocks` preserve `#if 0 / #elif 1` and `#if 0 || 1`
        from pulse_opt.kernel_workflow import _mask_if0_blocks
        from pulse_opt.repo_scan import _strip_if0_lines

        if0_elif_src = (
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "#if 0\n"
            "#define BRANCH_VAL 1\n"
            "#elif 1\n"
            "#define BRANCH_VAL 2\n"
            "#endif\n"
            "bool target_if0_elif(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == BRANCH_VAL) return true;\n"
            "  return false;\n"
            "}\n"
        )
        stripped_elif = _strip_if0_lines(if0_elif_src)
        assert "#elif 1" in stripped_elif and "#define BRANCH_VAL 2" in stripped_elif, stripped_elif
        assert "#define BRANCH_VAL 1" not in stripped_elif, stripped_elif
        masked_elif = _mask_if0_blocks(if0_elif_src)
        assert "#if 0" in masked_elif and "#elif 1" in masked_elif and "#define BRANCH_VAL 2" in masked_elif, masked_elif
        if0_elif_path = tmp / "if0_elif.h"
        if0_elif_path.write_text(if0_elif_src, encoding="utf-8")
        res_elif = extract_standalone_kernel(if0_elif_path, "target_if0_elif")
        assert "#elif 1" in res_elif["code"] and "#define BRANCH_VAL 2" in res_elif["code"], res_elif["code"]

        if0_or_src = (
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "#if 0 || 1\n"
            "#define OR_BRANCH_VAL 3\n"
            "#endif\n"
            "bool target_if0_or(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == OR_BRANCH_VAL) return true;\n"
            "  return false;\n"
            "}\n"
        )
        assert "#define OR_BRANCH_VAL 3" in _strip_if0_lines(if0_or_src)
        assert "#define OR_BRANCH_VAL 3" in _mask_if0_blocks(if0_or_src)
        if0_or_path = tmp / "if0_or.h"
        if0_or_path.write_text(if0_or_src, encoding="utf-8")
        res_or = extract_standalone_kernel(if0_or_path, "target_if0_or")
        assert "#if 0 || 1" in res_or["code"] and "#define OR_BRANCH_VAL 3" in res_or["code"], res_or["code"]

        # 13b. FTM `#undef` before redefinition MUST fail closed
        ftm_undef_src = tmp / "ftm_undef.c"
        ftm_undef_src.write_text(
            "#define _POSIX_C_SOURCE 200809L\n"
            "#undef _POSIX_C_SOURCE\n"
            "#define _POSIX_C_SOURCE 200112L\n"
            "#include <stddef.h>\n#include <stdint.h>\n"
            "int target_ftm_undef(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] >= 0x80U) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(ftm_undef_src, "target_ftm_undef")
            raise AssertionError("FTM #undef before min_fn_start must raise ValueError")
        except ValueError as exc:
            assert "_POSIX_C_SOURCE" in str(exc), str(exc)

        # 13c. Direct `#pragma pack(1) ... target ... #pragma pack()` MUST fail closed,
        #      while `#pragma pack(1) ... #pragma pack() ... target` succeeds.
        direct_pack_bad = tmp / "direct_pack_bad.h"
        direct_pack_bad.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#pragma pack(1)\n"
            "typedef struct { uint8_t a; uint32_t b; } dp_bad_t;\n"
            "int target_dp_bad(const uint8_t *p, size_t n) {\n"
            "  (void)sizeof(dp_bad_t);\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == 0x0AU) return 1;\n"
            "  return 0;\n"
            "}\n"
            "#pragma pack()\n",
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(direct_pack_bad, "target_dp_bad")
            raise AssertionError("active #pragma pack(1) without reset before target must raise ValueError")
        except ValueError as exc:
            assert "pragma pack" in str(exc).lower(), str(exc)

        direct_pack_ok = tmp / "direct_pack_ok.h"
        direct_pack_ok.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#pragma pack(1)\n"
            "typedef struct { uint8_t a; uint32_t b; } dp_ok_t;\n"
            "#pragma pack()\n"
            "int target_dp_ok(const uint8_t *p, size_t n) {\n"
            "  (void)sizeof(dp_ok_t);\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == 0x0AU) return 1;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        res_dp_ok = extract_standalone_kernel(direct_pack_ok, "target_dp_ok")
        assert "#pragma pack(1)" in res_dp_ok["code"] and "#pragma pack()" in res_dp_ok["code"], res_dp_ok["code"]

        # 13d. Unbalanced `#pragma push_macro("M") ... target ... #pragma pop_macro("M")` MUST fail closed
        unbal_pm = tmp / "unbal_pm.c"
        unbal_pm.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "#define M 0x41U\n"
            '#pragma push_macro("M")\n'
            "#undef M\n"
            "#define M 0x42U\n"
            "int target_unbal_pm(const uint8_t *p, size_t n) {\n"
            "  for (size_t i = 0; i < n; i++) if (p[i] == M) return 1;\n"
            "  return 0;\n"
            "}\n"
            '#pragma pop_macro("M")\n',
            encoding="utf-8",
        )
        try:
            extract_standalone_kernel(unbal_pm, "target_unbal_pm")
            raise AssertionError("unbalanced #pragma push_macro('M') before target must raise ValueError")
        except ValueError as exc:
            assert "push_macro" in str(exc).lower(), str(exc)

        print("OK   extract/scope+inc : #undef/define/include/pack fail-closed, late #include skipped, STACK_GUARD & pragma pack kept, missing clang fail-closed, Round-3 & Round-4 checks passed")


def main() -> int:
    from unittest.mock import patch
    from pulse_opt.toolchain import load_toolchain
    with tempfile.TemporaryDirectory() as td, patch("pulse_opt.repo_scan._compile_check_c_candidate", return_value=(True, "")):
        src = Path(td) / "many.c"
        src.write_text("".join(f"uint32_t scan{i}(const uint8_t *p) {{\n  for (int j=0;j<16;j++) if (p[j]>=128) return 1;\n  return 0;\n}}\n" for i in range(42)))
        tc = load_toolchain()
        limited = scan_repository(src, top=1, min_score=0, verify_compile=True, tc=tc)
        text = format_scan_text(limited)
        assert "--all-candidates" in text and "unchecked_candidates=2" in text and "compile_checked=40" in text
        assert limited["scan_truncated"] and limited["unchecked_candidates"] == 2
        full = scan_repository(src, top=1, min_score=0, verify_compile=True, tc=tc, all_candidates=True)
        assert not full["scan_truncated"] and full["total_matches"] == 42 and len(full["findings"]) == 1
    test_posix_c_source_strnlen()
    test_typedef_byte_ptr_and_bool_reduction()
    test_cpp_extensions_header_and_extraction_flag()
    test_prefilter_perf_include_only_huge_header()
    test_rust_filters_chars_and_cargo_subcommand()
    test_format_scan_text_min_score_zero_and_details()
    test_bool_predicate_strictness()
    test_extract_kernel_macro_qualifiers_preamble_and_validation()
    test_extract_kernel_macro_scope_and_includes()
    print("PASS test_v27_scan_extract: all W2 scan & extract-kernel regression tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
