#!/usr/bin/env python3
"""Tests for Clang AST-typed, compile-checked `pulse-opt scan` with (p, len, start) and --profile."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BIN = ROOT / "bin" / "pulse-opt"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="popt-scan-ast-") as td:
        tmp = Path(td)
        inc = tmp / "include"
        src = tmp / "src"
        inc.mkdir()
        src.mkdir()

        (inc / "common_defs.h").write_text("#define MY_ASCII_LIM 0x80U\n", encoding="utf-8")

        # 1. Valid header with 2-param bool scan, 3-param (p, len, start) scan, and an incompatible struct-param function
        (src / "good_scans.h").write_text(
            '#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include "common_defs.h"\n'
            "typedef struct { int x; } ctx_t;\n"
            "static inline bool bad_struct_scan(ctx_t *ctx, const uint8_t *p, size_t len) {\n"
            "  (void)ctx;\n"
            "  for (size_t i = 0; i < len; i++) if (p[i] >= MY_ASCII_LIM) return false;\n"
            "  return true;\n"
            "}\n"
            "static inline bool good_is_ascii(const uint8_t *p, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) if (p[i] >= MY_ASCII_LIM) return false;\n"
            "  return true;\n"
            "}\n"
            "static inline size_t good_find_quote_from(const uint8_t *p, size_t len, size_t start) {\n"
            "  for (size_t i = start; i < len; i++) {\n"
            "    if (p[i] == '\"' || p[i] == '\\\\' || p[i] < 0x20U) return i;\n"
            "  }\n"
            "  return len;\n"
            "}\n",
            encoding="utf-8",
        )

        # 2. File with `main()` collision (MUST be filtered out by compile+link check)
        (src / "with_main.c").write_text(
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "static inline bool scan_in_main_file(const uint8_t *p, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) if (p[i] >= 0x80U) return false;\n"
            "  return true;\n"
            "}\n"
            "int main(void) { uint8_t b[4] = {0}; return scan_in_main_file(b, 4) ? 0 : 1; }\n",
            encoding="utf-8",
        )

        # 3. File with unresolved external helper (MUST be filtered out by compile+link check)
        (src / "unresolved_ext.c").write_text(
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "extern int missing_external_helper(uint8_t b);\n"
            "bool scan_with_extern(const uint8_t *p, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) if (missing_external_helper(p[i]) && p[i] >= 0x80U) return false;\n"
            "  return true;\n"
            "}\n",
            encoding="utf-8",
        )

        # Run CLI `scan` (AST + compile-check ON by default)
        r = subprocess.run(
            [sys.executable, str(BIN), "scan", str(tmp), "--min-score", "20", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(r.stdout)
        assert data["ast_enabled"] is True, data
        assert data["compile_check_enabled"] is True, data
        found_names = {f["fn_name"]: f for f in data["findings"]}

        assert "good_is_ascii" in found_names, f"missing good_is_ascii: {found_names.keys()}"
        assert "good_find_quote_from" in found_names, f"missing good_find_quote_from: {found_names.keys()}"
        assert "bad_struct_scan" not in found_names, "struct-param function must be filtered by AST"
        assert "scan_in_main_file" not in found_names, "main-colliding .c file must be filtered by compile-check"
        assert "scan_with_extern" not in found_names, "unresolved external must be filtered by compile-check"
        assert data["filtered_uncompilable"] >= 2, data

        # Verify 3-param (p, len, start) emits working `extract-kernel` command
        f3 = found_names["good_find_quote_from"]
        assert f3["signature_kind"] == "span_start_offset", f3
        assert f3["recommended_argv"][1] == "extract-kernel", f3["recommended_argv"]
        assert "--start-arg" in f3["recommended_argv"], f3["recommended_argv"]
        assert f3["compile_verified"] is True, f3

        # Actually execute the recommended `extract-kernel` command!
        exec_argv = [sys.executable, str(BIN)] + f3["recommended_argv"][1:]
        r_ext = subprocess.run(exec_argv, cwd=data["cwd"], capture_output=True, text=True, check=False)
        assert r_ext.returncode == 0, f"recommended extract-kernel failed: {r_ext.stdout}{r_ext.stderr}"
        assert (Path(data["cwd"]) / "build/popt_kernel.h").is_file()
        print("OK   scan/ast+compile  : valid 2-param & 3-param kept, struct/main/extern filtered, extract-kernel executed")

        # 4. Verify `--profile` ranks hotter function first even with lower static score
        prof = tmp / "prof.json"
        prof.write_text(json.dumps({"functions": {"good_is_ascii": 42.5, "good_find_quote_from": 3.1}}), encoding="utf-8")
        r_p = subprocess.run(
            [sys.executable, str(BIN), "scan", str(tmp), "--min-score", "20", "--profile", str(prof), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        dp = json.loads(r_p.stdout)
        assert dp["findings"][0]["fn_name"] == "good_is_ascii", dp["findings"]
        assert dp["findings"][0]["profile_pct"] == 42.5, dp["findings"][0]
        print("OK   scan/profile      : --profile ranks hotter function first (42.5% > 3.1%)")

        # 5. UTF-8 multibyte comments + C++ namespace + 3-param needle (not start offset)
        extra_dir = tmp / "extra"
        extra_dir.mkdir()
        (extra_dir / "utf8_and_cpp.hpp").write_text(
            "/* 日本語コメント — UTF-8マルチバイト文字が関数の前にある場合 */\n"
            "#include <cstddef>\n#include <cstdint>\n"
            "namespace demo {\n"
            "static inline bool cpp_is_ascii(const uint8_t *p, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) if (p[i] >= 0x80U) return false;\n"
            "  return true;\n"
            "}\n"
            "static inline size_t find_needle(const uint8_t *p, size_t len, uint32_t needle) {\n"
            "  for (size_t i = 0; i < len; i++) if (p[i] == needle) return i;\n"
            "  return len;\n"
            "}\n"
            "}\n",
            encoding="utf-8",
        )
        r_cpp = subprocess.run(
            [sys.executable, str(BIN), "scan", str(extra_dir), "--min-score", "20", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        d_cpp = json.loads(r_cpp.stdout)
        cpp_names = {f["fn_name"]: f for f in d_cpp["findings"]}
        assert "demo::cpp_is_ascii" in cpp_names, f"C++ namespace + UTF-8 scan failed: {d_cpp}"
        assert cpp_names["demo::cpp_is_ascii"]["line"] == 5, cpp_names["demo::cpp_is_ascii"]
        assert "demo::find_needle" not in cpp_names, "3-param needle must not be misclassified as start offset"
        print("OK   scan/utf8+cpp     : UTF-8 offsets, C++17 namespace compile-check, and needle filter verified")

        # 6. bench-caller --min-speedup-pct rejects negative/NaN & CLI experimental routing works
        r_neg = subprocess.run(
            [
                sys.executable, str(BIN), "bench-caller",
                "--cmd-old", "true", "--cmd-new", "true",
                "--require-win", "--min-speedup-pct", "-5",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_neg.returncode == 4, f"negative --min-speedup-pct must fail with rc=4, got {r_neg.returncode}"
        r_exp = subprocess.run(
            [sys.executable, str(BIN), "experimental", "verify-crc32c-3way", "--bytes", "768", "--stripe", "256", "--json"],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(r_exp.stdout)["verified"] is True
        assert "deprecated" not in r_exp.stderr
        print("OK   cli/gate+exp      : negative --min-speedup-pct rejected (rc=4) and experimental subcommand works")

    print("PASS test_scan_ast: Clang AST typing, compile-check filtering, (p, len, start), and --profile verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
