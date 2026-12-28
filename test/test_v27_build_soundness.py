#!/usr/bin/env python3
"""Regression tests for v2.7 build soundness & UX fixes.

Round 19 coverage ledger and work log (2026-12-28)
## 対象ファイル
pulse_opt/build_driver.py, test/test_v27_build_soundness.py, test/test_build_and_avx512.py
## PICT
not_applicable: independent library forwarding and profile options, plus focused snapshot and output failure cases extending existing cache tests.
必須の組み合わせ: なし: direct enumeration.
## TLA+
not_applicable: single compiler invocation and file identity checks.

Round 16 coverage ledger and work log (2026-12-28)
## 対象ファイル
pulse_opt/build_driver.py, pulse_opt/mutant_prove.py
## PICT
not_applicable: independent forwarded modes, PAL flags, compile-only shadow and alias position checks supplement persistent shadow and leaf symlink tests.
必須の組み合わせ: なし: direct enumeration.
## TLA+
not_applicable: static compiler arguments and input identity checks.

Round 15 coverage ledger and work log (2026-12-28)
## 対象ファイル
pulse_opt/build_driver.py, pulse_opt/mutant_prove.py
## PICT
dep.pict (mode: E, fsyntax-only / flag: MD, MMD / side: report, cert) passed pict-check and all eight collision checks. Also test implicit links, missing headers, filename macros and verification failures.
必須の組み合わせ: dep.seed.tsv (E MD report, fsyntax-only MMD cert)
## TLA+
not_applicable: static path and input checks, no protocol change.

Round 14 coverage ledger and work log
## 対象ファイル
pulse_opt/build_driver.py, pulse_opt/mutant_prove.py
## PICT
not_applicable: exhaustive output forms and independent symbol and input-change checks.
必須の組み合わせ: なし: direct enumeration.
## TLA+
not_applicable: immutable input binding and verdict checks, no protocol changes.

P0-D coverage ledger and work log (2026-12-27)
## 対象ファイル
pulse_opt/{build_driver,maintain,tv_validate}.py, verification/tla/BundlePublish*, Makefile, test/{test_build_and_avx512,test_v03_build_upgrade}.py
## PICT
not_applicable: independent two-axis checks (side output × protected path, TV result × proof integrity, publication × index outcome). Existing TV context matrix retained.
必須の組み合わせ: なし: exhaustive collision cases and explicit fault injections.
## TLA+
BundlePublish models index failure and forged TV success, with negative controls.

R2 coverage ledger
## 対象ファイル
pulse_opt/build_driver.py, pulse_opt/tv_validate.py
## PICT
not_applicable: independent single-factor extensions to R1 (directive spelling,
counter expansion, symbol name, patched sibling, byte domain).
## TLA+
not_applicable: deterministic comparisons of compiler outputs and byte sets.

Batch A coverage ledger
## 対象ファイル
pulse_opt/{tv_validate,build_driver,cli}.py, verification/tla/BundlePublish*, Makefile
## PICT
Existing context matrix plus exhaustive single-factor cases for signature,
symbol, cache payload, tool identity, output mode and fallback failures.
## TLA+
BundlePublish checks TV version binding at both apply sites.

Covers:
- P0-1: C++ mode detection (clang++, g++, -x c++, .cpp) skips C kernel optimization fail-closed
  so `sizeof('a')` diffs never miscompile under normal or `--cached-only` builds.
- P0-1: TU Translation Validation (TV) pass/fail record bound to
  (orig_tu_sha256, patched_tu_sha256, compiler_flags_hash, checker_digest);
  `--cached-only` rejects missing/rejected/flag-drifted TV records fail-closed.
- P1-4: `BuildDecision.reason` surfaces `!tbaa` / `-fno-strict-aliasing` hints in JSON & stdout.
- P1-5: Truth-table probe dead-strips unrelated extern TU references (and reports
  `probe_link_failed` rather than silently collapsing to `no_winner` when linking fails).
- P1-6: Suppresses `PROVED` `assumption_notice` when 0 patches are applied, reports
  `target_fn_not_found`, and avoids creating empty `.pulse-opt-cache/` directories.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"

sys.path.insert(0, str(REPO))
from pulse_opt.build_driver import (  # noqa: E402
    ProofCache,
    _clang_fingerprint_bytes,
    _has_c_function_definition,
    _is_cpp_compiler_cmd,
    _is_cpp_compiler_driver,
    _parse_compiler_argv_ex,
    _replace_c_function_body,
    _toolchain_fingerprint,
    _tv_compiler_flags_hash,
    _tv_preprocessed_sha256,
    discover_ptr16_functions,
    format_build_summary,
    run_build_driver,
)
from pulse_opt.maintain import maintain_cache  # noqa: E402
from pulse_opt.toolchain import load_toolchain  # noqa: E402
from pulse_opt.tv_validate import _compiler_driver_index, normalize_single_c_compiler_cmd  # noqa: E402

DIFF_C = """\
#include <stdint.h>
#include <stdio.h>

static uint32_t scan16(const uint8_t *p) {
  const uint8_t target = (uint8_t)(sizeof('a') == 1 ? '<' : '>');
  for (int i = 0; i < 16; i++) {
    if (p[i] == target) return 1U;
  }
  return 0U;
}

int main(void) {
  uint8_t lt[16] = {'<','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
  uint8_t gt[16] = {'>','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
  printf("lt=%u gt=%u\\n", scan16(lt), scan16(gt));
  return 0;
}
"""

PURE_ASCII_C = """\
#include <stdint.h>
#include <stdio.h>

static uint32_t scan_ascii16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}

int main(void) {
  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};
  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};
  printf("%u %u\\n", scan_ascii16(clean), scan_ascii16(dirty));
  return 0;
}
"""

EXTERN_REF_TU_C = """\
#include <stdint.h>
#include <stdio.h>

extern int other_tu_helper(int x);

int call_external_tu(int x) {
  return other_tu_helper(x);
}

static uint32_t scan_ascii_ext16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}

int main(void) {
  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};
  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};
  printf("ok=%u/%u ext=%d\\n", scan_ascii_ext16(clean), scan_ascii_ext16(dirty), call_external_tu(41));
  return 0;
}
"""

OTHER_TU_C = """\
int other_tu_helper(int x) { return x + 1; }
"""

SAMPLE_CPP = """\
#include <cstdio>
int main() {
  std::puts("CPP_OK");
  return 0;
}
"""


def _clangxx_for(tc) -> str:
    cand = tc.clang.parent / "clang++"
    if cand.is_file():
        return str(cand)
    return "clang++"


def test_unit_lang_and_cache(tmp: Path) -> None:
    assert _is_cpp_compiler_driver("clang++")
    assert _is_cpp_compiler_driver("/usr/bin/g++-13")
    assert _is_cpp_compiler_driver("aarch64-linux-gnu-c++")
    assert not _is_cpp_compiler_driver("clang")
    assert not _is_cpp_compiler_driver("/usr/bin/gcc")

    c_file = tmp / "unit_a.c"
    cpp_file = tmp / "unit_b.cpp"
    c_file.write_text("int f(void) { return 0; }\n", encoding="utf-8")
    cpp_file.write_text("int g() { return 0; }\n", encoding="utf-8")

    p1 = _parse_compiler_argv_ex(["clang++", "-O3", "-x", "c++", str(c_file)])
    assert not p1.c_indices and len(p1.skipped_cpp_inputs) == 1

    p2 = _parse_compiler_argv_ex(["clang++", "-O3", str(c_file)])
    assert not p2.c_indices and len(p2.skipped_cpp_inputs) == 1

    p3 = _parse_compiler_argv_ex(["clang", "-O3", "-xc++", str(c_file)])
    assert not p3.c_indices and len(p3.skipped_cpp_inputs) == 1

    # Mixed -x c followed by -x c++ must NOT leak -x c++ into pp_flags
    p4 = _parse_compiler_argv_ex(["clang", "-O3", "-x", "c", str(c_file), "-x", "c++", str(cpp_file)])
    assert len(p4.c_indices) == 1 and len(p4.skipped_cpp_inputs) == 1
    assert "-x" not in p4.pp_flags and "c++" not in p4.pp_flags

    # Lazy ProofCache does not create directory on lookup
    lazy_dir = tmp / "lazy_cache_never_created"
    cache = ProofCache(lazy_dir)
    assert cache.lookup("0" * 24) is None
    assert cache.lookup_tv_record("0" * 32) is None
    assert not lazy_dir.exists()

    # Wrapper-prefixed C++ drivers and --driver-mode=g++
    assert _is_cpp_compiler_cmd(["ccache", "clang++", str(c_file)])
    assert _is_cpp_compiler_cmd(["sccache", "/usr/bin/g++-13", str(c_file)])
    assert _is_cpp_compiler_cmd(["clang", str(c_file), "--driver-mode=g++"])
    assert not _is_cpp_compiler_cmd(["ccache", "clang", str(c_file)])

    p_wrap = _parse_compiler_argv_ex(["ccache", "clang++", "-O3", str(c_file)])
    assert not p_wrap.c_indices and len(p_wrap.skipped_cpp_inputs) == 1 and p_wrap.driver_idx == 1
    p_dmode = _parse_compiler_argv_ex(["clang", str(c_file), "--driver-mode=g++", "-O3"])
    assert not p_dmode.c_indices and len(p_dmode.skipped_cpp_inputs) == 1 and p_dmode.is_cpp_driver

    # Response file (@file) detection
    p_rsp = _parse_compiler_argv_ex(["clang", "-O3", "@compile.rsp", str(c_file)])
    assert p_rsp.has_response_file

    # -imacros forwarded in pp_flags; -std=c++20 dropped from C pp_flags
    p_im = _parse_compiler_argv_ex([
        "clang", "-O3", "-imacros", str(tmp / "m.h"),
        "-x", "c", str(c_file),
        "-x", "c++", "-std=c++20", str(cpp_file),
    ])
    assert "-imacros" in p_im.pp_flags and str(tmp / "m.h") in p_im.pp_flags
    assert "-std=c++20" not in p_im.pp_flags
    assert p_im.total_source_inputs == 2 and len(p_im.c_indices) == 1 and len(p_im.skipped_cpp_inputs) == 1

    # Single-C normalizer strips -x <lang>, -std=c++*, and all source inputs
    norm = normalize_single_c_compiler_cmd([
        "ccache", "clang", "-O3", "-fno-strict-aliasing",
        "-x", "c", str(c_file),
        "-x", "c++", "-std=c++20", str(cpp_file),
        "-o", str(tmp / "app"),
    ])
    assert norm[:2] == ["ccache", "clang"]
    assert "-O3" in norm and "-fno-strict-aliasing" in norm
    assert "-x" not in norm and "c++" not in norm and "-std=c++20" not in norm
    assert str(c_file) not in norm and str(cpp_file) not in norm

    # _has_c_function_definition rejects control-flow calls & accepts attributed definitions
    assert not _has_c_function_definition("if (my_fn(p)) { return 1; }\n", "my_fn")
    assert not _has_c_function_definition("while (my_fn(p)) { step(); }\n", "my_fn")
    assert not _has_c_function_definition("for (int i = 0; my_fn(p); i++) { }\n", "my_fn")
    assert not _has_c_function_definition("switch (my_fn(p)) { case 1: break; }\n", "my_fn")
    assert not _has_c_function_definition("void f(const uint8_t *p) { if (my_fn(p)) { x(); } }\n", "my_fn")
    assert _has_c_function_definition("static uint32_t my_fn(const uint8_t *p) { return p[0]; }\n", "my_fn")
    assert _has_c_function_definition("__attribute__((noinline)) static int my_fn(const uint8_t *p) { return p[0]; }\n", "my_fn")
    assert _has_c_function_definition("static uint32_t __attribute__((unused)) my_fn(const uint8_t *p) __attribute__((hot)) { return p[0]; }\n", "my_fn")
    assert _has_c_function_definition("const uint8_t *my_fn(const uint8_t *p) { return p; }\n", "my_fn")

    # TV cache key sensitivity across all 10 bound fields
    def _mk_tv(**ov: Any) -> str:
        kw: dict[str, Any] = dict(
            orig_tu_sha256="a" * 64,
            orig_pp_sha256="b" * 64,
            patched_tu_sha256="c" * 64,
            patched_pp_sha256="f" * 64,
            compiler_flags_hash="d" * 64,
            checker_digest="e" * 16,
            fp_mode="window",
            evidence="user-asserted",
            width_bytes=16,
            tv_targets=["scan16"],
        )
        kw.update(ov)
        return ProofCache.make_tv_key(**kw)

    k_base = _mk_tv()
    assert k_base == _mk_tv(tv_targets=["scan16", "scan16"])
    for field, alt in [
        ("orig_tu_sha256", "1" * 64),
        ("orig_pp_sha256", "2" * 64),
        ("patched_tu_sha256", "3" * 64),
        ("patched_pp_sha256", "7" * 64),
        ("compiler_flags_hash", "4" * 64),
        ("checker_digest", "5" * 16),
        ("fp_mode", "lhs-implied"),
        ("evidence", "lhs-implied"),
        ("width_bytes", 32),
        ("tv_targets", ["scan16", "other_fn"]),
    ]:
        assert _mk_tv(**{field: alt}) != k_base, f"TV key must bind {field}"

    summary = format_build_summary(
        {
            "cpu": "apple-m5",
            "evidence": "user-asserted",
            "budget_sec": 5.0,
            "cached_only": False,
            "compiler_rc": 0,
            "elapsed_sec": 0.1,
            "assumption_notice": None,
            "skipped_cpp_inputs": [str(cpp_file)],
            "decisions": [
                {
                    "fn_name": "scan16",
                    "status": "tv_rejected",
                    "candidate": "neon",
                    "insn_delta": -5,
                    "bytes_delta": -20,
                    "reason": "scan16: !tbaa metadata is not modelled (compile with -fno-strict-aliasing)",
                }
            ],
        }
    )
    assert "PROVED" not in summary
    assert "skipped_cpp" in summary
    assert "!tbaa" in summary and "-fno-strict-aliasing" in summary
    print("OK   unit/lang_cache   : C++ detection, mixed -x isolation, lazy ProofCache, summary format verified")


def test_p0_cpp_diff_c(tc, tmp: Path) -> None:
    clangxx = _clangxx_for(tc)
    diff_c = tmp / "diff.c"
    diff_c.write_text(DIFF_C, encoding="utf-8")
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    cache_d = tmp / "cache_diff_cpp"

    # 1. Explicit `clang++ -O3 -x c++ diff.c` normal -> --cached-only
    a1 = tmp / "a1"
    r1 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "20s", "--evidence", "user-asserted",
            "--target-fn", "scan16", "--cache-dir", str(cache_d),
            "--json", "--",
            clangxx, *sdk, "-O3", "-x", "c++", str(diff_c), "-o", str(a1),
        ],
        capture_output=True, text=True, check=True,
    )
    d1 = json.loads(r1.stdout)
    assert d1["compiler_rc"] == 0 and d1["assumption_notice"].startswith("NOT APPLIED") and "PROVED" not in d1["assumption_notice"]
    assert d1["decisions"][0]["status"] == "skipped_cpp", d1
    assert not cache_d.exists(), f"cache dir must not be created for C++ TU: {cache_d}"
    assert subprocess.check_output([str(a1)], text=True).strip() == "lt=1 gt=0"

    a2 = tmp / "a2"
    env_nosolver = {
        **os.environ,
        "PATH": "/usr/bin:/bin",
        "PULSE_OPT_CLANG": str(tc.clang),
        "PULSE_OPT_OBJDUMP": str(tc.objdump),
    }
    r2 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan16", "--cache-dir", str(cache_d),
            "--json", "--",
            clangxx, *sdk, "-O3", "-x", "c++", str(diff_c), "-o", str(a2),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d2 = json.loads(r2.stdout)
    assert d2["compiler_rc"] == 0 and d2["assumption_notice"].startswith("NOT APPLIED") and "PROVED" not in d2["assumption_notice"]
    assert d2["decisions"][0]["status"] == "skipped_cpp", d2
    assert not cache_d.exists()
    assert subprocess.check_output([str(a2)], text=True).strip() == "lt=1 gt=0"

    # 2. Implicit C++ mode via `clang++ -O3 diff.c` (without -x c++)
    a3 = tmp / "a3"
    r3 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "20s", "--evidence", "user-asserted",
            "--target-fn", "scan16", "--cache-dir", str(cache_d),
            "--json", "--",
            clangxx, *sdk, "-O3", str(diff_c), "-o", str(a3),
        ],
        capture_output=True, text=True, check=True,
    )
    d3 = json.loads(r3.stdout)
    assert d3["compiler_rc"] == 0 and d3["decisions"][0]["status"] == "skipped_cpp", d3
    assert not cache_d.exists()
    assert subprocess.check_output([str(a3)], text=True).strip() == "lt=1 gt=0"
    print("OK   p0/cpp_diff_c     : clang++ / -x c++ diff.c skipped fail-closed, output lt=1 gt=0, no cache dir")


def test_p0_tv_record_gate_and_tbaa_reason(tc, tmp: Path) -> None:
    pure_c = tmp / "pure_ascii.c"
    pure_c.write_text(PURE_ASCII_C, encoding="utf-8")
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    cache_d = tmp / "cache_pure"
    env_nosolver = {
        **os.environ,
        "PATH": "/usr/bin:/bin",
        "PULSE_OPT_CLANG": str(tc.clang),
        "PULSE_OPT_OBJDUMP": str(tc.objdump),
    }

    # 1. Pure C with `-O3` (no `-fno-strict-aliasing`): TV MUST reject with `!tbaa` reason in stdout & JSON
    p1 = tmp / "pure_o3"
    r1 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "20s", "--evidence", "user-asserted",
            "--target-fn", "scan_ascii16", "--cache-dir", str(cache_d),
            "--",
            str(tc.clang), *sdk, "-O3", str(pure_c), "-o", str(p1),
        ],
        capture_output=True, text=True, check=True,
    )
    assert "PROVED" not in r1.stdout, f"PROVED must not appear when 0 applied: {r1.stdout}"
    assert "tv_rejected" in r1.stdout, r1.stdout
    assert "!tbaa" in r1.stdout or "-fno-strict-aliasing" in r1.stdout, r1.stdout
    assert subprocess.check_output([str(p1)], text=True).strip() == "0 1"

    # 2. Follow-up `--cached-only` with `-O3`: MUST stay tv_rejected (never cache_hit_applied!)
    p2 = tmp / "pure_o3_cached"
    r2 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_ascii16", "--cache-dir", str(cache_d),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", str(pure_c), "-o", str(p2),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d2 = json.loads(r2.stdout)
    assert d2["compiler_rc"] == 0 and d2["assumption_notice"].startswith("NOT APPLIED") and "PROVED" not in d2["assumption_notice"], d2
    assert d2["decisions"][0]["status"] == "tv_rejected", d2
    assert "cached_only_missing_or_rejected_tv_record" in d2["decisions"][0]["reason"], d2
    assert subprocess.check_output([str(p2)], text=True).strip() == "0 1"

    index = cache_d / "index.json"
    saved = index.read_bytes()
    forged = json.loads(saved)
    rejected = next(iter(forged["tv_records"].values()))
    assert rejected["tv_verified"] is False
    rejected["tv_verified"] = True
    index.write_text(json.dumps(forged))
    retry = json.loads(subprocess.check_output(r2.args, env=env_nosolver))
    assert retry["decisions"][0]["status"] == "tv_rejected", retry
    index.write_bytes(saved)

    # 3. Build with `-O3 -fno-strict-aliasing`: TV passes and records tv_verified=True
    p3 = tmp / "pure_nsa"
    r3 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "20s", "--evidence", "user-asserted",
            "--target-fn", "scan_ascii16", "--cache-dir", str(cache_d),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(pure_c), "-o", str(p3),
        ],
        capture_output=True, text=True, check=True,
    )
    d3 = json.loads(r3.stdout)
    assert d3["compiler_rc"] == 0 and d3["tv_verified"] is True, d3
    assert d3["decisions"][0]["status"] in ("cache_hit_applied", "synthesized_applied"), d3
    assert d3["assumption_notice"] is not None and "PROVED" in d3["assumption_notice"]
    assert subprocess.check_output([str(p3)], text=True).strip() == "0 1"

    # 4. Follow-up `--cached-only` with `-O3 -fno-strict-aliasing` (solver-free): cache_hit_applied!
    p4 = tmp / "pure_nsa_cached"
    r4 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_ascii16", "--cache-dir", str(cache_d),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(pure_c), "-o", str(p4),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d4 = json.loads(r4.stdout)
    assert d4["compiler_rc"] == 0 and d4["tv_verified"] is True, d4
    assert d4["decisions"][0]["status"] == "cache_hit_applied", d4
    assert d4["assumption_notice"] is not None and "PROVED" in d4["assumption_notice"]
    assert subprocess.check_output([str(p4)], text=True).strip() == "0 1"

    record = next(r for r in json.loads(index.read_bytes())["tv_records"].values() if r["tv_verified"])
    proof = cache_d / record["tv_bundle_dir"] / "tv_bundle_scan_ascii16" / "manifest.json"
    assert record["tv_kinds"] == {"scan_ascii16": "bundle"}
    assert d4["tv_reports"][0]["tu_tv_skipped"] is False
    original = proof.read_bytes()
    proof.write_text("{}")
    retry = json.loads(subprocess.check_output(r4.args, env=env_nosolver))
    assert retry["decisions"][0]["status"] == "tv_rejected", retry
    proof.write_bytes(original)

    stdout_cmd = r4.args[r4.args.index("--") + 1:-2] + ["-S", "-o", "-"]
    with patch("pulse_opt.build_driver.validate_tu_patch", side_effect=AssertionError("unexpected TV")):
        rc, report = run_build_driver(stdout_cmd, tc, cached_only=True, evidence="user-asserted",
                                      target_specs=["scan_ascii16"], cache_dir=cache_d, passthrough_io=False)
    assert rc == 0 and not report["decisions"], report

    unused = tmp / "unused.d"
    unused.write_text("keep")
    for mode, output in [(["-c", "-MF", "unused.d"], "pure_ascii.o"),
                         (["-c", "-MFunused.d"], "pure_ascii.o"),
                         (["-c", "-MMD"], "pure_ascii.o"), (["-S"], "pure_ascii.s"),
                         (["-c", "-MD", "-MF", "custom.d"], "pure_ascii.o")]:
        result = subprocess.run(r4.args[:-2] + mode, cwd=tmp, capture_output=True, text=True, check=True)
        report = json.loads(result.stdout)
        assert report["decisions"][0]["status"] == "cache_hit_applied", report
        assert (tmp / output).is_file()
        assert unused.read_text() == "keep"
    for path in ("pure_ascii.d", "custom.d"):
        deps = (tmp / path).read_text()
        assert "patched_" not in deps and str(pure_c) in deps, deps

    index = cache_d / "index.json"
    original = index.read_text()
    forged = tmp / "forged.c"
    cmd = r4.args[r4.args.index("--") + 1:]
    norm = normalize_single_c_compiler_cmd(cmd, {pure_c.resolve()})
    for expr in ("sizeof(__func__) == 15U", "__builtin_LINE()", "0U"):
        data = json.loads(original)
        for entry in data["entries"].values():
            code = entry["c_code"].replace("{", "{ if (" + expr + ") return 7U;", 1)
            entry["c_code"] = code
            body = _replace_c_function_body(PURE_ASCII_C, "scan_ascii16", code)
            forged.write_text(f'#line 1 "{pure_c.resolve()}"\n' + body)
            pp = _tv_preprocessed_sha256(forged, norm, tc, orig_dir=pure_c.resolve().parent,
                                         source_paths={pure_c.resolve(), forged.resolve()})
            assert pp
            record: dict = next(r for r in data["tv_records"].values() if r["tv_verified"])
            record = dict(record, patched_tu_sha256=hashlib.sha256(forged.read_bytes()).hexdigest(),
                          patched_pp_sha256=pp, tv_verified=True)
            key = ProofCache.make_tv_key(
                record["orig_tu_sha256"], record["orig_pp_sha256"], record["patched_tu_sha256"], pp,
                record["compiler_flags_hash"], record["checker_digest"], record["fp_mode"],
                record["evidence"], record["width_bytes"], record["tv_targets"],
            )
            data["tv_records"][key] = record
        index.write_text(json.dumps(data))
        result = subprocess.run(r4.args, capture_output=True, text=True, check=True)
        report = json.loads(result.stdout)
        assert report["decisions"][0]["status"] == "cache_miss_skipped", report
    index.write_text(original)

    # 5. Flag drift back to `-O3` (without `-fno-strict-aliasing`) under `--cached-only`: still tv_rejected!
    p5 = tmp / "pure_o3_drift"
    r5 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_ascii16", "--cache-dir", str(cache_d),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", str(pure_c), "-o", str(p5),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d5 = json.loads(r5.stdout)
    assert d5["decisions"][0]["status"] == "tv_rejected", d5
    assert "cached_only_missing_or_rejected_tv_record" in d5["decisions"][0]["reason"], d5
    print("OK   p0/tv_record_gate : -O3 !tbaa rejected -> --cached-only stays tv_rejected -> -fno-strict-aliasing cache_hit_applied")


def test_p1_extern_probe_and_ux(tc, tmp: Path) -> None:
    # 1. Extern TU reference does NOT fail truth-table probe linking
    ext_c = tmp / "ext_tu.c"
    other_c = tmp / "other_tu.c"
    ext_c.write_text(EXTERN_REF_TU_C, encoding="utf-8")
    other_c.write_text(OTHER_TU_C, encoding="utf-8")
    ext_exe = tmp / "ext_app"
    ext_cache = tmp / "cache_ext"
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    r_ext = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "25s", "--evidence", "user-asserted",
            "--target-fn", "scan_ascii_ext16", "--cache-dir", str(ext_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            str(ext_c), str(other_c), "-o", str(ext_exe),
        ],
        capture_output=True, text=True, check=True,
    )
    d_ext = json.loads(r_ext.stdout)
    assert d_ext["compiler_rc"] == 0, d_ext
    by_fn = {x["fn_name"]: x for x in d_ext["decisions"]}
    assert by_fn["scan_ascii_ext16"]["status"] == "synthesized_applied", d_ext["decisions"]
    assert by_fn["scan_ascii_ext16"]["insn_delta"] < 0, d_ext["decisions"]
    assert subprocess.check_output([str(ext_exe)], text=True).strip() == "ok=0/1 ext=42"

    # 2. `.cpp` input suppresses PROVED & creates no cache dir
    clangxx = _clangxx_for(tc)
    cpp_src = tmp / "hello.cpp"
    cpp_src.write_text(SAMPLE_CPP, encoding="utf-8")
    cpp_exe = tmp / "hello_cpp"
    cpp_cache = tmp / "cache_cpp_only"
    r_cpp = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "10s", "--evidence", "user-asserted",
            "--target-fn", "nonexistent_cpp_fn", "--cache-dir", str(cpp_cache),
            "--",
            clangxx, *sdk, "-O2", str(cpp_src), "-o", str(cpp_exe),
        ],
        capture_output=True, text=True, check=True,
    )
    assert "PROVED" not in r_cpp.stdout, r_cpp.stdout
    assert "skipped_cpp" in r_cpp.stdout, r_cpp.stdout
    assert "target_fn_not_found" in r_cpp.stdout, r_cpp.stdout
    assert not cpp_cache.exists(), cpp_cache
    assert subprocess.check_output([str(cpp_exe)], text=True).strip() == "CPP_OK"

    # 3. Nonexistent `--target-fn` on C TU reports target_fn_not_found, suppresses PROVED, creates no cache dir
    pure_c = tmp / "pure_missing.c"
    pure_c.write_text(PURE_ASCII_C, encoding="utf-8")
    miss_exe = tmp / "miss_app"
    miss_cache = tmp / "cache_miss_fn"
    r_miss = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "10s", "--evidence", "user-asserted",
            "--target-fn", "does_not_exist_16", "--cache-dir", str(miss_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O2", "-fno-strict-aliasing", str(pure_c), "-o", str(miss_exe),
        ],
        capture_output=True, text=True, check=True,
    )
    d_miss = json.loads(r_miss.stdout)
    assert d_miss["compiler_rc"] == 0 and d_miss["assumption_notice"].startswith("NOT APPLIED") and "PROVED" not in d_miss["assumption_notice"], d_miss
    assert d_miss["decisions"][0]["status"] == "target_fn_not_found", d_miss
    assert d_miss["decisions"][0]["reason"] == "target_fn_not_found", d_miss
    assert not miss_cache.exists(), miss_cache
    print("OK   p1/extern_and_ux  : extern TU probe ok=0/1 ext=42, .cpp/missing-fn no PROVED & no empty cache dir")


def test_p0_imacros_and_context_tv_binding(tc, tmp: Path) -> None:
    """Same .c with ONLY `-imacros` changed A/B: B fails TV, A passes TV, B `--cached-only` stays tv_rejected.

    Explicitly asserts that orig_tu_sha256, patched_tu_sha256, compiler_flags_hash, checker_digest,
    fp_mode, evidence, width_bytes, and tv_targets are IDENTICAL between A and B while ONLY
    orig_pp_sha256 differs — proving the P0 cache-key collision is closed.
    """
    ab_c = tmp / "ab_scan.c"
    ab_c.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "static uint32_t scan_ab16(const uint8_t *p) {\n"
        "  uint32_t flag = (uint32_t)AB_EXTRA_MARKER;\n"
        "  (void)flag;\n"
        "  for (int i = 0; i < 16; i++) {\n"
        "    if (p[i] >= 0x80U) return 1U;\n"
        "  }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};\n"
        '  printf("%u %u\\n", scan_ab16(clean), scan_ab16(dirty));\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    cfg_h = tmp / "ab_cfg.h"
    cache_d = tmp / "cache_ab_imacros"
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    env_nosolver = {
        **os.environ,
        "PATH": "/usr/bin:/bin",
        "PULSE_OPT_CLANG": str(tc.clang),
        "PULSE_OPT_OBJDUMP": str(tc.objdump),
    }
    build_cmd = [
        str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
        "-imacros", str(cfg_h), str(ab_c), "-o", str(tmp / "ab_b1"),
    ]

    # 1. Variant B (`AB_EXTRA_MARKER=1`): kernel proof succeeds & caches candidate, TU TV rejects
    cfg_h.write_text("#define AB_EXTRA_MARKER 1\n", encoding="utf-8")
    with patch(
        "pulse_opt.build_driver.validate_tu_patch",
        return_value={"schema": "popt-tv-report-v1", "verified": False, "error": "variant_b_tv_rejected"},
    ):
        rc_b1, d_b1 = run_build_driver(
            build_cmd,
            tc,
            budget_sec=25.0,
            evidence="user-asserted",
            target_specs=["scan_ab16"],
            cache_dir=cache_d,
            passthrough_io=False,
        )
    assert rc_b1 == 0 and d_b1["tv_verified"] is False, d_b1
    assert d_b1["decisions"][0]["status"] == "tv_rejected", d_b1

    # 2. Variant A (`AB_EXTRA_MARKER=0`) with the EXACT same `.c` & `-imacros` path: real TV passes!
    cfg_h.write_text("#define AB_EXTRA_MARKER 0\n", encoding="utf-8")
    exe_a = tmp / "ab_a"
    r_a = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "25s", "--evidence", "user-asserted",
            "--target-fn", "scan_ab16", "--cache-dir", str(cache_d),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-imacros", str(cfg_h), str(ab_c), "-o", str(exe_a),
        ],
        capture_output=True, text=True, check=True,
    )
    d_a = json.loads(r_a.stdout)
    assert d_a["compiler_rc"] == 0 and d_a["tv_verified"] is True, d_a
    assert d_a["decisions"][0]["status"] in ("synthesized_applied", "cache_hit_applied"), d_a

    # Verify ONLY orig_pp_sha256 differs between recorded TV entries for A and B
    # (AB_EXTRA_MARKER lives inside the replaced function body, so patched_pp_sha256 matches).
    cache_ctx = ProofCache(cache_d)
    idx_data = cache_ctx._read_index_unlocked()
    tv_recs = list(idx_data["tv_records"].values())
    assert len(tv_recs) == 2, tv_recs
    r_fail = next(r for r in tv_recs if r["tv_verified"] is False)
    r_pass = next(r for r in tv_recs if r["tv_verified"] is True)
    for same_field in (
        "orig_tu_sha256",
        "patched_tu_sha256",
        "patched_pp_sha256",
        "compiler_flags_hash",
        "checker_digest",
        "fp_mode",
        "evidence",
        "width_bytes",
        "tv_targets",
    ):
        assert r_fail[same_field] == r_pass[same_field], (same_field, r_fail, r_pass)
    assert r_fail["orig_pp_sha256"] != r_pass["orig_pp_sha256"], (r_fail, r_pass)

    # 3. Back to Variant B under real `--cached-only` CLI: MUST stay tv_rejected!
    cfg_h.write_text("#define AB_EXTRA_MARKER 1\n", encoding="utf-8")
    exe_b2 = tmp / "ab_b2"
    r_b2 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_ab16", "--cache-dir", str(cache_d),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-imacros", str(cfg_h), str(ab_c), "-o", str(exe_b2),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d_b2 = json.loads(r_b2.stdout)
    assert d_b2["compiler_rc"] == 0 and d_b2["tv_verified"] is False, d_b2
    assert d_b2["decisions"][0]["status"] == "tv_rejected", d_b2
    assert "variant_b_tv_rejected" in d_b2["decisions"][0]["reason"], d_b2
    assert subprocess.check_output([str(exe_b2)], text=True).strip() == "0 1"

    # 4. Also verify evidence / width_bytes changes never reuse an existing TV record
    tc_fp = _toolchain_fingerprint(tc)
    assert len(tc_fp) == 16
    assert cache_ctx.lookup_tv_record(
        ProofCache.make_tv_key(
            r_pass["orig_tu_sha256"],
            r_pass["orig_pp_sha256"],
            r_pass["patched_tu_sha256"],
            r_pass["patched_pp_sha256"],
            r_pass["compiler_flags_hash"],
            tc_fp,
            "window",
            "user-asserted",
            32,
            ["scan_ab16"],
        )
    ) is None
    assert cache_ctx.lookup_tv_record(
        ProofCache.make_tv_key(
            r_pass["orig_tu_sha256"],
            r_pass["orig_pp_sha256"],
            r_pass["patched_tu_sha256"],
            r_pass["patched_pp_sha256"],
            r_pass["compiler_flags_hash"],
            tc_fp,
            "lhs-implied",
            "lhs-implied",
            16,
            ["scan_ab16"],
        )
    ) is None
    # End-to-end: switching width_bytes 16 -> 32 under --cached-only must not apply
    exe_w32 = tmp / "ab_w32"
    cfg_h.write_text("#define AB_EXTRA_MARKER 0\n", encoding="utf-8")
    r_w32 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted", "--bytes", "32",
            "--target-fn", "scan_ab16", "--cache-dir", str(cache_d),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-imacros", str(cfg_h), str(ab_c), "-o", str(exe_w32),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d_w32 = json.loads(r_w32.stdout)
    assert d_w32["decisions"][0]["status"] not in ("cache_hit_applied", "synthesized_applied"), d_w32
    assert d_w32["assumption_notice"].startswith("NOT APPLIED"), d_w32
    print("OK   p0/imacros_tv_key : -imacros A/B isolated (B rejected -> A passed -> B cached-only rejected), width/evidence bound")


def test_p1_cached_only_no_validate_tu_and_rsp(tc, tmp: Path) -> None:
    pure_c = tmp / "pure_nv.c"
    pure_c.write_text(PURE_ASCII_C, encoding="utf-8")
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    cache_d = tmp / "cache_nv"
    out_exe = tmp / "pure_nv"

    # 1. API: run_build_driver rejects cached_only=True + validate_tu=False
    try:
        run_build_driver(
            [str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(pure_c), "-o", str(out_exe)],
            tc,
            cached_only=True,
            validate_tu=False,
            evidence="user-asserted",
            target_specs=["scan_ascii16"],
            cache_dir=cache_d,
            passthrough_io=False,
        )
        raise AssertionError("expected ValueError for cached_only + not validate_tu")
    except ValueError as exc:
        assert "cached-only" in str(exc) and "no-validate-tu" in str(exc)

    # 2. CLI: --cached-only --no-validate-tu fails closed with exit 4
    r_cli = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--no-validate-tu", "--evidence", "user-asserted",
            "--target-fn", "scan_ascii16", "--cache-dir", str(cache_d),
            "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(pure_c), "-o", str(out_exe),
        ],
        capture_output=True, text=True, check=False,
    )
    assert r_cli.returncode == 4, (r_cli.returncode, r_cli.stderr)
    assert "no-validate-tu" in r_cli.stderr

    # 3. Normal build with --no-validate-tu records explicit assumption notice when applied
    r_nv = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "25s", "--no-validate-tu", "--evidence", "user-asserted",
            "--target-fn", "scan_ascii16", "--cache-dir", str(cache_d),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(pure_c), "-o", str(out_exe),
        ],
        capture_output=True, text=True, check=True,
    )
    d_nv = json.loads(r_nv.stdout)
    assert d_nv["compiler_rc"] == 0
    assert d_nv["decisions"][0]["status"] == "synthesized_applied", d_nv
    assert "TU TV disabled (--no-validate-tu)" in (d_nv.get("assumption_notice") or ""), d_nv

    # 4. @response_file fails closed with skipped_response_file
    rsp = tmp / "flags.rsp"
    rsp.write_text("-O3\n", encoding="utf-8")
    rsp_cache = tmp / "cache_rsp"
    rc_rsp, rep_rsp = run_build_driver(
        [str(tc.clang), *sdk, f"@{rsp}", str(pure_c), "-o", str(tmp / "pure_rsp")],
        tc,
        evidence="user-asserted",
        target_specs=["scan_ascii16"],
        cache_dir=rsp_cache,
        passthrough_io=False,
    )
    assert rc_rsp == 0
    assert any(d["status"] == "skipped_response_file" for d in rep_rsp["decisions"]), rep_rsp
    assert not any(d["status"] in ("cache_hit_applied", "synthesized_applied") for d in rep_rsp["decisions"]), rep_rsp
    assert not rsp_cache.exists()
    print("OK   p1/flags_and_rsp  : --cached-only --no-validate-tu refused, --no-validate-tu notice set, @rsp skipped")


def test_p1_mixed_language_and_maintain_empty(tc, tmp: Path) -> None:
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    mixed_dir = tmp / "mixed"
    mixed_dir.mkdir()
    foo_c = mixed_dir / "foo.c"
    bar_cpp = mixed_dir / "bar.cpp"
    foo_c.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "extern int cpp_mul2(int x);\n"
        "static uint32_t scan_mix16(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) {\n"
        "    if (p[i] >= 0x80U) return 1U;\n"
        "  }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};\n"
        '  printf("%u/%u/%d\\n", scan_mix16(clean), scan_mix16(dirty), cpp_mul2(21));\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    bar_cpp.write_text(
        'extern "C" int cpp_mul2(int x) { return sizeof(\'a\') == 1 ? x * 2 : -1; }\n',
        encoding="utf-8",
    )
    mix_exe = mixed_dir / "mix_app"
    mix_cache = tmp / "cache_mix"
    r_mix = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "25s", "--evidence", "user-asserted",
            "--target-fn", "scan_mix16", "--cache-dir", str(mix_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-x", "c", str(foo_c),
            "-x", "c++", str(bar_cpp),
            "-o", str(mix_exe),
        ],
        capture_output=True, text=True, check=True,
    )
    d_mix = json.loads(r_mix.stdout)
    assert d_mix["compiler_rc"] == 0, d_mix
    by_fn = {d["fn_name"]: d for d in d_mix["decisions"]}
    assert by_fn["scan_mix16"]["status"] == "synthesized_applied", d_mix["decisions"]
    assert by_fn["bar.cpp"]["status"] == "skipped_cpp", d_mix["decisions"]
    assert subprocess.check_output([str(mix_exe)], text=True).strip() == "0/1/42"

    # `-c -x c++ first.c -x c second.c` must NOT append `-o second.o` or emit target_fn_not_found
    multi_dir = tmp / "multi_c_cpp"
    multi_dir.mkdir()
    first_c = multi_dir / "first.c"
    second_c = multi_dir / "second.c"
    first_c.write_text("int first_fn(void) { return (int)sizeof('a'); }\n", encoding="utf-8")
    second_c.write_text(
        "#include <stdint.h>\n"
        "uint32_t second_scan16(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) { if (p[i] >= 0x80U) return 1U; }\n"
        "  return 0U;\n"
        "}\n",
        encoding="utf-8",
    )
    multi_cache = tmp / "cache_multi"
    r_multi = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "15s", "--evidence", "user-asserted",
            "--target-fn", "second_scan16", "--cache-dir", str(multi_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-c", "-x", "c++", str(first_c), "-x", "c", str(second_c),
        ],
        cwd=str(multi_dir),
        capture_output=True, text=True, check=True,
    )
    d_multi = json.loads(r_multi.stdout)
    assert d_multi["compiler_rc"] == 0, d_multi
    assert (multi_dir / "first.o").is_file() and (multi_dir / "second.o").is_file()
    statuses = {d["status"] for d in d_multi["decisions"]}
    assert "skipped_cpp" in statuses and "target_fn_not_found" not in statuses, d_multi["decisions"]

    # Uncreated cache dir passed to maintain_cache returns empty result without FileNotFoundError
    missing_cache = tmp / "never_created_maintain_cache"
    m_empty = maintain_cache(missing_cache, tc)
    assert m_empty["total_entries"] == 0 and m_empty["entries"] == []
    assert all(v == 0 for v in m_empty["summary"].values())
    assert not missing_cache.exists()
    print("OK   p1/mixed_maintain : -x c/-x c++ mixed build 0/1/42, -c multi-lang ok, missing cache maintain empty")


def test_pict_dogfood_v27(tmp: Path) -> None:
    pict_path = REPO / "build" / "pict" / "dogfood_v27.tsv"
    model = REPO / "verification/pict/dogfood_v27.pict"
    seeds = model.with_suffix(".seed.tsv")
    if not pict_path.is_file():
        pict_path = tmp / pict_path.name
        pict_path.write_bytes(subprocess.check_output(["pict", model, f"/e:{seeds}"]))
    import shutil
    if shutil.which("pict-check"):
        subprocess.run(["pict-check", model, seeds, pict_path], check=True)
    with pict_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) > 0

    c_src = tmp / "pict_sample.c"
    c_src.write_text("static uint32_t pf(const uint8_t *p) { return p[0]; }\n", encoding="utf-8")
    pattern_samples = {
        "posix_macro": ("#define MY_RET uint32_t\nstatic MY_RET scan_p(const uint8_t *p) { return p[0]; }\n", True),
        "typedef_ptr": ("typedef unsigned char u8;\nstatic int scan_p(const u8 *p) { return p[0]; }\n", True),
        "cpp_method": ("void f(const uint8_t *p) { if (scan_p(p)) { return; } }\n", False),
        "rust_chars": ("// pub fn scan_p(p: &[u8]) -> bool { false }\n", False),
        "include_only": ("#include <stdint.h>\n", False),
    }

    for idx, row in enumerate(rows):
        lang = row["LangMode"]
        build_mode = row["BuildMode"]
        tv_state = row["TVState"]
        cadical_ver = row["CadicalVersion"]
        scan_pat = row["ScanPattern"]
        assert cadical_ver in ("v1_7_3", "v3_1_0"), row

        if lang == "c":
            argv = ["clang", "-O3", str(c_src)]
            parsed = _parse_compiler_argv_ex(argv)
            assert len(parsed.c_indices) == 1 and not parsed.skipped_cpp_inputs, (idx, row)
        elif lang == "cpp_driver":
            argv = ["clang++", "-O3", str(c_src)]
            parsed = _parse_compiler_argv_ex(argv)
            assert not parsed.c_indices and len(parsed.skipped_cpp_inputs) == 1, (idx, row)
            assert tv_state == "missing", (idx, row)
        elif lang == "cpp_x_flag":
            argv = ["clang", "-O3", "-x", "c++", str(c_src)]
            parsed = _parse_compiler_argv_ex(argv)
            assert not parsed.c_indices and len(parsed.skipped_cpp_inputs) == 1, (idx, row)
            assert tv_state == "missing", (idx, row)
        else:
            raise AssertionError(f"unexpected LangMode: {lang!r}")

        # Exercise real ProofCache TV record gate across BuildMode x TVState
        row_cache = ProofCache(tmp / f"pict_tv_{idx}")
        base_args: dict[str, Any] = dict(
            orig_tu_sha256="a" * 64,
            orig_pp_sha256="b" * 64,
            patched_tu_sha256="c" * 64,
            patched_pp_sha256="f" * 64,
            compiler_flags_hash="d" * 64,
            checker_digest="e" * 16,
            fp_mode="window",
            evidence="user-asserted",
            width_bytes=16,
            tv_targets=["scan_p"],
        )
        if tv_state == "verified":
            row_cache.record_tv_result(**base_args, tv_verified=True, reason="")
        elif tv_state == "rejected":
            row_cache.record_tv_result(**base_args, tv_verified=False, reason="rejected")
        elif tv_state == "flag_drift":
            drifted_args: dict[str, Any] = {**base_args, "compiler_flags_hash": "f" * 64}
            row_cache.record_tv_result(**drifted_args, tv_verified=True, reason="")
        cur_k = ProofCache.make_tv_key(**base_args)
        rec = row_cache.lookup_tv_record(cur_k)
        eligible_for_replay = (lang == "c") and isinstance(rec, dict) and (rec.get("tv_verified") is True)
        expected_eligible = (lang == "c") and (tv_state == "verified")
        assert eligible_for_replay is expected_eligible, (idx, row, rec)

        snippet, expected_has_def = pattern_samples[scan_pat]
        assert _has_c_function_definition(snippet, "scan_p") is expected_has_def, (idx, row, scan_pat)
        assert isinstance(discover_ptr16_functions(snippet), list)

    print(f"OK   pict/dogfood_v27  : verified {len(rows)} PICT rows across LangMode/BuildMode/TVState/ScanPattern")


def test_r2_patched_macro_and_pthread_tv_invalidation(tc, tmp: Path) -> None:
    """Round 2 P0 regressions: patched-only intrinsic macro, -pthread _REENTRANT, and pp-failure fail-closed."""
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    env_nosolver = {
        **os.environ,
        "PATH": "/usr/bin:/bin",
        "PULSE_OPT_CLANG": str(tc.clang),
        "PULSE_OPT_OBJDUMP": str(tc.objdump),
    }

    # 1. Patched-only intrinsic macro change (orig TU never includes the intrinsic header)
    wrap_inc = tmp / "wrap_inc"
    wrap_inc.mkdir()
    for hdr in ("arm_neon.h", "emmintrin.h", "immintrin.h"):
        (wrap_inc / hdr).write_text(
            f"#include_next <{hdr}>\n"
            "#ifndef POPT_PATCHED_MACRO\n"
            "#define POPT_PATCHED_MACRO 1\n"
            "#endif\n"
            "#ifndef _POPT_TEST_PATCHED_MACRO_VAL_DEFINED\n"
            "#define _POPT_TEST_PATCHED_MACRO_VAL_DEFINED 1\n"
            "enum { _popt_test_patched_macro_val = POPT_PATCHED_MACRO };\n"
            "#endif\n",
            encoding="utf-8",
        )
    pm_c = tmp / "patched_macro.c"
    pm_c.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "static uint32_t scan_lt16(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) { if (p[i] == '<') return 1U; }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g','<','i','j','k','l','m','n','o','p'};\n"
        '  printf("%u %u\\n", scan_lt16(clean), scan_lt16(dirty));\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    pm_cfg = tmp / "pm_cfg.h"
    pm_cfg.write_text("#define POPT_PATCHED_MACRO 1\n", encoding="utf-8")
    pm_cache = tmp / "cache_pm"

    pm_exe1 = tmp / "pm1"
    r_pm1 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "25s", "--evidence", "user-asserted",
            "--target-fn", "scan_lt16", "--cache-dir", str(pm_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-I", str(wrap_inc), "-imacros", str(pm_cfg),
            str(pm_c), "-o", str(pm_exe1),
        ],
        capture_output=True, text=True, check=True,
    )
    d_pm1 = json.loads(r_pm1.stdout)
    assert d_pm1["compiler_rc"] == 0 and d_pm1["tv_verified"] is True, d_pm1
    assert d_pm1["decisions"][0]["status"] == "synthesized_applied", d_pm1

    # Confirm orig_pp_sha256 is unchanged while patched_pp_sha256 changes after flipping POPT_PATCHED_MACRO
    pm_cmd = [
        str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
        "-I", str(wrap_inc), "-imacros", str(pm_cfg),
        str(pm_c), "-o", str(pm_exe1),
    ]
    norm_pm = normalize_single_c_compiler_cmd(pm_cmd, {pm_c.resolve()})
    orig_pp_1 = _tv_preprocessed_sha256(pm_c, norm_pm, tc, orig_dir=pm_c.parent, source_paths={pm_c.resolve()})
    pm_cfg.write_text("#define POPT_PATCHED_MACRO 2\n", encoding="utf-8")
    orig_pp_2 = _tv_preprocessed_sha256(pm_c, norm_pm, tc, orig_dir=pm_c.parent, source_paths={pm_c.resolve()})
    assert orig_pp_1 is not None and orig_pp_1 == orig_pp_2

    pm_exe2 = tmp / "pm2"
    r_pm2 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_lt16", "--cache-dir", str(pm_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-I", str(wrap_inc), "-imacros", str(pm_cfg),
            str(pm_c), "-o", str(pm_exe2),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d_pm2 = json.loads(r_pm2.stdout)
    assert d_pm2["compiler_rc"] == 0 and d_pm2["tv_verified"] is False, d_pm2
    assert d_pm2["decisions"][0]["status"] == "tv_rejected", d_pm2
    assert subprocess.check_output([str(pm_exe2)], text=True).strip() == "0 1"

    # 2. -pthread + #ifdef _REENTRANT header update invalidates --cached-only TV record
    reent_dir = tmp / "reent"
    reent_dir.mkdir()
    reent_h = reent_dir / "reent_cfg.h"
    reent_c = reent_dir / "reent.c"
    reent_h.write_text(
        "#ifdef _REENTRANT\n#define REENT_TAG 1\n#else\n#define REENT_TAG 0\n#endif\n",
        encoding="utf-8",
    )
    reent_c.write_text(
        '#include <stdint.h>\n'
        '#include <stdio.h>\n'
        '#include "reent_cfg.h"\n'
        "static uint32_t scan_reent16(const uint8_t *p) {\n"
        "  (void)REENT_TAG;\n"
        "  for (int i = 0; i < 16; i++) { if (p[i] >= 0x80U) return 1U; }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};\n"
        '  printf("%u %u\\n", scan_reent16(clean), scan_reent16(dirty));\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    reent_cache = tmp / "cache_reent"
    re1 = tmp / "re1"
    r_re1 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--budget", "25s", "--evidence", "user-asserted",
            "--target-fn", "scan_reent16", "--cache-dir", str(reent_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", "-pthread",
            str(reent_c), "-o", str(re1),
        ],
        capture_output=True, text=True, check=True,
    )
    d_re1 = json.loads(r_re1.stdout)
    assert d_re1["compiler_rc"] == 0 and d_re1["tv_verified"] is True, d_re1
    assert d_re1["decisions"][0]["status"] == "synthesized_applied", d_re1

    re_cmd = [str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", "-pthread", str(reent_c), "-o", str(re1)]
    norm_re = normalize_single_c_compiler_cmd(re_cmd, {reent_c.resolve()})
    re_pp_1 = _tv_preprocessed_sha256(reent_c, norm_re, tc, orig_dir=reent_dir, source_paths={reent_c.resolve()})
    reent_h.write_text(
        "#ifdef _REENTRANT\n#define REENT_TAG 2\n#else\n#define REENT_TAG 0\n#endif\n",
        encoding="utf-8",
    )
    re_pp_2 = _tv_preprocessed_sha256(reent_c, norm_re, tc, orig_dir=reent_dir, source_paths={reent_c.resolve()})
    assert re_pp_1 is not None and re_pp_2 is not None and re_pp_1 != re_pp_2

    re2 = tmp / "re2"
    r_re2 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_reent16", "--cache-dir", str(reent_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", "-pthread",
            str(reent_c), "-o", str(re2),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d_re2 = json.loads(r_re2.stdout)
    assert d_re2["compiler_rc"] == 0, d_re2
    assert d_re2["decisions"][0]["status"] in ("tv_rejected", "cache_miss_skipped"), d_re2
    assert d_re2["tv_verified"] in (False, None), d_re2
    assert subprocess.check_output([str(re2)], text=True).strip() == "0 1"

    # 3. Preprocessing failure fails closed (no raw_fallback persistence, cached-only rejected)
    bad_cache = ProofCache(tmp / "cache_raw_fb")
    for bad_orig, bad_patched in [("raw_fallback:abc", "b" * 64), ("a" * 64, "raw_fallback:def"), ("", "b" * 64)]:
        try:
            bad_cache.record_tv_result(
                orig_tu_sha256="a" * 64,
                orig_pp_sha256=bad_orig,
                patched_tu_sha256="c" * 64,
                patched_pp_sha256=bad_patched,
                compiler_flags_hash="d" * 64,
                checker_digest="e" * 16,
                fp_mode="window",
                evidence="user-asserted",
                width_bytes=16,
                tv_targets=["scan_reent16"],
                tv_verified=True,
            )
            raise AssertionError("expected ValueError for invalid TV pp hash")
        except ValueError:
            pass

    reent_h.write_text(
        "#ifdef _REENTRANT\n#define REENT_TAG 1\n#else\n#define REENT_TAG 0\n#endif\n",
        encoding="utf-8",
    )
    with patch("pulse_opt.build_driver._tv_preprocessed_sha256", return_value=None):
        rc_pp, rep_pp = run_build_driver(
            [str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", "-pthread", str(reent_c), "-o", str(tmp / "re3")],
            tc,
            cached_only=True,
            evidence="user-asserted",
            target_specs=["scan_reent16"],
            cache_dir=reent_cache,
            passthrough_io=False,
        )
    assert rc_pp == 0 and rep_pp["tv_verified"] is False, rep_pp
    assert rep_pp["decisions"][0]["status"] == "tv_rejected", rep_pp
    assert rep_pp["decisions"][0]["reason"] == "tv_preprocess_failed_cannot_verify_cache", rep_pp
    print("OK   r2/pp_tv_binding  : patched-only macro & -pthread _REENTRANT invalidate cache; pp fail closes")


def test_r2_clang_fingerprint_and_rsp_and_cpp_drivers(tc, tmp: Path) -> None:
    """Round 2 P1 regressions: binary SHA-256 fingerprint, -o @rsp, wrapper/C++ drivers & clang++ -x c."""
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []

    # 1. Identical --version output from two distinct binaries yields distinct fingerprints
    bin_a = tmp / "fake_clang_a"
    bin_b = tmp / "fake_clang_b"
    bin_a.write_text("#!/bin/sh\n# binary-variant-A\necho 'fake clang version 99.0.0'\n", encoding="utf-8")
    bin_b.write_text("#!/bin/sh\n# binary-variant-B-extra\necho 'fake clang version 99.0.0'\n", encoding="utf-8")
    bin_a.chmod(0o755)
    bin_b.chmod(0o755)
    fp_a = _clang_fingerprint_bytes(bin_a)
    fp_b = _clang_fingerprint_bytes(bin_b)
    assert fp_a.startswith(b"fake clang version 99.0.0\n\0")
    assert fp_b.startswith(b"fake clang version 99.0.0\n\0")
    assert fp_a != fp_b

    # 2. -o @args.rsp fails closed with skipped_response_file
    pure_c = tmp / "rsp_opt_arg.c"
    pure_c.write_text(PURE_ASCII_C, encoding="utf-8")
    p_rsp_opt = _parse_compiler_argv_ex(["clang", "-O3", str(pure_c), "-o", "@args.rsp"])
    assert p_rsp_opt.has_response_file is True

    rsp_file = tmp / "out_args.rsp"
    out_rsp_exe = tmp / "rsp_out_exe"
    rsp_file.write_text(f"{out_rsp_exe}\n", encoding="utf-8")
    rsp_cache = tmp / "cache_rsp_opt"
    rc_rsp, rep_rsp = run_build_driver(
        [str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(pure_c), "-o", f"@{rsp_file}"],
        tc,
        evidence="user-asserted",
        target_specs=["scan_ascii16"],
        cache_dir=rsp_cache,
        passthrough_io=False,
    )
    assert rc_rsp == 0 or any(d["status"] == "skipped_response_file" for d in rep_rsp["decisions"]), rep_rsp
    assert any(d["status"] == "skipped_response_file" for d in rep_rsp["decisions"]), rep_rsp
    assert not any(d["status"] in ("cache_hit_applied", "synthesized_applied") for d in rep_rsp["decisions"]), rep_rsp
    assert not rsp_cache.exists()

    # 3. C++ drivers (em++, afl-clang-fast++, mpicxx, mpic++, zig c++, env -u X clang++, clang++ -x c)
    assert _compiler_driver_index(["env", "-u", "FOO", "clang++", str(pure_c)]) == 3
    assert _compiler_driver_index(["env", "FOO=1", "clang++", str(pure_c)]) == 2
    assert _compiler_driver_index(["zig", "c++", str(pure_c)]) == 1
    assert _compiler_driver_index(["env", "-u", "BAR", "zig", "c++", str(pure_c)]) == 4
    for drv_cmd in [
        ["em++", "-O3", str(pure_c)],
        ["afl-clang-fast++", "-O3", str(pure_c)],
        ["mpicxx", "-O3", str(pure_c)],
        ["mpic++", "-O3", str(pure_c)],
        ["zig", "c++", "-O3", str(pure_c)],
        ["env", "-u", "X", "clang++", "-O3", str(pure_c)],
        ["env", "FOO=1", "clang++", "-O3", str(pure_c)],
        ["clang++", "-x", "c", "-O3", str(pure_c)],
    ]:
        assert _is_cpp_compiler_cmd(drv_cmd), drv_cmd
        parsed = _parse_compiler_argv_ex(drv_cmd)
        assert parsed.is_cpp_driver is True, drv_cmd
        assert not parsed.c_indices and len(parsed.skipped_cpp_inputs) == 1, (drv_cmd, parsed)

    # End-to-end: clang++ -x c diff.c must skip fail-closed
    clangxx = _clangxx_for(tc)
    diff_c = tmp / "diff_xc.c"
    diff_c.write_text(DIFF_C, encoding="utf-8")
    xc_cache = tmp / "cache_cpp_xc"
    xc_exe = tmp / "diff_xc_app"
    rc_xc, rep_xc = run_build_driver(
        [clangxx, *sdk, "-O3", "-x", "c", str(diff_c), "-o", str(xc_exe)],
        tc,
        evidence="user-asserted",
        target_specs=["scan16"],
        cache_dir=xc_cache,
        passthrough_io=False,
    )
    assert rc_xc == 0
    assert rep_xc["decisions"][0]["status"] == "skipped_cpp", rep_xc
    assert not xc_cache.exists()
    print("OK   r2/fp_rsp_cpp     : binary sha256 fp, -o @rsp, em++/mpicxx/zig c++/env -u/clang++ -x c verified")


def test_r2_mixed_dir_iquote_isolation(tc, tmp: Path) -> None:
    """Round 2 P1 regression: mixed-dir C + C++ TUs must NOT leak `-iquote a` into `b/bar.cpp`."""
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    dir_a = tmp / "md_a"
    dir_b = tmp / "md_b"
    dir_shared = tmp / "md_shared"
    dir_a.mkdir()
    dir_b.mkdir()
    dir_shared.mkdir()

    (dir_a / "config.h").write_text("#define CONFIG_VAL 999\n", encoding="utf-8")
    (dir_shared / "config.h").write_text("#define CONFIG_VAL 42\n", encoding="utf-8")
    foo_c = dir_a / "foo.c"
    bar_cpp = dir_b / "bar.cpp"
    foo_c.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "extern int bar_cfg(void);\n"
        "static uint32_t scan_md16(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) { if (p[i] >= 0x80U) return 1U; }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};\n"
        '  printf("%u/%u/%d\\n", scan_md16(clean), scan_md16(dirty), bar_cfg());\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    bar_cpp.write_text(
        '#include "config.h"\n'
        'extern "C" int bar_cfg(void) { return CONFIG_VAL; }\n',
        encoding="utf-8",
    )
    md_exe = tmp / "md_app"
    md_cache = tmp / "cache_md"
    rc_md, rep_md = run_build_driver(
        [
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-I", str(dir_shared),
            "-x", "c", str(foo_c),
            "-x", "c++", str(bar_cpp),
            "-o", str(md_exe),
        ],
        tc,
        budget_sec=25.0,
        evidence="user-asserted",
        target_specs=["scan_md16"],
        cache_dir=md_cache,
        passthrough_io=False,
    )
    assert rc_md == 0, rep_md
    assert not any(d["status"] in ("cache_hit_applied", "synthesized_applied") for d in rep_md["decisions"]), rep_md
    assert not md_cache.exists()
    assert subprocess.check_output([str(md_exe)], text=True).strip() == "0/1/42"
    print("OK   r2/mixed_dir_iq   : a/foo.c + b/bar.cpp skipped cleanly, bar.cpp reads shared/config.h (42)")


def test_r3_wrapper_non_clang_and_iquote_hijack(tc, tmp: Path) -> None:
    """Round 3 regressions: env/flagged wrappers, non-Clang drivers, driver-fp TV hash, nested -iquote hijack."""
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    env_nosolver = {
        **os.environ,
        "PATH": "/usr/bin:/bin",
        "PULSE_OPT_CLANG": str(tc.clang),
        "PULSE_OPT_OBJDUMP": str(tc.objdump),
    }

    # 1. env -C other clang ... and env CPATH=... clang ... skip fail-closed (skipped_wrapper_env)
    other_dir = tmp / "r3_env_other"
    other_dir.mkdir()
    rel_c = other_dir / "rel.c"
    rel_c.write_text(PURE_ASCII_C, encoding="utf-8")
    env_cache = tmp / "cache_r3_env"
    env_exe1 = tmp / "r3_env_exe1"
    rc_e1, rep_e1 = run_build_driver(
        ["env", "-C", str(other_dir), str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", "rel.c", "-o", str(env_exe1)],
        tc,
        evidence="user-asserted",
        target_specs=["scan_ascii16"],
        cache_dir=env_cache,
        passthrough_io=False,
    )
    assert rc_e1 == 0, rep_e1
    assert any(d["status"] == "skipped_wrapper_env" for d in rep_e1["decisions"]), rep_e1
    assert not any(d["status"] in ("cache_hit_applied", "synthesized_applied") for d in rep_e1["decisions"]), rep_e1
    assert not env_cache.exists()
    assert subprocess.check_output([str(env_exe1)], text=True).strip() == "0 1"

    inc_cpath = tmp / "r3_cpath"
    inc_cpath.mkdir()
    (inc_cpath / "cpath_hdr.h").write_text("#define CPATH_MARK 7\n", encoding="utf-8")
    cpath_c = tmp / "r3_cpath.c"
    cpath_c.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <cpath_hdr.h>\n"
        "static uint32_t scan_cp16(const uint8_t *p) {\n"
        "  (void)CPATH_MARK;\n"
        "  for (int i = 0; i < 16; i++) { if (p[i] >= 0x80U) return 1U; }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};\n"
        '  printf("%u %u %d\\n", scan_cp16(clean), scan_cp16(dirty), CPATH_MARK);\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    env_exe2 = tmp / "r3_env_exe2"
    rc_e2, rep_e2 = run_build_driver(
        ["env", f"CPATH={inc_cpath}", str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(cpath_c), "-o", str(env_exe2)],
        tc,
        evidence="user-asserted",
        target_specs=["scan_cp16"],
        cache_dir=env_cache,
        passthrough_io=False,
    )
    assert rc_e2 == 0, rep_e2
    assert any(d["status"] == "skipped_wrapper_env" for d in rep_e2["decisions"]), rep_e2
    assert not env_cache.exists()
    assert subprocess.check_output([str(env_exe2)], text=True).strip() == "0 1 7"

    # env -u FOO clang++ retains C++ detection AND sets wrapper_skip_reason
    p_env_cpp = _parse_compiler_argv_ex(["env", "-u", "FOO", "clang++", "-O3", str(rel_c)])
    assert p_env_cpp.is_cpp_driver is True and p_env_cpp.wrapper_skip_reason == "env_wrapper_not_supported"

    # Flagged launcher wrapper (ccache -o compression=true clang++ / clang) skips fail-closed
    shim_dir = tmp / "r3_shims"
    shim_dir.mkdir()
    fake_ccache = shim_dir / "ccache"
    fake_ccache.write_text('#!/bin/sh\n# skip -o <val>\nshift 2\nexec "$@"\n', encoding="utf-8")
    fake_ccache.chmod(0o755)
    fake_sccache = shim_dir / "sccache"
    fake_sccache.write_text('#!/bin/sh\n# skip --show-stats\nshift 1\nexec "$@"\n', encoding="utf-8")
    fake_sccache.chmod(0o755)
    clangxx = _clangxx_for(tc)
    for idx_fw, flagged_cmd in enumerate([
        [str(fake_ccache), "-o", "compression=true", clangxx, *sdk, "-O3", str(rel_c), "-o", str(tmp / "fw_0")],
        [str(fake_ccache), "-o", "compression=true", str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(rel_c), "-o", str(tmp / "fw_1")],
        [str(fake_sccache), "--show-stats", str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(rel_c), "-o", str(tmp / "fw_2")],
    ]):
        p_fw = _parse_compiler_argv_ex(flagged_cmd)
        assert p_fw.wrapper_skip_reason is not None and "wrapper_with_flags" in p_fw.wrapper_skip_reason, (flagged_cmd, p_fw)
        fw_cache = tmp / f"cache_r3_fw_{idx_fw}"
        rc_fw, rep_fw = run_build_driver(
            flagged_cmd,
            tc,
            evidence="user-asserted",
            target_specs=["scan_ascii16"],
            cache_dir=fw_cache,
            passthrough_io=False,
        )
        assert rc_fw == 0, (flagged_cmd, rep_fw)
        assert any(d["status"] == "skipped_wrapper_env" for d in rep_fw["decisions"]), (flagged_cmd, rep_fw)
        assert not any(d["status"] in ("cache_hit_applied", "synthesized_applied") for d in rep_fw["decisions"]), rep_fw
        assert not fw_cache.exists()
        assert subprocess.check_output([str(tmp / f"fw_{idx_fw}")], text=True).strip() == "0 1"

    # 2. Non-Clang drivers (simulated gcc-14 script and non-gcc-named non-clang script) skip fail-closed
    fake_gcc = tmp / "gcc-14"
    fake_gcc.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "gcc-14 (GCC) 14.2.0"; exit 0; fi\nexec "{tc.clang}" "$@"\n',
        encoding="utf-8",
    )
    fake_gcc.chmod(0o755)
    gcc_cache = tmp / "cache_r3_gcc"
    gcc_exe = tmp / "r3_gcc_exe"
    rc_g, rep_g = run_build_driver(
        [str(fake_gcc), *sdk, "-O3", "-fno-strict-aliasing", str(rel_c), "-o", str(gcc_exe)],
        tc,
        evidence="user-asserted",
        target_specs=["scan_ascii16"],
        cache_dir=gcc_cache,
        passthrough_io=False,
    )
    assert rc_g == 0, rep_g
    assert any(d["status"] == "skipped_non_clang_driver" for d in rep_g["decisions"]), rep_g
    assert not any(d["status"] in ("cache_hit_applied", "synthesized_applied") for d in rep_g["decisions"]), rep_g
    assert not gcc_cache.exists()
    assert subprocess.check_output([str(gcc_exe)], text=True).strip() == "0 1"

    fake_mycc = tmp / "mycc"
    fake_mycc.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "MyCC 1.0.0"; exit 0; fi\nexec "{tc.clang}" "$@"\n',
        encoding="utf-8",
    )
    fake_mycc.chmod(0o755)
    mycc_exe = tmp / "r3_mycc_exe"
    rc_m, rep_m = run_build_driver(
        [str(fake_mycc), *sdk, "-O3", "-fno-strict-aliasing", str(rel_c), "-o", str(mycc_exe)],
        tc,
        evidence="user-asserted",
        target_specs=["scan_ascii16"],
        cache_dir=gcc_cache,
        passthrough_io=False,
    )
    assert rc_m == 0, rep_m
    assert any(d["status"] == "skipped_non_clang_driver" for d in rep_m["decisions"]), rep_m
    assert not gcc_cache.exists()
    assert subprocess.check_output([str(mycc_exe)], text=True).strip() == "0 1"

    # _tv_compiler_flags_hash binds real driver binary fingerprint (same --version, different bytes)
    drv_a = tmp / "clang_drv_a"
    drv_b = tmp / "clang_drv_b"
    drv_a.write_text("#!/bin/sh\n# variant-A\necho 'clang version 99.0.0'\n", encoding="utf-8")
    drv_b.write_text("#!/bin/sh\n# variant-B-diff\necho 'clang version 99.0.0'\n", encoding="utf-8")
    drv_a.chmod(0o755)
    drv_b.chmod(0o755)
    h_a = _tv_compiler_flags_hash([str(drv_a), "-O3", "-fno-strict-aliasing", str(rel_c)], rel_c)
    h_b = _tv_compiler_flags_hash([str(drv_b), "-O3", "-fno-strict-aliasing", str(rel_c)], rel_c)
    assert h_a != h_b, (h_a, h_b)

    # 3. Nested header -iquote hijack detection (src/main.c -> "sub/inner.h" -> "config.h")
    iq_root = tmp / "r3_iq"
    iq_src = iq_root / "src"
    iq_sub = iq_src / "sub"
    iq_shared = iq_root / "shared"
    iq_sub.mkdir(parents=True)
    iq_shared.mkdir(parents=True)
    (iq_shared / "config.h").write_text("#define CFG_VAL 42\n#define CFG_UNUSED 1\n", encoding="utf-8")
    (iq_sub / "inner.h").write_text('#include "config.h"\n', encoding="utf-8")
    iq_main = iq_src / "main.c"
    iq_main.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        '#include "sub/inner.h"\n'
        "static uint32_t scan_iq16(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) { if (p[i] >= 0x80U) return 1U; }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};\n"
        '  printf("%u/%u/%d\\n", scan_iq16(clean), scan_iq16(dirty), CFG_VAL);\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    iq_cache = tmp / "cache_r3_iq"

    # 3a. Without src/config.h: normal build optimizes & caches cleanly
    iq_exe_ok = tmp / "r3_iq_ok"
    rc_iq0, rep_iq0 = run_build_driver(
        [str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", "-I", str(iq_shared), str(iq_main), "-o", str(iq_exe_ok)],
        tc,
        budget_sec=25.0,
        evidence="user-asserted",
        target_specs=["scan_iq16"],
        cache_dir=iq_cache,
        passthrough_io=False,
    )
    assert rc_iq0 == 0 and rep_iq0["tv_verified"] is True, rep_iq0
    assert rep_iq0["decisions"][0]["status"] == "synthesized_applied", rep_iq0
    assert subprocess.check_output([str(iq_exe_ok)], text=True).strip() == "0/1/42"

    # 3b. Introduce src/config.h with different content: BOTH normal and --cached-only reject!
    (iq_src / "config.h").write_text("#define CFG_VAL 999\n#define CFG_UNUSED 1\n", encoding="utf-8")
    iq_exe_hijack_n = tmp / "r3_iq_hijack_normal"
    rc_iq1, rep_iq1 = run_build_driver(
        [str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", "-I", str(iq_shared), str(iq_main), "-o", str(iq_exe_hijack_n)],
        tc,
        budget_sec=25.0,
        evidence="user-asserted",
        target_specs=["scan_iq16"],
        cache_dir=iq_cache,
        passthrough_io=False,
    )
    assert rc_iq1 == 0 and rep_iq1["tv_verified"] is False, rep_iq1
    assert rep_iq1["decisions"][0]["status"] == "tv_rejected", rep_iq1
    assert rep_iq1["decisions"][0]["reason"] == "iquote_changed_include_resolution", rep_iq1
    assert subprocess.check_output([str(iq_exe_hijack_n)], text=True).strip() == "0/1/42"

    iq_exe_hijack_c = tmp / "r3_iq_hijack_cached"
    r_iq2 = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_iq16", "--cache-dir", str(iq_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-I", str(iq_shared), str(iq_main), "-o", str(iq_exe_hijack_c),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d_iq2 = json.loads(r_iq2.stdout)
    assert d_iq2["compiler_rc"] == 0 and d_iq2["tv_verified"] is False, d_iq2
    assert d_iq2["decisions"][0]["status"] == "tv_rejected", d_iq2
    assert d_iq2["decisions"][0]["reason"] == "iquote_changed_include_resolution", d_iq2
    assert subprocess.check_output([str(iq_exe_hijack_c)], text=True).strip() == "0/1/42"

    # 3c. Even if src/config.h only alters an UNUSED macro, line-marker check still catches hijack!
    (iq_src / "config.h").write_text("#define CFG_VAL 42\n#define CFG_UNUSED 999\n", encoding="utf-8")
    iq_exe_unused = tmp / "r3_iq_hijack_unused"
    # The marker-aware key first misses. Populate it and exercise the TV gate again.
    for cached_only, expected in ((True, "cache_miss_skipped"), (False, "tv_rejected"), (True, "tv_rejected")):
        rc_iq3, rep_iq3 = run_build_driver(
            [str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", "-I", str(iq_shared), str(iq_main), "-o", str(iq_exe_unused)],
            tc,
            cached_only=cached_only,
            budget_sec=25.0,
            evidence="user-asserted",
            target_specs=["scan_iq16"],
            cache_dir=iq_cache,
            passthrough_io=False,
        )
        assert rc_iq3 == 0 and rep_iq3["decisions"][0]["status"] == expected, rep_iq3
        if expected == "tv_rejected":
            assert rep_iq3["tv_verified"] is False, rep_iq3
            assert rep_iq3["decisions"][0]["reason"] == "iquote_changed_include_resolution", rep_iq3
        assert subprocess.check_output([str(iq_exe_unused)], text=True).strip() == "0/1/42"
    print("OK   r3/wrap_gcc_iq    : env/flagged wrappers, gcc-14/mycc non-clang, driver-fp hash, nested -iquote hijack verified")


def test_r4_driver_mismatch_and_sibling_iquote(tc, tmp: Path) -> None:
    """Round 4 regressions: fake clang driver mismatch & same-dir sibling TU -iquote hijack."""
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    env_nosolver = {
        **os.environ,
        "PATH": "/usr/bin:/bin",
        "PULSE_OPT_CLANG": str(tc.clang),
        "PULSE_OPT_OBJDUMP": str(tc.objdump),
    }

    # (a) Fake driver that claims clang in --version but injects -DREAL_DRIVER=1
    drv_src = tmp / "r4_drv.c"
    drv_src.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#ifndef REAL_DRIVER\n"
        "#define REAL_DRIVER 0\n"
        "#endif\n"
        "static uint32_t scan_r4_drv(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) { if (p[i] >= 0x80U) return 1U; }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};\n"
        '  printf("%u/%u/%d\\n", scan_r4_drv(clean), scan_r4_drv(dirty), REAL_DRIVER);\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    fake_clang = tmp / "clang-fake-macro"
    fake_clang.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = "--version" ]; then exec "{tc.clang}" --version; fi\n'
        f'exec "{tc.clang}" -DREAL_DRIVER=1 "$@"\n',
        encoding="utf-8",
    )
    fake_clang.chmod(0o755)
    drv_cache = tmp / "cache_r4_drv"
    drv_exe_n = tmp / "r4_drv_normal"
    rc_dn, rep_dn = run_build_driver(
        [str(fake_clang), *sdk, "-O3", "-fno-strict-aliasing", str(drv_src), "-o", str(drv_exe_n)],
        tc,
        budget_sec=25.0,
        evidence="user-asserted",
        target_specs=["scan_r4_drv"],
        cache_dir=drv_cache,
        passthrough_io=False,
    )
    assert rc_dn == 0 and rep_dn["tv_verified"] is False, rep_dn
    assert rep_dn["decisions"][0]["status"] == "tv_rejected", rep_dn
    assert rep_dn["decisions"][0]["reason"] == "driver_preprocess_mismatch_with_tv_clang", rep_dn
    assert subprocess.check_output([str(drv_exe_n)], text=True).strip() == "0/1/1"

    drv_exe_c = tmp / "r4_drv_cached"
    rc_dc, rep_dc = run_build_driver(
        [str(fake_clang), *sdk, "-O3", "-fno-strict-aliasing", str(drv_src), "-o", str(drv_exe_c)],
        tc,
        cached_only=True,
        evidence="user-asserted",
        target_specs=["scan_r4_drv"],
        cache_dir=drv_cache,
        passthrough_io=False,
    )
    assert rc_dc == 0 and rep_dc["tv_verified"] is False, rep_dc
    assert rep_dc["decisions"][0]["status"] == "tv_rejected", rep_dc
    assert rep_dc["decisions"][0]["reason"] == "driver_preprocess_mismatch_with_tv_clang", rep_dc
    assert subprocess.check_output([str(drv_exe_c)], text=True).strip() == "0/1/1"

    # (b) Same-directory dir/foo.c + dir/bar.cpp (sub/inner.h -> config.h):
    #     adding -iquote dir must NOT change bar.cpp's resolution from shared/config.h (42) to dir/config.h (999)
    sib_dir = tmp / "r4_sib"
    sib_sub = sib_dir / "sub"
    sib_shared = tmp / "r4_shared"
    sib_sub.mkdir(parents=True)
    sib_shared.mkdir(parents=True)
    (sib_dir / "config.h").write_text("#define CFG_VAL 999\n", encoding="utf-8")
    (sib_shared / "config.h").write_text("#define CFG_VAL 42\n", encoding="utf-8")
    (sib_sub / "inner.h").write_text('#include "config.h"\n', encoding="utf-8")
    foo_c = sib_dir / "foo.c"
    bar_cpp = sib_dir / "bar.cpp"
    foo_c.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "extern int bar_cfg(void);\n"
        "static uint32_t scan_r4_sib(const uint8_t *p) {\n"
        "  for (int i = 0; i < 16; i++) { if (p[i] >= 0x80U) return 1U; }\n"
        "  return 0U;\n"
        "}\n"
        "int main(void) {\n"
        "  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};\n"
        "  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};\n"
        '  printf("%u/%u/%d\\n", scan_r4_sib(clean), scan_r4_sib(dirty), bar_cfg());\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    bar_cpp.write_text(
        '#include "sub/inner.h"\n'
        'extern "C" int bar_cfg(void) { return CFG_VAL; }\n',
        encoding="utf-8",
    )
    sib_cache = tmp / "cache_r4_sib"
    sib_exe_n = tmp / "r4_sib_normal"
    rc_sn, rep_sn = run_build_driver(
        [
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-I", str(sib_shared),
            "-x", "c", str(foo_c),
            "-x", "c++", str(bar_cpp),
            "-o", str(sib_exe_n),
        ],
        tc,
        budget_sec=25.0,
        evidence="user-asserted",
        target_specs=["scan_r4_sib"],
        cache_dir=sib_cache,
        passthrough_io=False,
    )
    assert rc_sn == 0 and rep_sn["tv_verified"] is False, rep_sn
    by_fn_sn = {d["fn_name"]: d for d in rep_sn["decisions"]}
    assert by_fn_sn["scan_r4_sib"]["status"] == "tv_rejected", rep_sn["decisions"]
    assert by_fn_sn["scan_r4_sib"]["reason"] == "iquote_changed_sibling_tu_resolution", rep_sn["decisions"]
    assert subprocess.check_output([str(sib_exe_n)], text=True).strip() == "0/1/42"

    sib_exe_c = tmp / "r4_sib_cached"
    r_sc = subprocess.run(
        [
            sys.executable, str(BIN), "build",
            "--cached-only", "--evidence", "user-asserted",
            "--target-fn", "scan_r4_sib", "--cache-dir", str(sib_cache),
            "--json", "--",
            str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing",
            "-I", str(sib_shared),
            "-x", "c", str(foo_c),
            "-x", "c++", str(bar_cpp),
            "-o", str(sib_exe_c),
        ],
        env=env_nosolver, capture_output=True, text=True, check=True,
    )
    d_sc = json.loads(r_sc.stdout)
    assert d_sc["compiler_rc"] == 0 and d_sc["tv_verified"] is False, d_sc
    by_fn_sc = {d["fn_name"]: d for d in d_sc["decisions"]}
    assert by_fn_sc["scan_r4_sib"]["status"] == "tv_rejected", d_sc["decisions"]
    assert by_fn_sc["scan_r4_sib"]["reason"] == "iquote_changed_sibling_tu_resolution", d_sc["decisions"]
    assert subprocess.check_output([str(sib_exe_c)], text=True).strip() == "0/1/42"
    print("OK   r4/drv_and_sib    : fake driver -DREAL_DRIVER rejected & same-dir sibling bar.cpp reads shared/config.h (42)")


def test_batch_a(tc, tmp: Path) -> None:
    from dataclasses import replace
    from pulse_opt.tv_validate import validate_tu_patch, _emit_tu_ir
    from pulse_opt.build_driver import _validate_cached_c_code

    src, alt = tmp / "batch.c", tmp / "alt.c"
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    cmd = [str(tc.clang), *sdk, "-O3", "-c", str(src)]
    for prefix in ("// bool f(int x) {", 'const char *s = "bool f(int x) {";',
                   "#if 0\nbool f(int x) { return 0; }\n#endif", ""):
        src.write_text(prefix + "\nstatic long int f(int x) { return 1L; }\n")
        alt.write_text(src.read_text().replace("1L", "4294967297L"))
        ll = tmp / "batch.ll"
        assert _emit_tu_ir(src, tmp, ["-O3"], tc, ll, force_keep_fns=["f"])[0]
        assert "i64 @__popt_tv_entry_f" in ll.read_text()
        assert not validate_tu_patch(src, alt, ["f"], cmd, tc)["verified"]
    for typ, ir_type in (("long int", "i64"), ("long long int", "i64"), ("unsigned int", "i32"), ("short", "i16")):
        src.write_text("#if 0\nint f(void) { return 1; }\n#endif\n"
                       f"static {typ} f(void) {{ return 2; }}\n{typ} g(void) {{ return f(); }}")
        assert _emit_tu_ir(src, tmp, ["-O3"], tc, ll, stub_fns=["f"])[0]
        assert f"{ir_type} @f(" in ll.read_text()
    for extra, label in [('int g(void) __asm__("odd name"); int g(void) {return 1;}', "odd name"),
                         ('__asm__(".byte 1");', "module asm")]:
        src.write_text("int f(int x) { return x; }\n" + extra)
        alt.write_text(src.read_text().replace("1", "2"))
        rep = validate_tu_patch(src, alt, ["f"], cmd, tc)
        assert not rep["verified"] and any(label in x for x in rep["unexpected_symbol_diffs"]), rep

    for token in ("__func__", "__FUNCTION__", "__PRETTY_FUNCTION__", "__builtin_LINE",
                  "__builtin_FILE", "__builtin_FUNCTION", "__STDC_VERSION__", "__CHAR_UNSIGNED__"):
        assert not _validate_cached_c_code("static inline uint32_t pulse_opt_cand(const uint8_t *p) {return sizeof(" + token + ");}")

    root = tmp / "tools-root"
    fake = replace(tc, pulse_equiv_root=root)
    for rel in ("bin/pequiv", "bin/pair-checker", "tools/pequiv-bundle.py"):
        tool = root / rel
        tool.parent.mkdir(exist_ok=True, parents=True)
        tool.write_text("v1")
        tool.chmod(0o755)
    fp = _toolchain_fingerprint(fake)
    def tv_key() -> str:
        return ProofCache.make_tv_key("a", "b", "c", "d", "flags", _toolchain_fingerprint(fake),
                                      "window", "user-asserted", 16, ["f"])

    old_key = tv_key()
    with patch("pulse_opt.__version__", "changed"):
        assert fp != _toolchain_fingerprint(fake) and tv_key() != old_key
    for tool in (root / "tools/pequiv-bundle.py", root / "bin/pequiv", root / "bin/pair-checker"):
        tool.write_text("v2")
        assert fp != _toolchain_fingerprint(fake) and tv_key() != old_key
        old_key = tv_key()
        fp = _toolchain_fingerprint(fake)
    tool.unlink()
    try:
        _toolchain_fingerprint(fake)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("accepted missing checker")

    cache = tmp / "bad-cache"
    cache.mkdir()
    obj = tmp / "batch.o"
    for mode in ("encoding", "index", "readonly"):
        src.write_bytes(PURE_ASCII_C.encode() + (b"// \xff\n" if mode == "encoding" else b""))
        if mode == "index":
            (cache / "index.json").write_text("{")
        if mode == "readonly":
            (cache / "index.json").unlink()
            cache.chmod(0o555)
        try:
            result = subprocess.run([sys.executable, str(BIN), "build", "--cache-dir", str(cache),
                                     "--target-fn", "scan_ascii16", "--evidence", "user-asserted",
                                     "--", *cmd, "-o", str(obj)], capture_output=True, check=True)
            assert obj.is_file() and b"warning: optimization skipped" in result.stderr, result
            obj.unlink()
        finally:
            cache.chmod(0o755)


def test_r1_tv(tc, tmp: Path) -> None:
    from pulse_opt.tv_validate import validate_tu_patch, _emit_tu_ir
    src, alt = tmp / "direct.c", tmp / "changed.c"
    cmd = [str(tc.clang), "-O3", "-c", str(src)]
    src.write_text("typedef unsigned char uint8_t;\nint f(const uint8_t *p) {\n#define MODE 1\nreturn 0; }\n"
                   "#ifndef MODE\n#define MODE 0\n#endif\nint g(void) {return MODE;}\n")
    alt.write_text(src.read_text().replace("#define MODE 1", ""))
    try:
        _replace_c_function_body(src.read_text(), "f", "int pulse_opt_cand(const uint8_t *p) {return 0;}")
    except ValueError as exc:
        assert str(exc) == "function body contains preprocessor directives"
    else:
        raise AssertionError("removed macro")
    assert not _emit_tu_ir(src, tmp, ["-O3"], tc, tmp / "stub.ll", stub_fns=["f"])[0]
    assert not validate_tu_patch(src, alt, ["f"], cmd, tc)["verified"]
    src.write_text("int f(int x) {return x;}\n")
    for prefix in ("static ", '__attribute__((visibility("hidden"))) ', ""):
        alt.write_text(prefix + src.read_text())
        rep = validate_tu_patch(src, alt, ["f"], cmd, tc)
        if prefix:
            assert not rep["verified"] and "target_abi:f" in rep["unexpected_symbol_diffs"], rep
        else:
            assert rep["verified"] and rep["assurance"]["level"] == "ir_identical", rep


def test_r1_build(tc, tmp: Path) -> None:
    from pulse_opt.build_driver import _quick_perf_gate
    with patch("pulse_opt.build_driver.render_driver_c", return_value="") as render, patch("pulse_opt.build_driver._run_bounded"):
        _quick_perf_gate(tmp / "a.c", "f", "none", "", {128}, 16, [], tc, tmp, kind="first_pos")
        assert render.call_args.kwargs["kind"] == "first_pos"

    root = tmp / "relative"
    (root / "src").mkdir(parents=True)
    source = PURE_ASCII_C.replace("0x80U", "LIMIT").replace("return 0;", "return __FILE__[0] == '/';")
    (root / "src/a.c").write_text("#ifndef LIMIT\n#define LIMIT 0x80U\n#endif\n" + source)
    (root / "src/other.c").write_text('#define LIMIT 1U\n#define scan_ascii16 other_scan\n#undef main\n#define main other_main\n#include "a.c"\n')
    wrapper = root / "clang-header"
    wrapper.write_text('#!/bin/sh\ncase " $* " in *" -ivfsoverlay "*) set -- -include stdlib.h "$@";; esac\n'
                       f'exec "{tc.clang}" "$@"\n')
    wrapper.chmod(0o755)
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    def build(driver, *extra, **kwargs):
        rc, rep = run_build_driver([str(driver), *sdk, "-O3", "-fno-strict-aliasing", "src/a.c", *extra, "-o", "app"],
                                   tc, budget_sec=25, evidence="user-asserted", target_specs=["scan_ascii16"],
                                   cache_dir=root / "cache", passthrough_io=False, **kwargs)
        assert rc == 0 and subprocess.check_output(["./app"]).strip() == b"0 1", rep
        return rep["decisions"][0]

    cwd = Path.cwd()
    try:
        os.chdir(root)
        with patch("pulse_opt.build_driver._quick_perf_gate", return_value=(True, "")) as gate:
            first = build(tc.clang, require_perf=True)
            assert first["status"] == "synthesized_applied" and gate.call_args.kwargs["kind"] == "any_true", first
            gate.return_value = (False, "stricter")
            assert build(tc.clang, require_perf=True, perf_policy="win")["status"] == "perf_rejected"
            assert gate.call_count == 2
        sibling = build(tc.clang, "src/other.c")
        assert sibling["status"] == "tv_rejected" and "sibling" in sibling["reason"], sibling
        driver = build(wrapper)
        assert driver["reason"] == "driver_preprocess_mismatch_with_tv_clang", driver
    finally:
        os.chdir(cwd)


def test_r2_tv_boundaries(tc, tmp: Path) -> None:
    from pulse_opt.tv_validate import validate_tu_patch, _emit_tu_ir
    src, alt = tmp / "counter.c", tmp / "replacement.c"
    cmd = [str(tc.clang), "-O3", "-c", str(src)]
    for prefix, macro in (("", "__COUNTER__"), ("#define NEXT __COUNTER__\n", "NEXT")):
        src.write_text(prefix + "int f(int x) { (void)" + macro + "; return x; } int g(void) { return __COUNTER__; }")
        alt.write_text(src.read_text().replace("(void)" + macro + "; ", ""))
        rep = validate_tu_patch(src, alt, ["f"], cmd, tc)
        assert not rep["verified"], rep
    for marker in ("%:", "??="):
        src.write_text("int f(int x) {\n" + marker + "define VALUE 1\nreturn x; }")
        try:
            _replace_c_function_body(src.read_text(), "f", "int pulse_opt_cand(int x) {return x;}")
        except ValueError as exc:
            assert "preprocessor directives" in str(exc)
        else:
            raise AssertionError(marker)
        ok, note = _emit_tu_ir(src, tmp, ["-trigraphs"], tc, tmp / "directive.ll", stub_fns=["f"])
        assert not ok and "preprocessor directives" in note, note
    for sym in ("_popt_fused_existing", "__popt_tv_entry_existing"):
        src.write_text(f"int f(int x) {{return x;}} int {sym}(void) {{return 1;}}")
        alt.write_text(src.read_text().replace("return 1", "return 2"))
        assert not validate_tu_patch(src, alt, ["f"], cmd, tc)["verified"]


def test_r2_perf_bytes(tc, tmp: Path) -> None:
    from pulse_opt.build_driver import _quick_perf_gate
    with patch("pulse_opt.build_driver.render_driver_c", return_value="") as render, patch("pulse_opt.build_driver._run_bounded"):
        for limit in (0x40, 0):
            result = _quick_perf_gate(tmp / "a.c", "f", "none", "", set(range(limit, 256)), 16, [], tc, tmp, kind="any_true")
            if limit:
                assert render.call_args.kwargs["safe_byte"] < limit
            else:
                assert not result[0] and render.call_count == 1


def test_r2_patched_siblings(tc, tmp: Path) -> None:
    root = tmp / "patched-siblings"
    root.mkdir()
    a, b, app = root / "a.c", root / "b.c", root / "app"
    a.write_text(PURE_ASCII_C.replace("scan_ascii16", "scan_a").replace("main(", "other_main("))
    b.write_text('#include "a.c"\n' + PURE_ASCII_C.replace("scan_ascii16", "scan_b"))
    a.write_text(a.read_text().replace("int other_main", "static int other_main"))
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    rc, rep = run_build_driver([str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(a), str(b), "-o", str(app)],
                               tc, budget_sec=50, evidence="user-asserted", target_specs=["scan_a", "scan_b"],
                               cache_dir=root / "cache", passthrough_io=False)
    assert rc == 0 and subprocess.check_output([str(app)]).strip() == b"0 1"
    assert {d["fn_name"] for d in rep["decisions"] if d["status"] == "tv_rejected"
            and d["reason"] == "overlay_changed_patched_tu_resolution"} == {"scan_a", "scan_b"}, rep["decisions"]


def test_r3_line_and_language(tc, tmp: Path) -> None:
    from pulse_opt.tv_validate import validate_tu_patch
    from pulse_opt.cli import main as cli_main
    src, alt = tmp / "line.c", tmp / "alt.c"
    src.write_text("int f(int x) { (void)__COUNTER__; return x; }\n"
                   "#if __COUNTER__\n#define ROW 128\n#else\n#define ROW 64\n#endif\n"
                   "#line ROW\nint g(void) { return __builtin_LINE(); }\n")
    alt.write_text(src.read_text().replace("(void)__COUNTER__;", ""))
    cmd = [str(tc.clang), "-O3", str(src)]
    rep = validate_tu_patch(src, alt, ["f"], cmd, tc)
    assert not rep["verified"] and "non_target_preprocessing" in rep["unexpected_symbol_diffs"], rep
    src.write_text('#ifdef AGAIN\nint g(void) { return 1; }\n#else\n#define AGAIN\n'
                   '#include "line.c"\nint f(int x) { return x; }\n#endif\n')
    alt.write_text(src.read_text().replace("return 1", "return 2"))
    rep = validate_tu_patch(src, alt, ["f"], cmd, tc)
    assert not rep["verified"] and "g" in rep["unexpected_symbol_diffs"], rep
    for flags in (["-xc++"], ["-x", "objective-c"], ["-x", "c++"], ["-xobjective-c++"], ["-std=c++20"], ["-std=gnu++17"]):
        assert cli_main(["tv-validate", "--orig", str(src), "--patched", str(src), "--fn", "f",
                         *["--flag=" + flag for flag in flags]]) == 4, flags


def test_r3_cache_and_self_include(tc, tmp: Path) -> None:
    root = tmp / "r3-cache"
    root.mkdir()
    late = root / "late"
    late.mkdir()
    src, header, app = root / "a.c", late / "row.h", root / "app"
    sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
    cmd = [str(tc.clang), *sdk, "-I", str(late), "-O3", "-fno-strict-aliasing", str(src), "-o", str(app)]

    last_report: dict = {}

    def build(**options):
        nonlocal last_report
        rc, report = run_build_driver(cmd, tc, budget_sec=30, evidence="user-asserted", target_specs=["scan_ascii16"],
                                      cache_dir=root / "cache", passthrough_io=False, **options)
        last_report = report
        assert rc == 0 and subprocess.check_output([str(app)]).strip() == b"0 1", report
        return report["decisions"][0]["status"]

    src.write_text('#include "row.h"\n' + PURE_ASCII_C)
    header.write_text("#line 128\nint g(void) { return __builtin_LINE(); }\n")
    from pulse_opt import build_driver, tv_validate
    validate = build_driver.validate_tu_patch
    emit = tv_validate._emit_tu_ir
    seen = []

    def transient_header(**kwargs):
        original = header.read_bytes()
        header.write_bytes(original.replace(b"128", b"64"))
        try:
            return validate(**kwargs)
        finally:
            header.write_bytes(original)

    def observe_snapshot(src, directory, flags, tools, ll, **kwargs):
        result = emit(src, directory, flags, tools, ll, **kwargs)
        if result[0]:
            seen.append("ret i32 128" in ll.read_text())
        return result

    with patch.object(build_driver, "validate_tu_patch", side_effect=transient_header), patch.object(
            tv_validate, "_emit_tu_ir", side_effect=observe_snapshot):
        assert build() == "synthesized_applied", last_report
    assert len(seen) >= 2 and all(seen), seen
    assert build(cached_only=True) == "cache_hit_applied"
    from unittest import TestCase
    hash_source = build_driver._preprocessed_source_hash

    def transient_source(*args, **kwargs):
        original = src.read_bytes()
        src.write_bytes(original + b"\nint other_generation;\n")
        try:
            return hash_source(*args, **kwargs)
        finally:
            src.write_bytes(original)

    with patch.object(build_driver, "_preprocessed_source_hash", transient_source):
        assert build(cached_only=True) == "cache_hit_applied"
    source_overlay = build_driver._source_overlay

    def late_collision(path, source_name, contents):
        if path.name.startswith("tv_"):
            contents.write_text('#include "app"\n' + contents.read_text())
        return source_overlay(path, source_name, contents)

    app.write_text("/* protected header */")
    with patch.object(build_driver, "_source_overlay", side_effect=late_collision), TestCase().assertRaisesRegex(
            ValueError, "build output collision"):
        build(cached_only=True)
    assert app.read_text() == "/* protected header */"
    scan = build_driver._check_side_outputs
    early = root / "row.h"
    run = subprocess.run
    final_calls = []

    def fail_after_output(command, *args, **kwargs):
        proc = run(command, *args, **kwargs)
        if str(src) in command and "-o" in command and "-c" not in command:
            final_calls.append(command)
            if "-ivfsoverlay" in command:
                proc.returncode = 1
        return proc

    with patch.object(subprocess, "run", fail_after_output):
        assert build(cached_only=True) == "compile_fallback_reverted"
    assert len(final_calls) == 2 and final_calls[-1] == cmd
    final_calls.clear()

    def transient_compile(command, *args, **kwargs):
        if "-o" in command and str(src) in command and "-c" not in command:
            final_calls.append(command)
            if "-ivfsoverlay" in command:
                early.write_bytes(header.read_bytes() + b"/* shadow */")
                try:
                    return run(command, *args, **kwargs)
                finally:
                    early.unlink()
        return run(command, *args, **kwargs)

    with patch.object(subprocess, "run", transient_compile):
        assert build(cached_only=True) == "optimization_skipped"
    assert len(final_calls) == 2 and final_calls[-1] == cmd
    dep = root / "user.d"
    dep.write_bytes(b"old deps")
    app.write_bytes(b"old app")
    attempts = []
    (late / "transient.h").write_text("int transient;")

    def reject_both(command, *args, **kwargs):
        if "-o" in command and str(src) in command and "-c" not in command:
            attempts.append(command)
            if "-ivfsoverlay" not in command:
                return subprocess.CompletedProcess(command, 1, "", "fallback failed")
            proc = run([*command, "-isystem", str(late), "-include", "transient.h"], *args, **kwargs)
            assert proc.returncode == 0
            assert "transient.h" in Path(command[command.index("-MF") + 1]).read_text()
            return proc
        return run(command, *args, **kwargs)

    with patch.object(subprocess, "run", reject_both):
        rc, _ = run_build_driver(cmd + ["-MMD", "-MF", str(dep)], tc, cached_only=True,
                                  evidence="user-asserted", target_specs=["scan_ascii16"],
                                  cache_dir=root / "cache", passthrough_io=False)
    assert rc and len(attempts) == 2 and "-MD" in attempts[0], attempts
    assert dep.read_bytes() == b"old deps" and app.read_bytes() == b"old app"
    original = header.read_bytes()
    for change_at, target in ((2, early), (3, early), (2, header)):
        scans = 0

        def change_set(command, *args, **kwargs):
            nonlocal scans
            if command.count("-ivfsoverlay") >= 2 and any(t.endswith("/sources.yaml") for t in command):
                scans += 1
                if scans == change_at:
                    target.write_bytes(original + b"/* changed */")
            return scan(command, *args, **kwargs)

        with patch.object(build_driver, "_check_side_outputs", side_effect=change_set):
            assert build(cached_only=True) == "optimization_skipped"
        assert scans == change_at
        early.unlink(missing_ok=True)
        header.write_bytes(original)
    precheck = build_driver._precompile_check_tu

    def change_header(**kwargs):
        result = precheck(**kwargs)
        header.write_text(header.read_text().replace("128", "64"))
        return result

    with patch.object(build_driver, "_precompile_check_tu", side_effect=change_header):
        assert build(cached_only=True) == "optimization_skipped"
    header.write_text(header.read_text().replace("64", "128"))
    norm = normalize_single_c_compiler_cmd(cmd, {src})
    before = _tv_preprocessed_sha256(src, norm, tc)
    header.write_text(header.read_text().replace("128", "64"))
    after = _tv_preprocessed_sha256(src, norm, tc)
    assert before and after and before != after
    assert build(cached_only=True) in {"cache_miss_skipped", "tv_rejected"}

    header.write_text(header.read_text().replace("64", "128"))
    index = root / "cache/index.json"
    cache = json.loads(index.read_text())
    for entry in cache["entries"].values():
        entry["hit_set"] = []
    index.write_text(json.dumps(cache))
    with patch("pulse_opt.build_driver._matches_generated_candidate", return_value=True), patch(
            "pulse_opt.build_driver._quick_perf_gate", return_value=(False, "probe")) as gate:
        assert build(require_perf=True) == "perf_rejected"
        assert gate.call_args.args[4] == set()

    src.write_text('#ifndef AGAIN\n#define AGAIN\n#include "a.c"\n' + PURE_ASCII_C + '#else\nint g(void) { return 1; }\n#endif\n')
    assert build() == "tv_rejected"


def test_r4_tv(tc, tmp: Path) -> None:
    from pulse_opt.tv_validate import validate_tu_patch
    src, alt = tmp / "column.c", tmp / "other.c"
    src.write_text("int f(int x){return x;} /* gap */ int g(void){return __builtin_COLUMN();}\n")
    alt.write_text(src.read_text().replace("return x", "return    x"))
    assert not validate_tu_patch(src, alt, ["f"], [str(tc.clang), "-O3"], tc)["verified"]
    src.write_text("int f(int x){return x;}\n#define return return 0;\n")
    report = validate_tu_patch(src, src, ["f"], [str(tc.clang)], tc)
    assert not report["verified"] and "keyword/type macro" in report["error"], report

    shared = tmp / "shared"
    shared.mkdir()
    (shared / "inner.h").write_text('#include "config.h"\n')
    (tmp / "config.h").write_text("#error wrong quote path\n")
    inc = tmp / "inc-r4"
    inc.mkdir()
    (inc / "config.h").write_text("#ifdef __OBJC__\n#error wrong language\n#endif\n")
    src = tmp / "forced.m"
    src.write_text('#include "shared/inner.h"\nint f(int x){return x;}\n')
    for lang in (["-xc"], ["-x", "c"]):
        report = validate_tu_patch(src, src, ["f"], [str(tc.clang), *lang, "-I", str(inc), "-O3"], tc)
        assert report["verified"] and "-x" in report["ir_flags"], report

    from pulse_opt.tv_validate import _emit_tu_ir, _observable_globals
    from pulse_opt.ir_pipeline import compile_kernel
    cmd = [str(tc.clang), "-xc", "-I", str(inc), "-O3"]
    for prefix in (["env", "CPATH=."], ["unknown-launcher"]):
        rep = validate_tu_patch(src, src, ["f"], prefix + cmd, tc)
        assert not rep["verified"] and "wrapper" in rep["error"]
    sentinel = tmp / "side.json"
    sentinel.write_text("protected")
    for flag in (["-MJ", str(sentinel)], ["--serialize-diagnostics", str(sentinel)], ["-MD", "-MF" + str(sentinel)]):
        rep = validate_tu_patch(src, src, ["f"], cmd + flag, tc)
        assert sentinel.read_text() == "protected" and rep["verified"], rep
    assert not validate_tu_patch(src, src, ["f"], cmd + ["@flags"], tc)["verified"]
    assert not validate_tu_patch(src, src, ["f"], cmd + ["-Xclang", "-dependency-file"], tc)["verified"]
    from pulse_opt.tv_validate import _extract_module_globals, _extract_ir_declares
    from pulse_opt.llvm_manifest import _extract_fn_ir_sha256
    from unittest import TestCase
    globals_ir = '@0 = global i8 0\n@"0" = global i8 1\n'
    assert len(_extract_module_globals(globals_ir)) == len(_observable_globals(globals_ir)) == 2
    with TestCase().assertRaises(ValueError):
        _extract_module_globals(globals_ir * 2)
    assert _extract_ir_declares('declare void @"f#0"() #0\nattributes #0 = { nounwind }') == [
        'declare void @"f#0"() { nounwind }']
    ll = tmp / "isolated.ll"
    for suffix in (".d", ".yaml", ".ast.yaml"):
        ll.with_suffix(suffix).write_text("protected")
    assert _emit_tu_ir(src, tmp, cmd[1:], tc, ll, force_keep_fns=["f"])[0]
    assert all(ll.with_suffix(x).read_text() == "protected" for x in (".d", ".yaml", ".ast.yaml"))
    for flags in (["-working-directory", str(tmp)], [f"-working-directory={tmp}"]):
        assert not validate_tu_patch(src, src, ["f"], cmd + flags, tc)["verified"]
    other = tmp / "other-r12.c"
    other.write_bytes(src.read_bytes())
    rep = validate_tu_patch(src, src, ["f"], cmd + [str(other)], tc)
    assert not rep["verified"] and rep["error"] == "source_name_mismatch", rep
    assert validate_tu_patch(src, src, ["f"], cmd, tc, source_name=str(other))["error"] == "source_name_mismatch"
    for param in ("int a[static 8]", "int a[static 1] __attribute__((unused))"):
        other.write_text("int f(int a[static 1]) { return 0; }")
        changed = tmp / "changed-r12.c"
        changed.write_text(f"int f({param}) {{ return 0; }}")
        rep = validate_tu_patch(other, changed, ["f"], cmd, tc)
        assert not rep["verified"] and "target_abi:f" in rep["unexpected_symbol_diffs"], rep
    mismatch = validate_tu_patch(src, src, ["f"], cmd + [str(src)], tc, source_name=src.name)
    assert not mismatch["verified"] and mismatch["error"] == "source_name_mismatch"

    def type_hash(field, triple="x86_64-linux-gnu"):
        ll.write_text(f'target triple = "{triple}"\n%"T" = type {{ {field} }}\ndefine %T @f() {{\n  ret %T zeroinitializer\n}}\n')
        return _extract_fn_ir_sha256(ll, "f")
    assert type_hash("i8") != type_hash("i32")
    assert type_hash("i8") != type_hash("i8", "x86_64-linux-musl")
    for root in ("llvm.used", "llvm.compiler.used", "alias"):
        kind = "internal alias" if root == "alias" else "appending global"
        assert "leaf" in _observable_globals(f"@{root} = {kind} ptr @mid\n@mid = internal global ptr @leaf\n")

    def drift(*args, **kwargs):
        result = _emit_tu_ir(*args, **kwargs)
        (inc / "config.h").write_text("// changed\n")
        return result

    with patch("pulse_opt.tv_validate._emit_tu_ir", side_effect=drift):
        rep = validate_tu_patch(src, src, ["f"], cmd, tc)
        assert not rep["verified"] and "source_changed" in rep["unexpected_symbol_diffs"], rep

    def metadata(*args, **kwargs):
        result = _emit_tu_ir(*args, **kwargs)
        with args[4].open("a") as stream:
            stream.write(f'!llvm.linker.options = !{{!900}}\n!900 = !{{!901}}\n!901 = !{{!"{args[4].stem}"}}\n')
        return result

    with patch("pulse_opt.tv_validate._emit_tu_ir", side_effect=metadata):
        rep = validate_tu_patch(src, src, ["f"], cmd, tc)
        assert not rep["verified"] and not rep["unchanged_symbols_preserved"], rep
    for ext in ("c", "ll", "s", "o"):
        output = tmp / ("pulse_opt_target." + ext)
        for link in (os.symlink, os.link):
            link(sentinel, output)
            try:
                compile_kernel(src, "f", "none", tmp, tc)
            except ValueError as exc:
                assert "kernel output" in str(exc)
            else:
                raise AssertionError(output)
            output.unlink()
            assert sentinel.read_text() == "protected"

    existing = tmp / "pulse_opt_target.ll"
    existing.write_text("protected")
    src.write_text("unsigned f(unsigned x) { return x; }")
    first = compile_kernel(src, "f", "none", tmp, tc, sig="u32_u32")
    second = compile_kernel(src, "f", "none", tmp, tc, sig="u32_u32")
    assert first.ll_path != second.ll_path and existing.read_text() == "protected"


def test_publication_and_outputs(tc, tmp):
    cache = ProofCache(tmp / "generation")
    key = "a" * 24
    staged = tmp / "stage"
    staged.mkdir()
    (staged / "proof").write_text("old")
    old = cache.store(key, {}, staged)
    before = cache.index_path.read_bytes()
    (staged / "proof").write_text("new")
    with patch.object(cache, "_write_index_unlocked", side_effect=OSError("full")):
        try:
            cache.store(key, {}, staged)
        except OSError:
            pass
        else:
            raise AssertionError("missing index failure")
    assert cache.index_path.read_bytes() == before and (old / "proof").read_text() == "old"
    assert list(cache.bundles_dir.resolve().iterdir()) == [old]
    new = cache.store(key, {}, staged)
    assert new != old and not old.exists() and (new / "proof").read_text() == "new"
    entry_k = cache.lookup(key)
    assert entry_k is not None
    assert cache.bundle_for_entry(key, entry_k).resolve() == new
    assert cache.bundle_for_entry(key, {}) == cache.bundle_path_for_key(key)
    try:
        cache.bundle_for_entry(key, {"bundle_dir": "../stage"})
    except ValueError:
        pass
    else:
        raise AssertionError("accepted out-of-cache generation")

    from pulse_opt.build_driver import _parse_compiler_argv_ex
    from unittest import TestCase
    nested = tmp / "nested.c"
    nested.write_text('#include "outer.h"\n')
    (tmp / "outer.h").write_text('#include "inner.h"\n')
    inner = tmp / "inner.h"
    inner.write_text("#define X 1\n")
    base = [str(tc.clang), str(nested)]
    for flags in (["-S", "-o", "-"], ["-o-"], ["-S", "-"], ["-E"], ["-foptimization-record-file=-"]):
        assert _parse_compiler_argv_ex(base + flags).passthrough_only
    for flags in (["-o", str(inner)], ["-MD", "-MF", str(inner)], ["-MJ", str(inner)],
                  [f"-ftime-trace={inner}"], [f"-foptimization-record-file={inner}"], [f"-Wl,-Map,{inner}"]):
        with TestCase().assertRaisesRegex(ValueError, "build output collision"):
            run_build_driver(base + flags, tc, cache_dir=tmp / "nested-cache")
        assert inner.read_text() == "#define X 1\n"

    src = tmp / "protected.c"
    src.write_text(PURE_ASCII_C)
    alias = tmp / "alias"
    os.link(src, alias)
    obj = tmp / "obj"
    obj.write_text("keep")
    dep = tmp / "dep"
    cmd = [str(tc.clang), str(src), "-c"]
    from pulse_opt.build_driver import _OutputCollision, _check_side_outputs, _without_auxiliary_outputs
    from typing import Any, cast
    options: dict[str, Any] = dict(cache_root=tmp / "cache", auxiliary=())
    for flags, record in ((["-fsave-optimization-record"], obj.with_suffix(".opt.yaml")),
                          (["-fsave-optimization-record=bitstream"], Path("protected.opt.bitstream")),
                          (["-fsave-optimization-record", f"-foptimization-record-file={dep}"], dep)):
        assert _without_auxiliary_outputs(cmd + flags + ["-foptimization-record-passes=inline"]) == cmd
        with TestCase().assertRaises(_OutputCollision):
            _check_side_outputs(cmd + flags + ["-o", str(obj)], None, record, **options)
        with TestCase().assertRaises(_OutputCollision):
            _check_side_outputs(cmd + flags + ["-o", str(obj)], record, None, **options)
    with TestCase().assertRaisesRegex(ValueError, "compiler output collision with proof cache"):
        _check_side_outputs(cmd + [f"-foptimization-record-file={tmp / 'cache' / 'opt.yaml'}"],
                            None, None, **options)
    link = [str(tc.clang), "-Werror=unused-command-line-argument", str(tmp / "main.o"), "-o", str(obj)]
    with patch("subprocess.run", side_effect=AssertionError("unexpected link scan")):
        assert _check_side_outputs(link, None, None, **options) == []
        with TestCase().assertRaises(_OutputCollision):
            _check_side_outputs(link, tmp / "main.o", None, **options)
    for name in ("report_path", "emit_pgs_derived_cert_path"):
        for path, flags in [(src, []), (alias, []), (obj, ["-o", str(obj)]),
                            (dep, ["-MF" + str(dep)]), (Path("protected.o"), []),
                            (Path("protected.s"), ["-S"])]:
            with patch("subprocess.run", side_effect=AssertionError("compiler started")):
                try:
                    run_build_driver(cmd + flags, tc, **cast(Any, {name: path}))
                except ValueError as error:
                    assert "collision" in str(error)
                else:
                    raise AssertionError(path)
    try:
        run_build_driver(cmd, tc, report_path=dep, emit_pgs_derived_cert_path=dep)
    except ValueError as error:
        assert "collision" in str(error)
    else:
        raise AssertionError("overlapping side outputs")
    assert src.read_text() == PURE_ASCII_C and obj.read_text() == "keep"


def test_round6(tc, tmp):
    from unittest import TestCase, mock
    from pulse_opt import tv_validate as tv

    src, alt, header = (tmp / name for name in ("six.c", "alt6.c", "six.h"))
    cmd = [str(tc.clang), "-O3"]
    code = ("static inline __attribute__((always_inline)) unsigned f(unsigned x) { "
            "static volatile unsigned v = 1; return __builtin_constant_p(x) ? v : 0; }\n"
            "unsigned g(void) { return f(7); }\n")
    src.write_text(code)
    alt.write_text(code.replace("v = 1", "v = 2"))
    report = tv.validate_tu_patch(src, alt, ["f"], cmd, tc)
    assert not report["verified"] and "global:f.v" in report["unexpected_symbol_diffs"], report

    out = tmp / "out6"
    link = out / "tv_bundle_f" / "input.c"
    link.parent.mkdir(parents=True)
    link.symlink_to(src)
    with TestCase().assertRaisesRegex(ValueError, "overlap"):
        tv.validate_tu_patch(link, alt, ["f"], cmd, tc, out_dir=out, force=True)
    assert link.is_symlink()
    with TestCase().assertRaisesRegex(ValueError, "collision"):
        tv.validate_tu_patch(src, alt, ["foo", "Foo"], cmd, tc, out_dir=out)
    for flags in (["-ivfsoverlay", "bad"], ["-ivfsoverlay=bad"], ["-Xclang", "-ivfsoverlay"]):
        result = tv.validate_tu_patch(src, alt, ["f"], cmd + flags, tc)
        assert not result["verified"] and "unsupported" in result["error"], result

    alias = tmp / "six-link"
    os.link(src, alias)
    for output in (src, alias):
        assert not tv._emit_tu_ir(alt, tmp, [], tc, output, source_name=str(src))[0]
    def signature(prefix):
        src.write_text(prefix + "static int f(int *p, int *q) { return p == q; }\n")
        abi = {}
        ok, msg = tv._emit_tu_ir(src, tmp, [], tc, tmp / "six.ll", force_keep_fns=["f"], abi_out=abi)
        assert ok, msg
        return abi["f"]
    signatures = [signature(prefix) for prefix in ("", "inline ", "__attribute__((pure)) ",
                  "__attribute__((nonnull(1))) ", "__attribute__((nonnull(2))) ")]
    assert len(set(signatures)) == len(signatures)
    layouts = []
    for attr in ("", "__attribute__((aligned(32)))"):
        src.write_text(f"typedef struct {attr} S {{ int x; }} S;\nstatic inline S f(S v) {{ return v; }}\n")
        abi = {}
        ok, msg = tv._emit_tu_ir(src, tmp, [], tc, tmp / "six.ll", force_keep_fns=["f"], abi_out=abi)
        assert ok, msg
        layouts.append(abi)
    assert layouts[0] != layouts[1]
    for code in ("#line 50\nint f(void) { return 1; }\n#line 50\nint g(void) { return 2; }\n",
                 "int f(void) {\n#line 1000000000\nreturn 1; }\n"):
        src.write_text(code)
        assert not tv._emit_tu_ir(src, tmp, [], tc, tmp / "six.ll", stub_fns=["f"])[0]
    for directive in ('#line 100 "example.c"', '# 100 "example.c"'):
        src.write_text(f'int\n{directive}\nf(void) {{ return 1; }}\nint line = __builtin_LINE();\n')
        assert not tv._emit_tu_ir(src, tmp, [], tc, tmp / "six.ll", stub_fns=["f"])[0]
        assert tv._non_target_pp(src, str(src), tmp, [], tc, None, ["f"], 20, []) is None

    src.write_text('#include "six.h"\nunsigned f(unsigned x) { return x; }\n')
    assert tv.extract_ir_build_flags(["clang", "-L", "missing-dir", "-l", "foo", "-O2"]) == ["-O2"]
    header.write_text('#pragma clang diagnostic ignored "-Wdate-time"\n')
    assert not tv.validate_tu_patch(src, src, ["f"], cmd, tc)["verified"]
    for macro in ("__TIMESTAMP__", "__TIME__", "__DATE__"):
        header.write_text(f'static const char stamp[] = {macro};\n')
        rep = tv.validate_tu_patch(src, src, ["f"], cmd, tc)
        assert not rep["verified"] and "date-time" in rep["error"], rep
    header.write_text("/* __TIMESTAMP__ */\n")
    stamp = 1600000000123456789
    for path in (src, header):
        os.utime(path, ns=(stamp, stamp))
    emit = tv._emit_tu_ir

    def observe(snapshot, directory, flags, tools, ll, **kwargs):
        result = emit(snapshot, directory, flags, tools, ll, **kwargs)
        assert snapshot.stat().st_mtime_ns == stamp, snapshot
        headers = list(snapshot.parent.glob("header-*"))
        assert headers and any(p.stat().st_mtime_ns == stamp for p in headers), headers
        header.touch()
        return result

    assert tv.validate_tu_patch(src, src, ["f"], cmd, tc)["verified"]
    with mock.patch.object(tv, "_emit_tu_ir", observe):
        assert not tv.validate_tu_patch(src, src, ["f"], cmd, tc)["verified"]


def test_round5(tc, tmp):
    from unittest import TestCase
    from pulse_opt import tv_validate as tv
    from pulse_opt.ir_pipeline import compile_kernel, check_direct_target

    src, alt = tmp / "round5.c", tmp / "changed5.c"
    cmd = [str(tc.clang), "-O3", "-isystem", str(tmp)]
    code = "int f(int x) { return x; }\n"
    src.write_text(code)
    assert tv.validate_tu_patch(src, src, ["f"], ["gcc"], tc)["error"] == "unsupported_non_clang_driver"
    for flag in ("-MD", "-MFout", "-MJout", "@rsp"):
        with TestCase().assertRaises(ValueError):
            compile_kernel(src, "f", "none", tmp / "side5", tc, extra_flags=[flag])
        assert not (tmp / "side5").exists()
    for macro in ("_POPT_ALWAYS_INLINE_STMT", "_POPT_ALWAYS_INLINE"):
        src.write_text(code + f"#define {macro} ++x;\n")
        with TestCase().assertRaisesRegex(ValueError, "macro interferes"):
            compile_kernel(src, "f", "none", tmp / "guard5", tc, sig="u32_u32")
    for stmt in ("++x; return f(x);", "return f(x+1);"):
        src.write_text(code + "int w(int x) {" + stmt + "}")
        with TestCase().assertRaises(ValueError):
            check_direct_target(cmd, str(src), "w", "f")
    for name in ("A", "B"):
        (tmp / (name + ".h")).write_text(name + ",\n")
    src.write_text(code + "enum {\n#if __COUNTER__\n#include <A.h>\n#include <B.h>\n#else\n"
                   "#include <B.h>\n#include <A.h>\n#endif\n};\nint g(void){return A;}\n")
    alt.write_text(src.read_text().replace("return x", "(void)__COUNTER__; return x"))
    rep = tv.validate_tu_patch(src, alt, ["f"], cmd, tc)
    assert "non_target_preprocessing" in rep["unexpected_symbol_diffs"], rep
    src.write_text('__attribute__((section("__TEXT,hooks_a"))) ' + code)
    alt.write_text(src.read_text().replace("hooks_a", "hooks_b"))
    rep = tv.validate_tu_patch(src, alt, ["f"], cmd, tc)
    assert "target_abi:f" in rep["unexpected_symbol_diffs"], rep
    for root in ("@g = global i32 0, !type !5", "define void @f() !kcfi_type !5 {", "define i8 @g(ptr %p) {\n  %x = load i8, ptr %p, !range !5\n  ret i8 %x\n}"):
        ir = root + "\n!5 = !{!6}\n!6 = !{i32 1}"
        assert tv._module_metadata(ir) != tv._module_metadata(ir.replace("i32 1", "i32 2"))
    src.write_text(code + "int g(int x) { return f(x); }\n")
    emit = tv._emit_tu_ir

    def attached(*args, **kwargs):
        result = emit(*args, **kwargs)
        ll = args[4]
        ir = ll.read_text()
        if ll.stem == "patched":
            ir = ir.replace("@g(", "@g( ")
        if ll.stem.endswith("_stub"):
            ir += f'@tag = global i32 0, !type !900\n!900 = !{{!901}}\n!901 = !{{!"{ll.stem}"}}\n'
        ll.write_text(ir)
        return result

    with patch.object(tv, "_emit_tu_ir", side_effect=attached):
        rep = tv.validate_tu_patch(src, src, ["f"], cmd, tc)
        assert not rep["verified"] and "module_metadata" in rep["unexpected_symbol_diffs"], rep
    def invalid_stub(*args, **kwargs):
        result = attached(*args, **kwargs)
        ll = args[4]
        if ll.stem == "patched_stub":
            ll.write_text(ll.read_text() + "\n%Bad\n = type { i32 }\n")
        return result

    with patch.object(tv, "_emit_tu_ir", side_effect=invalid_stub):
        rep = tv.validate_tu_patch(src, src, ["f"], cmd, tc)
        assert rep["unexpected_symbol_diffs"] == ["invalid_ir"], rep
    out = tmp / "r5out"
    header = out / "tv_bundle_f/value.h"
    header.parent.mkdir(parents=True)
    header.write_text("#define VALUE 0\n")
    src.write_text('#include "r5out/tv_bundle_f/value.h"\n' + code.replace("return x", "return x + VALUE"))
    with TestCase().assertRaises(ValueError):
        tv.validate_tu_patch(src, src, ["f"], cmd, tc, out_dir=out, force=True)

    def transient(*args, **kwargs):
        header.write_text("#error transient\n")
        try:
            return emit(*args, **kwargs)
        finally:
            header.write_text("#define VALUE 0\n")

    with patch.object(tv, "_emit_tu_ir", side_effect=transient):
        rep = tv.validate_tu_patch(src, src, ["f"], cmd, tc)
        assert rep["verified"], rep


def test_p0_tv_ir(tc, tmp: Path) -> None:
    from pulse_opt.tv_validate import validate_tu_patch
    from pulse_opt import tv_validate
    from pulse_opt.ir_pipeline import compile_kernel
    header = tmp / "r14 header.h"
    header.write_text("#define K 1\n")
    hardlink = tmp / "r14.ll"
    os.link(header, hardlink)
    unit = tmp / "r14.c"
    unit.write_text('#include "r14 header.h"\nint f(void) { return K; }\n')
    for dest in (hardlink, header):
        ok, note = tv_validate._emit_tu_ir(unit, tmp, [], tc, dest)
        assert not ok and "overlaps dependency" in note and header.read_text() == "#define K 1\n", note
    for expr in ("__COUNTER__", "NEXT"):
        unit.write_text("#define NEXT __COUNTER__\nint f(void) { return " + expr +
                        '; }\n#if __COUNTER__ == 1\n#include "r14 header.h"\n#endif\n')
        ok, note = tv_validate._emit_tu_ir(unit, tmp, [], tc, header, stub_fns=["f"])
        assert not ok and header.read_text() == "#define K 1\n", note
    unit.write_text('#include "r14 header.h"\nint f(void) { return K; }\n')
    calls = "%q = getelementptr %A, ptr %p, i64 1\ncall void @sink(ptr %q)"
    def context(body):
        return tv_validate._external_calls("define void @g(ptr %p) {\n" + body + "\nret void\n}", set(), {}, {"A", "B"})
    assert context(calls) != context(calls.replace("%A", "%B"))
    assert context(calls) == context(calls.replace("%q", "%renamed"))
    for mode in ("g++", "cl", "unknown"):
        report = validate_tu_patch(unit, unit, ["f"], [str(tc.clang), "--driver-mode=" + mode, "-c", str(unit)], tc)
        assert "driver-mode" in report["error"], report
    for macro in ("__COUNTER__", '_Pragma("pack(1)") 0'):
        unit.write_text(f"#define NEXT {macro}\nint f(void) {{ return NEXT; }}\nint g(void) {{ return __COUNTER__; }}\n")
        ok, note = tv_validate._emit_tu_ir(unit, tmp, [], tc, tmp / "macro.ll", stub_fns=["f"])
        assert not ok, note
    unit.write_text('#include "r14 header.h"\nint f(void) { return K; }\n')
    real_clang = tv_validate._run_clang

    late = tmp / "late.ll"

    def link_after_verify(cmd, **kwargs):
        result = real_clang(cmd, **kwargs)
        if "-disable-output" in cmd:
            os.link(unit, late)
        return result

    original = unit.read_bytes()
    with patch.object(tv_validate, "_run_clang", side_effect=link_after_verify):
        ok, note = tv_validate._emit_tu_ir(unit, tmp, [], tc, late)
        assert not ok and unit.read_bytes() == original and late.samefile(unit), note
    unit.write_text("int h(void);\nint f(void) { return h(); }\n")
    ok, note = tv_validate._emit_tu_ir(unit, tmp, [], tc, tmp / "direct.ll", stub_fns=["f"], context_dep_out=[])
    assert ok, note
    unit.write_text('int f(void) { asm goto ("" : : : : done); return 0; done: return 1; }\n')
    report = validate_tu_patch(unit, unit, ["f"], [str(tc.clang), "-O3", str(unit)], tc,
                               replay_dir=tmp, replay_kinds={"f": "identical_ir"})
    assert any(row["bundle_id"] == "f" and row["bundle_dir"] for row in report["functions"]), report
    unit.write_bytes(original)

    def swap_before_ast(cmd, **kwargs):
        if "-ast-dump=json" in cmd:
            unit.write_text("int different(void) { return 0; }\n")
        return real_clang(cmd, **kwargs)

    original_bytes = unit.read_bytes()
    with patch.object(tv_validate, "_run_clang", side_effect=swap_before_ast):
        ok, note = tv_validate._emit_tu_ir(unit, tmp, [], tc, tmp / "snapshot.ll", force_keep_fns=["f"])
        assert ok and unit.read_bytes() != original_bytes, note
    unit.write_bytes(original_bytes)
    sibling = tmp / "r14"
    sibling.mkdir()
    other = sibling / unit.name
    other.write_bytes(unit.read_bytes())
    (sibling / header.name).write_text("#define K 2\n")
    result = validate_tu_patch(unit, other, ["f"], [str(tc.clang), "-O2", str(other)], tc)
    assert not result["verified"], result
    unit.write_text(r'_Pragma("clang diagnostic ignored \"-Wdate-time\"")' + '\n#define CAT(a,b) a##b\n'
                    'const char *clock_value = CAT(__TI,ME__);\n')
    ok, note = tv_validate._emit_tu_ir(unit, tmp, [], tc, tmp / "clock.ll")
    assert not ok and "date-time" in note, note
    unit.write_text("int f(int x) { return x; }\nint g(void) { return 1; }\n")
    real_emit = tv_validate._emit_tu_ir

    for path, value in ((unit, 1), (other, 2)):
        path.write_text("int f(void) {\n static volatile int k = " + str(value) +
                        ";\n static volatile int *volatile p = &k;\n return *p;\n}\n")
    result = validate_tu_patch(unit, other, ["f"], [str(tc.clang), "-O2"], tc, replay_dir=tmp, replay_kinds={})
    assert any(row["bundle_id"] == "body-f" for row in result["functions"]), result
    unit.write_text("int f(int x) { return x; }\nint g(void) { return 1; }\n")

    def change_only_real_g(*args, **kwargs):
        result = real_emit(*args, **kwargs)
        ll = args[4]
        if ll.stem == "patched":
            ll.write_text(ll.read_text().replace("ret i32 1", "ret i32 2"))
        return result

    with patch.object(tv_validate, "_emit_tu_ir", side_effect=change_only_real_g):
        result = validate_tu_patch(unit, unit, ["f"], [str(tc.clang), "-O2"], tc)
    assert not result["verified"] and any(row["ir_symbol"] == "g" and "NotEqual" in row["verdict"]
                                          for row in result["functions"]), result
    for file, ty in ((unit, "unsigned"), (other, "int")):
        file.write_text(f"typedef {ty} R;\nR f(void) {{ return 1; }}\n")
    result = validate_tu_patch(unit, other, ["f"], [str(tc.clang), "-O2"], tc)
    assert "target_abi:f" in result["unexpected_symbol_diffs"], result
    cpp = tmp / "late.cpp"
    cpp.write_text("int f(void) { return 1; }\n")
    cmd = [str(tc.clang), "-O2", "-c", str(cpp), "-x", "c"]
    assert not validate_tu_patch(cpp, cpp, ["f"], cmd, tc)["verified"]
    src = tmp / "spelling.c"
    alt = tmp / "static.c"
    src.write_text(cpp.read_text())
    alt.write_text("static " + cpp.read_text())
    cmd = [str(tc.clang), "-O2", "-c", str(src)]
    report = validate_tu_patch(src, alt, ["f"], cmd, tc)
    assert not report["verified"] and "target_abi:f" in report["unexpected_symbol_diffs"], report
    alt.write_text("int f(void) { return 2; }\n")
    report = validate_tu_patch(src, alt, ["f"], cmd, tc, replay_dir=tmp, replay_kinds={})
    assert {r["ir_symbol"]: r["bundle_id"] for r in report["functions"]} == {
        "__popt_tv_entry_f": "f", "f": "body-f"}, report
    duplicate = [str(tc.clang), "-O2", "-x", "c++", str(src), "-x", "c", str(src)]
    assert not validate_tu_patch(src, src, ["f"], duplicate, tc)["verified"]
    stale = tmp / "stale.ll"
    stale.write_text("define i32 @f() { ret i32 1 }")
    assert not tv_validate._emit_tu_ir(src, tmp, ["-###"], tc, stale)[0]
    for path, expr in ((src, "1"), (alt, "1 / x")):
        path.write_text(f"static inline int f(int x) {{ return {expr}; }}\nint caller(void) {{ return f(0); }}\n")
    report = validate_tu_patch(src, alt, ["f"], cmd, tc, replay_dir=tmp, replay_kinds={})
    assert not report["verified"] and any(r["ir_symbol"] == "caller" for r in report["functions"]), report
    emit = tv_validate._emit_tu_ir
    link = tmp / "round13.c"
    link.symlink_to(src)
    alt.write_bytes(src.read_bytes())

    def swap(*args, **kwargs):
        result = emit(*args, **kwargs)
        if args[4].stem == "orig":
            link.unlink()
            link.symlink_to(alt)
        return result

    with patch.object(tv_validate, "_emit_tu_ir", side_effect=swap):
        report = validate_tu_patch(src, src, ["f"], cmd[:-1] + [str(link)], tc)
        assert not report["verified"] and report["reason"] == "source_changed", report

    src.write_text("extern int g(int); int f(int x) { return g(x); }\n")

    def change_group(*args, **kwargs):
        import re
        result = emit(*args, **kwargs)
        ll = args[4]
        text, count = re.subn(r"(?m)(call i32 @g\(.*\)) #\d+", r"\1 #999", ll.read_text(), count=1)
        assert count == 1
        attr = "nounwind" if ll.stem == "orig" else "nounwind nosync"
        ll.write_text(text + f"\nattributes #999 = {{ {attr} }}\n")
        return result

    with patch.object(tv_validate, "_emit_tu_ir", side_effect=change_group):
        report = validate_tu_patch(src, src, ["f"], cmd, tc, replay_dir=tmp, replay_kinds={})
        assert "body-f" in {r["bundle_id"] for r in report["functions"]}, report

    def invalid(*args, **kwargs):
        result = emit(*args, **kwargs)
        ll = args[4]
        ll.write_text(ll.read_text() + "\ndeclare void @bad() #999\n")
        return result

    with patch.object(tv_validate, "_emit_tu_ir", side_effect=invalid):
        report = validate_tu_patch(src, src, ["f"], cmd, tc)
        assert report["unexpected_symbol_diffs"] == ["invalid_ir"], report
    high, low = tmp / "high", tmp / "low"
    high.mkdir()
    low.mkdir()
    for folder, value in ((high, 1), (low, 2)):
        (folder / "config.h").write_text(f"#undef VALUE\n#define VALUE {value}\n")
    unit = high / "unit.c"
    alternate = low / "unit.c"
    unit.write_text(f'#include "{high}/config.h"\n#include "{low}/config.h"\n'
                    '#include "config.h"\nint f(void) { return VALUE; }\n')
    alternate.write_bytes(unit.read_bytes())
    report = validate_tu_patch(unit, alternate, ["f"], [str(tc.clang), "-c", str(unit)], tc)
    assert not report["verified"] and report.get("reason") == "dependency include order changed", report
    (low / "shadow.h").write_text("#define VALUE 1\n")
    src.write_text('#include <shadow.h>\nint f(void) { return VALUE; }\n')
    emit = tv_validate._emit_tu_ir

    def shadow(*args, **kwargs):
        result = emit(*args, **kwargs)
        if args[4].stem == "patched":
            (high / "shadow.h").write_text("#define VALUE 2\n")
        return result

    with patch.object(tv_validate, "_emit_tu_ir", side_effect=shadow):
        report = validate_tu_patch(src, src, ["f"], cmd + ["-I", str(high), "-I", str(low)], tc)
        assert not report["verified"] and "source_changed" in report["unexpected_symbol_diffs"], report
        assert report["reason"] == "dependency set changed", report
    src.write_text('#if __has_include("late.h")\n#include "late.h"\n#endif\nint f(void) { return sizeof(__FILE__); }\n')
    spelling = os.path.relpath(src)
    cmd = [str(tc.clang), "-O3", "-c", spelling]
    emit = tv_validate._emit_tu_ir

    def late_header(*args, **kwargs):
        assert kwargs["source_name"] == spelling
        if args[4].stem == "patched":
            (tmp / "late.h").write_text("/* new dependency */\n")
        return emit(*args, **kwargs)

    with patch.object(tv_validate, "_emit_tu_ir", side_effect=late_header):
        report = validate_tu_patch(src, src, ["f"], cmd, tc)
        assert not report["verified"] and "dependency set changed" in report["error"], report
    other = tmp / "clang"
    other.symlink_to("/usr/bin/true")
    assert "identity" in validate_tu_patch(src, src, ["f"], [str(other)], tc)["error"]
    parse = tv_validate._extract_defined_ir_functions
    assert "helper-fast" in parse("define void @helper-fast() {\n ret void\n}")
    for bad in ("define ???", "define void @f() {\n ret void"):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    glob = '@x = global i32 0 #1\nattributes #1 = { "data-section"=".a" }'
    assert tv_validate._extract_module_globals(glob) != tv_validate._extract_module_globals(glob.replace(".a", ".b"))
    src, alt = tmp / "input3.c", tmp / "other3.c"
    original = "unsigned f(unsigned x) { return x; }\n"
    src.write_text(original)
    alt.write_text(original)
    def wrapper_attribute(*args, **kwargs):
        import re
        result = emit(*args, **kwargs)
        ll = args[4]
        text, count = re.subn(r"(?m)^(define .*@__popt_tv_entry_f\(.*\) )#\d+", r"\g<1>#999", ll.read_text())
        assert count == 1
        ll.write_text(text + f'\nattributes #999 = {{ "data-section"=".{ll.stem}" }}\n')
        return result

    with patch.object(tv_validate, "_emit_tu_ir", side_effect=wrapper_attribute):
        report = validate_tu_patch(src, alt, ["f"], [str(tc.clang), "-O3"], tc,
                                   replay_dir=tmp, replay_kinds={"f": "identical_ir"})
        assert not report["verified"] and report["functions"][0]["verdict"] == "cached_tv_replay_failed", report
    for mode in ("force_keep_fns", "stub_fns"):
        assert tv_validate._emit_tu_ir(src, tmp, [], tc, src.with_suffix(".ll"), **{mode: ["f"]})[0]
        assert src.read_text() == original
    for ext in ("c", "ll", "s", "o"):
        directory = tmp / ext
        directory.mkdir(exist_ok=True)
        os.link(src, directory / f"pulse_opt_target.{ext}")
        try:
            compile_kernel(src, "f", "none", directory, tc)
        except ValueError:
            assert not (directory / "pulse_opt_target.c").exists() or ext == "c"
            assert src.read_text() == original
        else:
            raise AssertionError(ext)
    try:
        validate_tu_patch(src, alt, ["f"], [str(tc.clang)], tc, out_dir=tmp,
                          replay_dir=tmp / "tv_bundle_f", force=True)
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping replay")
    emit = tv_validate._emit_tu_ir

    def mutate(*args, **kwargs):
        alt.write_text(original + "// changed")
        return emit(*args, **kwargs)

    with patch.object(tv_validate, "_emit_tu_ir", side_effect=mutate):
        report = validate_tu_patch(src, alt, ["f"], [str(tc.clang), "-O3"], tc)
        assert not report["verified"] and report["orig_src_sha256"] == report["patched_src_sha256"]
    for decl in ('unsigned f(unsigned) __asm__("real_f");', 'unsigned g(unsigned) __asm__("f");'):
        src.write_text(decl + original)
        report = validate_tu_patch(src, alt, ["f"], [str(tc.clang)], tc)
        assert "unsupported_asm_label" in report["error"], report
    (tmp / "init.h").write_text("int new_data = 42;\n")
    from pulse_opt.tv_validate import _ast_has_inline_context_dep, _extract_module_globals
    ref = {"kind": "DeclRefExpr", "referencedDecl": {"kind": "VarDecl", "name": "op"}}
    body = {"kind": "CompoundStmt", "inner": [{"kind": "CallExpr", "inner": [ref]}]}
    fn = {"kind": "FunctionDecl", "name": "f", "inner": [body]}
    assert _ast_has_inline_context_dep([fn], ["f"])
    spelling = b'alias("f")'
    alias = {"kind": "FunctionDecl", "name": "h", "inner": [{"kind": "AliasAttr", "range": {
        "begin": {"offset": 0}, "end": {"offset": len(spelling) - 1, "tokLen": 1}}}]}
    caller = {"kind": "FunctionDecl", "name": "entry", "inner": [{"kind": "CompoundStmt", "inner": [
        {"kind": "DeclRefExpr", "referencedDecl": {"kind": "FunctionDecl", "name": "h"}}]}]}
    assert _ast_has_inline_context_dep([caller, alias, fn], ["entry"], spelling)
    assert _ast_has_inline_context_dep([caller, alias], ["entry"], spelling)
    assert not _ast_has_inline_context_dep([caller, alias, dict(fn, inner=[{"kind": "CompoundStmt"}])], ["entry"], spelling)
    body["inner"] = [{"kind": "DeclRefExpr", "referencedDecl": {"name": "__builtin_constant_p"}}]
    assert _ast_has_inline_context_dep([fn], ["other"])
    for kind in ("GenericSelectionExpr", "TypeTraitExpr"):
        body["inner"] = [{"kind": kind}]
        assert _ast_has_inline_context_dep([fn], ["other"])
    assert "my-data" in _extract_module_globals("@my-data = global i32 1")
    (tmp / "counter.h").write_text("int g(void) { return __COUNTER__; }\n")
    src, alt = tmp / "tv.c", tmp / "alt.c"
    src.write_text("int f(int x) { return x; }\nint data = 1;\n")
    alt.write_bytes(src.read_bytes())
    with patch("pulse_opt.tv_validate._extract_module_globals", return_value={}):
        report = validate_tu_patch(src, alt, ["f"], [str(tc.clang), "-O3"], tc)
        assert not report["unchanged_symbols_preserved"] and "unparsed_global" in report["unexpected_symbol_diffs"]
    cases = [
        ("static inline enum E { ZERO=0, K=-1 } f(void) { return ZERO; }\n"
         "int g(void) { return _Generic(f(), int: 1, default: 2); }\n", "K=-1", "K=1", "non_target_preprocessing"),
        ('#define PACK _Pragma("pack(1)")\nint f(int x) { return x; }\nstruct S { char a; int b; };\nint g(void) { return sizeof(struct S); }\n',
         "return x;", "PACK return x;", "non_target_preprocessing"),
        ("int f(int x) { return x; }\n#if __COUNTER__\n#include <init.h>\n#endif\n",
         "return x;", "(void)__COUNTER__; return x;", "non_target_preprocessing"),
        ("extern int ext(void); int f(int x) { return x; } int call(void) { return ext(); }",
         "extern", "extern __attribute__((weak))", "declare"),
        ('int f(int x) { static const int item __attribute__((used,section("__DATA,registry"))) = 1; return x; }',
         "= 1", "= 2", "global:f.item"),
        ("int h(int x) { return __builtin_constant_p(x) ? 1 : x; }\n"
         "static int (*const op)(int) = h;\n"
         "static inline __attribute__((always_inline)) int f(int x) { return op(x); }\n"
         "int g(void) { return f(7); }\n", "return op(x)", "return x", "g"),
        ("int f(int x) { (void)__COUNTER__; return x; }\n#include <counter.h>\n",
         "(void)__COUNTER__;", "", "non_target_preprocessing"),
        ('int f(int x) { return x; }\nint v __asm__("my-data") = 1;\n', "= 1", "= 2", "global:my-data"),
        ("static inline __attribute__((always_inline)) int f(int x) { return __builtin_constant_p(x) ? 1 : x; }\n"
         "int g(void) { return f(7); }\n", "? 1", "? 2", "g"),
        ('int f(int x) { (void)__COUNTER__; return x; }\n#line 1 "<generated>"\n'
         'int g(void) { return __COUNTER__; }\n', "(void)__COUNTER__;", "", "non_target_preprocessing"),
        ("struct S { int a[1]; int x; int b[2]; };\nint f(int x) { return x; }\n"
         "__attribute__((optnone)) int *g(struct S *p) { return &p->x; }\n", "a[1]; int x; int b[2]", "a[2]; int x; int b[1]", "type:struct.S"),
    ]
    for source, old, new, reason in cases:
        src.write_text(source)
        alt.write_text(source.replace(old, new))
        report = validate_tu_patch(src, alt, ["f"], [str(tc.clang), "-O3", "-isystem", str(tmp)], tc)
        assert not report["verified"] and not report["unchanged_symbols_preserved"], report
        if reason == "global:my-data":
            assert {reason, r"global:\01my-data"}.intersection(report["unexpected_symbol_diffs"]), report
        else:
            assert reason in report["unexpected_symbol_diffs"], report
        if reason == "g":
            assert any(r["ir_symbol"] == "g" and not r["verified"] for r in report["functions"]), report


def test_round16_flags(tc, tmp):
    from pulse_opt import build_driver as bd
    from unittest import TestCase
    src = tmp / "flags.c"
    src.write_text("int main(void){return 0;}")
    base = [str(tc.clang), *(["-isysroot", tc.sdk_path] if tc.sdk_path else []), str(src)]
    lib = tmp / "libentry.a"
    lib.write_bytes(b"archive")
    for flags in (["-Wl,-L," + str(tmp) + ",-lentry"],
                  ["-L", str(tmp), "-Xlinker", "-lentry"],
                  ["-Wl,--library-path=" + str(tmp), "-Wl,--library=entry"]):
        with TestCase().assertRaises(bd._OutputCollision):
            bd._check_side_outputs([base[0], *flags], lib, None, cache_root=tmp / "cache", auxiliary=())
    profiles = ["-fprofile-instr-generate=user", "-fprofile-generate=user", "-fcoverage-mapping",
                "--coverage", "-fprofile-arcs", "-ftest-coverage"]
    assert bd._host_probe_flags(["-O3", *profiles]) == ["-O3"]
    for suffix in (".o", ".a", ".cpp"):
        variant = tmp / ("variant" + suffix)
        variant.write_text("int variant;")
        cmd = [base[0], "-x", "c", str(src), str(variant), "-L", ".", "-l", "entry", "-xnone", "link.o"]
        parsed = bd._parse_compiler_argv_ex(cmd)
        assert parsed.total_source_inputs == 2 and parsed.c_indices == [(3, src.resolve()), (4, variant.resolve())]
        assert bd._collect_sibling_sources_and_flags(cmd, 0)[0] == [(i, p, "c") for i, p in parsed.c_indices]
    for flags in (["-lentry"], ["-l", "entry"], ["-Wl,-lentry"], ["-Wl,libentry.a"]):
        with TestCase().assertRaises(bd._OutputCollision):
            bd._check_side_outputs([base[0], "-L.", *flags], Path("a.out"), None,
                                   cache_root=tmp / "cache", auxiliary=())
    for mode in ("-S", "-c", "-E", "-fsyntax-only"):
        with TestCase().assertRaises(bd._OutputCollision):
            bd._check_side_outputs(base + ["-Xlinker", mode], Path("a.out"), None,
                                   cache_root=tmp / "cache", auxiliary=())
    for forward in ("-Xlinker", "-Xassembler", "-Xpreprocessor", "-Xclang"):
        for mode in ("-S", "-c", "-E", "-fsyntax-only", "-o", "-MD", "-MMD"):
            assert mode not in bd._driver_options([forward, mode])
    cwd = Path.cwd()
    try:
        os.chdir(tmp)
        rc, report = bd.run_build_driver(base + ["-Xlinker", "-S"], tc, cache_dir=tmp / "flags-cache")
        assert rc == 0 and report["output_artifact"] == "a.out" and report["output_sha256"], report
    finally:
        os.chdir(cwd)
    for flag in ("-Wp,-DSHORT", "-undef"):
        assert flag in bd._parse_compiler_argv_ex(base + [flag]).pp_flags


def main() -> int:
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-v27-build-") as tmp_str:
        tmp = Path(tmp_str)
        test_round16_flags(tc, tmp)
        test_round6(tc, tmp)
        test_round5(tc, tmp)
        test_p0_tv_ir(tc, tmp)
        test_publication_and_outputs(tc, tmp)
        test_r4_tv(tc, tmp)
        test_r3_line_and_language(tc, tmp)
        test_r3_cache_and_self_include(tc, tmp)
        test_r2_tv_boundaries(tc, tmp)
        test_r2_perf_bytes(tc, tmp)
        test_r2_patched_siblings(tc, tmp)
        test_r1_tv(tc, tmp)
        test_r1_build(tc, tmp)
        test_batch_a(tc, tmp)
        test_unit_lang_and_cache(tmp)
        test_p0_cpp_diff_c(tc, tmp)
        test_p0_tv_record_gate_and_tbaa_reason(tc, tmp)
        test_p0_imacros_and_context_tv_binding(tc, tmp)
        test_p1_cached_only_no_validate_tu_and_rsp(tc, tmp)
        test_p1_mixed_language_and_maintain_empty(tc, tmp)
        test_p1_extern_probe_and_ux(tc, tmp)
        test_r2_patched_macro_and_pthread_tv_invalidation(tc, tmp)
        test_r2_clang_fingerprint_and_rsp_and_cpp_drivers(tc, tmp)
        test_r2_mixed_dir_iquote_isolation(tc, tmp)
        test_r3_wrapper_non_clang_and_iquote_hijack(tc, tmp)
        test_r4_driver_mismatch_and_sibling_iquote(tc, tmp)
        test_pict_dogfood_v27(tmp)
    print("PASS test_v27_build_soundness: all P0-1 & P1-4/5/6 & Round-2 & Round-3 & Round-4 regressions verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
