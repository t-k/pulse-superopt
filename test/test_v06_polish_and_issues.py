#!/usr/bin/env python3
"""End-to-end tests for v0.6.0 polish (A-1..A-5) and all 5 resolved real-world issues:

- A-1 / Issue #5: doctor, broken clang shim fallback, empty --out dir allowed, PulseEquiv v0.6.2 pin
- A-2: Clang AST use-site discovery (rejects shadowed local fn pointer & chained cmp) + caller-level TV
- A-3: multiversion final dispatcher baseline x86-64 ISA audit (`dispatcher_verified=True`)
- A-4: unified `assurance` schema (`certificate_checked`, `scope`, `assumptions`)
- A-5: Span-Transform 2-block separability F* LRAT proof (`separability_2block_proved=True`)
- Issue #1: `bench-caller` ABBA/BAAB CLI
- Issue #2 & #4: `replay` unpinned checker_id fallback + `--pin-checker` strict reject + `--source` drift detection
- Issue #3: `suggest --all-fns --fail-on-improvement` (exit 10)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin" / "pulse-opt"
sys.path.insert(0, str(ROOT))

from pulse_opt.ast_usesite import find_ast_use_site_matches
from pulse_opt.build_driver import run_build_driver
from pulse_opt.multiversion import synthesize_multiversion
from pulse_opt.span_opt import suggest_span_transform
from pulse_opt.toolchain import load_toolchain


def test_doctor_and_empty_out() -> None:
    r = subprocess.run([sys.executable, str(BIN), "doctor", "--json"], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"doctor failed: {r.stdout} {r.stderr}"
    d = json.loads(r.stdout)
    assert d["schema"] == "popt-doctor-v1"
    assert d["ready_for_replay"] is True
    assert d["clang"]["version"] and d["objdump"]["version"]

    # Empty --out directory must be accepted without --force
    with tempfile.TemporaryDirectory(prefix="popt-empty-out-") as td:
        empty_dir = Path(td) / "already_exists_empty"
        empty_dir.mkdir()
        r2 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest",
                str(ROOT / "benchmarks" / "spike" / "spike_kernels.h"),
                "--fn", "baseline_first_non_ascii16",
                "--use-site", "ne16",
                "--out", str(empty_dir),
                "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r2.returncode == 0, f"suggest into empty dir failed: {r2.stderr}"
        d2 = json.loads(r2.stdout)
        assert d2["assurance"]["level"] == "certificate_checked"
        assert d2["target_triple"]
        assert len(d2["verified_candidates"]) >= 1
    print("OK   doctor/empty_out  : doctor JSON + empty --out dir + assurance/target_triple verified")


def test_ast_usesite_and_caller_tv() -> None:
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-ast-tv-") as td:
        tmp = Path(td)
        src = tmp / "caller_app.c"
        src.write_text(
            """\
#include <stdint.h>

static inline uint32_t first_non_ascii16(const uint8_t *p) {
  for (uint32_t i = 0; i < 16U; i++) {
    if (p[i] >= 0x80U) return i;
  }
  return 16U;
}

int check_buf(const uint8_t *p) {
  if (first_non_ascii16(p) != 16U) {
    return 1;
  }
  return 0;
}

int shadowed_and_chained(const uint8_t *p, uint32_t x) {
  uint32_t (*first_non_ascii16)(const uint8_t *) = 0;
  (void)first_non_ascii16;
  return (x < 2U) ? 1 : 0;
}

int main(void) {
  uint8_t a[16] = "0123456789abcdef";
  uint8_t b[16] = "0123456789abcde\\x80";
  if (check_buf(a) != 0 || check_buf(b) != 1) return 1;
  return 0;
}
""",
            encoding="utf-8",
        )
        matches = find_ast_use_site_matches(src, "first_non_ascii16", "ne16", [], [], tc)
        assert matches is not None and len(matches) == 1
        assert matches[0].enclosing_fn == "check_buf"

        # Now run build --validate-tu with use-site fusion -> caller-level TV on `check_buf` MUST succeed!
        out_bin = tmp / "caller_bin"
        sdk = ["-isysroot", tc.sdk_path] if tc.sdk_path else []
        rc, rep = run_build_driver(
            compiler_cmd=[str(tc.clang), *sdk, "-O3", "-fno-strict-aliasing", str(src), "-o", str(out_bin)],
            tc=tc,
            budget_sec=25.0,
            require_proof=True,
            validate_tu=True,
            evidence="user-asserted",
            target_specs=["first_non_ascii16:ne16"],
            cache_dir=tmp / "cache",
            passthrough_io=False,
        )
        assert rc == 0, f"AST caller-level TV build failed: {rep}"
        assert rep["tv_verified"] is True, f"expected caller-level tv_verified=True: {rep}"
        assert rep["tv_reports"][0]["functions"][0]["fn_name"] == "check_buf"
        assert subprocess.run([str(out_bin)], check=False).returncode == 0
    print("OK   ast_usesite_tv    : Clang AST caller discovery + caller-level F* LRAT TV verified")


def test_multiversion_isa_audit() -> None:
    res = synthesize_multiversion(
        source_path=ROOT / "test" / "fixtures" / "portable_scalar16.h",
        fn_name="portable_any_json_special16",
        cpus=["x86-64", "x86-64-v3", "znver5"],
        width_bytes=16,
        evidence="user-asserted",
    )
    assert res["dispatcher_verified"] is True
    assert res["assurance"]["level"] == "certificate_checked"
    assert any(a["symbol"] == "popt_mv_resolver" and a["ok"] for a in res["isa_audit"])
    print("OK   multiversion/sf4  : baseline x86-64 dispatcher & clone ISA audit verified")


def test_span_transform_separability() -> None:
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-sep-") as td:
        tmp = Path(td)
        src = tmp / "xform.h"
        src.write_text(
            """\
#include <stddef.h>
#include <stdint.h>
static inline void tolower_span(const uint8_t *in, uint8_t *out, size_t n) {
  for (size_t i = 0; i < n; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32U) : c;
  }
}
""",
            encoding="utf-8",
        )
        res = suggest_span_transform(src, "tolower_span", tc, width_bytes=16)
        assert res["block_verified_candidates"], f"no span-transform candidate: {res}"
        cand0 = res["block_verified_candidates"][0]
        assert cand0["separability_2block_proved"] is True, f"expected 2-block separability proved: {cand0}"
        assert res["assurance"]["level"] == "certificate_checked"
    print("OK   span/separability : 16B block + 32B 2-block separability T(x++y)=T(x)++T(y) F* LRAT proved")


def test_replay_unpinned_and_source_drift() -> None:
    gb = ROOT / "verification" / "golden_bundles" / "pair_ascii16_swar"
    with tempfile.TemporaryDirectory(prefix="popt-rep-test-") as td:
        tmp = Path(td)
        # 1. Corrupt checker_id in manifest (keeping valid bundle_digest) to simulate another machine/rebuild
        b_copy = tmp / "b_copy"
        shutil.copytree(gb, b_copy)
        m = json.loads((b_copy / "manifest.json").read_text(encoding="utf-8"))
        m["checker_id"]["pequiv_sha256"] = "0" * 64
        import hashlib
        payload = {k: v for k, v in m.items() if k != "bundle_digest"}
        m["bundle_digest"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        (b_copy / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

        # Default (unpinned): re-verifies LRAT under current checker and succeeds with notice
        r_unpin = subprocess.run([sys.executable, str(BIN), "replay", "--bundle", str(b_copy), "--json"], capture_output=True, text=True, check=False)
        assert r_unpin.returncode == 0, f"unpinned replay failed: {r_unpin.stdout} {r_unpin.stderr}"
        d_unpin = json.loads(r_unpin.stdout)
        assert d_unpin["replayed"] is True and d_unpin["checker_id_differs"] is True

        # Strict (--pin-checker): rejects with exit 2 and prints reprove hint
        r_pin = subprocess.run([sys.executable, str(BIN), "replay", "--bundle", str(b_copy), "--pin-checker"], capture_output=True, text=True, check=False)
        assert r_pin.returncode == 2 and "reprove" in r_pin.stderr

        # 2. Source drift check (--source with modified function must return exit 3)
        drifted_h = tmp / "drifted.h"
        drifted_h.write_text(
            "#include <stdint.h>\nstatic inline uint32_t my_fn(const uint8_t *p) { return p[0] == 42U ? 1U : 0U; }\n",
            encoding="utf-8",
        )
        r_drift = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", str(gb), "--source", str(drifted_h), "--fn", "my_fn"],
            capture_output=True, text=True, check=False,
        )
        assert r_drift.returncode == 3 and "SOURCE DRIFT" in r_drift.stderr
    print("OK   replay/drift      : unpinned checker replay + --pin-checker reject + --source drift (exit 3) verified")


def test_suggest_ci_batch_and_bench_caller() -> None:
    # --all-fns --fail-on-improvement -> exit 10
    r_ci = subprocess.run(
        [
            sys.executable, str(BIN), "suggest",
            str(ROOT / "benchmarks" / "spike" / "spike_kernels.h"),
            "--all-fns", "--fn-regex", "^baseline_first_non_ascii16$",
            "--use-site", "ne16", "--fail-on-improvement", "--json",
        ],
        capture_output=True, text=True, check=False,
    )
    assert r_ci.returncode == 10, f"expected exit 10 on improvement, got {r_ci.returncode}: {r_ci.stderr}"
    d_ci = json.loads(r_ci.stdout)
    assert d_ci["schema"] == "popt-suggest-batch-v1" and len(d_ci["results"]) == 1

    # bench-caller smoke test
    r_bc = subprocess.run(
        [
            sys.executable, str(BIN), "bench-caller",
            "--cmd-old", f"{sys.executable} -c 'sum(range(5000))'",
            "--cmd-new", f"{sys.executable} -c 'sum(range(5000))'",
            "--runs", "4", "--json",
        ],
        capture_output=True, text=True, check=False,
    )
    assert r_bc.returncode in (0, 2), f"bench-caller failed: {r_bc.stderr}"
    d_bc = json.loads(r_bc.stdout)
    assert d_bc["schema"] == "popt-bench-caller-v2" and d_bc["runs"] == 4
    print("OK   ci_batch/caller   : suggest --all-fns --fail-on-improvement (exit 10) + bench-caller verified")


def test_bench_sweep_and_emit_suite() -> None:
    tc = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-v061-") as td:
        tmp = Path(td)
        # 1. bench --sweep-runs
        sug_out = tmp / "sug_out"
        r_s = subprocess.run(
            [
                sys.executable, str(BIN), "suggest",
                str(ROOT / "benchmarks" / "spike" / "spike_kernels.h"),
                "--fn", "baseline_first_non_ascii16",
                "--use-site", "ne16",
                "--out", str(sug_out),
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_s.returncode == 0, f"suggest failed: {r_s.stderr}"
        r_b = subprocess.run(
            [
                sys.executable, str(BIN), "bench", str(sug_out),
                "--blocks", "15", "--len", "4096",
                "--sweep-runs", "0,16,4096", "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_b.returncode == 0, f"bench --sweep-runs failed: {r_b.stderr}"
        d_b = json.loads(r_b.stdout)
        cand0 = d_b["candidates"][0]
        assert len(cand0["sweep_results"]) == 3
        assert [s["run_len"] for s in cand0["sweep_results"]] == [0, 16, 4096]
        assert "break_even_run_bytes" in cand0

        # 2. emit-suite -> execute with PulseEquiv's real tools/pequiv-suite.py!
        hdr = tmp / "multi_scan.h"
        hdr.write_text(
            """\
#include <stdint.h>
#if !defined(TEST_SCALAR_SCANS) && defined(__aarch64__)
#include <arm_neon.h>
static inline uint32_t demo_any_non_ascii16(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  return vmaxvq_u8(vandq_u8(v, vdupq_n_u8(0x80U))) != 0U ? 1U : 0U;
}
#elif !defined(TEST_SCALAR_SCANS) && defined(__x86_64__)
#include <emmintrin.h>
static inline uint32_t demo_any_non_ascii16(const uint8_t *p) {
  __m128i v = _mm_loadu_si128((const __m128i *)p);
  return _mm_movemask_epi8(v) != 0 ? 1U : 0U;
}
#else
static inline uint32_t demo_any_non_ascii16(const uint8_t *p) {
  for (uint32_t i = 0; i < 16U; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}
#endif
""",
            encoding="utf-8",
        )
        suite_json = tmp / "pequiv.json"
        r_es = subprocess.run(
            [
                sys.executable, str(BIN), "emit-suite", str(hdr),
                "--fns", "demo_any_non_ascii16",
                "--bytes", "16",
                "--out", str(suite_json),
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_es.returncode == 0 and suite_json.is_file(), f"emit-suite failed: {r_es.stderr}"
        suite_tool = tc.pulse_equiv_root / "tools" / "pequiv-suite.py"
        assert suite_tool.is_file(), f"expected PulseEquiv tools/pequiv-suite.py at {suite_tool}"
        r_sq = subprocess.run(
            [sys.executable, str(suite_tool), str(suite_json)],
            capture_output=True, text=True, check=False,
        )
        assert r_sq.returncode == 0, f"pequiv-suite.py failed on generated suite:\n{r_sq.stdout}\n{r_sq.stderr}"

        # 3. suggest-span clean error on non-bool (size_t) target (exit 4, no traceback)
        non_bool_hdr = tmp / "span_idx.h"
        non_bool_hdr.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline size_t find_first_hi(const uint8_t *p, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) { if (p[i] >= 0x80U) return i; }\n"
            "  return len;\n"
            "}\n",
            encoding="utf-8",
        )
        r_nb = subprocess.run(
            [sys.executable, str(BIN), "suggest-span", str(non_bool_hdr), "--fn", "find_first_hi"],
            capture_output=True, text=True, check=False,
        )
        assert r_nb.returncode == 4, f"expected exit 4 on size_t span target, got {r_nb.returncode}: {r_nb.stderr}"
        assert "Traceback" not in r_nb.stderr and "bool" in r_nb.stderr.lower()

        # 4. suggest-span surfaces verifier_errors and exits 2 when prove-span fails
        # (use a genuinely length-dependent predicate where fixed-byte scan candidates cannot be proved equal)
        len_dep_hdr = tmp / "len_dep_span.h"
        len_dep_hdr.write_text(
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "static inline bool has_hi_unless_len7(const uint8_t *p, size_t len) {\n"
            "  if (len == 7) return false;\n"
            "  for (size_t i = 0; i < len; i++) { if (p[i] >= 0x80U) return true; }\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        r_ve = subprocess.run(
            [
                sys.executable, str(BIN), "suggest-span",
                str(len_dep_hdr),
                "--fn", "has_hi_unless_len7", "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_ve.returncode == 2, f"expected exit 2 on prove-span error, got {r_ve.returncode}: {r_ve.stdout}\n{r_ve.stderr}"
        d_ve = json.loads(r_ve.stdout)
        assert d_ve["verified_candidates"] == [] and len(d_ve["verifier_errors"]) >= 1
    print("OK   sweep/emit_suite  : bench --sweep-runs break-even + emit-suite + suggest-span diagnostics verified")


def main() -> int:
    test_doctor_and_empty_out()
    test_ast_usesite_and_caller_tv()
    test_multiversion_isa_audit()
    test_span_transform_separability()
    test_replay_unpinned_and_source_drift()
    test_suggest_ci_batch_and_bench_caller()
    test_bench_sweep_and_emit_suite()
    print("PASS test_v06_polish_and_issues: all A-1..A-5 & 5 resolved issues verified end-to-end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
