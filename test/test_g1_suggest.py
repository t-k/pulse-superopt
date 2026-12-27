#!/usr/bin/env python3
"""Phase 0 end-to-end tests for G1 synthesizer and `pulse-opt suggest`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
SPIKE_H = REPO / "benchmarks" / "spike" / "spike_kernels.h"

sys.path.insert(0, str(REPO))
from pulse_opt.g1_synth import solve_nibble_cmeq_lut, solve_single_cmp, synthesize_candidates
from pulse_opt.ir_pipeline import validate_c_identifier


def run_suggest(args: list[str], expected_rc: int = 0) -> dict:
    res = subprocess.run(
        [sys.executable, str(BIN), "suggest", *args, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == expected_rc, (res.stdout, res.stderr)
    return json.loads(res.stdout)


def main() -> int:
    # 1. Unit tests for classifier solvers
    assert solve_single_cmp(set(range(0x80, 0x100))) is not None
    assert solve_single_cmp({0x2F}) is not None
    assert solve_single_cmp({0x00, 0x2F}) is None  # requires 2 comparisons or LUT
    lut_res = solve_nibble_cmeq_lut({0x00, 0x2F})
    assert lut_res is not None
    assert solve_nibble_cmeq_lut({0x00, 0x10}) is None  # same low nibble -> unsolvable by single cmeq LUT

    with tempfile.TemporaryDirectory(prefix="popt-suggest-test-") as tmp_str:
        tmp = Path(tmp_str)
        for typ in ("uint64_t", "int64_t", "size_t", "long", "float"):
            wide = tmp / "wide.c"
            wide.write_text(f"#include <stdint.h>\n#include <stddef.h>\n{typ} wide(const uint8_t *p) {{ return p[0]; }}\n")
            bad = subprocess.run([sys.executable, str(BIN), "suggest", str(wide), "--fn", "wide"],
                                 capture_output=True, text=True)
            assert bad.returncode == 4 and "32-bit" in bad.stderr, bad


        # 2. Class U1: automatically synthesize SWAR 4-insn version for baseline_first_non_ascii16 != 16U
        out_u1 = tmp / "u1"
        r_u1 = run_suggest(
            [
                str(SPIKE_H),
                "--fn", "baseline_first_non_ascii16",
                "--use-site", "ne16",
                "--evidence", "lhs-implied",
                "--out", str(out_u1),
            ]
        )
        assert len(r_u1["verified_candidates"]) >= 1, f"U1 found no verified winner: {r_u1}"
        top_u1 = r_u1["verified_candidates"][0]
        assert top_u1["name"] == "swar_msb__any_swar"
        assert top_u1["features"]["insn_count"] == 5 and top_u1["comparison"]["insn_delta"] <= -4
        assert top_u1["features"]["vec_gpr_xfers"] == 0
        assert Path(top_u1["bundle_dir"]).is_dir() and Path(top_u1["patch_file"]).is_file()

        # Verify solver-free replay via `pulse-opt replay` with stripped PATH
        env = dict(os.environ)
        env["PATH"] = "/usr/bin:/bin"
        rep = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", top_u1["bundle_dir"]],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert rep.returncode == 0 and "Equal (replayed)" in rep.stdout, f"replay failed: {rep.stdout} {rep.stderr}"

        # 3. Class U3: automatically synthesize fused umaxv/shrn for baseline_first_json_special16 != 16U
        out_u3 = tmp / "u3"
        r_u3 = run_suggest(
            [
                str(SPIKE_H),
                "--fn", "baseline_first_json_special16",
                "--use-site", "ne16",
                "--evidence", "lhs-implied",
                "--out", str(out_u3),
            ]
        )
        assert len(r_u3["verified_candidates"]) >= 1, f"U3 found no verified winner: {r_u3}"
        top_u3 = r_u3["verified_candidates"][0]
        assert top_u3["comparison"]["insn_delta"] <= -3

        # 4. Class S1: scalar loop -> SWAR under user-asserted 16B window contract
        r_s1 = run_suggest(
            [
                str(SPIKE_H),
                "--fn", "lhs_scalar_any_non_ascii16",
                "--use-site", "none",
                "--evidence", "user-asserted",
            ]
        )
        assert "USER-ASSERTED" in r_s1["assumption_notice"]
        assert len(r_s1["verified_candidates"]) >= 1
        assert r_s1["verified_candidates"][0]["name"] == "swar_msb__any_swar"
        assert r_s1["verified_candidates"][0]["features"]["insn_count"] == 5

        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from pulse_opt import cli

        real_run = subprocess.run

        def refute(cmd, **kwargs):
            if "prove-pair" in cmd:
                return subprocess.CompletedProcess(cmd, 1, "verdict: NotEqual (replayed)\nwitness: 0xff", "")
            return real_run(cmd, **kwargs)

        for flags in ([], ["--json"]):
            buf = StringIO()
            with patch.object(subprocess, "run", refute), redirect_stdout(buf):
                assert cli.main(["suggest", str(SPIKE_H), "--fn", "baseline_first_non_ascii16",
                                 "--use-site", "ne16", "--max-verify", "1", *flags]) == 2
            if flags:
                assert json.loads(buf.getvalue())["counterexamples"][0]["candidate"] == top_u1["name"]
            else:
                assert "Counterexample" in buf.getvalue() and "0xff" in buf.getvalue()

        # 5. Class K negative control: standalone baseline_first_non_ascii16 (no use-site) has no better candidate
        r_k = run_suggest(
            [
                str(SPIKE_H),
                "--fn", "baseline_first_non_ascii16",
                "--use-site", "none",
                "--evidence", "lhs-implied",
            ], expected_rc=2,
        )
        assert len(r_k["verified_candidates"]) == 0, f"Class K unexpectedly found winner: {r_k['verified_candidates']}"

        # 6. Existing --out without --force must be refused without clobbering
        r_dup = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(SPIKE_H),
                "--fn", "baseline_first_non_ascii16", "--use-site", "ne16",
                "--out", str(out_u1),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_dup.returncode == 4 and (out_u1 / "result.json").is_file()

        # 7. Empty/full hit-set constant candidates and trailing-newline identifier guard
        assert len(synthesize_candidates("any_true", set())) == 1
        assert len(synthesize_candidates("any_true", set(range(256)))) == 1
        try:
            validate_c_identifier("foo\n", "test")
            raise AssertionError("trailing newline should be rejected")
        except ValueError:
            pass

        # 8. O-WRP-3: Non-static external linkage & extern inline regression (jsx_text_stop16)
        repro_c = tmp / "jsx_text_stop16.c"
        repro_c.write_text(
            "#include <stdint.h>\n"
            "#include <stdbool.h>\n"
            "uint32_t jsx_text_stop16(const uint8_t *p) {\n"
            "  for (uint32_t i = 0; i < 16; i++) {\n"
            "    if (p[i] == '<' || p[i] == '{') return i;\n"
            "  }\n"
            "  return 16;\n"
            "}\n"
            "extern inline uint32_t jsx_text_stop16_ext_inline(const uint8_t *p) {\n"
            "  for (uint32_t i = 0; i < 16; i++) {\n"
            "    if (p[i] == '<' || p[i] == '{') return i;\n"
            "  }\n"
            "  return 16;\n"
            "}\n",
            encoding="utf-8",
        )
        r_nonstatic_none = run_suggest(
            [
                str(repro_c),
                "--fn", "jsx_text_stop16",
                "--bytes", "16",
                "--reduction", "first",
                "--use-site", "none",
                "--evidence", "user-asserted",
                "--objective", "pareto",
                "--out", str(tmp / "out_nonstatic_none"),
            ]
        )
        assert r_nonstatic_none["lhs_features"]["insn_count"] > 1, (
            f"non-static fn miscounted as 1-insn tail-call: {r_nonstatic_none['lhs_features']}"
        )
        assert len(r_nonstatic_none["verified_candidates"]) >= 1, (
            f"non-static fn (--use-site none) found no verified winner: {r_nonstatic_none}"
        )

        r_nonstatic_ne16 = run_suggest(
            [
                str(repro_c),
                "--fn", "jsx_text_stop16",
                "--bytes", "16",
                "--use-site", "ne16",
                "--evidence", "user-asserted",
                "--objective", "pareto",
                "--out", str(tmp / "out_nonstatic_ne16"),
            ]
        )
        assert r_nonstatic_ne16["lhs_features"]["insn_count"] > 1
        assert len(r_nonstatic_ne16["verified_candidates"]) >= 1, (
            f"non-static fn (--use-site ne16) found no verified winner: {r_nonstatic_ne16}"
        )

        r_ext_inline = run_suggest(
            [
                str(repro_c),
                "--fn", "jsx_text_stop16_ext_inline",
                "--bytes", "16",
                "--use-site", "ne16",
                "--evidence", "user-asserted",
            ]
        )
        assert r_ext_inline["lhs_features"]["insn_count"] > 1 and len(r_ext_inline["verified_candidates"]) >= 1

        # 9. O-WRP-2: Extern-only declaration must fail with explicit inline diagnostic (exit 2)
        extern_c = tmp / "extern_only.c"
        extern_c.write_text("#include <stdint.h>\nextern uint32_t missing_body16(const uint8_t *p);\n", encoding="utf-8")
        r_ext = subprocess.run(
            [sys.executable, str(BIN), "suggest", str(extern_c), "--fn", "missing_body16", "--bytes", "16"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert (
            r_ext.returncode == 4
            and ("failed to inline" in r_ext.stderr or "must directly call the definition" in r_ext.stderr)
            and "@missing_body16" in r_ext.stderr
        ), (
            f"extern-only fn did not fail with expected inline diagnostic: rc={r_ext.returncode} stderr={r_ext.stderr}"
        )

        # 10. O-UX-1: suggest --fn-regex MUST NOT be silent on verifier errors and MUST hint --evidence user-asserted
        early_ret_h = tmp / "wire_ctl.h"
        early_ret_h.write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t any_strict_ctl16(const uint8_t *p) {\n"
            "  for (uint32_t i = 0; i < 16U; i++) {\n"
            "    uint8_t b = p[i];\n"
            "    if (b < 32U || b == 127U) return 1U;\n"
            "  }\n"
            "  return 0U;\n"
            "}\n",
            encoding="utf-8",
        )
        r_rx = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(early_ret_h),
                "--fn-regex", "^any_strict_ctl16$", "--objective", "pareto",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_rx.returncode == 2, f"expected exit 2, got {r_rx.returncode}"
        assert "Target: any_strict_ctl16" in r_rx.stdout, f"--fn-regex stdout was silent: {r_rx.stdout!r}"
        assert "footprint contract violated: lhs-implied" in r_rx.stderr, f"missing verifier error: {r_rx.stderr!r}"
        assert "--evidence user-asserted" in r_rx.stderr, f"missing actionable hint: {r_rx.stderr!r}"

        r_rx_json = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(early_ret_h),
                "--fn-regex", "^any_strict_ctl16$", "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_rx_json.returncode == 2
        d_rx = json.loads(r_rx_json.stdout)
        assert d_rx["schema"] == "popt-suggest-batch-v1" and len(d_rx["results"]) == 1
        assert any("--evidence user-asserted" in h for h in d_rx["results"][0].get("verifier_hints", []))

        # 11. O-SGN-1: Signed int8 wraparound interval (`[0..31] U {34, 92} U [128..255]` and `K=-128` boundary)
        wrap_h = tmp / "signed_wrap.h"
        wrap_h.write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t any_json_special_or_non_ascii16(const uint8_t *p) {\n"
            "  for (uint32_t i = 0; i < 16U; i++) {\n"
            "    uint8_t b = p[i];\n"
            "    if (b < 32U || b == 34U || b == 92U || b >= 128U) return 1U;\n"
            "  }\n"
            "  return 0U;\n"
            "}\n"
            "static inline uint32_t any_not_0x80_16(const uint8_t *p) {\n"
            "  for (uint32_t i = 0; i < 16U; i++) {\n"
            "    if (p[i] != 128U) return 1U;\n"
            "  }\n"
            "  return 0U;\n"
            "}\n",
            encoding="utf-8",
        )
        r_wrap = run_suggest(
            [
                str(wrap_h),
                "--fn", "any_json_special_or_non_ascii16",
                "--evidence", "user-asserted",
                "--objective", "pareto",
            ]
        )
        w_names = [w["name"] for w in r_wrap["verified_candidates"]]
        assert any(n.startswith("multi_cmp_or__") for n in w_names), (
            f"signed wraparound multi_cmp_or missing from Pareto winners: {w_names}"
        )
        r_m128 = run_suggest(
            [
                str(wrap_h),
                "--fn", "any_not_0x80_16",
                "--evidence", "user-asserted",
            ]
        )
        assert any(w["name"].startswith("single_cmp__") for w in r_m128["verified_candidates"]), (
            f"K=-128 signed gt boundary failed: {r_m128['verified_candidates']}"
        )

        # 12. O-KWF-1..3: Full PAL extract-kernel -> emit-kernel (NEON + SSE2 F* LRAT) -> emit-suite --merge -> pequiv-suite.py
        pal_tu = tmp / "pal_tu.c"
        pal_tu.write_text(
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "extern void unrelated_tu_dep(void);\n"
            "static inline bool _is_strict_ctl(uint8_t b) { return b < 32U || b == 127U; }\n"
            "static inline bool pal_has_ctl(_array const uint8_t *s, size_t len)\n"
            "  _requires(len <= 4096U) _ensures(true)\n"
            "{\n"
            "  size_t j = 0U;\n"
            "  while (j < len) {\n"
            "    _invariant(j <= len);\n"
            "    if (_is_strict_ctl(s[j])) return true;\n"
            "    j++;\n"
            "  }\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        extracted_h = tmp / "extracted_ctl.h"
        r_ex = subprocess.run(
            [
                sys.executable, str(BIN), "extract-kernel", str(pal_tu),
                "--fn", "pal_has_ctl", "--fixed-width", "16", "--out", str(extracted_h), "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d_ex = json.loads(r_ex.stdout)
        assert d_ex["wrapper_fn"] == "pal_has_ctl_blk16" and "_is_strict_ctl" in d_ex["helpers_included"]

        ver_dir = tmp / "verification"
        ver_dir.mkdir()
        pequiv_json = ver_dir / "pequiv.json"
        pequiv_json.write_text(
            json.dumps({"schema_version": 1, "suite": "demo-pal-suite", "base_dir": "..", "builds": {}, "checks": []}),
            encoding="utf-8",
        )
        emitted_h = tmp / "emitted_simd.h"
        r_emk = subprocess.run(
            [
                sys.executable, str(BIN), "emit-kernel", str(extracted_h),
                "--fn", "pal_has_ctl_blk16",
                "--out-fn", "demo_simd_any_ctl16",
                "--neon-macro", "DEMO_SIMD_NEON",
                "--sse2-macro", "DEMO_SIMD_SSE2",
                "--scalar-macro", "DEMO_SCALAR_SCANS",
                "--out", str(emitted_h),
                "--merge-suite", str(pequiv_json),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d_emk = json.loads(r_emk.stdout)
        assert d_emk["neon"]["proof_verdict"] == "Equal (checked+replayed)"
        assert d_emk["x86"]["proof_verdict"] == "Equal (checked+replayed)"
        assert d_emk["merged_suite"]["total_builds"] == 4 and d_emk["merged_suite"]["total_checks"] == 3
        assert "demo_simd_any_ctl16(s + pos)" in d_emk["pal_caller_snippet"]

        # Verify the emitted multi-backend header + merged pequiv.json directly with PulseEquiv's pequiv-suite.py!
        from pulse_opt.toolchain import load_toolchain
        suite_tool = load_toolchain().pulse_equiv_root / "tools" / "pequiv-suite.py"
        if suite_tool.is_file():
            r_suite = subprocess.run(
                [sys.executable, str(suite_tool), str(pequiv_json)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert r_suite.returncode == 0, f"pequiv-suite.py failed on emitted header: {r_suite.stdout}\n{r_suite.stderr}"

        # 13. O-KWF-4 & O-KWF-5: 3-param (ptr, len, start) extract-kernel -> emit-kernel on early-return wrapper (undef IR fallback)
        rtb_h = tmp / "rtbdata_escape.h"
        rtb_h.write_text(
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "static inline size_t rtbdata_escape_end(_array const uint8_t *text, size_t len, size_t start)\n"
            "  _requires(start <= len) {\n"
            "  size_t i = start;\n"
            "  while (i < len) {\n"
            "    uint8_t c = text[i];\n"
            "    if (c < 32U || c == 34U || c == 92U) return i;\n"
            "    i++;\n"
            "  }\n"
            "  return i;\n"
            "}\n"
            "static inline bool rtbdata_escape_any16(const uint8_t *p) {\n"
            "  return rtbdata_escape_end(p, 16U, 0U) < 16U;\n"
            "}\n",
            encoding="utf-8",
        )
        rtb_ext = tmp / "rtb_ext.h"
        r_rtb_ex = subprocess.run(
            [
                sys.executable, str(BIN), "extract-kernel", str(rtb_h),
                "--fn", "rtbdata_escape_end", "--fixed-width", "16", "--out", str(rtb_ext), "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(r_rtb_ex.stdout)["wrapper_fn"] == "rtbdata_escape_end_blk16"

        rtb_any_ext = tmp / "rtb_any_ext.h"
        subprocess.run(
            [
                sys.executable, str(BIN), "extract-kernel", str(rtb_h),
                "--fn", "rtbdata_escape_any16", "--out", str(rtb_any_ext),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        r_rtb_emk = subprocess.run(
            [
                sys.executable, str(BIN), "emit-kernel", str(rtb_any_ext),
                "--fn", "rtbdata_escape_any16",
                "--out-fn", "femu_simd_any_json_escape16",
                "--bytes", "16",
                "--reduction", "any",
                "--evidence", "user-asserted",
                "--scalar-macro", "FEMU_SCALAR_SCANS",
                "--out", str(tmp / "rtb_simd.h"),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d_rtb = json.loads(r_rtb_emk.stdout)
        assert d_rtb["neon"]["proof_verdict"] == "Equal (checked+replayed)"
        assert d_rtb["x86"]["proof_verdict"] == "Equal (checked+replayed)"

        # Also verify `suggest` directly on rtbdata_escape_any16 reaches scalar_undef_free & reports accurate verdict
        r_rtb_sug = run_suggest(
            [
                str(rtb_any_ext),
                "--fn", "rtbdata_escape_any16",
                "--out", str(tmp / "rtb_sug"),
                "--evidence", "user-asserted",
            ]
        )
        assert len(r_rtb_sug["verified_candidates"]) >= 1
        assert r_rtb_sug["verified_candidates"][0]["lhs_ir_mode"] == "scalar_undef_free"
        subprocess.run([sys.executable, str(BIN), "replay", "--bundle", r_rtb_sug["verified_candidates"][0]["bundle_dir"],
                        "--bind-side", "lhs", "--source", str(rtb_any_ext), "--fn", "rtbdata_escape_any16"], check=True)
        assert "undef-free-ir" in r_rtb_sug["verified_candidates"][0]["proof_verdict"]

        # And verify the generated 3-param fixed-width wrapper `rtbdata_escape_end_blk16` works in `emit-kernel` directly
        r_blk_emk = subprocess.run(
            [
                sys.executable, str(BIN), "emit-kernel", str(rtb_ext),
                "--fn", "rtbdata_escape_end_blk16",
                "--out-fn", "femu_simd_first_json_escape16",
                "--bytes", "16",
                "--reduction", "first",
                "--evidence", "user-asserted",
                "--out", str(tmp / "rtb_first_simd.h"),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d_blk = json.loads(r_blk_emk.stdout)
        assert d_blk["neon"]["proof_verdict"] == "Equal (checked+replayed)"
        assert d_blk["x86"]["proof_verdict"] == "Equal (checked+replayed)"

    print(
        "PASS test_g1_suggest: solver unit tests, U1 auto-SWAR (9->5) + solver-free replay, "
        "U3 auto-json_special (16->13), S1 scalar->SWAR (35->5), Class K (0 winners), --out guard, const cands, non-static inline, fn-regex, signed wraparound & PAL extract/emit-kernel"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
