#!/usr/bin/env python3
"""Tests for pulse-opt IR pipeline, use-site wrappers, asm features, and Backend-Undo detection."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
SPIKE_H = REPO / "benchmarks" / "spike" / "spike_kernels.h"
UDIV_H = REPO / "test" / "fixtures" / "udiv10_16.h"


def run_inspect(args: list[str]) -> dict:
    res = subprocess.run(
        [sys.executable, str(BIN), "inspect", *args, "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def main() -> int:
    # 1. O-INS-1: All 4 use-site wrappers compile and produce valid features
    for us in ("none", "ne16", "lt16", "eq16"):
        data = run_inspect([str(SPIKE_H), "--fn", "baseline_first_non_ascii16", "--use-site", us])
        assert data["lhs"]["features"]["insn_count"] >= 5, f"unexpected insn count for {us}: {data}"
        assert len(data["lhs"]["machine_code_sha256"]) == 64

    # 2. O-INS-2: Backend-Undo negative control (udiv10_ref vs udiv10_magic -> identical machine code)
    udiv = run_inspect(
        [
            str(UDIV_H),
            "--fn", "udiv10_ref",
            "--sig", "u32_u32",
            "--compare", str(UDIV_H),
            "--rhs-fn", "udiv10_magic",
        ]
    )
    assert udiv["comparison"]["backend_undo"] is True, (
        f"Expected backend_undo=True for udiv10, got: {udiv['comparison']}\n"
        f"LHS: {udiv['lhs']['normalized_disasm']}\nRHS: {udiv['rhs']['normalized_disasm']}"
    )

    # 3. O-INS-3: Distinct machine code (Class U1: baseline_first_non_ascii16 ne16 vs SWAR)
    u1 = run_inspect(
        [
            str(SPIKE_H),
            "--fn", "baseline_first_non_ascii16",
            "--use-site", "ne16",
            "--compare", str(SPIKE_H),
            "--rhs-fn", "rhs_any_non_ascii16_swar",
            "--rhs-use-site", "none",
        ]
    )
    assert u1["comparison"]["backend_undo"] is False
    assert u1["lhs"]["features"]["insn_count"] == 9
    assert u1["rhs"]["features"]["insn_count"] == 5
    assert u1["lhs"]["features"]["vec_gpr_xfers"] >= 1
    assert u1["rhs"]["features"]["vec_gpr_xfers"] == 0
    assert u1["comparison"]["insn_delta"] == -4
    assert "ll_path" not in u1["lhs"]

    # 4. Security: reject C injection in --fn before creating any files
    bad_fn = subprocess.run(
        [sys.executable, str(BIN), "inspect", str(SPIKE_H), "--fn", "foo(p); return 0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_fn.returncode != 0, "Expected invalid C identifier to be rejected"

    # 5. Path with spaces + constant-pool diff must NOT be falsely classified as Backend-Undo
    import tempfile

    with tempfile.TemporaryDirectory(prefix="popt space test ") as tmp_str:
        hdr = Path(tmp_str) / "const diff.h"
        hdr.write_text(
            "#include <arm_neon.h>\n"
            "#include <stdint.h>\n"
            "static const uint8_t LUT_A[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};\n"
            "static const uint8_t LUT_B[16] = {15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};\n"
            "static inline uint32_t lut_a(const uint8_t *p) {\n"
            "  uint8x16_t t = vld1q_u8(LUT_A); uint8x16_t v = vld1q_u8(p);\n"
            "  return vgetq_lane_u8(vqtbl1q_u8(t, v), 0);\n"
            "}\n"
            "static inline uint32_t lut_b(const uint8_t *p) {\n"
            "  uint8x16_t t = vld1q_u8(LUT_B); uint8x16_t v = vld1q_u8(p);\n"
            "  return vgetq_lane_u8(vqtbl1q_u8(t, v), 0);\n"
            "}\n",
            encoding="utf-8",
        )
        const_cmp = run_inspect(
            [str(hdr), "--fn", "lut_a", "--compare", str(hdr), "--rhs-fn", "lut_b"]
        )
        assert const_cmp["comparison"]["backend_undo"] is False, (
            f"Different constant pools falsely classified as Backend-Undo: {const_cmp['comparison']}"
        )

    # 6. O-WRP-1 / O-WRP-2: Generate fresh PICT table in isolated temp dir & execute all rows of wrapper_inline.pict
    pict_model = REPO / "verification" / "pict" / "wrapper_inline.pict"
    pict_seed = REPO / "verification" / "pict" / "wrapper_inline.seed.tsv"
    sys.path.insert(0, str(REPO))
    from pulse_opt.ir_pipeline import WrapperInlineError, compile_kernel
    from pulse_opt.toolchain import load_toolchain

    tc_pict = load_toolchain()
    with tempfile.TemporaryDirectory(prefix="popt-wrapper-pict-") as pict_tmp:
        pt = Path(pict_tmp)
        pict_tsv = pt / "wrapper_inline.tsv"
        gen = subprocess.run(
            ["pict", str(pict_model), f"/e:{pict_seed}"],
            capture_output=True,
            text=True,
            check=True,
        )
        pict_tsv.write_text(gen.stdout, encoding="utf-8")
        import shutil
        if shutil.which("pict-check"):
            subprocess.run(
                ["pict-check", str(pict_model), str(pict_seed), str(pict_tsv)],
                capture_output=True,
                text=True,
                check=True,
            )

        rows = [line.split("\t") for line in pict_tsv.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
        assert len(rows) >= 20, f"expected full PICT table, got {len(rows)} rows"

        def _emit_pict_source(linkage: str, sig: str) -> str:
            prefix = {
                "static_inline": "static inline ",
                "non_static": "",
                "noinline_attr": "__attribute__((noinline)) ",
                "extern_only": "extern ",
                "recursive_fn": "",
            }[linkage]
            if linkage == "recursive_fn":
                if sig == "ptr16":
                    return (
                        "#include <stdint.h>\n"
                        "uint32_t target_fn(const uint8_t *p) {\n"
                        "  if (p[0] == 0) return 0;\n"
                        "  return (target_fn(p + 1) ^ p[0]) + target_fn(p + 2);\n"
                        "}\n"
                    )
                if sig == "u32_u32":
                    return (
                        "#include <stdint.h>\n"
                        "uint32_t target_fn(uint32_t x) {\n"
                        "  if (x <= 1) return x;\n"
                        "  return target_fn(x - 1) + target_fn(x - 2);\n"
                        "}\n"
                    )
                return (
                    "#include <stdint.h>\n"
                    "void target_fn(const uint8_t *in, uint8_t *out) {\n"
                    "  if (in[0] == 0) return;\n"
                    "  out[0] = in[0];\n"
                    "  target_fn(in + 1, out + 1);\n"
                    "  target_fn(in + 2, out + 1);\n"
                    "}\n"
                )
            if sig == "ptr16":
                proto = f"{prefix}uint32_t target_fn(const uint8_t *p)"
                body = "{\n  for (uint32_t i = 0; i < 16; i++) { if (p[i] == '<' || p[i] == '{') return i; }\n  return 16;\n}\n"
            elif sig == "u32_u32":
                proto = f"{prefix}uint32_t target_fn(uint32_t x)"
                body = "{\n  uint32_t s = x;\n  for (uint32_t i = 0; i < 8; i++) s = (s * 33U) ^ (s >> 3);\n  return s;\n}\n"
            else:
                proto = f"{prefix}void target_fn(const uint8_t *in, uint8_t *out)"
                body = "{\n  for (uint32_t i = 0; i < 16; i++) out[i] = (uint8_t)(in[i] ^ 0x5AU);\n}\n"
            if linkage == "extern_only":
                return f"#include <stdint.h>\n{proto};\n"
            return f"#include <stdint.h>\n{proto} {body}"

        for idx, (linkage, sig, use_site, expected) in enumerate(rows):
            src = pt / f"case_{idx:02d}.c"
            src.write_text(_emit_pict_source(linkage, sig), encoding="utf-8")
            if sig == "outbuf":
                if expected == "inlined_ok":
                    art = compile_kernel(src, "target_fn", use_site, pt / f"out_{idx:02d}", tc_pict, sig="outbuf")
                    assert art.features.insn_count > 1, (
                        f"PICT row {idx} ({linkage},{sig},{use_site}) fell back to 1-insn tail-call: {art}"
                    )
                else:
                    try:
                        compile_kernel(src, "target_fn", use_site, pt / f"out_{idx:02d}", tc_pict, sig="outbuf")
                        raise AssertionError(f"PICT row {idx} ({linkage},{sig},{use_site}) expected WrapperInlineError")
                    except WrapperInlineError as exc:
                        assert "failed to inline" in str(exc) and "@target_fn" in str(exc)
                continue

            res = subprocess.run(
                [
                    sys.executable, str(BIN), "inspect", str(src),
                    "--fn", "target_fn", "--sig", sig, "--use-site", use_site, "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if expected == "inlined_ok":
                assert res.returncode == 0, f"PICT row {idx} ({linkage},{sig},{use_site}) failed: {res.stderr}"
                info = json.loads(res.stdout)
                assert info["lhs"]["features"]["insn_count"] > 1, (
                    f"PICT row {idx} ({linkage},{sig},{use_site}) fell back to 1-insn tail-call: {info['lhs']}"
                )
            else:
                assert res.returncode == 2, (
                    f"PICT row {idx} ({linkage},{sig},{use_site}) expected exit 2, got {res.returncode}: {res.stdout} {res.stderr}"
                )
                assert "failed to inline" in res.stderr and "@target_fn" in res.stderr, (
                    f"PICT row {idx} missing diagnostic message: {res.stderr}"
                )

        # 7. Edge cases: __asm__ renamed extern declaration & strict -std=c11 -pedantic-errors
        asm_rename_c = pt / "asm_rename.c"
        asm_rename_c.write_text(
            '#include <stdint.h>\nextern uint32_t target_fn(const uint8_t *p) __asm__("external_renamed_fn");\n',
            encoding="utf-8",
        )
        res_asm = subprocess.run(
            [sys.executable, str(BIN), "inspect", str(asm_rename_c), "--fn", "target_fn", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_asm.returncode == 2 and "failed to inline" in res_asm.stderr and "external_renamed_fn" in res_asm.stderr, (
            f"__asm__ renamed extern did not fail with expected diagnostic: rc={res_asm.returncode} stderr={res_asm.stderr}"
        )

        pedantic_c = pt / "pedantic_c11.c"
        pedantic_c.write_text(
            "#include <stdint.h>\n"
            "uint32_t target_fn(const uint8_t *p) {\n"
            "  for (uint32_t i = 0; i < 16; i++) { if (p[i] == '<' || p[i] == '{') return i; }\n"
            "  return 16;\n"
            "}\n",
            encoding="utf-8",
        )
        ped_art = compile_kernel(
            pedantic_c, "target_fn", "ne16", pt / "out_ped", tc_pict, extra_flags=["-std=c11", "-pedantic-errors"]
        )
        assert ped_art.features.insn_count > 1

        # 8. Indirect call via function pointer must also be rejected with WrapperInlineError (exit 2)
        indirect_c = pt / "indirect_call.c"
        indirect_c.write_text(
            "#include <stdint.h>\n"
            "extern uint32_t (*g_cb)(const uint8_t *);\n"
            "static inline uint32_t target_fn(const uint8_t *p) { return g_cb(p); }\n",
            encoding="utf-8",
        )
        res_ind = subprocess.run(
            [sys.executable, str(BIN), "inspect", str(indirect_c), "--fn", "target_fn", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_ind.returncode == 2 and "failed to inline" in res_ind.stderr, (
            f"indirect call did not fail with expected diagnostic: rc={res_ind.returncode} stderr={res_ind.stderr}"
        )

    print(f"PASS test_inspect: all 4 use-sites, udiv10 Backend-Undo=True, U1 NEON->SWAR (9->5), C-ident guard, space-path, const-pool diff & wrapper_inline PICT ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
