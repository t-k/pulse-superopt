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

    print("PASS test_inspect: all 4 use-sites, udiv10 Backend-Undo=True, U1 NEON->SWAR (9->5), C-ident guard, space-path & const-pool diff")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
