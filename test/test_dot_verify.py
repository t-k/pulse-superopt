"""Tests for Z/2^32Z symbolic polynomial normal-form verifier (`pulse_opt.dot_verify`)."""

from __future__ import annotations

import io
import json
import platform
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt.cli import main as cli_main
from pulse_opt.dot_verify import (
    emit_q8_0_sdot_4way_c,
    verify_i8_mul_widening_lemma,
    verify_q8_0_sdot_equivalence,
    verify_sdot_llvm_ir,
)
from pulse_opt.toolchain import load_toolchain


class DotVerifyTest(unittest.TestCase):
    def test_widening_lemma_exhaustive(self) -> None:
        self.assertTrue(verify_i8_mul_widening_lemma(signed=True))
        self.assertTrue(verify_i8_mul_widening_lemma(signed=False))

    def test_q8_0_sdot_4way_proved_and_tail(self) -> None:
        res_1k = verify_q8_0_sdot_equivalence(1024, ways=4)
        self.assertTrue(res_1k.verified)
        self.assertEqual(res_1k.status, "VERIFIED_RING")
        self.assertEqual(res_1k.input_bits_proved, 16384)
        self.assertEqual(res_1k.monomials_checked, 1024)
        self.assertTrue(res_1k.widening_lemma_proved)

        # Non-multiple of 64/16/4 exercises 64B loop + 16B tail + scalar tail
        res_tail = verify_q8_0_sdot_equivalence(83, ways=4)
        self.assertTrue(res_tail.verified)
        self.assertEqual(res_tail.status, "VERIFIED_RING")
        self.assertEqual(res_tail.monomials_checked, 83)

    def test_q8_0_sdot_bug_refuted(self) -> None:
        res_bug = verify_q8_0_sdot_equivalence(64, ways=4, inject_bug=True)
        self.assertFalse(res_bug.verified)
        self.assertEqual(res_bug.status, "REFUTED_RING")
        self.assertIn("monomial", res_bug.detail)

    def test_verify_sdot_llvm_ir_synthetic_and_fail_closed(self) -> None:
        ir_good = """
define i32 @dot16(ptr noundef readonly captures(none) %0, ptr noundef readonly captures(none) %1) {
  %3 = load <16 x i8>, ptr %0, align 1
  %4 = load <16 x i8>, ptr %1, align 1
  %5 = tail call <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32> zeroinitializer, <16 x i8> %3, <16 x i8> %4)
  %6 = tail call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %5)
  ret i32 %6
}
"""
        res = verify_sdot_llvm_ir(ir_good, "dot16", 16)
        self.assertTrue(res.verified)
        self.assertEqual(res.status, "VERIFIED_RING")
        self.assertTrue(res.ir_verified)

        ir_unsupported = """
define i32 @dot_bad_op(ptr %0, ptr %1) {
  %3 = load i8, ptr %0, align 1
  %4 = sdiv i8 %3, 3
  %5 = sext i8 %4 to i32
  ret i32 %5
}
"""
        res_unsup = verify_sdot_llvm_ir(ir_unsupported, "dot_bad_op", 1)
        self.assertFalse(res_unsup.verified)
        self.assertEqual(res_unsup.status, "UNSUPPORTED_IR")

    @unittest.skipUnless(platform.machine() in ("arm64", "aarch64"), "ARM64 clang SDOT IR test")
    def test_verify_sdot_llvm_ir_real_clang_arm64(self) -> None:
        tc = load_toolchain()
        src = """
#include <arm_neon.h>
#include <stdint.h>
int32_t dot64_sdot4(const int8_t *a, const int8_t *b) {
    int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 0),  vld1q_s8(b + 0));
    int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 16), vld1q_s8(b + 16));
    int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 32), vld1q_s8(b + 32));
    int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 48), vld1q_s8(b + 48));
    return vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
}
int32_t dot64_sdot4_bug(const int8_t *a, const int8_t *b) {
    int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 0),  vld1q_s8(b + 0));
    int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 16), vld1q_s8(b + 16));
    int32x4_t s2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 32), vld1q_s8(b + 32));
    int32x4_t s3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a + 48), vld1q_s8(b + 32));
    return vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
}
"""
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "dot64.c"
            ll_path = Path(td) / "dot64.ll"
            c_path.write_text(src, encoding="utf-8")
            subprocess.run(
                [str(tc.clang), "-O3", "-march=armv8.2-a+dotprod", "-S", "-emit-llvm", str(c_path), "-o", str(ll_path)],
                check=True,
            )
            ir = ll_path.read_text(encoding="utf-8")
            good = verify_sdot_llvm_ir(ir, "dot64_sdot4", 64)
            self.assertTrue(good.verified, f"{good.status}: {good.detail}")
            self.assertEqual(good.status, "VERIFIED_RING")
            self.assertEqual(good.ways, 4)

            bug = verify_sdot_llvm_ir(ir, "dot64_sdot4_bug", 64)
            self.assertFalse(bug.verified)
            self.assertEqual(bug.status, "REFUTED_RING")
            self.assertIn("a48", bug.detail)

    def test_cli_verify_dot_sdot_and_emit_c(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_c = Path(td) / "q8_0_sdot4.c"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["verify-dot-sdot", "--elems", "128", "--ways", "4", "--emit-c", str(out_c), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["verified"])
            self.assertEqual(payload["status"], "VERIFIED_RING")
            self.assertEqual(payload["input_bits_proved"], 2048)
            self.assertTrue(out_c.exists())
            self.assertIn("vdotq_s32", out_c.read_text(encoding="utf-8"))
            self.assertIn("vdotq_s32", emit_q8_0_sdot_4way_c())


if __name__ == "__main__":
    unittest.main()
