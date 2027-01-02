"""Coverage ledger for pulse_opt/asm_verify.py.
v10 covers source binding. Exercise conditional arithmetic and selection at both
widths, invalid operands, and first-position scans with deliberate mutations.
PICT: test_compare exhausts all eight opcode x width x operand rows.
Required cases in ccmp.seed.tsv: ccmp/w/imm and ccmn/x/reg.
TLA+: not applicable to straight-line bit-vector expressions.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pulse_opt import asm_verify as asm
from pulse_opt.toolchain import load_toolchain


# Reverse selection keeps the first match without an early-exit branch.
SCALAR = """
#include <stdint.h>
static inline uint32_t scalar(const uint8_t *p) {
    uint32_t first = 16;
    for (int i = 15; i >= 0; --i) {
        uint8_t b = p[i];
        first = (b == 47 || b == 63 || b == 64) ? i : first;
    }
    return first;
}
"""
NEON = """
#include <arm_neon.h>
static inline uint32_t scan(const uint8_t *p) {
    uint8x16_t v = vld1q_u8(p);
    uint8x16_t hits = vorrq_u8(vceqq_u8(v, vdupq_n_u8(47)),
        vorrq_u8(vceqq_u8(v, vdupq_n_u8(63)), vceqq_u8(v, vdupq_n_u8(64))));
    uint8x8_t packed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);
    uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(packed), 0);
    return mask ? __builtin_ctzll(mask) >> 2 : 16;
}
"""


class ConditionalTests(unittest.TestCase):
    def test_scan(self):
        tc = load_toolchain()
        if tc.arch != "aarch64":
            self.skipTest("requires AArch64 Clang")
        self.assertIn("-O3", tc.clang_base_flags())
        with tempfile.TemporaryDirectory() as directory:
            ref = Path(directory) / "ref.h"
            src = Path(directory) / "scan.h"
            ref.write_text(SCALAR)
            for value, status in [(64, "VERIFIED_ASM"), (65, "REFUTED_ASM")]:
                src.write_text(NEON.replace("u8(64)", f"u8({value})"))
                with patch.object(asm, "verify_asm_against_spec", wraps=asm.verify_asm_against_spec) as verify:
                    result = asm.verify_asm_from_source(source_path=src, fn_name="scan", tc=tc,
                                                       ref_source_path=ref, ref_fn_name="scalar")
                self.assertEqual(result.status, status, result.detail)
                self.assertGreaterEqual(verify.call_count, 2)
                if value == 64:
                    with self.subTest(codegen="ccmp"):
                        lines = verify.call_args_list[0].kwargs["disasm"]
                        if not any(line.split()[0] == "ccmp" for line in lines):
                            self.skipTest("Clang chose a different scalar lowering")

    def test_fallback_mutations(self):
        for bit, cond in enumerate(("vs", "hs", "eq", "mi")):
            for nzcv in (0, 1 << bit):
                code = ["cmp wzr, wzr", f"ccmp wzr, #0, #{nzcv}, ne", f"cset w0, {cond}", "ret"]
                result = asm.verify_asm_against_spec(disasm=code, arch="aarch64", width_bytes=1,
                    raw_code_sha256="0" * 64, symbol="flag", hit_set=set(), kind="any_true")
                self.assertEqual(result.status, "REFUTED_ASM" if nzcv else "VERIFIED_ASM", result.detail)

    def test_invalid(self):
        for line in ("ccmp wzr, #32, #0, eq", "ccmn xzr, #-1, #0, eq",
                     "ccmp wzr, #0, #16, eq", "ccmn xzr, #0, #-1, eq",
                     "ccmp wzr, xzr, #0, eq", "csneg w0, wzr, xzr, eq", "cinv x0, wzr, eq"):
            with self.subTest(line=line), self.assertRaises(asm.UnsupportedAsmInsn):
                asm.lift_aarch64_to_smt2(["mov w0, #0", "cmp wzr, wzr", line, "ret"], 1)
        with self.assertRaisesRegex(asm.UnsupportedAsmInsn, "uninitialized"):
            asm.lift_aarch64_to_smt2(["ccmp wzr, #0, #4, ls", "ret"], 1)

    def prove(self, r, instructions, expected):
        w = 32 if r == "w" else 64
        code = [f"ldr {r}1, [x0]", f"ldr {r}2, [x0, #8]", "ldrb w3, [x0, #16]", "cmp w3, #0"]
        query = ["(set-logic QF_BV)"]
        query.extend(f"(declare-const b{i} (_ BitVec 8))" for i in range(17))
        for name, start in (("a", 0), ("b", 8)):
            data = " ".join(f"b{i}" for i in reversed(range(start, start + w // 8)))
            query.append(f"(define-fun {name} () (_ BitVec {w}) (concat {data}))")
        query.append("(define-fun gate () Bool (= b16 #x00))")
        for shift in (0, 32):
            tail = ["lsr x0, x0, #32"] if shift else []
            defs, out = asm.lift_aarch64_to_smt2(code + instructions + tail + ["ret"], 17)
            want = f"((_ extract {shift+31} {shift}) {expected})"
            script = "\n".join(query + defs + [f"(assert (distinct {out} {want}))", "(check-sat)"])
            result = subprocess.run(["z3", "-in"], input=script, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
            self.assertEqual(result.stdout.strip(), "unsat", (instructions, result.stderr))

    def test_select(self):
        for r, w in (("w", 32), ("x", 64)):
            def wide(expr):
                return f"((_ zero_extend 32) {expr})" if w == 32 else expr

            for suffix, expr in (("inc", f"(bvadd b (_ bv1 {w}))"), ("inv", "(bvnot b)"), ("neg", "(bvneg b)")):
                self.prove(r, [f"cs{suffix} {r}0, {r}1, {r}2, eq"], wide(f"(ite gate a {expr})"))
                self.prove(r, [f"c{suffix} {r}0, {r}2, eq"], wide(f"(ite gate {expr} b)"))
            self.prove(r, [f"csetm {r}0, eq"], wide(f"(ite gate (bvnot (_ bv0 {w})) (_ bv0 {w}))"))
            self.prove(r, [f"csinc {r}0, {r}zr, {r}zr, ne"], "(ite gate (_ bv1 64) (_ bv0 64))")

    def test_compare(self):
        for r, w in (("w", 32), ("x", 64)):
            for op, arithmetic in (("ccmp", "bvsub"), ("ccmn", "bvadd")):
                for rhs, operand in ((f"{r}2", "b"), ("#31", f"(_ bv31 {w})")):
                    # An extra bit gives the exact signed result and unsigned carry/borrow.
                    signed = f"({arithmetic} ((_ sign_extend 1) a) ((_ sign_extend 1) {operand}))"
                    unsigned = f"({arithmetic} ((_ zero_extend 1) a) ((_ zero_extend 1) {operand}))"
                    sign = f"((_ extract {w-1} {w-1}) {signed})"
                    flags = [
                        ("vs", f"(distinct {sign} ((_ extract {w} {w}) {signed}))"),
                        ("cs", f"(= ((_ extract {w} {w}) {unsigned}) #b{int(op == 'ccmn')})"),
                        ("eq", f"(= ((_ extract {w-1} 0) {signed}) (_ bv0 {w}))"),
                        ("mi", f"(= {sign} #b1)"),
                    ]
                    for bit, (cond, flag) in enumerate(flags):
                        nzcv = 15 if rhs == "#31" else 5
                        code = [f"{op} {r}1, {rhs}, #{nzcv}, eq", f"cset w0, {cond}"]
                        fallback = (nzcv >> bit) & 1
                        self.prove(r, code, f"(ite gate (ite {flag} (_ bv1 64) (_ bv0 64)) (_ bv{fallback} 64))")


if __name__ == "__main__":
    unittest.main()
