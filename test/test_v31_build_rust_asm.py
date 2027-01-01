import csv
import io
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pulse_opt.asm_verify import verify_asm_against_spec
from pulse_opt.build_driver import _matches_generated_candidate, _validate_cached_c_code, try_synthesize_const_memcmp_patch
from pulse_opt.ir_pipeline import repair_backend_undo_c
from pulse_opt.rust_frontend import suggest_rust_two_slice
from pulse_opt.toolchain import load_toolchain
from pulse_opt.span_opt import _prove_generated_pair


class Expansion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tc = load_toolchain()

    def test_literal(self):
        src = 'int is_get(const uint8_t *p) { return memcmp(p, "GET ", 4) == 0; }'
        # Keep the library call in machine code even on targets that inline four-byte memcmp.
        flags = self.tc.clang_base_flags() + ["-mllvm", "-fast-isel", "-mllvm", "-max-loads-per-memcmp=0"]
        with patch.object(type(self.tc), "clang_base_flags", return_value=flags):
            result = try_synthesize_const_memcmp_patch(src, "is_get", self.tc, self.root)
        assert result is not None, result
        self.assertTrue(result["verified"], result)
        self.assertTrue(Path(result["bundle_dir"]).is_dir())
        entry: dict = dict(fn_name="is_get", use_site="none", kind="memcmp_literal", cpu=self.tc.cpu,
                     width_bytes=16, candidate="const_memcmp", hit_set=[], c_code=result["c_code"],
                     insn_delta=-1, bytes_delta=0)
        self.assertTrue(_validate_cached_c_code(entry["c_code"]))
        self.assertTrue(_matches_generated_candidate(entry, "is_get", "none", 16, self.tc, src))
        self.assertFalse(_matches_generated_candidate(entry, "is_get", "none", 16, self.tc, src.replace("GET ", "POST")))
        self.assertIsNone(try_synthesize_const_memcmp_patch(src, "is_get", self.tc, self.root, timeout=0))
        self.assertLess(result["candidate_cost"]["insn_count"], result["literal_cost"]["insn_count"])
        with patch("pulse_opt.partial_eval.prove_const_memcmp", return_value=dict(result, verified=False)):
            self.assertIsNone(try_synthesize_const_memcmp_patch(src, "is_get", self.tc, self.root))
        with patch("pulse_opt.partial_eval.prove_const_memcmp", return_value=result), patch(
                "pulse_opt.guarded_opt._measure_fn_cost", return_value=result["candidate_cost"]):
            self.assertIsNone(try_synthesize_const_memcmp_patch(src, "is_get", self.tc, self.root))
        for bad in (src.replace("4)", "5)"), src.replace("int ", "void "), src + src):
            self.assertIsNone(try_synthesize_const_memcmp_patch(bad, "is_get", self.tc, self.root))

    def test_rust_rejection_and_exit(self):
        from pulse_opt.cli import cmd_suggest_rust_two_slice
        from argparse import Namespace

        src = self.root / "src.rs"
        out = self.root / "proof"
        src.write_text('include /* c */ !("other.rs"); fn equal(a: &[u8], b: &[u8]) -> bool { a == b }')
        with self.assertRaises(ValueError):
            suggest_rust_two_slice(src, "equal", tc=self.tc, out_dir=out)
        args = Namespace(source=src, fn="equal", op="bytes_eq", bytes=16, cpu=self.tc.cpu, out=out)
        with patch("pulse_opt.rust_frontend.suggest_rust_two_slice", return_value={"verified": False}):
            self.assertEqual(cmd_suggest_rust_two_slice(args), 2)

    def test_rust(self):
        src = self.root / "src.rs"
        src.write_text("fn equal(a: &[u8], b: &[u8]) -> bool { a == b }")
        def run():
            return suggest_rust_two_slice(src, "equal", tc=self.tc, out_dir=self.root / "proof")
        with patch("pulse_opt.rust_frontend.shutil.which", return_value=None):
            self.assertIn("u128", run()["rust_code"])
        if shutil.which("rustc"):
            result = run()
            self.assertTrue(result["verified"], result)
            for layout in ("identical", "disjoint"):
                self.assertTrue((Path(result["bundle_dir"]) / layout).is_dir())
        src.write_text("fn equal(a: &[u8]) -> bool { true }")
        with self.assertRaises(ValueError):
            run()

    @unittest.skipUnless(shutil.which("rustc"), "requires rustc")
    def test_rust_operations(self):
        src = self.root / "ops.rs"
        for op, body in [
            ("ascii_ieq", "bool { a.eq_ignore_ascii_case(b) }"),
            ("first_diff", "usize { a.iter().zip(b).position(|(x,y)| x != y).unwrap_or(a.len()) }"),
            ("bytes_eq", "bool { a != b }"),
        ]:
            with self.subTest(op=op):
                src.write_text("fn check(a:&[u8], b:&[u8]) -> " + body)
                result = suggest_rust_two_slice(src, "check", op, tc=self.tc, out_dir=self.root / op)
                self.assertEqual(result["verified"], op != "bytes_eq", result)
                self.assertFalse(result["full_length_verified"])
                if op == "bytes_eq":
                    self.assertFalse((self.root / op).exists())

    def test_repair(self):
        src = """#include <stdint.h>
uint32_t scan(const uint8_t *p) {
  uint32_t mask = p[0] | (p[1] << 8);
  return (uint32_t)(mask ? __builtin_ctz(mask) : 16U);
}"""
        variants = dict(repair_backend_undo_c(src))
        self.assertIn("1U << 16", variants["ctz_sentinel"])
        from pulse_opt.build_driver import CandidateSpec
        cand = CandidateSpec("base", "first_pos", "eq", src)
        entry: dict = dict(fn_name="scan", use_site="none", kind="first_pos", cpu=self.tc.cpu,
                     width_bytes=16, candidate="base_ctz_sentinel", hit_set=[34],
                     c_code=variants["ctz_sentinel"], insn_delta=-1, bytes_delta=0)
        with patch("pulse_opt.build_driver.synthesize_candidates", return_value=[cand]):
            self.assertTrue(_matches_generated_candidate(entry, "scan", "none", 16, self.tc))
            entry["c_code"] += " "
            self.assertFalse(_matches_generated_candidate(entry, "scan", "none", 16, self.tc))
        for i, code in enumerate(variants.values()):
            ok, verdict = _prove_generated_pair(self.tc, src, code, "scan", 2, self.root / str(i))
            self.assertTrue(ok, verdict)
        self.assertTrue(repair_backend_undo_c("(uint32_t)(flag ? 1 : 0)"))
        reverse = "m == 0 ? 16U : (uint32_t)__builtin_ctz((unsigned int)m)"
        self.assertIn("ctz_sentinel", dict(repair_backend_undo_c(reverse)))
        self.assertEqual(repair_backend_undo_c("return 0;"), [])

    def test_invalid_shuffles(self):
        for insn in ["ext.16b v0, v0, v1, #16", "ext.16b v0, v0, v1, #-1",
                     "zip1 v0.16b, v0.8b, v1.16b", "tbl.16b v0, {v0, v2}, v1"]:
            result = verify_asm_against_spec(
                disasm=["ldr q0, [x0]", "movi.16b v1, #0", "movi.16b v2, #0", insn, "fmov w0, s0", "ret"],
                raw_code_sha256="synthetic", symbol="bad", arch="aarch64", width_bytes=16,
                hit_set=set(), kind="any_true")
            self.assertEqual(result.status, "UNSUPPORTED_ASM", result)

    def test_neon(self):
        model = ROOT / "verification/pict/v31_ab_expansion.pict"
        seeds = model.with_suffix(".seed.tsv")
        table = subprocess.check_output(["pict", model, f"/e:{seeds}"], text=True)
        path = self.root / "table.tsv"
        path.write_text(table)
        subprocess.run(["pict-check", model, seeds, path], check=True)
        for op, syntax, shift in list(csv.reader(io.StringIO(table), delimiter="\t"))[1:]:
            with self.subTest(op=op, syntax=syntax, shift=shift):
                lines = ["ldr q0, [x0]", "movi.16b v1, #0"]
                if op == "tbl":
                    lines += [f"movi.16b v2, #{16-int(shift)}", "tbl.16b v3, {v0, v1}, v2"]
                    hits = set()
                else:
                    hits = set()
                    if op == "ext":
                        lines += ["ext.16b v3, v0, v0, #15", f"ext.16b v3, v3, v3, #{1+int(shift)}"]
                    else:
                        inverse = "uzp" if op.startswith("zip") else "zip"
                        a, b = ("v0", "v1") if op.endswith("1") else ("v1", "v0")
                        lines += [f"{inverse}1.16b v2, {a}, {b}", f"{inverse}2.16b v4, {a}, {b}",
                                  f"{op}.16b v3, v2, v4", f"ext.16b v3, v3, v1, #{shift}"]
                    lines += ["eor.16b v3, v3, v0"]
                if syntax == "elf":
                    lines = [re.sub(r'v\d+', r'\g<0>.16b', s.replace(".16b ", " "))
                             if ".16b " in s else s for s in lines]
                result = verify_asm_against_spec(
                    disasm=lines + ["umaxv b3, v3.16b", "fmov w0, s3", "cmp w0, #0", "cset w0, ne", "ret"],
                    raw_code_sha256="synthetic", symbol=op, arch="aarch64", width_bytes=16,
                    hit_set=hits, kind="any_true")
                self.assertEqual(result.status, "VERIFIED_ASM" if shift == "0" else "REFUTED_ASM", result)


if __name__ == "__main__":
    unittest.main()
