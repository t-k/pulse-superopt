"""Coverage ledger and work log (2027-01-01).
## 対象ファイル
pulse_opt/partial_eval.py, pulse_opt/cli.py, test/test_v30_top3_partial_fusion.py
Extend fixed-window scan proofs with constant specialization, packed first hit,
dual observations and table classification. Reject a changed constant.
## PICT
not_applicable: length x equality mode, transform x observation, fixed width 16.
## TLA+
not_applicable: pure fixed-window operations without state transitions.
"""
import io
import json
import sys
from contextlib import redirect_stdout
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt import partial_eval as pe
from pulse_opt.toolchain import load_toolchain


class PartialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = load_toolchain(), Path(tmp.name)

    def checked(self, result):
        self.assertTrue(result["verified"], result["verdict"])
        self.assertEqual(result["proof_scope"], "fixed_width_lrat_and_replay")
        self.assertIsInstance(result["assumptions"], list)
        if "out" in result["c_code"]:
            self.assertIn("out 16-byte aligned", result["assumptions"])
            self.assertIn("disjoint", " ".join(result["assumptions"]))
        self.assertIn("replayed", result["verdict"])
        self.assertTrue(Path(result["bundle_dir"]).is_dir())

    def test_constants(self):
        for pattern in (b"GET ", b"HTTP/1.1", b"Content-Type: ", b"0123456789abcdef"):
            with self.subTest(pattern=pattern):
                result = pe.prove_const_memcmp(pattern, *self.args)
                self.checked(result)
                self.assertGreater(result["candidate_cost"]["insn_count"], 0)
        self.checked(pe.prove_const_memcmp(b"Get@", *self.args, mode="ascii_ieq"))

    def test_mutation(self):
        with patch.object(pe, "synthesize_const_memcmp_c", return_value=pe.synthesize_const_memcmp_c(b"GFT ")):
            result = pe.prove_const_memcmp(b"GET ", *self.args)
        self.assertFalse(result["verified"])
        self.assertIn("NotEqual (replayed)", result["verdict"])
        self.assertIn("witness:", result["verdict"])

    def test_first(self):
        self.checked(pe.prove_first_and_class({1: {34}, 2: {92}, 3: set(range(32))}, 16, *self.args))
        with self.assertRaises(ValueError):
            pe.prove_first_and_class({1: {1}, 2: {1}}, 16, *self.args)

    def test_fusion(self):
        for kind in ("ascii_tolower", "ascii_toupper", "xor_mask"):
            for options in (dict(mode="scan_and_transform", hit_set={65, 34}),
                            dict(mode="transform_and_xor_checksum")):
                with self.subTest(kind=kind, options=options):
                    self.checked(pe.prove_vertical_fusion(kind, options, 16, *self.args))

    def test_table(self):
        table = [1 if 48 <= b <= 57 else 2 if 65 <= b <= 90 else 3 if 97 <= b <= 122 else 0
                 for b in range(256)]
        self.checked(pe.prove_multiclass_classifier(table, 16, *self.args))

    def test_cli(self):
        from pulse_opt.cli import main

        for args in (["partial-eval", "--pattern", "GET ", "--mode", "eq"],
                     ["vertical-fuse", "--transform", "ascii_tolower", "--bytes", "16",
                      "--mode", "scan_and_transform"]):
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["experimental", *args, "--out", str(self.args[1])]), 0)
                self.checked(json.loads(output.getvalue()))

    def test_invalid(self):
        for pattern in (b"", bytes(33), "test"):
            with self.assertRaises(ValueError):
                pe.synthesize_const_memcmp_c(pattern)  # ty: ignore[invalid-argument-type]
        for table in ([0]*255, [8]*256, [True]*256):
            with self.assertRaises(ValueError):
                pe.synthesize_multiclass_classifier_c(table)  # ty: ignore[invalid-argument-type]
        with self.assertRaises(ValueError):
            pe.synthesize_vertical_fusion_c("xor_mask", dict(mode="scan_and_transform", hit_set={256}))


if __name__ == "__main__":
    unittest.main()
