"""Coverage ledger and work log (2027-01-02).
## 対象ファイル
pulse_opt/{span_multiloop,two_buf_opt,codec_opt,cli}.py and test/test_v32_coverage_boost.py
Extend v31 O1 spans with O3 and a fixed block bridge. Extend v30 comparisons
with arithmetic and output contracts. Reject signed SAD and permissive ASCII.
## PICT
not_applicable: exhaustive operation by layout at fixed width, paired codec sizes.
## TLA+
not_applicable: stateless block equivalence and Span induction.
"""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt import codec_opt as codec, span_multiloop as span, two_buf_opt as two
from pulse_opt.toolchain import load_toolchain


class CoverageBoost(unittest.TestCase):
    def setUp(self):
        self.tc = load_toolchain()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_multiloop_cli(self):
        from pulse_opt import cli
        with patch.object(span, "prove_multiloop_span_from_hit_set",
                          return_value={"full_length_verified": True}) as prove:
            self.assertEqual(cli.main(["experimental", "prove-span-multiloop", "--opt-level", "-O3",
                                       "--verify-naive-bridge", "--reduction", "any", "--bytes", "16",
                                       "--hit-bytes", "34", "--out", str(self.root / "cli")]), 0)
            self.assertEqual(prove.call_args.kwargs["opt_level"], "-O3")
            self.assertTrue(prove.call_args.kwargs["verify_naive_bridge"])

    def test_bridge_failure(self):
        with patch.object(span, "_prove_snapshot", return_value=dict(
                full_length_verified=True, verdict="VERIFIED", assumptions=[])), patch.object(
                span, "verify_naive_to_block_bridge", return_value={"bridge_verified": False}):
            result = span.prove_multiloop_span_from_hit_set(
                {34}, "any", 16, self.tc, self.root / "failed", verify_naive_bridge=True)
        self.assertFalse(result["full_length_verified"])
        self.assertEqual(result["verdict"], "UNPROVED")

    def test_bridge(self):
        with self.assertRaises(ValueError):
            span.prove_multiloop_span_from_hit_set({34}, "any", 16, self.tc, self.root, opt_level="-O2")
        for op in ("any", "first", "count"):
            with self.subTest(op=op):
                out = self.root / op
                r = span.prove_multiloop_span_from_hit_set(
                    {34}, op, 16, self.tc, out, opt_level="-O3", verify_naive_bridge=True)
                self.assertTrue(r["full_length_verified"], r)
                self.assertIn("-O3", r["compile_flags"])
                for key, name in (("a", "scalar"), ("b", "simd")):
                    self.assertEqual(r[key + "_ll_sha256"], hashlib.sha256((out / (name + ".ll")).read_bytes()).hexdigest())
                self.assertTrue(r["naive_bridge"]["bridge_verified"], r["naive_bridge"])
                self.assertIn("replayed", r["naive_bridge"]["verdict"])

    def test_contracts(self):
        for op in ("hamming_dist", "sad_u8", "xor_buf"):
            with self.subTest(op=op):
                r = two.prove_two_buf_contract(op, 16, self.tc, self.root)
                contracts = r["contracts"]
                self.assertEqual(set(contracts), {"disjoint", "identical", "overlap_1", "overlap_7"})
                self.assertTrue(r["all_contracts_verified"], contracts)
                for c in contracts.values():
                    self.assertIn("replayed", c["verdict"])

    def test_signed_sad(self):
        code = two.synthesize_two_buf_c("sad_u8").replace(
            "a0 > b0", "(a0 ^ 128) > (b0 ^ 128)")
        with patch.object(two, "synthesize_two_buf_c", return_value=code):
            r = two.prove_two_buf_contract("sad_u8", 16, self.tc, self.root, overlap_deltas=())
        self.assertIn("NotEqual", r["contracts"]["disjoint"]["verdict"])

    def test_ascii(self):
        for op, n, m in (("utf8_ascii_to_utf16", 8, 16), ("utf16_to_utf8_ascii", 16, 8)):
            with self.subTest(op=op):
                r = codec.prove_codec(op, n, tc=self.tc, out_dir=self.root)
                self.assertEqual(r["out_bytes"], m)
                self.assertTrue(r["verified"], r["verdict"])
                self.assertIn("replayed", r["verdict"])
                bad = r["c_code"].replace("< 128U", "<= 128U")
                with patch.object(codec, "synthesize_codec_c", return_value=bad):
                    mutant = codec.prove_codec(op, n, tc=self.tc, out_dir=self.root)
                self.assertIn("NotEqual", mutant["verdict"])


if __name__ == "__main__":
    unittest.main()
