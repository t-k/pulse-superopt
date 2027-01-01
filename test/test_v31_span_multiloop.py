"""Coverage ledger and work log (2027-01-02).
## 対象ファイル
pulse_opt/span_multiloop.py, pulse_opt/cli.py, pulse_opt/span_opt.py
Existing tests cover BLOCK-ONLY. Check direct full proofs and an extra count here.
## PICT
not_applicable: reduction and result correctness with paired width/predicate fixtures.
## TLA+
not_applicable: pure equivalence checked by Span induction.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt import span_multiloop as span
from pulse_opt.toolchain import load_toolchain, prove_subprocess_env


class MultiLoop(unittest.TestCase):
    def setUp(self):
        self.tc = load_toolchain()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_every_length(self):
        for width, hits in [(16, {34}), (32, set(range(128, 256)))]:
            for op in ("any", "first", "count"):
                with self.subTest(op=op, width=width):
                    self.check_proof(op, width, hits)

    def check_proof(self, op, width, hits):
        out = self.root / f"{op}-{width}"
        result = span.prove_multiloop_span_from_hit_set(hits, op, width, self.tc, out)
        self.assertIs(result["full_length_verified"], True, result)
        self.assertEqual(result["verdict"], "VERIFIED")
        self.assertEqual(result["proof_scope"], "every_length_lt_2_63_fstar_span")
        cert = (out / "span.cert.fst").read_text()
        self.assertIn("cuts = [cut_0; cut_1]", cert)

        self.assertIn("verdict: Equal (checked, every length)", result["diagnostic"])
        if width == 16:
            root = self.tc.pulse_equiv_root
            tool = [sys.executable, root / "tools/pequiv-bundle.py", "--root", root]
            bundle = out / "bundle"
            for args in (["prove-span", "--a", out / "scalar.ll", "scan", "--b", out / "simd.ll",
                          "scan", "--cert", out / "span.cert.fst", "--emit-bundle", bundle],
                         ["replay-span", "--bundle", bundle]):
                proc = subprocess.run(tool + args, capture_output=True, text=True,
                                      env=prove_subprocess_env(), timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_checker_failures(self):
        equal = "verdict: Equal (checked, every length)\n"
        cases = [subprocess.CompletedProcess([], 1, equal, ""),
                 subprocess.CompletedProcess([], 0, "no verdict", ""),
                 subprocess.CompletedProcess([], 0, equal + "verdict: Unknown\n", ""),
                 subprocess.TimeoutExpired([], 1)]
        for i, case in enumerate(cases):
            with self.subTest(case=case), patch.object(span, "synthesize_multiloop_cert", return_value=""), \
                    patch.object(span, "prove_subprocess_env", return_value={}), \
                    patch.object(subprocess, "run", side_effect=[case]):
                result = span.prove_multiloop_span(Path("a.ll"), "a", Path("b.ll"), "b",
                                                   self.tc, self.root / str(i))
                self.assertIs(result["full_length_verified"], False)
                self.assertEqual(result["verdict"], "UNPROVED")

    def test_extra_count(self):
        for side in ("scalar", "simd"):
            src = span._source({34}, "count", 16, side == "simd")
            if side == "simd":
                self.assertIn("return acc;", src)
                src = src.replace("return acc;", "return acc + 1;")
            span._compile(src, self.root / (side + ".ll"), self.tc)
        result = span.prove_multiloop_span(self.root / "scalar.ll", "scan",
                                           self.root / "simd.ll", "scan", self.tc, self.root)
        self.assertIs(result["full_length_verified"], False)
        self.assertEqual(result["verdict"], "UNPROVED")
        self.assertIn("verdict:", result["diagnostic"])


if __name__ == "__main__":
    unittest.main()
