"""Coverage ledger and work log (2027-01-02).
## 対象ファイル
pulse_opt/codec_opt.py, pulse_opt/cli.py, test/test_v31_codec_compact.py
Extend fixed-window proofs to unequal buffers and counts. Check every operation and width, plus two incorrect candidates.
## PICT
not_applicable: exhaustive operation x input width.
必須の組み合わせ: なし: exhaustive pairs.
## TLA+
not_applicable: pure block functions.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pulse_opt import codec_opt as codec
from pulse_opt.toolchain import load_toolchain


class Codec(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tc = load_toolchain()
        self.out_dir = Path(tmp.name)

    def test_output_symlink(self):
        root = self.out_dir
        link = root / "link"
        link.symlink_to(root, target_is_directory=True)
        with self.assertRaises(ValueError):
            codec.prove_codec("hex_encode_lower", tc=self.tc, out_dir=link / "proof")

    def test_pairs(self):
        for op, widths in {
            "hex_encode_lower": [(8, 16), (16, 32)],
            "hex_encode_upper": [(8, 16), (16, 32)],
            "hex_decode": [(16, 8)], "base64_encode": [(12, 16)],
            "base64_decode": [(16, 12)], "compact_remove": [(8, 8), (16, 16)],
        }.items():
            for n, m in widths:
                with self.subTest(op=op, n=n):
                    result = codec.prove_codec(op, n, tc=self.tc, out_dir=self.out_dir)
                    self.assertTrue(result["verified"], result["verdict"])
                    self.assertEqual(result["out_bytes"], m)
                    self.assertEqual(result["verdict"], "Equal (checked+replayed)")
                    self.assertEqual(result["proof_scope"], "fixed_width_lrat_and_replay")
                    self.assertIs(result["full_length_verified"], False)
                    self.assertTrue(result["assumptions"])
                    self.assertTrue(Path(result["bundle_dir"]).is_dir())

    def test_mutants(self):
        for op, old, new in [("hex_decode", "x <= 70", "x <= 69"),
                             ("compact_remove", "return k;", "return k + 1;")]:
            with self.subTest(op=op):
                code = codec.synthesize_codec_c(op)
                self.assertIn(old, code)
                with patch.object(codec, "synthesize_codec_c", return_value=code.replace(old, new)):
                    result = codec.prove_codec(op, tc=self.tc, out_dir=self.out_dir)
                self.assertFalse(result["verified"])
                self.assertIn("NotEqual", result["verdict"])

    def test_cli(self):
        from pulse_opt.cli import main

        args = ["experimental", "codec", "--op", "compact_remove", "--bytes", "8",
                "--remove-bytes", "0x20,9,10,13", "--out"]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertNotEqual(main(args + ["."]), 0)
            self.assertIn("working directory", err.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(args + [str(self.out_dir.resolve())]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["proof_scope"], "fixed_width_lrat_and_replay")
        self.assertIs(result["full_length_verified"], False)
        self.assertTrue(result["assumptions"])

    def test_invalid(self):
        for args in [("bad", 8), ("hex_decode", 8), ("base64_encode", 12.0),
                     ("compact_remove", 8, {256}), ("compact_remove", 8, {False}),
                     ("hex_encode_lower", 8, set())]:
            with self.assertRaises(ValueError):
                codec.synthesize_codec_c(*args)


if __name__ == "__main__":
    unittest.main()
