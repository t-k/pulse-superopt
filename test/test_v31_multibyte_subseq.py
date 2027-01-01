"""Coverage ledger and work log (2027-01-02).
## 対象ファイル
pulse_opt/multibyte_opt.py, pulse_opt/cli.py, test/test_v31_multibyte_subseq.py
Extend existing pair checks to typed windows and adjacent bytes. Require
replay, reject invalid parameters and distinguish two incorrect kernels.
## PICT
width x length x start: all 24 cases include the 12 checked PICT rows.
必須の組み合わせ: scan.seed.tsv (16/2/partial, 32/4/middle, 16/2/first)
## TLA+
not_applicable: pure fixed-window functions.
"""
import contextlib
import ctypes
import io
import itertools
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pulse_opt import multibyte_opt as mb
from pulse_opt.toolchain import load_toolchain


class Windows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tc = load_toolchain()
        self.out_dir = Path(tmp.name)

    def check(self, result):
        self.assertTrue(result["verified"], result["verdict"])
        self.assertEqual(result["verdict"], "Equal (checked+replayed)")
        self.assertFalse(result["full_length_verified"])
        self.assertTrue(result["assumptions"])
        self.assertTrue(Path(result["bundle_dir"]).is_dir())

    def test_output_symlink(self):
        root = self.out_dir
        link = root / "link"
        link.symlink_to(root, target_is_directory=True)
        with self.assertRaises(ValueError):
            mb.prove_multibyte("sum", tc=self.tc, out_dir=link / "proof")
        with self.assertRaises(ValueError):
            mb.prove_subseq_or_delta("delta_decode_u8", tc=self.tc, out_dir=link / "proof")

    def test_typed(self):
        for op, typ, count in [
            ("sum", "u32", 4), ("min", "i32", 4), ("max", "u16", 8),
            ("argmin", "u32", 4), ("clamp", "i32", 4), ("count_if", "u16", 8),
            ("prefix_sum", "u32", 4), ("rgba_swap_rb", "u32", 4),
        ]:
            with self.subTest(op=op):
                self.check(mb.prove_multibyte(op, typ, count, tc=self.tc, out_dir=self.out_dir))

    def test_bytes(self):
        for needle in (b"\r\n", b"/*", b"HTTP"):
            with self.subTest(needle=needle):
                self.check(mb.prove_subseq_or_delta("first_subseq", needle=needle, tc=self.tc, out_dir=self.out_dir))
        for op in ("delta_encode_u8", "delta_decode_u8"):
            with self.subTest(op=op):
                result = mb.prove_subseq_or_delta(op, tc=self.tc, out_dir=self.out_dir)
                self.check(result)
                if op == "delta_decode_u8":
                    self.assertIn("prefix sums", " ".join(result["assumptions"]))

    def test_mutants(self):
        for name, prove, op, old, new in [
            ("synthesize_subseq_or_delta_c", mb.prove_subseq_or_delta, "first_subseq",
             "bits & 32767ULL", "bits & 65535ULL"),
            ("synthesize_multibyte_c", mb.prove_multibyte, "argmin",
             "== best", "== best && index == 4"),
        ]:
            with self.subTest(op=op):
                code = getattr(mb, name)(op)
                self.assertIn(old, code)
                mutant = code.replace(old, new)
                with patch.object(mb, name, return_value=mutant):
                    result = prove(op, tc=self.tc, out_dir=self.out_dir)
                self.assertFalse(result["verified"])
                self.assertIn("NotEqual", result["verdict"])

    def test_native_boundaries(self):
        sources = []
        for w in (16, 32):
            for n in (2, 3, 4):
                sources.append(mb.synthesize_subseq_or_delta_c(
                    "first_subseq", w, needle=b"HTTP"[:n], fn_name=f"scan{w}_{n}"))
            sources.append(mb.synthesize_subseq_or_delta_c("delta_decode_u8", w, fn_name=f"decode{w}"))
        path = self.out_dir / "windows.so"
        subprocess.run(self.tc.clang_host_flags() +
                       ["-shared", "-fPIC", "-x", "c", "-", "-o", str(path)],
                       input="\n".join(sources), text=True, check=True)
        lib = ctypes.CDLL(str(path))
        for w in (16, 32):
            data = bytes((253 - 7*i) % 256 for i in range(w))
            out = ctypes.create_string_buffer(w)
            decode = getattr(lib, f"decode{w}")
            decode.restype = None
            decode(data, out)
            self.assertEqual(out.raw, bytes(s % 256 for s in itertools.accumulate(data)))
            for n in (2, 3, 4):
                scan = getattr(lib, f"scan{w}_{n}")
                needle = b"HTTP"[:n]
                for i in (0, w//2-1, w-n, w-n+1):
                    window = (b"." * i + needle).ljust(w, b".")[:w]
                    self.assertEqual(scan(window), i if i+n <= w else w)

    def test_cli_rejects_unsafe_output(self):
        from pulse_opt.cli import main

        for command, op in (("multibyte", "sum"), ("subseq", "first_subseq")):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertNotEqual(main(["experimental", command, "--op", op, "--out", "."]), 0)
            self.assertIn("working directory", err.getvalue())

    def test_invalid(self):
        clamp_cases: tuple[dict[str, Any], ...] = (dict(lo=2, hi=1), dict(elem_type="u8"), dict(count=3))
        for kw in clamp_cases:
            with self.assertRaises(ValueError):
                mb.synthesize_multibyte_c("clamp", **kw)
        count_cases: tuple[dict[str, Any], ...] = (dict(cmp_op="="), dict(thresh=-1), dict(fn_name="bad;name"))
        for kw in count_cases:
            with self.assertRaises(ValueError):
                mb.synthesize_multibyte_c("count_if", **kw)
        for needle in (b"x", b"12345"):
            with self.assertRaises(ValueError):
                mb.synthesize_subseq_or_delta_c("first_subseq", needle=needle)


if __name__ == "__main__":
    unittest.main()
