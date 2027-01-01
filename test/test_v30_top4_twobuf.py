"""Coverage ledger and work log (2027-01-01).
## 対象ファイル
pulse_opt/two_buf_opt.py, pulse_opt/cli.py, test/test_v30_top4_twobuf.py
Extend constant comparisons to independent inputs. Check slice sizes, proof
replay, two incorrect equality kernels, and span results against Python.
## PICT
op x width x n: all 54 combinations cover the 27 generated rows.
必須の組み合わせ: two.seed.tsv (bytes_eq/16/16, first_diff/32/33, ascii_ieq/16/17)
## TLA+
not_applicable: pure comparisons over immutable slices.
"""
import ctypes
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt import two_buf_opt as tb
from pulse_opt.toolchain import load_toolchain

OPS = ("bytes_eq", "first_diff", "ascii_ieq")


class TwoBuffers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tc = load_toolchain()

    def test_proofs(self):
        for op in OPS:
            with self.subTest(op=op):
                result = tb.prove_two_buf_contract(op, 16, self.tc, self.root, self.tc.cpu)
                contracts = result["contracts"]
                self.assertEqual({k: v["bytes"] for k, v in contracts.items()},
                                 dict(disjoint=32, identical=16, overlap_1=17, overlap_7=23))
                self.assertEqual(result["proof_scope"], "fixed_width_window_only")
                self.assertIs(result["span_verified"], False)
                self.assertIn("NOT formally proved", result["assumptions"][0])
                self.assertTrue(result["all_contracts_verified"], contracts)
                for item in contracts.values():
                    self.assertTrue(item["verified"])
                    self.assertIn("replayed", item["verdict"])
                    self.assertTrue(Path(item["bundle_dir"]).is_dir())

    def test_mutants(self):
        for op, body in [
            ("bytes_eq", "return 1U;"),
            ("ascii_ieq", """unsigned ok = 1;
                for (unsigned i = 0; i < 16; ++i)
                    ok &= (a[i] | 32) == (b[i] | 32);
                return ok;"""),
        ]:
            code = f"""#include <stdint.h>
uint32_t pulse_opt_two_buf(const uint8_t *a, const uint8_t *b) {{ {body} }}
"""
            with self.subTest(op=op), patch.object(tb, "synthesize_two_buf_c", return_value=code):
                r = tb.prove_two_buf_contract(op, 16, self.tc, self.root, self.tc.cpu, ())
                self.assertFalse(r["all_contracts_verified"])
                self.assertIn("NotEqual (replayed)", r["contracts"]["disjoint"]["verdict"])

    def test_spans(self):
        for op in OPS:
            for w in (16, 32):
                src = tb.synthesize_two_buf_span_c(op, w, cpu=self.tc.cpu)
                lib = self.root / f"{op}{w}.so"
                subprocess.run(self.tc.clang_host_flags() + ["-shared", "-fPIC", "-x", "c", "-", "-o", str(lib)],
                               input=src, text=True, check=True)
                fn = ctypes.CDLL(str(lib)).pulse_opt_two_buf_span
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
                fn.restype = ctypes.c_size_t if op == "first_diff" else ctypes.c_uint32

                def check(data, d, n):
                    a, b = data[:n], data[d:d+n]
                    if op == "first_diff":
                        expected = next((i for i in range(n) if a[i] != b[i]), n)
                    elif op == "ascii_ieq":
                        expected = a.lower() == b.lower()
                    else:
                        expected = a == b
                    buf = ctypes.create_string_buffer(data)
                    self.assertEqual(fn(buf, ctypes.byref(buf, d), n), expected, (op, w, n, d, data))

                for n in (0, 1, 15, 16, 17, 31, 32, 33, 40, 97):
                    for d in (0, 1, 7, n):
                        data = b"A" * (n + d)
                        check(data, d, n)
                        if n:
                            for i in (0, n // 2, n - 1):
                                check(data[:d+i] + b"B" + data[d+i+1:], d, n)
                if op == "ascii_ieq":
                    for a, b in ((b"@", b"`"), (b"[", b"{"), (b"A", b"a"), (b"Z", b"z"), (b"\xc0", b"\xe0")):
                        check(a*w + b*w, w, w)


if __name__ == "__main__":
    unittest.main()
