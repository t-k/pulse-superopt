"""Phase A-3 algebraic identities and checked guarded pairs."""
import json
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt import gf2_verify as gf
from pulse_opt.dot_verify import emit_generic_dot_c, verify_generic_dot_poly32
from pulse_opt.pal_contract import ScalarPrecond
from pulse_opt.precond_prove import normalize_and_check_multi_u32_preconds, prove_guarded_multi_u32_pair
from pulse_opt.toolchain import load_toolchain


class Algebra(unittest.TestCase):
    def test_crc_check_values(self):
        checks = {"crc32c": 0xE3069283, "crc32_ieee": 0xCBF43926,
                  "crc16_ccitt": 0x906E, "crc64_ecma": 0x995DC9BBDF1939FA}
        for name, check in checks.items():
            spec = gf.CRC_POLYS[name]
            mask = (1 << spec["width"]) - 1
            self.assertEqual(gf.crc_serial_generic(mask, b"123456789", **spec) ^ mask, check)
        with self.assertRaises(ValueError):
            gf.crc_serial_generic(0, b"", width=24)

    def test_cli(self):
        cmd = [sys.executable, "-m", "pulse_opt.cli", "experimental", "verify-crc-generic",
               "--pmull-fold", "--bytes", "129", "--k-ways", "2", "--poly"]
        root = Path(__file__).resolve().parents[1]
        result = json.loads(subprocess.check_output(cmd + ["crc32_ieee"], cwd=root))
        self.assertTrue(result["verified"] and result["pmull_fold"]["verified"])
        self.assertEqual(result["k_ways"], 2)
        bad = subprocess.run(cmd + ["crc64_ecma"], cwd=root, capture_output=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn(b"CRC32", bad.stderr)

    def test_model_boundaries(self):
        for n in (31, True, 32.0):
            with self.assertRaises(ValueError):
                gf.verify_crc_kway_gf2(n, k_ways=2, stripe_bytes=16)  # ty: ignore[invalid-argument-type]
        for n in (127, True, 128.0):
            with self.assertRaises(ValueError):
                gf.verify_pmull_fold_gf2(n)  # ty: ignore[invalid-argument-type]
        cases: tuple[dict[str, Any], ...] = (dict(signed_a="banana"), dict(k_ways=True), dict(signed_b=1))
        for kw in cases:
            with self.assertRaises(ValueError):
                verify_generic_dot_poly32(8, 128, **kw)

    def test_crc(self):
        for spec in gf.CRC_POLYS.values():
            for k in (2, 3, 4):
                result = gf.verify_crc_kway_gf2(259, **spec, k_ways=k)
                self.assertTrue(result["verified"])
                self.assertEqual(result["basis_vectors_checked"], 259 * 8 + spec["width"] + 1)
            wrong = gf.crc_zero_operator_generic(64, width=spec["width"], poly=spec["poly"] ^ 1)
            with patch.object(gf, "crc_zero_operator_generic", return_value=wrong):
                self.assertFalse(gf.verify_crc_kway_gf2(192, **spec)["verified"])

    def test_fold(self):
        for name in ("crc32c", "crc32_ieee"):
            poly = gf.CRC_POLYS[name]["poly"]
            self.assertTrue(gf.verify_pmull_fold_gf2(257, poly=poly)["verified"])
            for key in ("k_hi", "k_lo"):
                bad = gf.compute_pmull_fold_constants(poly=poly)
                bad[key] ^= 1
                with patch.object(gf, "compute_pmull_fold_constants", return_value=bad):
                    self.assertFalse(gf.verify_pmull_fold_gf2(poly=poly)["verified"])

    def test_dot(self):
        for bits, k, signed in [(8, 4, True), (8, 4, False), (16, 2, True), (16, 4, True)]:
            self.assertTrue(verify_generic_dot_poly32(bits, 128, k_ways=k, signed_a=signed)["verified"])
        for args in [(8, 15), (16, 0), (32, 16)]:
            with self.assertRaises(ValueError):
                verify_generic_dot_poly32(*args)

    def test_codegen(self):
        for arch in ("arm64_sdot", "arm64_i8mm", "x86_avx2_i16", "x86_avx512_vnni"):
            flags = (["-target", "aarch64-none-elf", "-march=armv8.6-a+crypto+i8mm+dotprod"]
                     if arch.startswith("arm") else ["-target", "x86_64-none-elf", "-march=icelake-server"])
            code = emit_generic_dot_c(16 if arch.endswith("i16") else 8, arch=arch)
            code += gf.render_crc_pmull_fold_c("fold")
            subprocess.run([str(load_toolchain().clang), *flags, "-ffreestanding", "-fsyntax-only", "-x", "c", "-"],
                           input=code, text=True, check=True)

    def test_guards(self):
        norm = normalize_and_check_multi_u32_preconds
        self.assertEqual(norm([ScalarPrecond("known_bits", 3, zero_mask=1, one_mask=4)], 4)[0], [0, 0, 0, 4])
        witnesses, guard = norm([ScalarPrecond("range", 0, 7, (1 << 64) - 1)], 1)
        self.assertEqual(witnesses, [7])
        self.assertIn("4294967295U", guard)
        with self.assertRaises(ValueError):
            norm([ScalarPrecond("range", 0, 1 << 32, (1 << 64) - 1)], 1)
        for n in (0, 5):
            with self.assertRaises(ValueError):
                norm([], n)
        for p in (-1, 2):
            with self.assertRaises(ValueError):
                norm([ScalarPrecond("nonzero", p)], 2)
        with self.assertRaises(ValueError):
            norm([ScalarPrecond("nonzero", 1), ScalarPrecond("range", 1, 0, 0)], 2)

    def test_division(self):
        guards = [ScalarPrecond("nonzero", 1), ScalarPrecond("range", 0, 0, 65535),
                  ScalarPrecond("range", 1, 10, 10)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lhs, rhs = root / "lhs.c", root / "rhs.c"
            decl = "#include <stdint.h>\nuint32_t f(uint32_t a, uint32_t b) { return "
            lhs.write_text(decl + "a / b; }\n")
            for constant in (52429, 52428):
                rhs.write_text(decl + f"(a * {constant}U) >> 19; }}\n")
                dest = root / str(constant)
                result = prove_guarded_multi_u32_pair(lhs, "f", rhs, "f", guards, 2, load_toolchain(), dest)
                self.assertEqual(result["witnesses"], [0, 10])
                self.assertEqual(result["verified"], constant == 52429, result)
                self.assertEqual(result["bundle_dir"], str(dest) if result["verified"] else None)
                self.assertEqual(dest.is_dir(), result["verified"])
                self.assertIn("checked+replayed" if result["verified"] else "NotEqual", result["detail"])


if __name__ == "__main__":
    unittest.main()
