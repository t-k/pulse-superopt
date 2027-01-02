"""Coverage ledger: classify supported and unknown kernels, require replay,
keep C++ advisory and opt-in, and check each emitted kernel at every boundary.
## 対象ファイル
pulse_opt/build_driver.py, pulse_opt/cli.py, pulse_opt/gf2_verify.py, pulse_opt/dot_verify.py
## PICT
not_applicable: each kernel exhausts its length × input-pattern product.
必須の組み合わせ: なし: direct enumeration.
## TLA+
not_applicable: pure classification and single build decisions, no protocol changes.
"""
import platform
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt import build_driver as build, dot_verify as dot, gf2_verify as gf
from pulse_opt.toolchain import load_toolchain

PAIR = "uint32_t cmp(const uint8_t *a, const uint8_t *b)"
SUM = "uint32_t sum4(const uint32_t *p){return p[0]+p[1]+p[2]+p[3];}"
CPP = 'extern "C" { ' + SUM + " }"


class PhaseThree(unittest.TestCase):
    def setUp(self):
        self.tc = load_toolchain()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pair(self):
        for op, fold in (("bytes_eq", ""), ("ascii_ieq", """
            if (x>=65 && x<=90) x+=32;
            if (y>=65 && y<=90) y+=32;
        """)):
            src = PAIR + """{
                for(int i=0;i<16;i++){
                    unsigned x=a[i],y=b[i];
            """ + fold + "if(x!=y)return 0;}return 1;}"
            result = build.try_synthesize_two_buf_patch(src, "cmp", self.tc, self.root)
            assert result is not None
            self.assertEqual(result["op"], op)
            self.assertTrue(result["verified"])
            for contract in result["contracts"].values():
                self.assertEqual(contract["verdict"], "Equal (checked+replayed)")
                self.assertTrue(Path(contract["bundle_dir"]).is_dir())
        self.assertIsNone(build.try_synthesize_two_buf_patch(
            PAIR + "{return a[0]+b[0];}", "cmp", self.tc, self.root))

    def test_sum(self):
        result = build.try_synthesize_multibyte_patch(SUM, "sum4", self.tc, self.root)
        assert result is not None
        self.assertEqual(result["op"], "sum")
        self.assertEqual(result["verdict"], "Equal (checked+replayed)")
        self.assertTrue(Path(result["bundle_dir"]).is_dir())
        with patch("pulse_opt.multibyte_opt.prove_multibyte", return_value={"verified": False}):
            self.assertIsNone(build.try_synthesize_multibyte_patch(SUM, "sum4", self.tc, self.root))

    def test_cpp(self):
        self.assertEqual([x["fn_name"] for x in build.extract_cpp_extern_c_subset(CPP)], ["sum4"])
        direct = 'extern "C" int add(int a, int b) { return a+b; }'
        self.assertEqual(build.extract_cpp_extern_c_subset(direct)[0]["fn_name"], "add")
        for bad in ("(strtok)(0,0);", "*(uint32_t*)p=1;", "class X {};", "template<class T>", "try {} catch(...) {}",
                    "std::abs(3);", "global++;", "static int x;"):
            self.assertFalse(build.extract_cpp_extern_c_subset(CPP.replace("return", bad + "return")))
        src = self.root / "x.cpp"
        src.write_text("#include <stdint.h>\n" + CPP)
        cmd = [*self.tc.clang_host_flags(), "-c", str(src), "-o", str(self.root / "x.o")]
        for enabled in (False, True):
            if enabled:
                rc, report = build.run_build_driver(cmd, self.tc, cache_dir=self.root / "cache", allow_cpp_extern_c=True)
            else:
                rc, report = build.run_build_driver(cmd, self.tc, cache_dir=self.root / "cache")
            self.assertEqual(rc, 0)
            if enabled:
                self.assertIn(str(src.resolve()), report["skipped_cpp_inputs"])
                self.assertEqual(report["extended_candidates"][0]["fn_name"], "sum4")
            else:
                self.assertEqual(report["decisions"][0]["status"], "skipped_cpp")

    def test_pair_advisory(self):
        src = self.root / "pair.c"
        src.write_text("#include <stdint.h>\n" + PAIR + "{return a[0] == b[0];}")
        cmd = [*self.tc.clang_host_flags(), "-c", str(src), "-o", str(self.root / "pair.o")]
        with patch.object(build, "try_synthesize_two_buf_patch") as synth:
            rc, report = build.run_build_driver(cmd, self.tc, cache_dir=self.root / "cache")
            synth.assert_not_called()
        self.assertEqual(rc, 0)
        self.assertTrue(report["extended_candidates"])

    def test_strict_tv(self):
        src = self.root / "window.c"
        src.write_text("#include <stdint.h>\n" + SUM + "\n")
        cmd = [*self.tc.clang_host_flags(), "-c", str(src), "-o", str(self.root / "window.o")]
        costs = [dict(insn_count=12, code_bytes=48), dict(insn_count=4, code_bytes=16)]
        with patch("pulse_opt.guarded_opt._measure_fn_cost", side_effect=costs), patch.object(
                build, "validate_tu_patch", return_value={"verified": False, "error": "forced rejection"}) as tv:
            rc, report = build.run_build_driver(cmd, self.tc, cache_dir=self.root / "cache")
        self.assertEqual(rc, 0)
        self.assertEqual(tv.call_args.kwargs["fp_mode"], "lhs-implied")
        self.assertEqual(report["decisions"][0]["status"], "tv_rejected")
        self.assertEqual(report["decisions"][0]["reason"], "forced rejection")
        # Force only the cost ranking. Proof, replay, TV and compilation are real.
        with patch("pulse_opt.guarded_opt._measure_fn_cost", side_effect=costs):
            rc, report = build.run_build_driver(cmd, self.tc, cache_dir=self.root / "accepted")
        self.assertEqual(rc, 0)
        self.assertEqual(report["decisions"][0]["status"], "synthesized_applied", report["decisions"])
        with patch.object(build, "try_synthesize_multibyte_patch") as synth:
            build.run_build_driver(cmd, self.tc, cache_dir=self.root / "cache", validate_tu=False)
            synth.assert_not_called()

    def test_corrupt_emission(self):
        crc = gf.render_crc_pmull_fold_c("check_crc").replace("return state;", "return state ^ 1;")
        with patch.object(gf, "render_crc_pmull_fold_c", return_value=crc):
            result = gf.verify_pmull_c_execution(tc=self.tc, lengths=(129,))
        self.assertTrue(result["compiled"])
        self.assertFalse(result["c_execution_verified"])
        if platform.machine() in ("arm64", "aarch64"):
            code = dot.emit_generic_dot_c(8).replace("return total;", "return total + 1;")
            with patch.object(dot, "emit_generic_dot_c", return_value=code):
                result = dot.verify_generic_dot_c_execution(8, tc=self.tc, lengths=(131,))
            self.assertTrue(result["compiled"])
            self.assertFalse(result["c_execution_verified"])

    def test_crc(self):
        for poly in ("crc32c", "crc32_ieee"):
            r = gf.verify_pmull_c_execution(poly_name=poly, tc=self.tc)
            self.assertTrue(r["c_execution_verified"], r)
            self.assertEqual(r["lengths_checked"], [0, 1, 7, 15, 16, 63, 64, 65, 127, 128, 129, 256, 513])

    def test_vnni_lengths(self):
        with patch.object(platform, "machine", return_value="x86_64"), patch.object(
                gf, "_compiled_boundary_oracle") as oracle:
            dot.verify_generic_dot_c_execution(8, arch="x86_avx512_vnni", tc=self.tc)
            self.assertTrue({256, 257, 259} <= {case[0] for case in oracle.call_args.args[4]})

    def test_dot(self):
        arm = platform.machine() in ("arm64", "aarch64")
        for bits in (8, 16):
            r = dot.verify_generic_dot_c_execution(bits, tc=self.tc)
            self.assertEqual(r["c_execution_verified"], arm, r)
            self.assertEqual(r["lengths_checked"], [0, 1, 4, 15, 16, 17, 32, 64, 128, 131, *([65, 67] if bits == 8 else [33, 35])] if arm else [])
        r = dot.verify_generic_dot_c_execution(16, arch="x86_avx2_i16", tc=self.tc)
        self.assertTrue(r["compiled"], r)
        self.assertEqual(r["c_execution_verified"], not arm)


if __name__ == "__main__":
    unittest.main()
