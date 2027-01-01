"""Regression tests for kernel widths and upstream comparison scopes."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.strong_baselines import run_real_simdutf_bench as simdutf
from pulse_opt.bench import confirm_bench_dir, render_driver_c
from pulse_opt.repo_scan import scan_repository


class BenchmarkTests(unittest.TestCase):
    def test_driver_width(self):
        for width in (32, 64):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, f"length 16 is smaller than kernel width {width}"):
                render_driver_c(lhs_expr="dummy(p)", safe_byte=65, hit_byte=128, step_bytes=width, length=16)
        driver = render_driver_c(lhs_expr="dummy(p)", safe_byte=65, hit_byte=128, step_bytes=64, length=64)
        self.assertIn("size_t buf_len = 64U;", driver)
        self.assertIn("while (pos + 64U <= len)", driver)

    def test_confirm_rejects_short_length_before_probing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kernel.c").touch()
            result = {"schema": "popt-result-v1", "source": "kernel.c", "fn": "kernel", "use_site": "none", "n_bytes": 64}
            (root / "result.json").write_text(json.dumps(result))
            with patch("pulse_opt.bench._pick_probe_bytes") as probe:
                with self.assertRaisesRegex(ValueError, "length 16 is smaller than kernel width 64"):
                    confirm_bench_dir(root, None, lengths=[16])  # ty: ignore[invalid-argument-type]
                probe.assert_not_called()

    def test_same_spec_verdicts(self):
        for ratio, expected in ((1.2, "WIN"), (1.01, "TIE"), (0.99, "TIE"), (0.8, "LOSS")):
            row = simdutf.classify_benchmark_entry("ascii_32B_vs_simdutf", ratio, ratio, ratio)
            self.assertEqual(row["comparison_scope"], "same_spec")
            self.assertIs(row["same_spec_claim"], True)
            self.assertEqual(row["verdict"], expected)

    def test_reference_results(self):
        report = json.loads(Path(simdutf.__file__).with_name("results_real_simdutf_m5max.json").read_text())
        self.assertEqual(report, simdutf.build_report(report["results"]))
        refs = {
            "utf8_4096B_vs_simdutf": "ascii_only_reference",
            "b64_4096B_vs_simdutf_decode": "different_workload_reference",
        }
        self.assertEqual(report["results"], report["same_spec_results"] + report["reference_only_results"])
        self.assertEqual({r["name"] for r in report["reference_only_results"]}, set(refs))
        for row in report["same_spec_results"]:
            self.assertEqual(row["comparison_scope"], "same_spec")
            self.assertIs(row["same_spec_claim"], True)
        for saved in report["reference_only_results"]:
            name = saved["name"]
            for row in (saved, simdutf.classify_benchmark_entry(name, 2, 1.9, 2.1)):
                self.assertEqual(row["comparison_scope"], refs[name])
                self.assertIs(row["same_spec_claim"], False)
                self.assertEqual(row["verdict"], "REFERENCE_ONLY")

    def test_scan_skips_variadic_and_unnamed_third_param_without_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "repro.c"
            src.write_text(
                "#include <stddef.h>\n"
                "size_t scan_var(const unsigned char *p, size_t n, ...) {\n"
                "  size_t i = 0;\n"
                "  while (i < n && p[i] != 34) i++;\n"
                "  return i;\n"
                "}\n"
                "size_t scan_ok(const unsigned char *p, size_t n) {\n"
                "  size_t i = 0;\n"
                "  while (i < n && p[i] != 34) i++;\n"
                "  return i;\n"
                "}\n",
                encoding="utf-8",
            )
            rep = scan_repository(src, use_ast=False, verify_compile=False)
            fn_names = [f["fn_name"] for f in rep["findings"]]
            self.assertNotIn("scan_var", fn_names)
            self.assertIn("scan_ok", fn_names)


if __name__ == "__main__":
    unittest.main()
