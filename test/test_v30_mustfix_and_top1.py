"""Coverage ledger and work log (2027-01-01).
## 対象ファイル
pulse_opt/hybrid_opt.py, pulse_opt/build_driver.py, pulse_opt/cli.py, test/test_v30_mustfix_and_top1.py
## PICT
op x variant x n. Full product below includes all 78 pict-check rows (135 pairs).
必須の組み合わせ: scan.seed.tsv (count w16 17, any hybrid 64, first k4 65)
Supplement v27 cache tests with native lane oracles, mask mutation, LRAT replay and measured ranking.
## TLA+
not_applicable: pure code generation and ranking, no concurrency or protocol changes.
"""
import ctypes
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pulse_opt import build_driver as driver
from pulse_opt import hybrid_opt as h
from pulse_opt.toolchain import load_toolchain


class ScanTests(unittest.TestCase):
    def test_native(self):
        hits = {0, 42, 128, 255}
        lengths = (0, 1, 15, 16, 17, 31, 32, 33, 40, 63, 64, 65, 128)
        for op in ("any", "first", "count"):
            variants = {f"w{w}": h.synthesize_overlap_tail_c(hits, op, w, fn_name=f"w{w}") for w in (16, 32)}
            variants.update({r["name"]: r["c_code"] for r in h.synthesize_kway_candidates(hits, op)})
            variants["hybrid"] = h.synthesize_hybrid_dispatch_c(hits, op, fn_name="hybrid")
            self.assertEqual(len(variants), 6)
            if op == "count":
                variants["broken"] = variants["w16"].replace("w16", "broken").replace("tail_mask >>=", "/* mutant */ (void)")
            with tempfile.TemporaryDirectory() as tmp:
                lib = Path(tmp) / "scan.so"
                subprocess.run(load_toolchain().clang_host_flags() + ["-shared", "-fPIC", "-x", "c", "-", "-o", str(lib)],
                               input="\n".join(variants.values()), text=True, check=True)
                dll = ctypes.CDLL(str(lib))
                for name in variants:
                    fn = getattr(dll, name)
                    fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
                    fn.restype = ctypes.c_uint32 if op == "any" else ctypes.c_size_t
                    if name == "broken":
                        self.assertEqual(fn(b"*" * 17, 17), 32)
                        continue
                    for n in lengths:
                        for i in range(n + 2):
                            data = b"*" * n if i > n else b"A" * i + bytes([sorted(hits)[i % 4]]) * (i < n) + b"A" * (n-i-1)
                            indices = [j for j, x in enumerate(data) if x in hits]
                            expected = dict(any=bool(indices), first=min(indices, default=n), count=len(indices))[op]
                            self.assertEqual(fn(data, n), expected, (name, op, n, i))

    def test_prove_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep = h.verify_overlap_tail_fixed_lengths({42}, "count", 16, [0, 17], load_toolchain(), Path(tmp))
            self.assertTrue(rep["fixed_lengths_verified"], rep)
            self.assertEqual(rep["proof_scope"], "fixed_lengths_only")
            self.assertIs(rep["full_length_verified"], False)
            self.assertEqual(rep["proved_lengths"], [17])
            self.assertEqual(rep["oracle_only_lengths"], [0])
            self.assertEqual(len(rep["bundle_dirs"]), 1)

    def test_hybrid_proof_and_swar(self):
        with tempfile.TemporaryDirectory() as tmp:
            tc = load_toolchain()
            rep = h.verify_hybrid_dispatch({42}, "first", tc, tmp, lengths=(63, 64, 65))
            self.assertTrue(rep["fixed_lengths_verified"], rep)
            rep = h.verify_hybrid_dispatch(set(range(128, 256)), "any", tc, tmp, lengths=(7, 8, 9))
            self.assertTrue(rep["fixed_lengths_verified"], rep)

    def test_invalid(self):
        cases: tuple[dict[str, Any], ...] = (dict(t_small=15), dict(t_large=63), dict(k_large=3), dict(t_small=80), dict(fn_name="x;"))
        for opts in cases:
            with self.assertRaises(ValueError):
                h.synthesize_hybrid_dispatch_c({1}, "any", **opts)
        for hits, op, w in (({256}, "any", 16), ({True}, "first", 16), ({1}, "bad", 16), ({1}, "count", 8)):
            with self.assertRaises(ValueError):
                h.synthesize_overlap_tail_c(hits, op, w)  # ty: ignore[invalid-argument-type]


class SelectionTests(unittest.TestCase):
    def test_perf_deadline(self):
        row = dict(cand=SimpleNamespace(c_code="candidate"))
        with patch.object(driver, "_quick_perf_gate") as gate:
            self.assertIsNone(driver._select_best_by_perf([row], width_bytes=16, deadline=0))
            gate.assert_not_called()

        stats = dict(status="WIN", speedup_pct=5, ci95_lo_pct=1, ci95_hi_pct=9)
        result = SimpleNamespace(timed_out=False, returncode=0, stdout="")
        with tempfile.TemporaryDirectory() as tmp, patch.object(driver, "time") as clock, \
                patch.object(driver, "_run_bounded", return_value=result) as run, \
                patch.object(driver, "_analyze_tsv", return_value=stats), \
                patch.object(driver, "render_driver_c", return_value=""):
            clock.monotonic.side_effect = [1, 27.2, 29.4, 29.5]
            ok, note = driver._quick_perf_gate(
                Path(tmp) / "src.c", "scan", next(iter(driver.USE_SITE_EXPRESSIONS)), "",
                {42}, 16, [], load_toolchain(), Path(tmp), kind="any",
                lengths=(64, 256, 2048), deadline=30)
            self.assertFalse(ok)
            self.assertEqual(note, "perf_budget_exhausted")
            self.assertEqual([call.kwargs["timeout"] for call in run.call_args_list], [20, 2, 1])

    def test_measured_winner(self):
        rows = [dict(cand=SimpleNamespace(c_code=name), features=dict(insn_count=i)) for i, name in enumerate("AB")]
        def measure(*args, **kw):
            self.assertEqual(list(kw["lengths"]), [64, 256, 2048])
            for sp in scores[kw["cand_c_code"]]:
                kw["measurements"].append(dict(speedup_pct=sp, ci95_hi_pct=sp+1, ci95_lo_pct=sp-1, status="WIN"))
            return True, "ok"
        with patch.object(driver, "_quick_perf_gate", side_effect=measure):
            scores = {"A": [1]*3, "B": [3, 5, 7]}
            self.assertIs(driver._select_best_by_perf(rows, width_bytes=16), rows[1])
            scores = {"A": [28]*3, "B": [0, 0, 100]}
            self.assertIs(driver._select_best_by_perf(rows, width_bytes=16), rows[0])
            scores["B"] = [-5, 50, 50]
            self.assertIs(driver._select_best_by_perf(rows, width_bytes=16), rows[0])
            scores["A"] = [-8]*3
            self.assertIsNone(driver._select_best_by_perf(rows, width_bytes=16))
            scores = {"A": [-1]*3, "B": [-0.5]*3}
            self.assertIsNone(driver._select_best_by_perf(rows, width_bytes=16))
            scores = {"A": [0]*3, "B": [0]*3}
            self.assertIsNone(driver._select_best_by_perf(rows, width_bytes=16))

    def test_policy_boundaries(self):
        stats = dict(status="NO_WIN", speedup_pct=-3, ci95_hi_pct=-2, ci95_lo_pct=-4)
        self.assertTrue(driver._perf_accepted(stats, "reject-regression", True))
        self.assertFalse(driver._perf_accepted(stats, "reject-regression", False))
        for policy in ("non-inferior", "win", "invalid"):
            self.assertFalse(driver._perf_accepted(stats, policy, True))
        for change in (dict(ci95_hi_pct=-2.01), dict(speedup_pct=float("nan")), dict(status="INCONCLUSIVE")):
            self.assertFalse(driver._perf_accepted({**stats, **change}, "reject-regression", True))

    def test_threshold_selection(self):
        # Two small thresholds and K=2 for a 32-byte large threshold.
        def samples(scores):
            return [dict(status="NO_WIN", speedup_pct=sp) for sp in scores]
        with tempfile.TemporaryDirectory() as tmp, patch.object(h.subprocess, "run"), patch.object(h, "_analyze_tsv") as analyze:
            tc = SimpleNamespace(cpu="native", clang_base_flags=lambda: [])
            analyze.side_effect = samples([-2, 100, 100, 1, 1, 1])
            best = h.select_hybrid_thresholds({42}, "any", tc, tmp, (8,), (32,))
            self.assertEqual((best["t_small"], best["t_large"], best["k_large"]), (32, 32, 2))
            self.assertAlmostEqual(best["speedup_pct"], 1)
            analyze.side_effect = samples([-2]*6)
            self.assertEqual(h.select_hybrid_thresholds({42}, "count", tc, tmp, (8,), (32,))["status"], "perf_rejected")

    def test_hybrid_cli(self):
        from io import StringIO
        from pulse_opt.cli import main
        with patch("sys.stdout", new_callable=StringIO) as stdout:
            self.assertEqual(main(["experimental", "hybrid", "--hit-set", "0,0xff", "--reduction", "first"]), 0)
            self.assertEqual(stdout.getvalue().strip(), h.synthesize_hybrid_dispatch_c({0, 255}, "first").strip())

    def test_build_flags(self):
        from pulse_opt.cli import main
        with patch("pulse_opt.cli.run_build_driver", return_value=(0, {})) as run, patch("sys.stdout"):
            for flags in ([], ["--no-perf-select"]):
                self.assertEqual(main(["build", "--objective", "speed", "--require-perf", "--json",
                                       *flags, "--", "clang", "-c", "scan.c"]), 0)
                self.assertEqual(run.call_args.kwargs["perf_select"], not flags)
                self.assertEqual(run.call_args.kwargs["objective"], "speed")


if __name__ == "__main__":
    unittest.main()
