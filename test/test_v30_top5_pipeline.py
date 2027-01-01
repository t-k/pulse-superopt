"""Coverage ledger and work log (2027-01-01)
## 対象ファイル
pulse_opt/build_driver.py, pulse_opt/maintain.py, pulse_opt/cli.py
## PICT
verification/pict/v30_top5.pict covers width, length, reduction, tail and selection.
必須の組み合わせ: v30_top5.seed.tsv
Exercise metadata and advisory discovery across generated cases. Existing v27 and
v05 suites cover TV binding, real replay and maintenance publication.
## TLA+
not_applicable: independent classifications with unchanged cache locking and publication.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pulse_opt.build_driver import ProofCache, _select_best_by_perf, discover_extended_candidates
from pulse_opt.maintain import maintain_cache
from pulse_opt.build_driver import run_build_driver
from pulse_opt.toolchain import load_toolchain


def measure(*, lengths, measurements, **kwargs):
    measurements.extend(dict(status="WIN", ci95_lo_pct=1, ci95_hi_pct=9, speedup_pct=5)
                        for _ in lengths)
    return True, "ok"


class Pipeline(unittest.TestCase):
    def test_discovery(self):
        src = '''
        int get(const char *p) { return memcmp(p, "GET ", 4) == 0; }
        int bytes_eq(const uint8_t *a, const uint8_t *b) { return *a == *b; }
        int scan(const uint8_t *p, size_t n) { while (n--) if (*p++) return 1; return 0; }
        // memcmp(p, "NO", 2) == 0
        '''
        self.assertEqual([r["command"] for r in discover_extended_candidates(src)],
                         ["experimental partial-eval", "experimental two-buf", "suggest-span"])

    def test_measured_build(self):
        tc = load_toolchain()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "scan.c"
            src.write_text("""
#include <stdint.h>
int scan_ascii16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) if (p[i] >= 128) return 1;
  return 0;
}
int bytes_eq(const uint8_t *a, const uint8_t *b) { return *a == *b; }
""")
            cache = ProofCache(root / "cache")
            cmd = tc.clang_base_flags() + ["-c", str(src), "-o", str(root / "scan.o")]
            with patch("pulse_opt.build_driver._quick_perf_gate", measure), \
                    patch.object(ProofCache, "make_key", wraps=ProofCache.make_key) as make_key:
                rc, report = run_build_driver(cmd, tc, objective="speed", require_perf=True,
                                              budget_sec=30, cache_dir=cache.root, target_specs=["scan_ascii16"],
                                              evidence="user-asserted", passthrough_io=False)
            self.assertEqual(make_key.call_args.args[4], "speed-multi-v1:reject-regression")
            self.assertEqual(rc, 0, report)
            self.assertEqual([r["command"] for r in report["extended_candidates"]], ["experimental two-buf"])
            decision, = report["decisions"]
            self.assertEqual(decision["fn_name"], "scan_ascii16")
            self.assertEqual(decision["status"], "synthesized_applied", report)
            stored, = json.loads(cache.index_path.read_text())["entries"].values()
            self.assertEqual(decision["perf_summary"], stored["perf_summary"])
            self.assertTrue(stored["perf_summary"]["compiler_fingerprint"])
            self.assertEqual(maintain_cache(cache.root, tc)["entries"][0]["perf_status"], "preserved")

    def test_maintenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache = ProofCache(root / "cache")
            stage = root / "stage"
            stage.mkdir()
            manifest = dict(schema="pequiv-bundle-v1", fn_a="pulse_opt_target",
                            fn_b="pulse_opt_target", bytes=16, footprint="lhs-implied")
            for side in "ab":
                (stage / (side + ".ll")).write_text(side)
                manifest[side + "_ll_sha256"] = hashlib.sha256(side.encode()).hexdigest()
            (stage / "manifest.json").write_text(json.dumps(manifest))
            entry = dict(width_bytes=16, evidence="lhs-implied")
            perf = dict(selection_mode="perf_multi_len", measured_lengths=[64, 256, 2048],
                        geomean_speedup_pct=5, compiler_fingerprint="old")
            key = "a" * 24
            cache.store(key, entry, stage, perf_summary=perf, opt_family="two_buf_eq")
            stored = cache.lookup(key)
            assert stored is not None
            self.assertEqual(stored["perf_summary"], perf)
            self.assertEqual(stored["opt_family"], "two_buf_eq")
            cache.store("b" * 24, entry, stage)
            index = json.loads(cache.index_path.read_text())
            index["entries"]["b" * 24].pop("opt_family")
            cache.index_path.write_text(json.dumps(index))
            legacy = cache.lookup("b" * 24)
            assert legacy is not None
            self.assertNotIn("perf_summary", legacy)
            tc: Any = SimpleNamespace(cpu="cpu", arch="arch")
            def features(*args):
                size = 8 if args[-1] == "lhs" else rhs
                return True, size, size, args[-1]
            rhs = 4
            with patch("pulse_opt.maintain._toolchain_fingerprint", return_value="new") as fp, \
                    patch("pulse_opt.maintain._compile_ll_to_obj_features", features), \
                    patch("pulse_opt.maintain._replay_bundle_nosolver", return_value=(True, "")):
                self.assertEqual(maintain_cache(cache.root, tc)["summary"]["KEEP"], 2)
                report = maintain_cache(cache.root, tc, reselect_perf=True)
                self.assertEqual(report["summary"]["RESELECT"], 1)
                self.assertEqual([r["perf_status"] for r in report["entries"]], ["stale_compiler", "none"])
                rhs = 12
                report = maintain_cache(cache.root, tc, reselect_perf=True, prune_retired=True)
                self.assertEqual(report["summary"]["RESELECT"], 1)
                self.assertEqual(report["summary"]["RETIRE"], 0)
                retained = cache.lookup(key)
                assert retained is not None
                self.assertEqual(retained["perf_summary"], perf)
                fp.return_value = "old"
                self.assertEqual(maintain_cache(cache.root, tc)["summary"]["KEEP"], 1)
                self.assertEqual(maintain_cache(cache.root, tc)["entries"][0]["perf_status"], "preserved")

    def test_pict(self):
        base = ROOT / "verification/pict/v30_top5"
        model, seed = base.with_suffix(".pict"), base.with_suffix(".seed.tsv")
        axes = [line.split(": ") for line in model.read_text().splitlines()]
        header, *rows = seed.read_text().splitlines()
        self.assertEqual(header.split("\t"), [name for name, _ in axes])
        self.assertEqual(len(axes), 5)
        self.assertTrue({
            "16 below_width any scalar_tail static_only",
            "64 below_width any scalar_tail static_only",
            "16 width_plus_1 count overlap_tail static_only",
            "16 two_width_minus_1 two_buf_eq scalar_tail static_only",
            "16 large_4096 any hybrid_dispatch perf_multi_len",
        }.issubset({row.replace("\t", " ") for row in rows}))
        if shutil.which("pict"):
            rows += subprocess.check_output(["pict", model, f"/e:{seed}"], text=True).splitlines()[1:]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        stage = root / "stage"
        stage.mkdir()
        cache = ProofCache(root / "cache")

        for row in rows:
            values = row.split("\t")
            self.assertEqual(len(values), len(axes))
            for value, (_, domain) in zip(values, axes):
                self.assertIn(value, domain.split(", "))
            width, length, kind, tail, mode = values
            key = hashlib.sha256(row.encode()).hexdigest()[:24]
            entry = dict(width_bytes=int(width), length_class=length, tail=tail)
            summary = None
            if mode == "perf_multi_len":
                candidates = [dict(cand=SimpleNamespace(c_code=name)) for name in ("a", "b")]
                with patch("pulse_opt.build_driver._quick_perf_gate", measure):
                    winner = _select_best_by_perf(candidates, width_bytes=int(width))
                summary = winner["perf_summary"]
                self.assertEqual(summary["selection_mode"], mode)
                self.assertEqual(summary["measured_lengths"], [64, 256, 2048])
                self.assertEqual(summary["candidates_evaluated"], 2)
                self.assertAlmostEqual(summary["geomean_speedup_pct"], 5)
            cache.store(key, entry, stage, perf_summary=summary, opt_family=kind)
            stored = cache.lookup(key)
            assert stored is not None
            self.assertEqual(stored["opt_family"], kind)
            self.assertEqual(stored.get("perf_summary"), summary)
            for field, value in entry.items():
                self.assertEqual(stored[field], value)


if __name__ == "__main__":
    unittest.main()
