"""Coverage ledger and work log (2027-01-01) for composable scans and guarded buffers.

## 対象ファイル
pulse_opt/{span_opt,stateful_opt,guarded_opt,cli}.py
Existing span tests cover BLOCK-ONLY. Check generated summaries, composition,
overlap, both incoming bits, and unconditional output equality here.
## PICT
kind x carry x n. The full product covers all 18 PICT rows (40 pairs).
必須の組み合わせ: state.seed.tsv (toggle_prefix_xor 0 16, escape_parity 1 17)
## TLA+
Check carry transfer across block boundaries, including a carry-reset mutant.
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pulse_opt import guarded_opt, span_opt, stateful_opt
from pulse_opt.toolchain import load_toolchain


class TopTwo(unittest.TestCase):
    def setUp(self):
        self.tc = load_toolchain()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check_lengths(self, result):
        self.assertTrue(result["composable_induction_verified"], result.get("verdicts"))
        self.assertEqual(result["oracle_lengths_verified"], [0, 1, 15, 16, 17, 31, 32, 33, 40])
        for path in result["bundles"].values():
            self.assertTrue((Path(path) / "manifest.json").is_file())

    def test_span(self):
        for op in ("first", "count"):
            with self.subTest(op=op):
                hits = set(range(128, 256)) if op == "first" else {92}
                r = span_opt.prove_composable_span_induction(hits, op, 16, self.tc, self.root / op)
                self.check_lengths(r)
                self.assertTrue(r["base_verified"] and r["composition_verified"] and r["tail_verified"])

    @unittest.skipUnless(shutil.which("tla2tools"), "TLC unavailable")
    def test_carry_model(self):
        # Quotient the stream position by block width. A transition consumes
        # an arbitrary hit bit. At wraparound the next block takes the carry.
        (self.root / "Carry.tla").write_text(r"""---- MODULE Carry ----
EXTENDS Naturals
CONSTANT Reset
VARIABLES lane, ref, carry, toggle
Init == /\ lane = 0
        /\ ref \in 0..1
        /\ carry = ref
        /\ toggle \in BOOLEAN
Step(s,h) == IF h = 1 THEN 1 - s ELSE IF toggle THEN s ELSE 0
Next == \E h \in 0..1 :
          /\ lane' = (lane + 1) % 16
          /\ ref' = Step(ref,h)
          /\ carry' = IF Reset /\ lane' = 0 THEN 0 ELSE Step(carry,h)
          /\ UNCHANGED toggle
Consistent == ref = carry
====
""")
        for reset in ("FALSE", "TRUE"):
            cfg = self.root / ("negative.cfg" if reset == "TRUE" else "positive.cfg")
            cfg.write_text(f"CONSTANT Reset = {reset}\nINIT Init\nNEXT Next\nINVARIANT Consistent\n")
            run = subprocess.run(["tla2tools", "-config", cfg.name, "Carry.tla"], cwd=self.root,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            if reset == "TRUE":
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("Invariant Consistent is violated", run.stdout)
            else:
                self.assertEqual(run.returncode, 0, run.stdout)

    def test_stateful(self):
        for kind in ("toggle_prefix_xor", "escape_parity"):
            with self.subTest(kind=kind):
                self.check_lengths(stateful_opt.verify_stateful_span_composable(
                    kind, {92}, self.tc, self.root / kind))

    def test_buffer(self):
        for mode in ("copy_if_clean", "skip_if_clean"):
            with self.subTest(mode=mode):
                r = guarded_opt.synthesize_buffer_fastpath({34, 92}, mode, tc=self.tc, out_dir=self.root / mode)
                self.assertTrue(r["verified"], r["verdict"])
                self.assertTrue((Path(r["bundle_dir"]) / "manifest.json").is_file())

    def test_cli_scope(self):
        from pulse_opt.cli import main

        source = self.root / "scan.h"
        source.write_text("""#include <stddef.h>
#include <stdint.h>
static inline size_t find_byte(const uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; ++i) if (p[i] == 92) return i;
  return n;
}
static inline size_t count_byte(const uint8_t *p, size_t n) {
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) total += p[i] == 92;
  return total;
}
""")
        for op, fn in (("index", "find_byte"), ("count", "count_byte")):
            out = self.root / op
            with self.subTest(op=op), contextlib.redirect_stdout(io.StringIO()) as stdout:
                rc = main(["experimental", "suggest-span-" + op, str(source), "--fn", fn,
                           "--prove-composition", "--json", "--out", str(out)])
                self.assertEqual(rc, 3)
                r = json.loads(stdout.getvalue())
                self.assertEqual(r["verdict"], "BLOCK-ONLY")
                self.assertFalse(r["full_length_verified"])
                self.check_lengths(r["composable_induction"])
                self.assertEqual(r, json.loads((out / "result.json").read_text()))

    def test_guarded_cli(self):
        from pulse_opt.cli import main

        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            rc = main(["experimental", "guarded-buffer", "--preset", "ascii", "--bytes", "32",
                       "--out", str(self.root)])
        self.assertEqual(rc, 0, stdout.getvalue())
        self.assertTrue(json.loads(stdout.getvalue())["verified"])

    def test_double_count(self):
        from pulse_opt import hybrid_opt
        render = hybrid_opt.synthesize_overlap_tail_c
        with patch.object(hybrid_opt, "synthesize_overlap_tail_c",
                          lambda *a, **kw: render(*a, **kw).replace("tail_mask >>=", "tail_mask |= 0U *")):
            r = span_opt.prove_composable_span_induction({92}, "count", 16, self.tc, self.root)
        self.assertFalse(r["composable_induction_verified"])
        self.assertIn("NotEqual", r["verdicts"]["tail"])

    def test_bad_guard(self):
        for mode in ("copy_if_clean", "skip_if_clean"):
            with self.subTest(mode=mode), patch.object(guarded_opt, "_clean_condition", return_value="1"):
                r = guarded_opt.synthesize_buffer_fastpath({92}, mode, tc=self.tc, out_dir=self.root)
                self.assertFalse(r["verified"])
                self.assertIn("NotEqual", r["verdict"])

    def test_invalid_requests(self):
        for op, width in (("any", 16), ("first", 64), ("count", 0)):
            with self.assertRaises(ValueError):
                span_opt.prove_composable_span_induction({92}, op, width, self.tc, self.root)
        with self.assertRaises(ValueError):
            stateful_opt.render_stateful_span_c("unknown", {92})
        with self.assertRaises(ValueError):
            guarded_opt.synthesize_buffer_fastpath({256})
        with self.assertRaises(ValueError):
            guarded_opt.synthesize_buffer_fastpath({92}, width_bytes=64)
        with self.assertRaises(ValueError):
            guarded_opt.synthesize_buffer_fastpath({92}, mode="unknown")
        self.assertFalse(guarded_opt.synthesize_buffer_fastpath({92})["verified"])


if __name__ == "__main__":
    unittest.main()
