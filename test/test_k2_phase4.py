#!/usr/bin/env python3
"""Phase 4 Go/No-Go tests: K2 cross-project transfer, precondition minimization, and Pareto selection."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
SPIKE_H = REPO / "benchmarks" / "spike" / "spike_kernels.h"

sys.path.insert(0, str(REPO))
from pulse_opt.k2_store import minimize_scalar_preconditions, pareto_frontier
from pulse_opt.pal_contract import ScalarPrecond
from pulse_opt.toolchain import load_toolchain

UNSEEN_EXTERNAL_H = """\
#include <stdint.h>

/* Unseen external codebase kernel (e.g. simdjson-like whitespace/control scan) */
static inline uint32_t unseen_has_json_ctrl_or_quote(const uint8_t *p) {
  for (uint32_t i = 0; i < 16U; i++) {
    uint8_t b = p[i];
    if (b < 0x20U || b == '"' || b == '\\\\') return 1U;
  }
  return 0U;
}

/* Unseen external codebase kernel (e.g. zstd/xxhash-like ASCII check) */
static inline uint32_t unseen_has_high_bit(const uint8_t *p) {
  for (uint32_t i = 0; i < 16U; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}
"""

MINIMIZE_H = """\
#include <stdint.h>
static inline uint32_t div10_lhs(uint32_t x) { return x / 10U; }
static inline uint32_t div10_narrow_rhs(uint32_t x) { return (x * 52429U) >> 19; }
"""


def main() -> int:
    # 1. Pareto frontier unit test
    pts = [
        ((5, 0, 20), "swar"),
        ((6, 1, 24), "umaxv_dominated"),
        ((4, 2, 16), "smaller_but_more_xfer"),
    ]
    front = [name for _, name in pareto_frontier(pts)]
    assert "swar" in front and "smaller_but_more_xfer" in front and "umaxv_dominated" not in front

    tc = load_toolchain()
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-k2-test-") as tmp_str:
        tmp = Path(tmp_str)
        k2_store = tmp / "k2_rules.json"

        # 2. Learn K2 rules from Project A (spike_kernels / fireemu-like kernels)
        out_u1 = tmp / "projA_u1"
        subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(SPIKE_H),
                "--fn", "baseline_first_non_ascii16", "--use-site", "ne16",
                "--objective", "pareto", "--out", str(out_u1),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [sys.executable, str(BIN), "k2-learn", str(out_u1), "--store", str(k2_store)],
            check=True,
            capture_output=True,
            text=True,
        )

        out_u3 = tmp / "projA_u3"
        subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(SPIKE_H),
                "--fn", "baseline_first_json_special16", "--use-site", "ne16",
                "--out", str(out_u3),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [sys.executable, str(BIN), "k2-learn", str(out_u3), "--store", str(k2_store)],
            check=True,
            capture_output=True,
            text=True,
        )

        # 3. Cross-project knowledge transfer (--k2-only) on UNSEEN external project code!
        unseen_h = tmp / "unseen_ext.h"
        unseen_h.write_text(UNSEEN_EXTERNAL_H, encoding="utf-8")

        out_ext1 = tmp / "ext_json"
        r_ext1 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(unseen_h),
                "--fn", "unseen_has_json_ctrl_or_quote", "--evidence", "user-asserted",
                "--k2-store", str(k2_store), "--k2-only", "--objective", "size",
                "--out", str(out_ext1), "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d_ext1 = json.loads(r_ext1.stdout)
        assert d_ext1["k2_only"] is True and d_ext1["objective"] == "size"
        assert len(d_ext1["verified_candidates"]) >= 1, f"K2 transfer failed on unseen JSON: {d_ext1}"

        out_ext2 = tmp / "ext_ascii"
        r_ext2 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(unseen_h),
                "--fn", "unseen_has_high_bit", "--evidence", "user-asserted",
                "--k2-store", str(k2_store), "--k2-only",
                "--out", str(out_ext2), "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d_ext2 = json.loads(r_ext2.stdout)
        assert len(d_ext2["verified_candidates"]) >= 1
        assert d_ext2["verified_candidates"][0]["name"] == "swar_msb__any_swar"

        # Verify solver-free replay on transferred proofs
        for d in (d_ext1, d_ext2):
            rep = subprocess.run(
                [sys.executable, str(BIN), "replay", "--bundle", d["verified_candidates"][0]["bundle_dir"]],
                capture_output=True,
                text=True,
                env=env_nosolver,
                check=False,
            )
            assert rep.returncode == 0 and "Equal (replayed)" in rep.stdout

        # 4. Precondition inclusion-minimization (drop redundant nonzero & extra bound, keep x <= 65535)
        min_h = tmp / "min.h"
        min_h.write_text(MINIMIZE_H, encoding="utf-8")
        redundant_preconds = [
            ScalarPrecond(kind="nonzero", param=0, source_text="x != 0 (redundant)"),
            ScalarPrecond(kind="range", param=0, lo=0, hi=65535, source_text="x <= 65535 (essential)"),
            ScalarPrecond(kind="known_bits", param=0, zero_mask=0, one_mask=0, source_text="trivial"),
        ]
        minimal = minimize_scalar_preconditions(min_h, "div10_lhs", "div10_narrow_rhs", redundant_preconds, tc)
        assert len(minimal) == 1 and minimal[0].kind == "range" and minimal[0].hi == 65535, (
            f"Expected single essential precond [x <= 65535], got: {minimal}"
        )

        # 5. Security & edge tests: symlink K2 store rejected, malformed JSON rejected, missing store rejected
        sym_store = tmp / "sym_k2.json"
        os.symlink(k2_store, sym_store)
        r_sym = subprocess.run(
            [sys.executable, str(BIN), "k2-learn", str(out_u1), "--store", str(sym_store)],
            capture_output=True, text=True, check=False,
        )
        assert r_sym.returncode == 4 and "Traceback" not in r_sym.stderr

        bad_store = tmp / "bad_k2.json"
        bad_store.write_text('{"schema": "popt-k2-store-v1", "rules": {}}\n', encoding="utf-8")
        r_bad = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(unseen_h),
                "--fn", "unseen_has_high_bit", "--evidence", "user-asserted",
                "--k2-store", str(bad_store), "--k2-only",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_bad.returncode == 4 and "Traceback" not in r_bad.stderr

        # K2 miss: empty valid store yields 0 candidates cleanly
        empty_store = tmp / "empty_k2.json"
        empty_store.write_text('{"schema": "popt-k2-store-v1", "rules": []}\n', encoding="utf-8")
        r_miss = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(unseen_h),
                "--fn", "unseen_has_high_bit", "--evidence", "user-asserted",
                "--k2-store", str(empty_store), "--k2-only", "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_miss.returncode == 2 and len(json.loads(r_miss.stdout)["verified_candidates"]) == 0

    print(
        "PASS test_k2_phase4: Pareto frontier, K2 cross-project transfer (--k2-only) on unseen JSON & ASCII "
        "+ solver-free replay, precondition minimization (3 -> 1), symlink/malformed/miss guards"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
