#!/usr/bin/env python3
"""Tests for v0.3 Extension 5: K2 proved rewrite rules (with precondition necessity), true avg_insn_delta, and E-Graph Backend-Undo."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"

sys.path.insert(0, str(REPO))
from pulse_opt.k2_store import learn_rules_from_result, load_k2_store  # noqa: E402


def test_counterexample_verdict() -> None:
    from unittest.mock import Mock, patch
    from pulse_opt import k2_store as store

    tc = Mock(pulse_equiv_root=REPO)
    tc.clang_base_flags.return_value = []
    compiled = Mock(timed_out=False, returncode=0)
    expr = store.parse_expr("x")
    verdict = "verdict: NotEqual"
    for code, stdout, stderr, expected in (
        (1, verdict, "", "not_equal"), (1, verdict + " (replayed)", "", "not_equal"),
        (-9, verdict, "", "error"), (2, verdict, "", "error"), (1, "", verdict, "error"),
        (1, "error: NotEqual", "", "error"), (1, verdict + " failed", "", "error"),
    ):
        result = Mock(timed_out=False, returncode=code, stdout=stdout, stderr=stderr)
        with patch.object(store, "_run_bounded", side_effect=[compiled, compiled, result]):
            assert store._prove_conditional_expr_pair(expr, expr, ["x"], 32, [], tc) == (expected, None)


def main() -> int:
    test_counterexample_verdict()
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-v03-e5-") as tmp_str:
        tmp = Path(tmp_str)
        store = tmp / "k2_store.json"
        bundles = tmp / "k2_bundles"

        # 1. True running average for `avg_insn_delta` (fixing last-write-wins bug)
        for idx, delta in enumerate((-10, -20)):
            res_p = tmp / f"res_{idx}.json"
            res_p.write_text(
                json.dumps(
                    {
                        "schema": "popt-result-v1",
                        "cpu": "apple-m5",
                        "semantics_kind": "any_true",
                        "fn": f"fn_{idx}",
                        "hit_set_class": "msb_only",
                        "verified_candidates": [
                            {"template": "swar_msb", "reduction": "any_swar", "comparison": {"insn_delta": delta}}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            learn_rules_from_result(res_p, store)
        loaded = load_k2_store(store)
        assert len(loaded) == 1 and loaded[0].samples == 2 and loaded[0].avg_insn_delta == -15, f"bad avg: {loaded}"
        print("OK   k2/avg_delta      : samples=2, avg_insn_delta=-15 (true running average)")

        # 2. Precondition-guarded rewrite rule: `(x & 255) => x` under `x <= 255` with necessity proof
        r_cond = subprocess.run(
            [
                sys.executable, str(BIN), "k2-prove-rule",
                "--lhs", "(x & 255)", "--rhs", "x", "--params", "x", "--width", "32",
                "--precond", "x <= 255", "--verify-precond-necessity",
                "--store", str(store), "--out-bundles", str(bundles), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_cond = json.loads(r_cond.stdout)
        assert d_cond["preconds_necessary"] is True and d_cond["bundle_digest"], f"cond rule failed: {d_cond}"
        r_rep = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", d_cond["bundle_dir"]],
            capture_output=True, text=True, env=env_nosolver, check=False,
        )
        assert r_rep.returncode == 0 and "Equal (replayed)" in r_rep.stdout
        print(f"OK   k2/cond_rule      : (x & 255) => x under [x <= 255] necessary=True [Equal (replayed)]")

        # 2b. Unsound rule without precondition MUST be rejected
        r_bad = subprocess.run(
            [
                sys.executable, str(BIN), "k2-prove-rule",
                "--lhs", "(x & 255)", "--rhs", "x", "--params", "x", "--width", "32",
                "--store", str(store), "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_bad.returncode == 4, f"unsound rule should be rejected: rc={r_bad.returncode}"

        # 2c. Param-to-param precondition: `(x ^ y) => 0` under `x == y`
        r_pp = subprocess.run(
            [
                sys.executable, str(BIN), "k2-prove-rule",
                "--lhs", "(x ^ y)", "--rhs", "0", "--params", "x,y", "--width", "32",
                "--precond", "x == y", "--verify-precond-necessity",
                "--store", str(store), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(r_pp.stdout)["preconds_necessary"] is True
        print("OK   k2/param_precond  : (x ^ y) => 0 under [x == y] necessary=True + unsound rule rejected")

        # 3. Unconditional proved rule stored in K2 -> applied in `egraph --k2-store` with Backend-Undo reporting
        r_rw = subprocess.run(
            [
                sys.executable, str(BIN), "k2-prove-rule",
                "--lhs", "((x & y) + (x ^ y))", "--rhs", "(x | y)", "--params", "x,y", "--width", "32",
                "--store", str(store), "--out-bundles", str(bundles), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(r_rw.stdout)["bundle_digest"]

        r_eg = subprocess.run(
            [
                sys.executable, str(BIN), "egraph",
                "--expr", "((a & b) + (a ^ b))", "--width", "32",
                "--k2-store", str(store), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_eg = json.loads(r_eg.stdout)
        assert d_eg["verified"] is True and d_eg["k2_rules_applied"] >= 1, f"egraph k2 failed: {d_eg}"
        assert d_eg["rhs_c"].replace("(", "").replace(")", "").strip() == "a | b", f"unexpected egraph rhs: {d_eg}"
        assert isinstance(d_eg["backend_undo"], bool), f"missing backend_undo: {d_eg}"
        print(
            f"OK   egraph/k2_apply   : ((a & b) + (a ^ b)) => {d_eg['rhs_c']} "
            f"(k2_applied={d_eg['k2_rules_applied']}, backend_undo={d_eg['backend_undo']}, insns={d_eg['insn_delta']})"
        )

    print("PASS test_v03_k2_rewrite: K2 proved rewrite rules + precond necessity + avg_insn_delta + E-Graph Backend-Undo verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
