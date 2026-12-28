#!/usr/bin/env python3
"""Phase 4 Go/No-Go tests: K2 cross-project transfer, precondition minimization, and Pareto selection."""

from __future__ import annotations

import json
import os
import shutil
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


def test_store_transactions() -> None:
    from unittest import TestCase, mock
    from pulse_opt import k2_store as store

    check = TestCase()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        path = root / "store.json"
        source = root / "result.json"
        source.write_text('{"schema":"other"}')
        with check.assertRaises(ValueError):
            store.save_k2_store(source, [], rewrite_rules=[])
        assert source.read_text() == '{"schema":"other"}'
        from dataclasses import replace as changed
        with mock.patch.object(store.fcntl, "flock", wraps=store.fcntl.flock) as lock:
            store.save_k2_store(path, [])
            lock.assert_any_call(mock.ANY, store.fcntl.LOCK_EX)
        regular = store.K2Rule("aarch64:any_true:general:t:r", "aarch64", "any_true", "t", "r", "general", "f", -1)
        rw = store.ProvedRewriteRule("rw_0d042440d89c14b7", "x", "x", ["x"], 32, [], None, None)
        for name in (".store.json.lock", "rules.LOCK", "rules.Tmp", ".hidden"):
            with mock.patch.object(store.fcntl, "flock") as lock:
                with check.assertRaises(ValueError):
                    store.save_k2_store(root / name, [])
                lock.assert_not_called()
        assert store._rewrite_id(32, ["x"], ["x==0", "y==1"], "x", "x") != store._rewrite_id(
            32, ["x"], ["x==0;y==1"], "x", "x")
        legacy = root / "legacy"
        legacy.write_text(json.dumps({**json.loads(path.read_text()), "rewrite_rules": [rw.to_dict()]}))
        assert store.load_rewrite_rules(legacy)[0].rule_id == store._rewrite_id(32, ["x"], [], "x", "x")
        import hashlib
        old_id = "rw_" + hashlib.sha256(b"32|x,y|x==0;y==1|x=>x").hexdigest()[:16]
        old_rule = changed(rw, rule_id=old_id, params=["x", "y"], preconds=["x==0", "y==1"])
        assert store._validate_rewrite_rules([old_rule.to_dict()])[0].preconds == old_rule.preconds
        with check.assertRaises(ValueError):
            store._validate_rewrite_rules([changed(old_rule, preconds=["x==0;y==1"]).to_dict()])
        original = path.read_bytes()
        for rules, rewrites in (([changed(regular, template="other")], []), ([regular, regular], []), ([], [changed(rw, width=64)]), ([], [rw, rw]), ([], [changed(rw, width=16)]),
                                ([], [changed(rw, params=["x", "x"])]), ([], [changed(rw, lhs_expr=" ")])):
            with check.assertRaises(ValueError):
                store.save_k2_store(path, rules, rewrites)
            assert path.read_bytes() == original
        before = path.read_bytes()
        for field in ("fn", "template", "reduction"):
            candidate = dict(template="t", reduction="r", comparison=dict(insn_delta=-1))
            data = dict(schema="popt-result-v1", semantics_kind="any_true", fn="f", verified_candidates=[candidate])
            (data if field == "fn" else candidate)[field] = ""
            source.write_text(json.dumps(data))
            with check.assertRaises(ValueError):
                store.learn_rules_from_result(source, path)
            assert path.read_bytes() == before

        bundles = root / "bundles"

        checked, replayed = "verdict: Equal (checked)", "verdict: Equal (replayed)"
        tc = mock.Mock(pulse_equiv_root=root)
        tc.clang_base_flags.return_value = []
        for stdout, replay, digest in (("", replayed, "a"*64), (checked+"\nverdict: NotEqual", replayed, "a"*64),
                                       (checked, replayed+"\n"+replayed, "a"*64), (checked, replayed, None),
                                       (checked, replayed, "z"*64), (checked, replayed, "a"*63)):
            def run(cmd, **kwargs):
                if "--emit-bundle" in cmd:
                    stage = Path(cmd[-1])
                    stage.mkdir()
                    (stage / "manifest.json").write_text(json.dumps({"bundle_digest": digest}))
                return mock.Mock(returncode=0, timed_out=False, stdout=replay if "replay-pair" in cmd else stdout, stderr=checked)

            with mock.patch.object(store, "_run_bounded", run), check.assertRaises(ValueError):
                store.prove_and_store_rewrite_rule("x", "x", ["x"], 32, [], path, tc)
            assert path.read_bytes() == before

        def prove(*args, bundle_out, **kwargs):
            if bundle_out is not None:
                bundle_out.mkdir(parents=True, exist_ok=True)
            return "equal", "a" * 64

        from typing import Any, cast
        no_tc = cast(Any, None)

        def register(destination=bundles):
            return store.prove_and_store_rewrite_rule("x", "x", ["x"], 32, [], path, no_tc, bundles_dir=destination)

        with mock.patch.object(store, "_prove_conditional_expr_pair", prove):
            assert register(None).bundle_dir is None
            with mock.patch.object(store, "_save_k2_store_unlocked", side_effect=OSError), mock.patch.object(store.shutil, "rmtree") as cleanup:
                with check.assertRaises(OSError):
                    register(None)
                cleanup.assert_not_called()
            cwd = Path.cwd()
            try:
                os.chdir(root)
                old = Path(register(Path("bundles")).bundle_dir)
            finally:
                os.chdir(cwd)
            assert old.is_absolute() and old.is_dir()
            assert store.load_rewrite_rules(path)[0].bundle_dir == str(old)
            with mock.patch.object(store, "_prove_conditional_expr_pair", return_value=("equal", "a" * 64)):
                assert register(None).bundle_dir == str(old)
                assert store.load_rewrite_rules(path)[0].bundle_digest == "a" * 64
                guarded = root / "guarded"
                with mock.patch.object(store, "_prove_conditional_expr_pair", side_effect=[("equal", "a" * 64), ("not_equal", None)]):
                    store.prove_and_store_rewrite_rule("x", "x", ["x"], 32, ["x==0"], guarded, no_tc, verify_precond_necessity=True)
                assert store.prove_and_store_rewrite_rule("x", "x", ["x"], 32, ["x==0"], guarded, no_tc).preconds_necessary
            before = path.read_bytes()
            with mock.patch.object(store, "_save_k2_store_unlocked", side_effect=OSError), check.assertRaises(OSError):
                register()
            assert path.read_bytes() == before and list(bundles.iterdir()) == [old]
            collision = old.with_name(old.name[:-32] + "0" * 32)
            collision.mkdir()
            with mock.patch.object(store.uuid, "uuid4", return_value=mock.Mock(hex="0" * 32)), mock.patch.object(
                    store, "_prove_conditional_expr_pair", side_effect=FileExistsError), check.assertRaises(FileExistsError):
                register()
            collision.rmdir()
            copy = root / "copy.json"
            copy.write_bytes(before)
            new_dir = register().bundle_dir
            assert new_dir is not None
            new = Path(new_dir)
            copy_dir = store.load_rewrite_rules(copy)[0].bundle_dir
            assert copy_dir is not None and Path(copy_dir).is_dir()
            assert new.is_dir() and old.is_dir() and store.load_rewrite_rules(path)[0].bundle_dir == str(new)

            replace = os.replace

            def interrupt(src, dst, **kwargs):
                replace(src, dst, **kwargs)
                raise KeyboardInterrupt

            with mock.patch.object(os, "replace", interrupt), check.assertRaises(KeyboardInterrupt):
                register()
            pub_dir = store.load_rewrite_rules(path)[0].bundle_dir
            assert pub_dir is not None
            published = Path(pub_dir)
            assert published.is_dir()
            other = root / "other.json"
            other.write_bytes(path.read_bytes())
            store.prove_and_store_rewrite_rule("x", "x", ["x"], 32, [], other, no_tc, bundles_dir=bundles)
            assert published.is_dir()

            saved = path.read_bytes()
            payload = json.loads(saved)
            valid = payload["rewrite_rules"][0]
            for bad in ([{**valid, "lhs_expr": "y"}], {}, [None], [{}], [valid, valid]):
                path.write_text(json.dumps({**payload, "rewrite_rules": bad}))
                with check.assertRaises(ValueError):
                    store.load_rewrite_rules(path)
            path.write_bytes(saved)
            with check.assertRaises(ValueError):
                register(published / "nested")
            nested = published / "child"
            nested.mkdir()
            payload["rewrite_rules"].append({**valid, "rule_id": "rw_f34d9e92cdeaa3ba", "width": 64, "bundle_dir": str(nested)})
            path.write_text(json.dumps(payload))
            current = Path(register().bundle_dir)
            assert nested.is_dir()
            marker = current / "notes"
            marker.touch()
            shared = Path(register().bundle_dir)
            assert marker.exists()
            payload = json.loads(path.read_text())
            payload["rules"] = [dict(rule_id="aarch64:any_true:general:t:r", arch="aarch64", semantics_kind="any_true",
                                     template="t", reduction="r", hit_set_class="general", origin_fn="f",
                                     avg_insn_delta=-1, bundle_dir=str(shared))]
            path.write_text(json.dumps(payload))
            register()
            assert shared.is_dir() and store.load_k2_store(path)[0].bundle_dir == str(shared)

            for kind in ("link", "directory"):
                managed = Path(register().bundle_dir)
                child = managed / "a.ll"
                if kind == "link":
                    child.symlink_to(path)
                else:
                    child.mkdir()
                register()
                assert child.exists()
            for ref in (bundles, shared / "missing"):
                rule = store.K2Rule("aarch64:any_true:general:t:r", "aarch64", "any_true", "t", "r", "general", "f", -1, bundle_dir=str(ref))
                store._remove_unused_generation(shared, [rule])
                assert shared.is_dir()
            unused = root / "unused"
            unused.mkdir()
            (unused / "a.ll").touch()
            missing = store.K2Rule("aarch64:any_true:general:t:r", "aarch64", "any_true", "t", "r", "general", "f", -1,
                                   bundle_dir=str(root / "missing"))
            store._remove_unused_generation(unused, [missing])
            assert not unused.exists()
            link = root / "alias"
            link.symlink_to(shared)
            with mock.patch.object(store.shutil, "rmtree") as cleanup:
                store._remove_unused_generation(link, [])
                store._remove_unused_generation(path, [])
                cleanup.assert_not_called()

            # A store path alone cannot authorize deletion outside the managed generations.
            rid = store.load_rewrite_rules(path)[0].rule_id
            for unrelated in (root / new.name, bundles / "unrelated", bundles / rid, bundles / f"{rid}.gen-{'0' * 32}"):
                unrelated.mkdir()
                payload = json.loads(path.read_text())
                payload["rewrite_rules"][0]["bundle_dir"] = str(unrelated)
                path.write_text(json.dumps(payload))
                register()
                assert unrelated.is_dir()
            with mock.patch.object(store.shutil, "rmtree", wraps=shutil.rmtree) as cleanup:
                register()
                cleanup.assert_not_called()
                with mock.patch.object(store, "_save_k2_store_unlocked", side_effect=OSError), check.assertRaises(OSError):
                    register()
                assert cleanup.call_args.kwargs["ignore_errors"]


def test_locked_target_and_inputs() -> None:
    from unittest import mock
    from pulse_opt import k2_store as store

    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        a, b, link = root / "a", root / "b", root / "current"
        a.mkdir()
        b.mkdir()
        link.symlink_to(a)
        params, guards = ["x"], ["x != 0"]

        def prove(*args, **kwargs):
            params.append("y")
            guards.clear()
            link.unlink()
            link.symlink_to(b)
            a.rename(root / "original")
            a.symlink_to(b)
            return "equal", "a" * 64

        from typing import Any, cast
        with mock.patch.object(store, "_prove_conditional_expr_pair", prove):
            store.prove_and_store_rewrite_rule("x", "x", params, 32, guards, link / "store", cast(Any, None))
        assert not (b / "store").exists()
        saved, = store.load_rewrite_rules(root / "original" / "store")
        assert saved.params == ["x"] and saved.preconds == ["x != 0"]


def test_structured_rule_ids() -> None:
    from pulse_opt import k2_store as store

    with tempfile.TemporaryDirectory() as td:
        path, source = Path(td) / "store", Path(td) / "result"
        candidates = [dict(template=t, reduction=r, comparison=dict(insn_delta=d))
                      for t, r, d in (("a", "b:c", -2), ("a:b", "c", -1))]
        source.write_text(json.dumps(dict(schema="popt-result-v1", semantics_kind="any_true",
                                          fn="f", verified_candidates=candidates)))
        legacy = "aarch64:any_true:interval_le_3:a:b:c"
        store.save_k2_store(path, [store.K2Rule(legacy, "aarch64", "any_true", "a:b", "c", "interval_le_3", "f", -1)])
        from unittest import TestCase
        payload = json.loads(path.read_text())
        entry = payload["rules"][0]
        rid = json.dumps(["aarch64", "any_true", "interval_le_3", "a:b", "c"], separators=(",", ":"))
        for rows in ([dict(entry, rule_id=rid, template="wrong")], [entry, dict(entry, rule_id=rid)]):
            path.write_text(json.dumps(dict(payload, rules=rows)))
            with TestCase().assertRaises(ValueError):
                store.learn_rules_from_result(source, path)
        path.write_text(json.dumps(payload))
        for n in (1, 2):
            store.learn_rules_from_result(source, path)
            rules = store.load_k2_store(path)
            assert {(r.template, r.reduction): r.samples for r in rules} == {("a", "b:c"): n, ("a:b", "c"): n + 1}


def main() -> int:
    test_locked_target_and_inputs()
    test_structured_rule_ids()
    test_store_transactions()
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
