#!/usr/bin/env python3
"""Phase 2 end-to-end tests: G3 mutation + automatic arbitrary-length Span SIMD synthesis & tamper-proof replay."""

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
sys.path.insert(0, str(REPO))

from pulse_opt.g3_mutate import mutate_affine_byte_filter, synth_narrow_udiv_mul_shift

SCALAR_LOOPS_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Early-exit Loop 1 (2-cut scalar shape, matching pulsetok PTOK_SCALAR_SCANS): pure ASCII (< 0x80) */
static inline bool scalar_is_pure_ascii(const uint8_t *p, size_t len) {
  size_t pos = 0U;
  while (len - pos >= 16U) {
    for (size_t k = 0U; k < 16U; k++) {
      if (p[pos + k] >= 0x80U) return false;
    }
    pos += 16U;
  }
  while (pos < len) {
    if (p[pos] >= 0x80U) return false;
    pos++;
  }
  return true;
}

/* Early-exit Loop 2 (2-cut scalar shape): no ASCII control bytes (< 0x20) */
static inline bool scalar_no_ctrl(const uint8_t *p, size_t len) {
  size_t pos = 0U;
  while (len - pos >= 16U) {
    for (size_t k = 0U; k < 16U; k++) {
      if (p[pos + k] < 0x20U) return false;
    }
    pos += 16U;
  }
  while (pos < len) {
    if (p[pos] < 0x20U) return false;
    pos++;
  }
  return true;
}
"""


def main() -> int:
    from pulse_opt.span_opt import _emit_span_ll, extract_span_loop_truth_table
    from pulse_opt.toolchain import load_toolchain

    tc = load_toolchain()
    with tempfile.TemporaryDirectory() as td:
        src, ll = Path(td) / "level.h", Path(td) / "level.ll"
        src.write_text('#if __INCLUDE_LEVEL__ != 1\n#error wrong level\n#endif\n' + SCALAR_LOOPS_H)
        _emit_span_ll(src, "scalar_is_pure_ascii", ll, tc)
        first = ll.read_bytes()
        _emit_span_ll(src, "scalar_is_pure_ascii", ll, tc)
        assert first == ll.read_bytes()
        assert b"popt-span-ir-" not in first
        src.write_text(SCALAR_LOOPS_H + "\n#define bad scalar_is_pure_ascii\n")
        for check in (lambda: extract_span_loop_truth_table(src, "bad", tc), lambda: _emit_span_ll(src, "bad", ll, tc)):
            try:
                check()
            except ValueError as exc:
                assert "macro" in str(exc), exc
            else:
                raise AssertionError("accepted a macro")
        src.write_text('#include <stddef.h>\n#include <stdint.h>\n'
                       '_Bool bad(const uint8_t *, size_t) __asm__("other");\n'
                       '_Bool bad(const uint8_t *p, size_t n) { return n != 0; }\n')
        for check in (lambda: extract_span_loop_truth_table(src, "bad", tc), lambda: _emit_span_ll(src, "bad", ll, tc)):
            try:
                check()
            except ValueError as exc:
                assert "directly call" in str(exc), exc
            else:
                raise AssertionError("accepted a renamed function")

    # 1. G3 constant mutation synthesizer tests
    c10 = synth_narrow_udiv_mul_shift(10, 65535)
    assert c10 is not None and c10.multiplier == 52429 and c10.shift == 19, f"unexpected div10: {c10}"
    c5 = synth_narrow_udiv_mul_shift(5, 65535)
    assert c5 is not None and all(((x * c5.multiplier) >> c5.shift) == (x // 5) for x in (0, 4, 5, 1000, 65535))
    c7_14b = synth_narrow_udiv_mul_shift(7, 16383)
    assert c7_14b is not None and all(((x * c7_14b.multiplier) >> c7_14b.shift) == (x // 7) for x in (0, 6, 7, 16383))
    af = mutate_affine_byte_filter(lambda b: b >= 0x80)
    assert af == ("shr_mask_eq", 0, 128, 128), f"unexpected affine filter: {af}"

    with tempfile.TemporaryDirectory(prefix="popt-span-test-") as tmp_str:
        tmp = Path(tmp_str)
        hdr = tmp / "scalar_loops.h"
        hdr.write_text('_Static_assert(sizeof(__BASE_FILE__) > sizeof("<stdin>"), "wrong main file");\n' + SCALAR_LOOPS_H, encoding="utf-8")

        # 2. Loop 1: scalar_is_pure_ascii -> auto SWAR 16B+1B + F* Span proof (< 2^63) + solver-free replay
        out1 = tmp / "out_ascii"
        r1 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest-span", str(hdr),
                "--fn", "scalar_is_pure_ascii", "--max-verify", "1", "--out", str(out1), "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d1 = json.loads(r1.stdout)
        assert len(d1["verified_candidates"]) == 1, f"Loop 1 failed: {d1}"
        b1 = Path(d1["verified_candidates"][0]["bundle_dir"])
        assert b1.is_dir()

        # Solver-free replay
        env = dict(os.environ)
        env["PATH"] = "/usr/bin:/bin"
        rep1 = subprocess.run(
            [sys.executable, str(BIN), "replay-span", "--bundle", str(b1)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert rep1.returncode == 0 and "Equal (replayed, len < 2^63)" in rep1.stdout, (
            f"Loop 1 replay failed: {rep1.stdout} {rep1.stderr}"
        )

        # 3. Span obligation tamper tests: missing obligation file & swapped obligations MUST BE REJECTED
        tamper_missing = tmp / "tamper_missing"
        shutil.copytree(b1, tamper_missing)
        (tamper_missing / "obl0.lrat").unlink()
        rt1 = subprocess.run(
            [sys.executable, str(BIN), "replay-span", "--bundle", str(tamper_missing)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert rt1.returncode == 2 and "Rejected" in rt1.stdout, f"Missing obl0 not rejected: {rt1.stdout}"

        tamper_swap = tmp / "tamper_swap"
        shutil.copytree(b1, tamper_swap)
        if (tamper_swap / "obl1.lrat").is_file():
            shutil.copyfile(tamper_swap / "obl1.lrat", tamper_swap / "obl0.lrat")
            rt2 = subprocess.run(
                [sys.executable, str(BIN), "replay-span", "--bundle", str(tamper_swap)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            assert rt2.returncode == 2 and "Rejected" in rt2.stdout, f"Swapped obl0/obl1 not rejected: {rt2.stdout}"

        # 4. Loop 2: scalar_no_ctrl -> auto NEON umaxv 16B+1B + F* Span proof (< 2^63) + solver-free replay
        out2 = tmp / "out_ctrl"
        r2 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest-span", str(hdr),
                "--fn", "scalar_no_ctrl", "--max-verify", "1", "--out", str(out2), "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        d2 = json.loads(r2.stdout)
        assert len(d2["verified_candidates"]) == 1, f"Loop 2 failed: {d2}"
        assert d2["verified_candidates"][0]["name"] in {"single_cmp__any_umaxv", "single_cmp__any_shrn"}, d2["verified_candidates"][0]
        b2 = Path(d2["verified_candidates"][0]["bundle_dir"])
        rep2 = subprocess.run(
            [sys.executable, str(BIN), "replay-span", "--bundle", str(b2)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert rep2.returncode == 0 and "Equal (replayed, len < 2^63)" in rep2.stdout, (
            f"Loop 2 replay failed: {rep2.stdout} {rep2.stderr}"
        )

        # 5. Non-bool return function MUST be rejected at compile time
        bad_hdr = tmp / "non_bool.h"
        bad_hdr.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline int bad_ret(const uint8_t *p, size_t n) { return n > 0 && p[0] ? 2 : 0; }\n",
            encoding="utf-8",
        )
        r_bad = subprocess.run(
            [sys.executable, str(BIN), "suggest-span", str(bad_hdr), "--fn", "bad_ret"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bad.returncode != 0, "Non-bool function should be rejected"

        # 6. O-SPN-3: 1-loop scalar scan (`while (j < len)`) bridged via verified 2-step Span proof
        one_loop_hdr = tmp / "one_loop.h"
        one_loop_hdr.write_text(
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            "static inline bool femu_bytes_has_control(const uint8_t *s, size_t len) {\n"
            "  size_t j = 0U;\n"
            "  while (j < len) {\n"
            "    if (s[j] < 32U || s[j] == 127U) return true;\n"
            "    j = j + 1U;\n"
            "  }\n"
            "  return false;\n"
            "}\n"
            "static inline bool buggy_pos_dep_scan(const uint8_t *s, size_t len) {\n"
            "  size_t j = 0U;\n"
            "  while (j < len) {\n"
            "    if (s[j] < 32U || (j == 5U && s[j] == 65U)) return true;\n"
            "    j = j + 1U;\n"
            "  }\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        from pulse_opt.toolchain import load_toolchain
        tc = load_toolchain()
        out3 = tmp / "out_one_loop"
        r3 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest-span", str(one_loop_hdr),
                "--fn", "femu_bytes_has_control", "--bytes", "16", "--max-verify", "1", "--out", str(out3), "--json",
            ],
            env={**os.environ, "PEQUIV_CC": str(tc.clang)},
            capture_output=True,
            text=True,
            check=True,
        )
        d3 = json.loads(r3.stdout)
        assert len(d3["verified_candidates"]) == 1, f"1-loop bridge failed: {d3}"
        assert d3["verified_candidates"][0]["proof_mode"] == "two_step_span_bridge"
        b3 = Path(d3["verified_candidates"][0]["bundle_dir"])
        b3_bridge = Path(d3["verified_candidates"][0]["lhs_bridge_bundle_dir"])
        from pulse_opt.span_opt import verify_span_bridge_binding
        verify_span_bridge_binding(b3_bridge, b3, d3["verified_candidates"][0]["bridge_binding"])
        candidate = d3["verified_candidates"][0]
        assert "scalar1" in str(candidate["assurance"]["assumptions"])
        binding = candidate["bridge_binding"]
        import hashlib
        from unittest import TestCase
        from pulse_opt.span_opt import _span_digest
        hits = sorted(set(binding["hit_set"]) ^ {42})
        forged = dict(binding, hit_set=hits, hit_set_sha256=hashlib.sha256(bytes(hits)).hexdigest())
        originals = {}
        for bundle, field in ((b3_bridge, "lhs_bridge_bundle_digest"), (b3, "span_bundle_digest")):
            path = bundle / "manifest.json"
            originals[path] = path.read_bytes()
            manifest = json.loads(originals[path])
            manifest.update(hit_set=hits, hit_set_sha256=forged["hit_set_sha256"])
            forged[field] = manifest["bundle_digest"] = _span_digest(manifest)
            path.write_text(json.dumps(manifest))
        with TestCase().assertRaisesRegex(ValueError, "template"):
            verify_span_bridge_binding(b3_bridge, b3, forged)
        for path, data in originals.items():
            path.write_bytes(data)
        # Replace only scalar2 and recompute every affected hash.
        from pulse_opt.span_opt import _build_scalar_2loop_ref_c, _emit_span_ll
        mixed = tmp / "mixed"
        mixed.mkdir()
        shutil.copyfile(b3 / "a.ll", mixed / "a.ll")
        other = tmp / "other.h"
        other.write_text(_build_scalar_2loop_ref_c(binding["empty_ret"], set(hits), binding["width_bytes"]))
        _emit_span_ll(other, "pulse_opt_scalar_ref2", mixed / "b.ll", tc, compiler=str(tc.clang))
        manifest = json.loads(originals[b3 / "manifest.json"])
        manifest["b_ll_sha256"] = hashlib.sha256((mixed / "b.ll").read_bytes()).hexdigest()
        manifest["bundle_digest"] = _span_digest(manifest)
        (mixed / "manifest.json").write_text(json.dumps(manifest))
        forged = dict(binding, scalar2_ll_sha256=manifest["b_ll_sha256"], span_bundle_digest=manifest["bundle_digest"])
        with TestCase().assertRaisesRegex(ValueError, "scalar2 template"):
            verify_span_bridge_binding(b3_bridge, mixed, forged)
        for changes in ({"hit_set": None}, {"hit_set_sha256": "g" * 64}, {"hit_set_sha256": "a" * 63},
                        {"hit_set_sha256": "0" * 64}, {"empty_ret": 1 - binding["empty_ret"]},
                        {"width_bytes": 48 - binding["width_bytes"]}):
            try:
                verify_span_bridge_binding(b3_bridge, b3, {**binding, **changes})
            except ValueError:
                continue
            raise AssertionError(changes)
        for bundle in (b3_bridge, b3):
            manifest_path = bundle / "manifest.json"
            original = manifest_path.read_bytes()
            for key in ("empty_ret", "width_bytes", "a_ll_sha256", "b_ll_sha256"):
                manifest = json.loads(original)
                del manifest[key]
                manifest_path.write_text(json.dumps(manifest))
                try:
                    verify_span_bridge_binding(b3_bridge, b3, binding)
                except ValueError:
                    pass
                else:
                    raise AssertionError((bundle, key))
                finally:
                    manifest_path.write_bytes(original)
        # Swapping lhs_bridge_bundle with a different valid bundle (b2) or empty binding MUST be rejected
        for bad_b, bad_bind in ((b2, d3["verified_candidates"][0]["bridge_binding"]), (b3_bridge, {})):
            try:
                verify_span_bridge_binding(bad_b, b3, bad_bind)
                raise AssertionError("swapped/empty bridge binding must be rejected")
            except ValueError:
                pass
        for bpath in (b3, b3_bridge):
            rep3 = subprocess.run(
                [sys.executable, str(BIN), "replay-span", "--bundle", str(bpath)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            assert rep3.returncode == 0 and "Equal (replayed, len < 2^63)" in rep3.stdout, (
                f"1-loop bridge replay failed ({bpath.name}): {rep3.stdout} {rep3.stderr}"
            )

            if bpath == b3:
                assert rep3.stdout.count("Equal (replayed") == 2 and "binding verified" in rep3.stdout
            else:
                assert "original one-loop" in rep3.stdout and "not verified" in rep3.stdout

        d3["verified_candidates"][0]["bridge_binding"]["span_bundle_digest"] = "wrong"
        (out3 / "result.json").write_text(json.dumps(d3), encoding="utf-8")
        bad = subprocess.run([sys.executable, str(BIN), "replay-span", "--bundle", str(b3)],
                             capture_output=True, text=True, env=env)
        assert bad.returncode != 0 and "digest mismatch" in bad.stderr

        # Soundness negative test: position-dependent 1-loop function MUST be rejected by bridge proof
        r_bug = subprocess.run(
            [
                sys.executable, str(BIN), "suggest-span", str(one_loop_hdr),
                "--fn", "buggy_pos_dep_scan", "--bytes", "16", "--max-verify", "1", "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bug.returncode == 2, f"position-dependent 1-loop must fail: rc={r_bug.returncode} out={r_bug.stdout}"
        d_bug = json.loads(r_bug.stdout)
        assert len(d_bug["verified_candidates"]) == 0 and len(d_bug["verifier_errors"]) >= 1

        # 7. O-UX-2: Unresolved symbol during probe link MUST surface symbol name and header extraction hint
        link_fail_c = tmp / "link_fail.c"
        link_fail_c.write_text(
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "extern bool external_tu_helper(uint8_t b);\n"
            "static inline bool calls_ext_tu(const uint8_t *s, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) if (external_tu_helper(s[i])) return true;\n"
            "  return false;\n"
            "}\n",
            encoding="utf-8",
        )
        r_lf = subprocess.run(
            [sys.executable, str(BIN), "suggest-span", str(link_fail_c), "--fn", "calls_ext_tu", "--bytes", "16"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_lf.returncode != 0
        assert "external_tu_helper" in r_lf.stderr and "self-contained header" in r_lf.stderr, (
            f"link error diagnostic missing symbol/hint: {r_lf.stderr}"
        )

    print(
        "PASS test_span_phase2: G3 mul-shift/affine synth, 2-loop & 1-loop bridged arbitrary-length early-exit loops "
        "proved for all len < 2^63 + solver-free replay + soundness & link diagnostic checks"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
