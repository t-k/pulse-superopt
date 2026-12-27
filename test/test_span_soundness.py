#!/usr/bin/env python3
"""Soundness regression tests for span commands and original-LHS IR proof binding.

Covers:
1. `len == 40` counterexample on `suggest-span-index` must NOT print VERIFIED or exit 0.
2. `len == 40` counterexample on `suggest-span-transform` must NOT print VERIFIED or exit 0.
3. Byte-pair divergence at `len == W` (undetectable by 1-byte probes) MUST be rejected by
   `suggest-span-index` because the original function's IR is proved directly as LHS.
4. Upper-32-bit return divergence at `len == W` MUST be rejected by `suggest-span-index`
   (no `uint32_t` truncation in LHS/RHS wrapper).
5. `suggest-span-transform` 2W separability counterexample MUST NOT leave a rejected patch
   file behind in the output directory.
6. Block-only span commands (`suggest-span-index`, `suggest-span-transform`, `suggest-span-count`)
   MUST print `BLOCK-ONLY`, return exit code 3, set `full_length_verified=False`, and keep
   `verified_candidates=[]` while placing block-proved candidates in `block_verified_candidates`.
7. `verify_original_lhs_binding` rejects tampered / mismatched LHS IR bundles.
8. Full-length `suggest-span` (inductive span-checker) still prints `VERIFIED` and exits 0.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BIN = ROOT / "bin" / "pulse-opt"

LEN40_INDEX_H = """#include <stddef.h>
#include <stdint.h>
static inline size_t index_len40_bug(const uint8_t *p, size_t len) {
  if (len == 40U) return 7U;
  for (size_t i = 0; i < len; i++) {
    if (p[i] == '"') return i;
  }
  return len;
}
"""

LEN40_TRANSFORM_H = """#if __INCLUDE_LEVEL__ != 1
#error wrong transform include level
#endif
#include <stddef.h>
#include <stdint.h>
static inline void xform_len40_bug(const uint8_t *in, uint8_t *out, size_t len) {
  for (size_t i = 0; i < len; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32U) : c;
  }
  if (len == 40U) {
    out[0] = 7U;
  }
}
"""

PAIR_DIVERGE_W16_H = """#include <stddef.h>
#include <stdint.h>
/* Matches 1-byte probe and single-hit multi-length probe, but diverges when p[0]=='X' && p[1]=='Y' at len==16. */
static inline size_t index_pair_diverge16(const uint8_t *p, size_t len) {
  if (len == 16U && p[0] == 'X' && p[1] == 'Y') return 5U;
  for (size_t i = 0; i < len; i++) {
    if (p[i] == '"') return i;
  }
  return len;
}
"""

UPPER32_DIVERGE_W16_H = """#include <stddef.h>
#include <stdint.h>
/* Diverges only in upper 32 bits of size_t when p[0]=='Z' && p[1]=='Q' at len==16. */
static inline size_t index_upper32_diverge16(const uint8_t *p, size_t len) {
  if (len == 16U && p[0] == 'Z' && p[1] == 'Q') return ((size_t)1U << 32) | 16U;
  for (size_t i = 0; i < len; i++) {
    if (p[i] == '"') return i;
  }
  return len;
}
"""

SEP2W_FAIL_XFORM_H = """#include <stddef.h>
#include <stdint.h>
/* Matches tolower at len=16, fails 2-block separability at len=32 when in[0]=='A' && in[16]=='B'. */
static inline void xform_sep2w_fail(const uint8_t *in, uint8_t *out, size_t len) {
  for (size_t i = 0; i < len; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32U) : c;
  }
  if (len == 32U && in[0] == 'A' && in[16] == 'B') {
    out[0] = 99U;
  }
}
"""

CLEAN_SPAN_H = """#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
static inline bool clean_is_ascii(const uint8_t *p, size_t len) {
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
static inline size_t clean_find_quote(const uint8_t *p, size_t len) {
  for (size_t i = 0; i < len; i++) {
    if (p[i] == '"') return i;
  }
  return len;
}
static inline void clean_tolower(const uint8_t *in, uint8_t *out, size_t len) {
  for (size_t i = 0; i < len; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32U) : c;
  }
}
static inline size_t clean_count_hi(const uint8_t *p, size_t len) {
  size_t c = 0;
  for (size_t i = 0; i < len; i++) {
    if (p[i] >= 0x80U) c++;
  }
  return c;
}
"""


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(BIN), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_proof_inputs() -> None:
    import hashlib
    from pulse_opt.build_driver import _check_proof_bundle
    from pulse_opt.mutant_prove import _signature
    from pulse_opt.toolchain import load_toolchain
    from unittest import TestCase

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, b = root / "lhs.ll", root / "rhs.ll"
        manifest = dict(schema="pequiv-bundle-v1", fn_a="f", fn_b="g", bytes=16, footprint="window",
                        out_param=1, out_bytes=16, out_init="poison")
        for side, path in zip("ab", (a, b)):
            path.write_text(side)
            (root / f"{side}.ll").write_text(side)
            manifest[f"{side}_ll_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

        def check(**updates):
            (root / "manifest.json").write_text(json.dumps(manifest | updates))
            _check_proof_bundle(root, a, b, "f", "g", 16, "window", 1, 16, "poison")

        check()
        for key in manifest:
            with TestCase().assertRaises(ValueError):
                check(**{key: True})
        (root / "b.ll").write_text("changed")
        with TestCase().assertRaises(ValueError):
            check()

    def signature(field, param="struct P *p"):
        tree = json.loads(subprocess.check_output(
            [*load_toolchain().clang_host_flags(), "-x", "c", "-Xclang", "-ast-dump=json", "-fsyntax-only", "-"],
            input=f"typedef int *T; struct P {{ {field} x; }}; int f({param}) {{ return 0; }}", text=True))
        return _signature(tree, tree["inner"][-1])

    assert signature("int", "const T *p") is None
    assert signature("const T *") is None
    assert signature("int") is not None
    assert signature("int") != signature("long")


def main() -> int:
    test_proof_inputs()
    from pulse_opt.assurance import EXIT_BLOCK_ONLY, verify_original_lhs_binding

    with tempfile.TemporaryDirectory(prefix="popt-span-sound-") as td:
        tmp = Path(td)

        from pulse_opt.span_opt import _emit_span_ll
        from pulse_opt.toolchain import load_toolchain
        from unittest import TestCase

        tc = load_toolchain()
        from pulse_opt.span_opt import _CSource

        root = tmp.resolve()
        from unittest.mock import patch
        from pulse_opt import span_opt

        candidate_src = root / "clean.h"
        candidate_src.write_text(CLEAN_SPAN_H)
        dest = root / "old"
        dest.mkdir()
        protected = dest / "candidate_only.h"
        protected.write_text("/* keep */")
        with patch.object(span_opt, "build_span_candidate_c", return_value=f'#include "{protected}"\n'):
            with TestCase().assertRaisesRegex(ValueError, "overlap"):
                span_opt.suggest_span_loop(candidate_src, "clean_is_ascii", tc, dest, force=True)
        assert protected.read_text() == "/* keep */"
        (dest / "arm_neon.h").touch()
        with TestCase().assertRaisesRegex(ValueError, "shadows"):
            _CSource(candidate_src, root, tc, [dest], None)
        header = root / "short.h"
        dep = root / "dep.h"
        src = root / "scan.c"
        src.write_text('#include "outer.h"')
        (root / "outer.h").write_text('#include "dep.h"')
        for macro in ("__INCLUDE_LEVEL__", "__BASE_FILE__", "__FILE__", "__TIME__", "__TIMESTAMP__"):
            dep.write_text(f"#define MODE {macro}")
            work = root / macro
            work.mkdir()
            with TestCase().assertRaisesRegex(ValueError, macro):
                _CSource(src, work, tc, None, None)
        dep.write_text("#define veorq_u8 vorrq_u8")
        macro_work = root / "simd"
        macro_work.mkdir()
        shadowed = _CSource(src, macro_work, tc, None, None)
        with TestCase().assertRaisesRegex(ValueError, "veorq_u8"):
            shadowed.check_candidate_macros(tc, "return veorq_u8(a, b);")
        dep.write_text("#define N 1")
        for i, macro in enumerate(("__FILE__", "__BASE_FILE__", "CAT(__BASE_,FILE__)", "CAT(__FI,LE__)", "CAT(__TI,ME__)")):
            work = root / f"macro{i}"
            work.mkdir()
            header.write_text(f"#define CAT(a,b) a##b\nconst char *path = {macro};")
            with TestCase().assertRaisesRegex(ValueError, "macro|context"):
                _CSource(header, work, tc, None, None)
        header.write_text('#include "dep.h"\n_Static_assert(N == 1, "wrong snapshot");')
        import os
        os.utime(header, (1000000000, 1000000000))
        snap = _CSource(header, root, tc, None, root / "pub")
        assert snap.frozen.stat().st_mtime_ns == header.stat().st_mtime_ns
        dep.write_text("#define N 2")
        subprocess.run(tc.clang_host_flags() + snap.flags + ["-include", str(snap.path), "-x", "c", "-fsyntax-only", "/dev/null"], check=True)
        dep.write_text("#define N 1")
        snap.check()
        dep.write_text("#define N 2")
        with TestCase().assertRaisesRegex(RuntimeError, "changed"):
            snap.check()
        for kind in ("index", "count"):
            for ret, value in (("unsigned __int128", "((unsigned __int128)1 << 96) + n"), ("double", "n")):
                header = tmp / "wide.h"
                header.write_text(CLEAN_SPAN_H + f"\n{ret} bad(const uint8_t *p, size_t n) {{ return {value}; }}\n")
                result = _run_cli(["suggest-span-" + kind, str(header), "--fn", "bad", "--bytes", "16"])
                assert result.returncode == 4 and "size_t return" in result.stderr, result

        for macro in (
            "pequiv_entry(P,N) replacement(P,N)", "p other", "n other", "bool int",
            "main fake", "pulse_opt_target fake", "in other", "out other", "len other",
        ):
            header = tmp / "macro.h"
            header.write_text("#include <stdint.h>\n#include <stddef.h>\n"
                              "static inline _Bool f(const uint8_t *p, size_t n) { return n != 0; }\n"
                              f"#define {macro}\n")
            with TestCase().assertRaisesRegex(ValueError, "macro interferes"):
                _emit_span_ll(header, "f", tmp / "macro.ll", tc)

        # 1. len==40 counterexample on suggest-span-index: MUST NOT print VERIFIED, MUST NOT exit 0
        f_idx40 = tmp / "idx40.h"
        f_idx40.write_text("#if __has_include(<orig_blk.h>)\n#error leaked adapter\n#endif\n" + LEN40_INDEX_H, encoding="utf-8")
        r1 = _run_cli(["suggest-span-index", str(f_idx40), "--fn", "index_len40_bug", "--bytes", "16"])
        assert r1.returncode == EXIT_BLOCK_ONLY, f"expected rc={EXIT_BLOCK_ONLY}, got {r1.returncode}: {r1.stdout}{r1.stderr}"
        assert "VERIFIED" not in r1.stdout, f"false VERIFIED printed for len==40 index bug:\n{r1.stdout}"
        assert "BLOCK-ONLY" in r1.stdout, f"expected BLOCK-ONLY in output:\n{r1.stdout}"

        r1j = _run_cli(["suggest-span-index", str(f_idx40), "--fn", "index_len40_bug", "--bytes", "16", "--json"])
        assert r1j.returncode == EXIT_BLOCK_ONLY, f"expected json rc={EXIT_BLOCK_ONLY}, got {r1j.returncode}"
        d1 = json.loads(r1j.stdout)
        assert d1["verdict"] == "BLOCK-ONLY", d1
        assert d1["full_length_verified"] is False, d1
        assert d1["verified_candidates"] == [], f"verified_candidates must be empty for BLOCK-ONLY: {d1}"
        assert len(d1["block_verified_candidates"]) >= 1, d1
        assert d1["lhs_origin"] == "original_function", d1
        print("OK   span-index/len40      : BLOCK-ONLY (rc=3), verified_candidates=[], no false VERIFIED")

        # 2. len==40 counterexample on suggest-span-transform: MUST NOT print VERIFIED, MUST NOT exit 0
        f_xf40 = tmp / "xf40.h"
        other = tmp / "other"
        other.mkdir()
        # Also collide with the temporary adapter name injected by compile_kernel.
        f_xf40.write_text("#if __has_include(<blk_wrap.h>)\n#error leaked adapter\n#endif\n" + LEN40_TRANSFORM_H)
        hidden = _run_cli(["suggest-span-transform", str(f_xf40), "--fn", "xform_len40_bug", "--bytes", "16"])
        assert hidden.returncode == EXIT_BLOCK_ONLY, hidden
        (tmp / "config.h").write_text("#error wrong include order\n")
        (tmp / "blk_wrap.h").write_text("#error leaked source directory\n")
        (other / "blk_wrap.h").write_text("/* Explicit include directory. */\n")
        (other / "sub").mkdir()
        (other / "sub/config.h").write_text("#include \"blk_wrap.h\"\n")
        f_xf40.write_text("#include <sub/config.h>\n" + LEN40_TRANSFORM_H, encoding="utf-8")
        r2 = _run_cli(["suggest-span-transform", str(f_xf40), "--fn", "xform_len40_bug", "-I", str(other), "--bytes", "16"])
        assert r2.returncode == EXIT_BLOCK_ONLY, f"expected rc={EXIT_BLOCK_ONLY}, got {r2.returncode}: {r2.stdout}{r2.stderr}"
        assert "VERIFIED" not in r2.stdout, f"false VERIFIED printed for len==40 transform bug:\n{r2.stdout}"
        assert "BLOCK-ONLY" in r2.stdout, f"expected BLOCK-ONLY in output:\n{r2.stdout}"

        transform_args = ["suggest-span-transform", str(f_xf40), "--fn", "xform_len40_bug", "-I", str(other), "--bytes", "16", "--json"]
        for name in ("arm_neon.h", "immintrin.h"):
            shadow = other / name
            shadow.write_text("#error shadowed SIMD header")
            rejected = _run_cli(transform_args)
            assert rejected.returncode == 4 and "shadows" in rejected.stderr, rejected
            shadow.unlink()
        r2j = _run_cli(transform_args)
        assert r2j.returncode == EXIT_BLOCK_ONLY
        d2 = json.loads(r2j.stdout)
        assert d2["verdict"] == "BLOCK-ONLY", d2
        assert d2["full_length_verified"] is False, d2
        assert d2["verified_candidates"] == [], d2
        assert len(d2["block_verified_candidates"]) >= 1, d2
        import hashlib
        for candidate in d2["block_verified_candidates"]:
            binding = candidate["lhs_binding"]
            assert binding["fn"] == "xform_len40_bug"
            assert binding["source_path"] == str(f_xf40.resolve())
            assert binding["source_sha256"] == hashlib.sha256(f_xf40.read_bytes()).hexdigest()
        print("OK   span-transform/len40  : BLOCK-ONLY (rc=3), verified_candidates=[], no false VERIFIED")

        # 3. Byte-pair divergence at len==16 MUST be rejected by original-LHS proof in suggest-span-index
        f_pair = tmp / "pair16.h"
        f_pair.write_text(PAIR_DIVERGE_W16_H, encoding="utf-8")
        r3 = _run_cli(["suggest-span-index", str(f_pair), "--fn", "index_pair_diverge16", "--bytes", "16", "--json"])
        assert r3.returncode == 2, f"expected rc=2 (UNPROVED) for len==16 pair divergence, got {r3.returncode}: {r3.stdout}{r3.stderr}"
        d3 = json.loads(r3.stdout)
        assert d3["block_verified_candidates"] == [] and d3["verified_candidates"] == [], d3
        print("OK   span-index/pair16     : rejected by original-function LHS F* LRAT proof (rc=2)")

        # 4. Upper-32-bit return divergence at len==16 MUST be rejected (size_t wrapper, no uint32_t truncation)
        f_u32 = tmp / "u32_16.h"
        f_u32.write_text(UPPER32_DIVERGE_W16_H, encoding="utf-8")
        r4 = _run_cli(["suggest-span-index", str(f_u32), "--fn", "index_upper32_diverge16", "--bytes", "16", "--json"])
        assert r4.returncode == 2, f"expected rc=2 (UNPROVED) for upper-32-bit divergence, got {r4.returncode}: {r4.stdout}{r4.stderr}"
        d4 = json.loads(r4.stdout)
        assert d4["block_verified_candidates"] == [] and d4["verified_candidates"] == [], d4
        print("OK   span-index/upper32    : rejected (full size_t return verified, rc=2)")

        # 5. 2W separability counterexample in suggest-span-transform MUST NOT leak patch files
        f_sep = tmp / "sep2w.h"
        f_sep.write_text(SEP2W_FAIL_XFORM_H, encoding="utf-8")
        out_sep = tmp / "out_sep2w"
        r5 = _run_cli(["suggest-span-transform", str(f_sep), "--fn", "xform_sep2w_fail", "--bytes", "16", "--out", str(out_sep), "--json"])
        assert r5.returncode == 2, f"expected rc=2 for 2W separability counterexample, got {r5.returncode}: {r5.stdout}{r5.stderr}"
        d5 = json.loads(r5.stdout)
        assert d5["block_verified_candidates"] == [] and d5["verified_candidates"] == [], d5
        leaked = list(out_sep.glob("span_transform_*.h")) if out_sep.exists() else []
        assert not leaked, f"rejected 2W counterexample leaked patch files: {leaked}"
        assert not (out_sep / "block_proof").exists(), "rejected 2W counterexample leaked block_proof dir"
        assert d5["assumption_notice"].startswith("UNPROVED"), d5["assumption_notice"]
        print("OK   span-transform/sep2w  : rejected with zero leaked patch/bundle files (rc=2)")

        # 6. Clean span-count also returns BLOCK-ONLY (rc=3) and verified_candidates=[]
        f_clean = tmp / "clean.h"
        bad = tmp / "redirect.h"
        for kind in ("index", "transform", "count"):
            bad.write_text(CLEAN_SPAN_H + "\n#define bad clean_find_quote\n")
            result = _run_cli(["suggest-span-" + kind, str(bad), "--fn", "bad", "--bytes", "16"])
            assert result.returncode == 4 and "defined as a macro" in result.stderr, result
            signature = "void bad(const uint8_t *p, uint8_t *q, size_t n)" if kind == "transform" else "size_t bad(const uint8_t *p, size_t n)"
            body = "{}" if kind == "transform" else "{ return n; }"
            bad.write_text(CLEAN_SPAN_H + f'\n{signature} __asm__("other");\n{signature} {body}\n')
            result = _run_cli(["suggest-span-" + kind, str(bad), "--fn", "bad", "--bytes", "16"])
            assert result.returncode == 4 and "directly call" in result.stderr, result
        bad.write_text(CLEAN_SPAN_H + "\nint bad(const uint8_t *p, uint8_t *q, size_t n) { return 1; }\n")
        result = _run_cli(["suggest-span-transform", str(bad), "--fn", "bad", "--bytes", "16"])
        assert result.returncode == 4 and "void return" in result.stderr, result
        f_clean.write_text("#if __INCLUDE_LEVEL__ != 1\n#error wrong level\n#endif\n" + CLEAN_SPAN_H, encoding="utf-8")
        r6 = _run_cli(["suggest-span-count", str(f_clean), "--fn", "clean_count_hi", "--bytes", "16", "--json"])
        assert r6.returncode == EXIT_BLOCK_ONLY, f"expected rc={EXIT_BLOCK_ONLY}, got {r6.returncode}: {r6.stdout}{r6.stderr}"
        d6 = json.loads(r6.stdout)
        assert d6["verdict"] == "BLOCK-ONLY" and d6["full_length_verified"] is False
        assert d6["verified_candidates"] == [] and len(d6["block_verified_candidates"]) >= 1
        print("OK   span-count/clean      : BLOCK-ONLY (rc=3), verified_candidates=[]")

        # 7. verify_original_lhs_binding rejects tampered a.ll
        out_idx = tmp / "out_idx_clean"
        r7 = _run_cli(["suggest-span-index", str(f_clean), "--fn", "clean_find_quote", "--bytes", "16", "--out", str(out_idx), "--json"])
        assert r7.returncode == EXIT_BLOCK_ONLY, f"expected rc={EXIT_BLOCK_ONLY}, got {r7.returncode}"
        d7 = json.loads(r7.stdout)
        bdir = Path(d7["block_verified_candidates"][0]["bundle_dir"])
        fake_ll = tmp / "fake.ll"
        fake_ll.write_text("; synthetic ref_first_pos\n", encoding="utf-8")
        try:
            verify_original_lhs_binding(bdir, fake_ll, role="a", fn_name="clean_find_quote")
            raise AssertionError("verify_original_lhs_binding must reject mismatched LHS IR")
        except ValueError as exc:
            assert "mismatch" in str(exc).lower(), exc

        # 7b. Tampered manifest.json a_ll_sha256 MUST be rejected even if a.ll matches
        import shutil as _sh
        tampered_bdir = tmp / "tampered_bundle"
        _sh.copytree(bdir, tampered_bdir)
        m_path = tampered_bdir / "manifest.json"
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["a_ll_sha256"] = "0" * 64
        m_path.write_text(json.dumps(m_data), encoding="utf-8")
        try:
            verify_original_lhs_binding(tampered_bdir, tampered_bdir / "a.ll", role="a", fn_name="clean_find_quote")
            raise AssertionError("verify_original_lhs_binding must reject tampered manifest a_ll_sha256")
        except ValueError as exc:
            assert "manifest" in str(exc).lower(), exc

        # 7c. Missing manifest.json MUST fail closed
        m_path.unlink()
        try:
            verify_original_lhs_binding(tampered_bdir, tampered_bdir / "a.ll", role="a", fn_name="clean_find_quote")
            raise AssertionError("verify_original_lhs_binding must reject missing manifest.json")
        except ValueError as exc:
            assert "manifest" in str(exc).lower(), exc
        print("OK   lhs-binding/tamper    : verify_original_lhs_binding rejects mismatched LHS IR, manifest tamper, and missing manifest")

        # 8. Full-contract `suggest` still returns VERIFIED, rc=0, and verified original-LHS binding
        f_blk = tmp / "clean_blk16.h"
        f_blk.write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t clean_any_non_ascii16(const uint8_t *p) {\n"
            "  for (int i = 0; i < 16; i++) if (p[i] >= 0x80U) return 1U;\n"
            "  return 0U;\n"
            "}\n",
            encoding="utf-8",
        )
        r8 = _run_cli(["suggest", str(f_blk), "--fn", "clean_any_non_ascii16", "--evidence", "user-asserted", "--max-verify", "1"])
        assert r8.returncode == 0, f"suggest failed: {r8.stdout}{r8.stderr}"
        assert "VERIFIED" in r8.stdout, f"expected VERIFIED from full-contract suggest:\n{r8.stdout}"
        r8j = _run_cli(["suggest", str(f_blk), "--fn", "clean_any_non_ascii16", "--evidence", "user-asserted", "--max-verify", "1", "--json"])
        assert r8j.returncode == 0
        d8 = json.loads(r8j.stdout)
        assert d8["verified_candidates"] and d8["verified_candidates"][0]["lhs_origin"] == "original_function"
        assert d8["verified_candidates"][0]["lhs_binding"]["verified_binding"] is True
        print("OK   suggest/full          : full-contract proof still VERIFIED (rc=0, original-LHS bound)")

    print("PASS test_span_soundness: all span soundness and LHS-binding checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
