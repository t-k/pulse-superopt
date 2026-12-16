#!/usr/bin/env python3
"""Tests for v0.4 Carbon-proposed features and Must-Fix regressions:
1. Carbon Must-Fix regressions (n_bytes + 64B bench, multi-.c build, ne0/eq0 use-site, x86 CPU table)
2. Pure SSE2 16B & AVX2 32B output-buffer transforms on x86-64-v3 (avx512_insns == 0)
3. Proved multi-ISA dynamic dispatch (`pulse-opt multiversion --cpus x86-64,x86-64-v3,znver5`)
4. Conditional K2 rewrite rule firing inside `pulse-opt egraph --precond`
5. TMT-C equivalent-mutant prover & non-equivalent classifier (`pulse-opt prove-mutant`)
"""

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
from pulse_opt.toolchain import arch_for_cpu, load_toolchain  # noqa: E402

MULTI_A_C = """\
#include <stdint.h>
static uint32_t scan_a(const uint8_t *restrict buf) {
  for (int i = 0; i < 16; i++) if (buf[i] >= 0x80U) return 1U;
  return 0U;
}
uint32_t call_a(const uint8_t *p) { return scan_a(p); }
"""

MULTI_B_C = """\
#include <stdint.h>
#include <stdio.h>
extern uint32_t call_a(const uint8_t *p);
static uint32_t scan_b(const uint8_t *buf) {
  for (int i = 0; i < 16; i++) if (buf[i] < 0x20U) return 1U;
  return 0U;
}
int main(void) {
  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};
  uint8_t non_ascii[16] = {'a',0xC3,'c','d','e','f','g','h','i','j','k','l','m','n','o','p'};
  uint8_t ctrl[16] = {'a',0x07,'c','d','e','f','g','h','i','j','k','l','m','n','o','p'};
  if (call_a(clean) != 0U || call_a(non_ascii) != 1U) return 1;
  if (scan_b(clean) != 0U || scan_b(ctrl) != 1U) return 2;
  printf("MULTI_TU_OK\\n");
  return 0;
}
"""

XFORM_H = """\
#include <stdint.h>
static inline void scalar_tolower16(const uint8_t *in, uint8_t *out) {
  for (int i = 0; i < 16; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32U) : c;
  }
}
static inline void scalar_tolower32(const uint8_t *in, uint8_t *out) {
  for (int i = 0; i < 32; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32U) : c;
  }
}
"""

MUTANT_C = """\
#include <stdint.h>
uint32_t orig_or(uint32_t x, uint32_t y) { return (x & y) + (x ^ y); }
uint32_t equiv_or(uint32_t x, uint32_t y) { return x | y; }
uint32_t bad_xor(uint32_t x, uint32_t y) { return x ^ y; }
"""


def main() -> int:
    tc_m5 = load_toolchain(cpu_override="apple-m5")
    tc_x86 = load_toolchain(cpu_override="x86-64-v3")
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    # 1. Carbon MF-4: x86 CPU table alignment
    for cpu in ("haswell", "broadwell", "icelake-server", "skylake-avx512", "znver1", "znver2", "znver5"):
        assert arch_for_cpu(cpu) == "x86_64", f"arch_for_cpu({cpu!r}) wrong"

    with tempfile.TemporaryDirectory(prefix="popt-v04-") as tmp_str:
        tmp = Path(tmp_str)

        # 1b. Carbon MF-2 & SF-2: multi-.c build + `const uint8_t *restrict buf`
        a_c = tmp / "a.c"
        b_c = tmp / "b.c"
        a_c.write_text(MULTI_A_C, encoding="utf-8")
        b_c.write_text(MULTI_B_C, encoding="utf-8")
        exe = tmp / "multi_app"
        r_m = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--budget", "25s", "--evidence", "user-asserted",
                "--target-fn", "scan_a", "--target-fn", "scan_b",
                "--cache-dir", str(tmp / "c_multi"), "--json",
                "--", *tc_m5.clang_base_flags(), str(a_c), str(b_c), "-o", str(exe),
            ],
            capture_output=True, text=True, check=True,
        )
        dm = json.loads(r_m.stdout)
        assert dm["compiler_rc"] == 0 and "MULTI_TU_OK" in subprocess.check_output([str(exe)], text=True)
        print("OK   mf2/multi_tu      : 2-file C build + restrict param patched & linked cleanly")

        # 1c. Carbon MF-1 & MF-3: 64B suggest writes n_bytes=64 & ne0 use-site works
        w64_h = tmp / "w64.h"
        w64_h.write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t scan64(const uint8_t *p) { for (int i=0;i<64;i++) if (p[i]>=0x80U) return 1U; return 0U; }\n",
            encoding="utf-8",
        )
        out64 = tmp / "out64"
        r64 = subprocess.run(
            [
                sys.executable, str(BIN), "suggest", str(w64_h),
                "--fn", "scan64", "--bytes", "64", "--use-site", "ne0",
                "--evidence", "user-asserted", "--cpu", "apple-m5", "--out", str(out64), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d64 = json.loads(r64.stdout)
        assert d64["n_bytes"] == 64 and d64["verified_candidates"], f"64B ne0 suggest failed: {d64}"
        r_b64 = subprocess.run(
            [sys.executable, str(BIN), "bench", str(out64), "--blocks", "15", "--len", "256", "--json"],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(r_b64.stdout)["candidates"], "64B bench failed"
        print("OK   mf1_mf3/64b_ne0   : n_bytes=64 + ne0 use-site + 64B bench end-to-end passed")

        # 2. Pure SSE2 16B & AVX2 32B output-buffer transforms on x86-64-v3 (avx512=0)
        xf_h = tmp / "xform.h"
        xf_h.write_text(XFORM_H, encoding="utf-8")
        for fn, wb, expect_tag in (("scalar_tolower16", 16, "sse2_xmm16"), ("scalar_tolower32", 32, "avx2_ymm32")):
            r_xf = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest-transform", str(xf_h),
                    "--fn", fn, "--bytes", str(wb), "--cpu", "x86-64-v3", "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            d_xf = json.loads(r_xf.stdout)
            assert d_xf["verified_candidates"], f"x86-64-v3 transform failed for {fn}: {d_xf}"
            w0 = d_xf["verified_candidates"][0]
            assert expect_tag in w0["name"] and w0["features"]["avx512_insns"] == 0
            print(f"OK   xform/{fn:16s}: {w0['name']} avx512=0 insns={d_xf['lhs_features']['insn_count']}->{w0['features']['insn_count']} [Equal (replayed)]")

        # 3. Proved multi-ISA dynamic dispatch (`pulse-opt multiversion`)
        mv_out = tmp / "mv_out"
        r_mv = subprocess.run(
            [
                sys.executable, str(BIN), "multiversion",
                str(REPO / "test" / "fixtures" / "portable_scalar16.h"),
                "--fn", "portable_any_json_special16",
                "--cpus", "x86-64,x86-64-v3,znver5",
                "--evidence", "user-asserted",
                "--out", str(mv_out), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_mv = json.loads(r_mv.stdout)
        clones_by_cpu = {c["cpu"]: c for c in d_mv["verified_clones"]}
        assert set(clones_by_cpu.keys()) == {"x86-64", "x86-64-v3", "znver5"}, f"missing clones: {clones_by_cpu}"
        assert clones_by_cpu["x86-64"]["avx512_insns"] == 0
        assert clones_by_cpu["x86-64-v3"]["avx512_insns"] == 0
        assert clones_by_cpu["znver5"]["avx512_insns"] > 0
        mv_hdr = Path(d_mv["dispatch_header"])
        assert mv_hdr.is_file()
        # Syntax-check generated multi-version dispatcher header under x86-64 clang
        chk_c = tmp / "check_mv.c"
        chk_c.write_text(f'#include "{mv_hdr}"\nuint32_t entry(const uint8_t *p) {{ return portable_any_json_special16_dispatch(p); }}\n', encoding="utf-8")
        subprocess.run(tc_x86.clang_base_flags() + ["-fsyntax-only", str(chk_c)], check=True)
        # 3b. multiversion MUST fail closed when no unguarded baseline clone (e.g. x86-64) is proved
        r_mv_bad = subprocess.run(
            [
                sys.executable, str(BIN), "multiversion",
                str(REPO / "test" / "fixtures" / "portable_scalar16.h"),
                "--fn", "portable_any_json_special16",
                "--cpus", "x86-64-v3", "--evidence", "user-asserted", "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_mv_bad.returncode == 4 and "baseline" in r_mv_bad.stderr.lower()
        print("OK   multiversion      : x86-64 + x86-64-v3 (avx512=0) + znver5 (avx512>0) proved, baseline-missing rejected")

        # 4. Conditional K2 rule firing inside `egraph --precond`
        k2_p = tmp / "k2_cond.json"
        subprocess.run(
            [
                sys.executable, str(BIN), "k2-prove-rule",
                "--lhs", "(x & 255)", "--rhs", "x", "--params", "x", "--width", "32",
                "--precond", "x <= 255", "--store", str(k2_p), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        r_eg_no = subprocess.run(
            [sys.executable, str(BIN), "egraph", "--expr", "(x & 255)", "--width", "32", "--k2-store", str(k2_p), "--json"],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(r_eg_no.stdout)["k2_rules_applied"] == 0
        r_eg_yes = subprocess.run(
            [
                sys.executable, str(BIN), "egraph", "--expr", "(x & 255)", "--width", "32",
                "--k2-store", str(k2_p), "--precond", "x <= 255", "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_eg_yes = json.loads(r_eg_yes.stdout)
        assert d_eg_yes["verified"] is True and d_eg_yes["k2_rules_applied"] >= 1 and d_eg_yes["rhs_c"].strip("()") == "x"
        # Compound subexpression `((x + 1) & 255)` MUST NOT bind `x <= 255` onto `x + 1`
        r_eg_cmp = subprocess.run(
            [
                sys.executable, str(BIN), "egraph", "--expr", "((x + 1) & 255)", "--width", "32",
                "--k2-store", str(k2_p), "--precond", "x <= 255", "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(r_eg_cmp.stdout)["k2_rules_applied"] == 0
        print("OK   egraph/precond_k2 : conditional K2 rule fires ONLY on identity var match under --precond")

        # 5. TMT-C `prove-mutant` (equivalent + non_equivalent)
        mut_c = tmp / "mut.c"
        mut_c.write_text(MUTANT_C, encoding="utf-8")
        eq_bnd = tmp / "eq_mutant_bundle"
        r_eq = subprocess.run(
            [
                sys.executable, str(BIN), "prove-mutant",
                "--orig", str(mut_c), "orig_or", "--mutant", str(mut_c), "equiv_or",
                "--out", str(eq_bnd), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_eq = json.loads(r_eq.stdout)
        assert d_eq["classification"] == "equivalent" and d_eq["bundle_digest"]
        r_eq_rep = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", str(eq_bnd)],
            capture_output=True, text=True, env=env_nosolver, check=False,
        )
        assert r_eq_rep.returncode == 0 and "Equal (replayed)" in r_eq_rep.stdout

        r_neq = subprocess.run(
            [
                sys.executable, str(BIN), "prove-mutant",
                "--orig", str(mut_c), "orig_or", "--mutant", str(mut_c), "bad_xor",
                "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_neq = json.loads(r_neq.stdout)
        assert d_neq["classification"] == "non_equivalent", f"bad_xor should be non_equivalent: {d_neq}"
        print("OK   prove-mutant      : equivalent mutant F* LRAT proved+replayed & non_equivalent mutant classified")

    print("PASS test_v04_carbon_features: all Carbon Must-Fix + SSE2/AVX2 transforms + multiversion + precond E-Graph + prove-mutant verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
