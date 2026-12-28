#!/usr/bin/env python3
"""Tests for Carbon Part 2 features:
1. 32B/64B first_pos & `suggest-span-index` (ARM64 32B, x86-64-v3 AVX2 32B, Zen 5 AVX-512 64B + exhaustive length check)
2. `suggest-span-transform` (arbitrary-length tolower with F* LRAT `--out-bytes` block proof + boundary length check)
3. `ternlog` (SHA-256 Ch=0xCA & Maj=0xE8 -> Zen 5 vpternlogd imm8 + F* LRAT-proved NEON vbsl)
4. `narrow-div` (x / 10 => (x * 52429) >> 19 under x <= 65535, F* LRAT proved + replayed)
5. PGS x PulseSuperopt chained certificate (`build --evidence pal-derived --emit-pgs-derived-cert`)
6. PMU-feedback K2 rule store (`perf_record.json` ingestion & WIN-prioritized ranking)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"

sys.path.insert(0, str(REPO))
from pulse_opt.k2_store import instantiate_k2_candidates, learn_rules_from_result, load_k2_store  # noqa: E402
from pulse_opt.toolchain import load_toolchain  # noqa: E402

SPAN_IDX_XF_H = """\
#include <stddef.h>
#include <stdint.h>

static inline size_t scalar_find_quote(const uint8_t *p, size_t len) {
  for (size_t i = 0; i < len; i++) {
    if (p[i] == '"' || p[i] == '\\\\' || p[i] < 0x20U) return i;
  }
  return len;
}

static inline void scalar_tolower_span(const uint8_t *in, uint8_t *out, size_t len) {
  for (size_t i = 0; i < len; i++) {
    uint8_t c = in[i];
    out[i] = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32U) : c;
  }
}
"""

# Leave enough logical lines for the generated SWAR body before the
# driver restores the caller's line number.
PAL_C = """\
#include <stdint.h>
#include <string.h>
static uint32_t certified_ascii16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) {
    if (p[i] >= 0x80U) {
      return 1U;
    }
  }

  return 0U;
}
uint32_t entry_pal(const uint8_t *p) { return certified_ascii16(p); }
"""


def main() -> int:
    tc_m5 = load_toolchain(cpu_override="apple-m5")
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-v04-p2-") as tmp_str:
        tmp = Path(tmp_str)
        from types import SimpleNamespace
        from unittest import TestCase
        from pulse_opt.pgs_bridge import emit_pgs_derived_cert

        src, other, bundle = tmp / "input.c", tmp / "other.c", tmp / "bundle"
        bundle.mkdir()
        manifest = bundle / "manifest.json"
        alias = tmp / "alias"
        for item in (src, other, manifest):
            item.write_text("keep")
        os.link(manifest, alias)
        from typing import Any
        contracts: dict[tuple[str, str], Any] = {("input", "f"): SimpleNamespace(cert_path=tmp / "cert", source_path=src)}
        decisions = [dict(source_path=str(other), bundle_dir=str(bundle))]
        for output in (src, other, manifest, alias, bundle / "new"):
            with TestCase().assertRaises(ValueError):
                emit_pgs_derived_cert(output, contracts, decisions)
            assert not output.exists() or output.read_text() == "keep"
        hdr = tmp / "span_ops.h"
        hdr.write_text(SPAN_IDX_XF_H, encoding="utf-8")

        # 1. `suggest-span-index` across ARM64 32B, x86-64-v3 AVX2 32B (avx512=0), Zen 5 AVX-512 64B (avx512>0)
        for cpu, wb, expect_avx512 in (("apple-m5", 32, False), ("x86-64-v3", 32, False), ("znver5", 64, True)):
            out_si = tmp / f"si_{cpu}_{wb}"
            r_si = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest-span-index", str(hdr),
                    "--fn", "scalar_find_quote", "--bytes", str(wb), "--cpu", cpu,
                    "--out", str(out_si), "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            assert r_si.returncode == 3, f"expected BLOCK-ONLY rc=3 on {cpu}/{wb}, got {r_si.returncode}: {r_si.stdout}{r_si.stderr}"
            d_si = json.loads(r_si.stdout)
            assert d_si["verdict"] == "BLOCK-ONLY" and d_si["verified_candidates"] == []
            assert d_si["block_verified_candidates"], f"span-index failed on {cpu}/{wb}: {d_si}"
            w0 = d_si["block_verified_candidates"][0]
            if expect_avx512:
                assert w0["avx512_insns"] > 0
            else:
                assert w0["avx512_insns"] == 0
            r_rep = subprocess.run(
                [sys.executable, str(BIN), "replay", "--bundle", w0["bundle_dir"]],
                capture_output=True, text=True, env=env_nosolver, check=False,
            )
            assert r_rep.returncode == 0 and "Equal (replayed)" in r_rep.stdout
            print(f"OK   span-index ({cpu:9s}, {wb}B): {w0['name']} insns={w0['block_lhs_insns']}->{w0['block_rhs_insns']} avx512={w0['avx512_insns']}")

            if cpu == "apple-m5":
                # Runtime boundary check across len in {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65} and all hit positions
                chk_c = tmp / "chk_si.c"
                chk_exe = tmp / "chk_si"
                chk_c.write_text(
                    f'#include "{hdr}"\n#include "{w0["patch_file"]}"\n#include <string.h>\n'
                    "int main(void) {\n"
                    "  size_t lens[] = {0,1,15,16,17,31,32,33,63,64,65};\n"
                    "  uint8_t buf[80];\n"
                    "  for (size_t li = 0; li < sizeof(lens)/sizeof(lens[0]); li++) {\n"
                    "    size_t L = lens[li];\n"
                    "    memset(buf, 'a', sizeof(buf));\n"
                    "    if (scalar_find_quote(buf, L) != pulse_opt_span_index(buf, L)) return 1;\n"
                    "    for (size_t hp = 0; hp < L; hp++) {\n"
                    "      memset(buf, 'a', sizeof(buf));\n"
                    "      buf[hp] = '\"';\n"
                    "      if (scalar_find_quote(buf, L) != pulse_opt_span_index(buf, L)) return 2;\n"
                    "    }\n"
                    "  }\n"
                    "  return 0;\n"
                    "}\n",
                    encoding="utf-8",
                )
                subprocess.run(tc_m5.clang_host_flags() + [str(chk_c), "-o", str(chk_exe)], check=True)
                subprocess.run([str(chk_exe)], check=True)

        # 2. `suggest-span-transform` (M5 Max 16B NEON & Zen 5 64B AVX-512)
        for cpu, wb in (("apple-m5", 16), ("znver5", 64)):
            out_st = tmp / f"st_{cpu}_{wb}"
            r_st = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest-span-transform", str(hdr),
                    "--fn", "scalar_tolower_span", "--bytes", str(wb), "--cpu", cpu,
                    "--out", str(out_st), "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            assert r_st.returncode == 3, f"expected BLOCK-ONLY rc=3 on {cpu}/{wb}, got {r_st.returncode}: {r_st.stdout}{r_st.stderr}"
            d_st = json.loads(r_st.stdout)
            assert d_st["verdict"] == "BLOCK-ONLY" and d_st["verified_candidates"] == []
            assert d_st["block_verified_candidates"], f"span-transform failed on {cpu}/{wb}"
            w0 = d_st["block_verified_candidates"][0]
            print(f"OK   span-xform ({cpu:9s}, {wb}B): {w0['name']} [{w0['block_proof_verdict']}]")

        # 3. `ternlog`: SHA-256 Ch (0xCA) & Maj (0xE8)
        for name, expr, exp_imm8 in (
            ("Ch", "((a & b) ^ ((~a) & c))", 0xCA),
            ("Maj", "((a & b) ^ ((a & c) ^ (b & c)))", 0xE8),
        ):
            out_tl = tmp / f"tl_{name}"
            r_tl = subprocess.run(
                [
                    sys.executable, str(BIN), "ternlog",
                    "--expr", expr, "--params", "a,b,c", "--cpu", "apple-m5",
                    "--out", str(out_tl), "--json",
                ],
                capture_output=True, text=True, check=True,
            )
            d_tl = json.loads(r_tl.stdout)
            assert d_tl["imm8"] == exp_imm8 and d_tl["neon_proved"] is True, f"ternlog {name} failed: {d_tl}"
            r_rep = subprocess.run(
                [sys.executable, str(BIN), "replay", "--bundle", d_tl["bundle_dir"]],
                capture_output=True, text=True, env=env_nosolver, check=False,
            )
            assert r_rep.returncode == 0 and "Equal (replayed)" in r_rep.stdout
            print(f"OK   ternlog/{name:3s}       : imm8={d_tl['imm8_hex']} neon={d_tl['neon_template']} [Equal (replayed)]")

        # 4. `narrow-div`: x / 10 => (x * 52429) >> 19 under x <= 65535
        out_nd = tmp / "ndiv_10"
        r_nd = subprocess.run(
            [
                sys.executable, str(BIN), "narrow-div",
                "--divisor", "10", "--max-val", "65535", "--out", str(out_nd), "--json",
            ],
            capture_output=True, text=True, check=True,
        )
        d_nd = json.loads(r_nd.stdout)
        assert d_nd["multiplier"] == 52429 and d_nd["shift"] == 19
        r_rep_nd = subprocess.run(
            [sys.executable, str(BIN), "replay", "--bundle", d_nd["bundle_dir"]],
            capture_output=True, text=True, env=env_nosolver, check=False,
        )
        assert r_rep_nd.returncode == 0 and "Equal (replayed)" in r_rep_nd.stdout
        print(f"OK   narrow-div        : x / 10 => {d_nd['c_expr']} (x <= 65535) [Equal (replayed)]")

        # 5. PGS x PulseSuperopt chained certificate (`--emit-pgs-derived-cert`)
        from pulse_opt.build_driver import _parse_compiler_argv_ex, _preprocessed_source_hash
        pal_c = tmp / "pal.c"
        pal_c.write_text(PAL_C, encoding="utf-8")
        pal_cmd = [*tc_m5.clang_base_flags(), "-c", str(pal_c), "-o", str(tmp / "pal.o")]
        pal_parsed = _parse_compiler_argv_ex(pal_cmd)
        pal_pp_sha = _preprocessed_source_hash(pal_c, pal_parsed.include_dirs, pal_parsed.pp_flags, tc_m5, source_name=str(pal_c))
        assert pal_pp_sha is not None
        cert_p = tmp / "pal.cert.json"
        cert_p.write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "files": {
                        str(pal_c.resolve()): {
                            "sha256": hashlib.sha256(pal_c.read_bytes()).hexdigest(),
                            "abi_flags": pal_parsed.pp_flags,
                            "preprocessed_sha256": pal_pp_sha,
                            "functions": {
                                "certified_ascii16": {
                                    "status": "verified",
                                    "proven_classes": ["memory_safety", "bounds_ub"],
                                    "param_count": 1,
                                    "regions": [
                                        {"ptr_param": 0, "is_write": False, "len_kind": "const", "len_const": 16, "elem_size": 1, "align": 1}
                                    ],
                                    "scalar_preconds": [],
                                }
                            },
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        bridge_p = tmp / "derived_pgs.cert.json"
        r_br = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--budget", "25s", "--evidence", "pal-derived", "--pgs-cert", str(cert_p),
                "--emit-pgs-derived-cert", str(bridge_p),
                "--cache-dir", str(tmp / "c_br"), "--json",
                "--", *tc_m5.clang_base_flags(), "-c", str(pal_c), "-o", str(tmp / "pal.o"),
            ],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(r_br.stdout)["pgs_derived_functions"] == 1
        bdata = json.loads(bridge_p.read_text(encoding="utf-8"))
        assert bdata["schema"] == "popt-pgs-bridge-v1" and len(bdata["derived_functions"]) == 1
        assert bdata["derived_functions"][0]["chain_sha256"]
        unchecked = subprocess.run([*r_br.args[:3], "--no-validate-tu", *r_br.args[3:]],
                                   capture_output=True, text=True, check=True)
        unchecked_report = json.loads(unchecked.stdout)
        assert unchecked_report["decisions"][0]["status"] == "cache_hit_applied", unchecked_report
        assert unchecked_report["pgs_derived_functions"] == 0
        assert json.loads(bridge_p.read_bytes())["derived_functions"] == []
        from unittest import TestCase
        from unittest.mock import patch
        from pulse_opt import build_driver as bd
        for validate in (True, False):
            with patch.object(bd, "_preprocessed_source_hash", side_effect=[pal_pp_sha, "changed"]), \
                    TestCase().assertRaisesRegex(ValueError, "preprocessed_sha256 changed"):
                bd.run_build_driver(pal_cmd, tc_m5, evidence="pal-derived", pgs_cert=cert_p,
                                    cache_dir=tmp / "c_br", validate_tu=validate)
        print("OK   pgs-bridge        : popt-pgs-bridge-v1 chained PGS v3 + F* LRAT bundle digest emitted")

        # 6. PMU-feedback K2 rule store
        pmu_dir = tmp / "pmu_suggest"
        pmu_dir.mkdir()
        (pmu_dir / "result.json").write_text(
            json.dumps(
                {
                    "schema": "popt-result-v1",
                    "cpu": "apple-m5",
                    "semantics_kind": "any_true",
                    "fn": "demo_ascii",
                    "hit_set_class": "msb_only",
                    "verified_candidates": [
                        {"name": "swar_msb__any_swar", "template": "swar_msb", "reduction": "any_swar", "comparison": {"insn_delta": -4}},
                        {"name": "single_cmp__any_umaxv", "template": "single_cmp", "reduction": "any_umaxv", "comparison": {"insn_delta": -5}},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (pmu_dir / "perf_record.json").write_text(
            json.dumps(
                {
                    "schema": "popt-perf-v1",
                    "candidates": [
                        {
                            "name": "swar_msb__any_swar",
                            "scenarios": [{"len": 4096, "status": "WIN", "speedup_pct": 21.5, "hw_counters": {"rhs_ipc": 3.1}}],
                        },
                        {
                            "name": "single_cmp__any_umaxv",
                            "scenarios": [{"len": 4096, "status": "NO_WIN", "speedup_pct": 1.2, "hw_counters": {"rhs_ipc": 1.8}}],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        k2_pmu = tmp / "k2_pmu.json"
        learn_rules_from_result(pmu_dir / "result.json", k2_pmu)
        rules = load_k2_store(k2_pmu)
        ranked = instantiate_k2_candidates(rules, "aarch64", "any_true", set(range(0x80, 0x100)))
        assert ranked and ranked[0].name == "swar_msb__any_swar", f"WIN candidate should rank first: {[c.name for c in ranked]}"
        print("OK   k2/pmu_feedback   : perf_record.json WIN (+21.5%, IPC 3.1) ranked above NO_WIN despite fewer static insns")

        # 7. Review regression guards: reject length-dependent Span-Index & position-dependent Span-Transform
        bad_h = tmp / "bad_span.h"
        bad_h.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline size_t bad_len2_scan(const uint8_t *p, size_t len) {\n"
            "  if (len == 2U) return len;\n"
            "  for (size_t i = 0; i < len; i++) if (p[i] == '\"') return i;\n"
            "  return len;\n"
            "}\n"
            "static inline void bad_pos_xform(const uint8_t *in, uint8_t *out, size_t len) {\n"
            "  for (size_t i = 0; i < len; i++) out[i] = (uint8_t)(in[i] ^ (uint8_t)i);\n"
            "}\n",
            encoding="utf-8",
        )
        r_bad_si = subprocess.run(
            [sys.executable, str(BIN), "suggest-span-index", str(bad_h), "--fn", "bad_len2_scan", "--bytes", "16", "--json"],
            capture_output=True, text=True, check=False,
        )
        assert r_bad_si.returncode == 4, f"length-dependent Span-Index must be rejected: rc={r_bad_si.returncode}"
        r_bad_st = subprocess.run(
            [sys.executable, str(BIN), "suggest-span-transform", str(bad_h), "--fn", "bad_pos_xform", "--bytes", "16", "--json"],
            capture_output=True, text=True, check=False,
        )
        assert r_bad_st.returncode == 4, f"position-dependent Span-Transform must be rejected: rc={r_bad_st.returncode}"
        print("OK   span/soundness_rej: length-dependent Span-Index & position-dependent Span-Transform rejected")

    print("PASS test_v04_carbon_part2: Span-Index + Span-Transform + ternlog + narrow-div + PGS bridge + PMU-K2 all verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
