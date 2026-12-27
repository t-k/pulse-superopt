#!/usr/bin/env python3
"""Tests for v0.3 Extension 4: build driver use-site fusion patching, --bytes 64, --evidence pal-derived, and --require-perf."""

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
from pulse_opt.toolchain import load_toolchain  # noqa: E402

USE_SITE_APP_C = """\
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>

static inline uint32_t first_non_ascii16(const uint8_t *p) {
  uint8x16_t v = vld1q_u8(p);
  uint8x16_t ge = vcgeq_u8(v, vdupq_n_u8(0x80U));
  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(ge), 4);
  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
  return mask == 0ULL ? 16U : (uint32_t)(__builtin_ctzll(mask) >> 2);
}

uint32_t has_non_ascii_block(const uint8_t *p) {
  /* comment containing fake call: first_non_ascii16(p) != 16U */
  return (first_non_ascii16(p) != 16U) ? 1U : 0U;
}

int main(void) {
  uint8_t clean[16] = {'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p'};
  uint8_t dirty[16] = {'a','b','c','d','e','f','g',0xC3,'i','j','k','l','m','n','o','p'};
  if (has_non_ascii_block(clean) != 0U) return 1;
  if (has_non_ascii_block(dirty) == 0U) return 2;
  printf("USE_SITE_APP_OK\\n");
  return 0;
}
"""

WIDE64_APP_C = """\
#include <stdint.h>
static inline __attribute__((always_inline)) uint32_t scan_ascii64(const uint8_t *p) {
  for (int i = 0; i < 64; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}
uint32_t entry_scan64(const uint8_t *p) { return scan_ascii64(p); }
"""

PAL_APP_C = """\
#include <stdint.h>
static uint32_t certified_ascii16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}
static uint32_t uncertified_ascii16(const uint8_t *p) {
  for (int i = 0; i < 16; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}
uint32_t run_both(const uint8_t *p) { return certified_ascii16(p) ^ uncertified_ascii16(p); }
"""


def main() -> int:
    tc_m5 = load_toolchain(cpu_override="apple-m5")
    tc_z5 = load_toolchain(cpu_override="znver5")
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-v03-e4-") as tmp_str:
        tmp = Path(tmp_str)

        # 1. Use-site fusion auto-patching (`first_non_ascii16:ne16`) + `--require-perf` + `--cached-only`
        app_c = tmp / "use_site_app.c"
        app_c.write_text(USE_SITE_APP_C, encoding="utf-8")
        orig_bytes = app_c.read_bytes()
        exe = tmp / "use_site_app"
        cache_d = tmp / "cache_u"
        cc_cmd = tc_m5.clang_base_flags() + [str(app_c), "-o", str(exe)]

        r1 = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--budget", "25s", "--require-perf",
                "--target-fn", "first_non_ascii16:ne16",
                "--cache-dir", str(cache_d), "--json",
                "--", *cc_cmd,
            ],
            capture_output=True, text=True, check=True,
        )
        d1 = json.loads(r1.stdout)
        assert d1["compiler_rc"] == 0 and app_c.read_bytes() == orig_bytes
        assert d1["decisions"][0]["status"] == "synthesized_applied", f"use-site not applied: {d1}"
        assert "USE_SITE_APP_OK" in subprocess.check_output([str(exe)], text=True)

        exe2 = tmp / "use_site_app_cached"
        cc_cmd2 = tc_m5.clang_base_flags() + [str(app_c), "-o", str(exe2)]
        r2 = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--cached-only", "--target-fn", "first_non_ascii16:ne16",
                "--cache-dir", str(cache_d), "--json",
                "--", *cc_cmd2,
            ],
            capture_output=True, text=True, env=env_nosolver, check=True,
        )
        d2 = json.loads(r2.stdout)
        assert d2["decisions"][0]["status"] == "cache_hit_applied", f"use-site cache hit failed: {d2}"
        assert "USE_SITE_APP_OK" in subprocess.check_output([str(exe2)], text=True)
        from unittest.mock import patch
        from pulse_opt import build_driver as bd

        with patch.object(bd, "patch_use_site_calls_ast", return_value=None) as ast:
            rc, report = bd.run_build_driver(cc_cmd2, tc_m5, validate_tu=False,
                                             target_specs=["first_non_ascii16:ne16"], cache_dir=cache_d)
            ast.assert_called_once()
            assert rc == 0 and report["decisions"][0]["status"] == "verified_not_patched", report

        index = cache_d / "index.json"
        data = json.loads(index.read_bytes())
        for entry in data["entries"].values():
            entry["perf_verified"] = "false"
        index.write_text(json.dumps(data))
        with patch.object(bd, "_quick_perf_gate", return_value=(False, "rechecked")) as gate:
            rc, report = bd.run_build_driver(cc_cmd2, tc_m5, cached_only=True, require_perf=True,
                                             target_specs=["first_non_ascii16:ne16"], cache_dir=cache_d)
            gate.assert_called_once()
            assert rc == 0 and report["decisions"][0]["status"] == "perf_rejected", report
        print("OK   build/use_site    : first_non_ascii16:ne16 synthesized_applied + --require-perf + cache_hit_applied + binary OK")

        # 2. Wide 64B build on Zen 5 (`--bytes 64 --cpu znver5`)
        w64_c = tmp / "wide64.c"
        w64_c.write_text(WIDE64_APP_C, encoding="utf-8")
        w64_o = tmp / "wide64.o"
        r_w = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--budget", "25s", "--bytes", "64", "--cpu", "znver5",
                "--evidence", "user-asserted", "--target-fn", "scan_ascii64",
                "--cache-dir", str(tmp / "cache_w64"), "--json",
                "--", *tc_z5.clang_base_flags(), "-c", str(w64_c), "-o", str(w64_o),
            ],
            capture_output=True, text=True, check=True,
        )
        dw = json.loads(r_w.stdout)
        assert dw["compiler_rc"] == 0 and w64_o.is_file()
        assert dw["decisions"][0]["status"] == "synthesized_applied" and dw["decisions"][0]["insn_delta"] < 0
        print(f"OK   build/wide64_z5   : scan_ascii64 {dw['decisions'][0]['candidate']} insns={dw['decisions'][0]['insn_delta']:+d}")

        # 3. `--evidence pal-derived --pgs-cert` (certified applied, uncertified rejected)
        from pulse_opt.build_driver import _parse_compiler_argv_ex, _preprocessed_source_hash
        pal_c = tmp / "pal_app.c"
        pal_c.write_text(PAL_APP_C, encoding="utf-8")
        pal_o = tmp / "pal_app.o"
        pal_cmd = [*tc_m5.clang_base_flags(), "-c", str(pal_c), "-o", str(pal_o)]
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
        r_pal = subprocess.run(
            [
                sys.executable, str(BIN), "build",
                "--budget", "25s", "--evidence", "pal-derived", "--pgs-cert", str(cert_p),
                "--cache-dir", str(tmp / "cache_pal"), "--json",
                "--", *tc_m5.clang_base_flags(), "-c", str(pal_c), "-o", str(pal_o),
            ],
            capture_output=True, text=True, check=True,
        )
        dp = json.loads(r_pal.stdout)
        by_fn = {x["fn_name"]: x["status"] for x in dp["decisions"]}
        assert by_fn["certified_ascii16"] == "synthesized_applied", f"certified not applied: {by_fn}"
        assert by_fn["uncertified_ascii16"] == "pal_contract_rejected", f"uncertified not rejected: {by_fn}"
        print("OK   build/pal-derived : certified_ascii16 applied, uncertified_ascii16 pal_contract_rejected")

    print("PASS test_v03_build_upgrade: use-site patching + --require-perf + --bytes 64 + --evidence pal-derived verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
