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
        hdr.write_text(SCALAR_LOOPS_H, encoding="utf-8")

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
        assert d2["verified_candidates"][0]["name"] == "single_cmp__any_umaxv"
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

    print(
        "PASS test_span_phase2: G3 mul-shift/affine synth, 2 arbitrary-length early-exit loops "
        "(pure_ascii SWAR + no_ctrl NEON umaxv) proved for all len < 2^63 + solver-free replay + tamper rejects"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
