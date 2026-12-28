#!/usr/bin/env python3
"""Tests for v0.3 Extension 3: Generalized Span (x86-64, 32B AVX2/SWAR, and PGS len_kind='param' contract)."""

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

SPAN_FIXTURE_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static inline bool scalar_is_pure_ascii16(const uint8_t *p, size_t len) {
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

static inline bool scalar_is_pure_ascii32(const uint8_t *p, size_t len) {
  size_t pos = 0U;
  while (len - pos >= 32U) {
    for (size_t k = 0U; k < 32U; k++) {
      if (p[pos + k] >= 0x80U) return false;
    }
    pos += 32U;
  }
  while (pos < len) {
    if (p[pos] >= 0x80U) return false;
    pos++;
  }
  return true;
}
"""


def _make_pgs_param_cert(src_path: Path, fn_name: str, len_param: int) -> dict:
    from pulse_opt.build_driver import _preprocessed_source_hash
    from pulse_opt.toolchain import load_toolchain
    sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    return {
        "schema_version": 3,
        "files": {
            str(src_path.resolve()): {
                "sha256": sha,
                "abi_flags": [],
                "preprocessed_sha256": _preprocessed_source_hash(src_path.resolve(), [], [], load_toolchain()),
                "functions": {
                    fn_name: {
                        "status": "verified",
                        "proven_classes": ["memory_safety", "bounds_ub"],
                        "param_count": 2,
                        "regions": [
                            {
                                "ptr_param": 0,
                                "is_write": False,
                                "len_kind": "param",
                                "len_param": len_param,
                                "elem_size": 1,
                                "align": 1,
                            }
                        ],
                        "scalar_preconds": [],
                    }
                },
            }
        },
    }


def test_include_dirs(tmp: Path) -> None:
    from unittest import TestCase

    sys.path.insert(0, str(REPO))
    from pulse_opt.mutant_prove import prove_mutant_pair
    from pulse_opt.span_opt import suggest_span_loop, suggest_span_count, suggest_span_index, suggest_span_transform
    from pulse_opt.toolchain import load_toolchain

    tc = load_toolchain()
    inc = tmp / "shared"
    inc.mkdir()
    (inc / "config.h").write_text("#define VALUE 7\n")
    sources = []
    for value in (1, 2):
        directory = tmp / str(value)
        directory.mkdir()
        (directory / "config.h").write_text(f"#define VALUE {value}\n")
        src = directory / "input.c"
        src.write_text('#include "config.h"\nunsigned f(unsigned x) { return x + VALUE; }\n')
        sources.append(src)
    from typing import Any, cast
    args = (sources[0], "f", sources[1], "f", tc)
    fn_cases: tuple[tuple[Any, tuple[Any, ...]], ...] = (
        (prove_mutant_pair, args),
        (suggest_span_loop, (src, "f", tc)),
        (suggest_span_index, (src, "f", tc)),
        (suggest_span_transform, (src, "f", tc)),
        (suggest_span_count, (src, "f", 16, tc)),
    )
    for fn, params in fn_cases:
        with TestCase().assertRaisesRegex(ValueError, "overlap"):
            cast(Any, fn)(*params, include_dirs=[inc], out_dir=inc, force=True)
    result = prove_mutant_pair(*args, include_dirs=[inc])
    assert result["classification"] == "non_equivalent", result

    for src in sources:
        src.write_text(src.read_text().replace('"config.h"', '<config.h>'))
    result = prove_mutant_pair(*args, include_dirs=[inc])
    assert result["classification"] == "equivalent", result

    for src in sources:
        (src.parent / "sub").mkdir()
        (src.parent / "sub/helper.h").write_text('#include "config.h"\n')
        src.write_text('#include "sub/helper.h"\nunsigned f(unsigned x) { return x + VALUE; }')
    assert prove_mutant_pair(*args, include_dirs=[inc])["classification"] == "equivalent"
    sources[0].write_text("int f(int x) { return x; }")
    for signature in ("unsigned f(int x)", "int f(unsigned x)", "int f(int x, ...)"):
        src.write_text(signature + " { return x; }")
        assert prove_mutant_pair(*args)["classification"] == "unknown"

    for decl in ('int f(void) __asm__("actual_f");', 'int helper(void) __asm__("f");'):
        src.write_text(decl + ' int f(void) { return 1; }')
        result = prove_mutant_pair(src, "f", src, "f", tc)
        assert result["classification"] == "unknown" and "symbol" in result["reason"], result

    from pulse_opt.outbuf_opt import suggest_transform
    generated = tmp / "generated $ #headers"
    generated.mkdir()
    header = generated / "config.h"
    header.write_text("#define VALUE 7\n")
    src.write_text('#include "../generated $ #headers/config.h"\nint f(void) { return VALUE; }')
    gen_cases: tuple[tuple[Any, tuple[Any, ...]], ...] = (
        (prove_mutant_pair, (src, "f", src, "f", tc)),
        (suggest_span_loop, (src, "f", tc)),
        (suggest_span_index, (src, "f", tc)),
        (suggest_span_transform, (src, "f", tc)),
        (suggest_span_count, (src, "f", 16, tc)),
        (suggest_transform, (src, "f", 16, tc)),
    )
    for fn, params in gen_cases:
        with TestCase().assertRaisesRegex(ValueError, "overlap"):
            cast(Any, fn)(*params, out_dir=generated, force=True)
        assert header.is_file()
    with TestCase().assertRaisesRegex(ValueError, "overlap"):
        suggest_transform(src, "f", 16, tc, out_dir=src.parent, force=True)
    from unittest.mock import patch
    src.write_text("#include <config.h>\nint f(void) { return VALUE; }")
    with patch.dict(os.environ, {"C_INCLUDE_PATH": str(generated)}):
        inc_cases: tuple[tuple[Any, tuple[Any, ...]], ...] = (
            (prove_mutant_pair, (src, "f", src, "f", tc)),
            (suggest_transform, (src, "f", 16, tc)),
            (suggest_span_loop, (src, "f", tc)),
        )
        for fn, params in inc_cases:
            with TestCase().assertRaisesRegex(ValueError, "overlap"):
                cast(Any, fn)(*params, out_dir=generated, force=True)
            assert header.is_file()
    for macro in ("__BASE_FILE__", "__INCLUDE_LEVEL__"):
        src.write_text(f"#define LOCATION {macro}\n")
        with TestCase().assertRaisesRegex(ValueError, macro):
            suggest_span_loop(src, "f", tc)


def main() -> int:
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-v03-e3-") as tmp_str:
        tmp = Path(tmp_str)
        test_include_dirs(tmp.resolve())
        hdr = tmp / "span_gen.h"
        config = tmp / "settings.h"
        config.write_text("enum { setting = 1 };")
        hdr.write_text('#include "settings.h"\n' + SPAN_FIXTURE_H, encoding="utf-8")

        # 1. PGS v3 len_kind='param' certificate verification (valid & invalid)
        good_cert = tmp / "good_pgs.cert.json"
        good_cert.write_text(json.dumps(_make_pgs_param_cert(hdr, "scalar_is_pure_ascii16", len_param=1)), encoding="utf-8")
        config.write_text("enum { setting = 2 };")
        stale = subprocess.run([sys.executable, str(BIN), "suggest-span", str(hdr), "--fn", "scalar_is_pure_ascii16",
                                "--pgs-cert", str(good_cert)], capture_output=True, text=True)
        assert stale.returncode == 4 and "preprocessed_sha256 mismatch" in stale.stderr, stale
        config.write_text("enum { setting = 1 };")
        bad_cert = tmp / "bad_pgs.cert.json"
        bad_cert.write_text(json.dumps(_make_pgs_param_cert(hdr, "scalar_is_pure_ascii16", len_param=0)), encoding="utf-8")

        r_bad = subprocess.run(
            [
                sys.executable, str(BIN), "suggest-span", str(hdr),
                "--fn", "scalar_is_pure_ascii16", "--pgs-cert", str(bad_cert), "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_bad.returncode == 4, f"bad param len cert should fail: rc={r_bad.returncode}"

        # 2. Cross-arch & wide Span proofs: AArch64 16B+PGS, x86-64 16B, x86-64 32B AVX2, AArch64 32B
        cases = [
            ("scalar_is_pure_ascii16", 16, "apple-m5", ["--pgs-cert", str(good_cert)]),
            ("scalar_is_pure_ascii16", 16, "x86-64-v3", []),
            ("scalar_is_pure_ascii32", 32, "x86-64-v3", []),
            ("scalar_is_pure_ascii32", 32, "apple-m5", []),
        ]
        for fn, width, cpu, extra in cases:
            out_d = tmp / f"span_{fn}_{width}_{cpu}"
            r = subprocess.run(
                [
                    sys.executable, str(BIN), "suggest-span", str(hdr),
                    "--fn", fn, "--bytes", str(width), "--cpu", cpu,
                    "--max-verify", "1", "--out", str(out_d), "--json", *extra,
                ],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(r.stdout)
            assert data["verified_candidates"], f"no verified span candidate for {fn}/{width}/{cpu}: {data}"
            w0 = data["verified_candidates"][0]
            if extra:
                assert data["pal_contract"]["param_regions"][0]["len_param"] == 1
            r_rep = subprocess.run(
                [sys.executable, str(BIN), "replay-span", "--bundle", w0["bundle_dir"]],
                capture_output=True, text=True, env=env_nosolver, check=False,
            )
            assert r_rep.returncode == 0 and "Equal (replayed, len < 2^63)" in r_rep.stdout
            print(f"OK   span/{fn:22s} ({cpu:9s}, {width}B): {w0['name']} [Equal (replayed, len < 2^63)]")

    print("PASS test_v03_span_general: cross-arch x86/ARM64 16B+32B Span + PGS param_regions verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
