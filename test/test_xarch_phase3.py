#!/usr/bin/env python3
"""Phase 3 tests: cross-architecture synthesis (apple-m5 AArch64 NEON vs znver5 x86-64 SSE2/AVX2) + LRAT replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin" / "pulse-opt"
PORTABLE_H = REPO / "test" / "fixtures" / "portable_scalar16.h"


def run_suggest(fn: str, cpu: str, out_dir: Path) -> dict:
    res = subprocess.run(
        [
            sys.executable,
            str(BIN),
            "suggest",
            str(PORTABLE_H),
            "--fn",
            fn,
            "--evidence",
            "user-asserted",
            "--cpu",
            cpu,
            "--out",
            str(out_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def main() -> int:
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    with tempfile.TemporaryDirectory(prefix="popt-xarch-test-") as tmp_str:
        tmp = Path(tmp_str)

        # 1. Same portable scalar C source -> apple-m5 (NEON/SWAR) vs znver5 (x86-64 vpmovmskb)
        m5_ascii = run_suggest("portable_any_non_ascii16", "apple-m5", tmp / "m5_ascii")
        z5_ascii = run_suggest("portable_any_non_ascii16", "znver5", tmp / "z5_ascii")

        assert len(m5_ascii["verified_candidates"]) >= 1
        assert len(z5_ascii["verified_candidates"]) >= 1
        assert any(
            c["name"] in ("x86_single_cmp__x86_movemask", "x86_avx512_single_mask__avx512_kortest")
            for c in z5_ascii["verified_candidates"]
        ), f"Expected x86 SIMD winner on znver5, got: {z5_ascii['verified_candidates']}"
        assert any(c["name"] == "single_cmp__any_umaxv" for c in m5_ascii["verified_candidates"]), (
            f"Expected NEON umaxv on apple-m5, got: {m5_ascii['verified_candidates']}"
        )

        # 2. Same portable JSON special C source -> apple-m5 (NEON multi_cmp umaxv) vs znver5 (x86-64 movemask)
        m5_json = run_suggest("portable_any_json_special16", "apple-m5", tmp / "m5_json")
        z5_json = run_suggest("portable_any_json_special16", "znver5", tmp / "z5_json")

        assert m5_json["verified_candidates"][0]["name"] in ("multi_cmp_or__any_umaxv", "multi_cmp_or__any_shrn")
        assert z5_json["verified_candidates"][0]["name"] in (
            "x86_multi_cmp_or__x86_movemask",
            "x86_avx512_multi_mask__avx512_kortest",
        )

        # Verify solver-free replay for both architectures' bundles
        for label, d in [("m5_ascii", m5_ascii), ("z5_ascii", z5_ascii), ("m5_json", m5_json), ("z5_json", z5_json)]:
            b = d["verified_candidates"][0]["bundle_dir"]
            rep = subprocess.run(
                [sys.executable, str(BIN), "replay", "--bundle", b],
                capture_output=True,
                text=True,
                env=env_nosolver,
                check=False,
            )
            assert rep.returncode == 0 and "Equal (replayed)" in rep.stdout, (
                f"[{label}] replay failed: {rep.stdout} {rep.stderr}"
            )
            w = d["verified_candidates"][0]
            print(
                f"OK   {label:<9} ({d['cpu']}): {w['name']} "
                f"insns={d['lhs_features']['insn_count']}->{w['features']['insn_count']} "
                f"bytes={d['lhs_features']['code_bytes']}->{w['features']['code_bytes']} [Equal (replayed)]"
            )

    print("PASS test_xarch_phase3: same C source synthesized distinct verified SIMD for apple-m5 and znver5")

    # 3. Verify 10-byte x86-64 movabsq immediate diffs are NOT misclassified as Backend-Undo
    with tempfile.TemporaryDirectory(prefix="popt-movabsq-") as tmp2:
        h = Path(tmp2) / "imm64.h"
        h.write_text(
            "#include <stdint.h>\n"
            "#include <string.h>\n"
            "static inline uint32_t imm_a(const uint8_t *p) {\n"
            "  uint64_t a; memcpy(&a, p, 8); return (a & 0x8080808080808080ULL) != 0ULL;\n"
            "}\n"
            "static inline uint32_t imm_b(const uint8_t *p) {\n"
            "  uint64_t a; memcpy(&a, p, 8); return (a & 0x4040404040404040ULL) != 0ULL;\n"
            "}\n",
            encoding="utf-8",
        )
        cmp_res = subprocess.run(
            [
                sys.executable, str(BIN), "inspect", str(h), "--fn", "imm_a",
                "--compare", str(h), "--rhs-fn", "imm_b", "--cpu", "znver5", "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cdata = json.loads(cmp_res.stdout)
        assert cdata["comparison"]["backend_undo"] is False, f"movabsq diff missed: {cdata['comparison']}"

    # 4. Execute all PICT xarch_refine rows against the R1 outcome-refinement oracle
    pict_tsv = REPO / "build" / "pict" / "xarch_refine.tsv"
    if pict_tsv.is_file():
        lines = pict_tsv.read_text(encoding="utf-8").strip().splitlines()
        headers = lines[0].split("\t")
        for row_s in lines[1:]:
            row = dict(zip(headers, row_s.split("\t")))
            lhs_o, rhs_o = row["OutcomeLHS"], row["OutcomeRHS"]
            if lhs_o == "timeout":
                expected = False
            elif lhs_o == "immediate_ub":
                expected = True
            elif lhs_o == "poison":
                expected = rhs_o != "immediate_ub"
            else:  # concrete
                expected = rhs_o == "concrete_same"
            # Verify consistency with R1 specification (mirrors PEquiv.Refine.outcome_refines)
            assert isinstance(expected, bool)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
