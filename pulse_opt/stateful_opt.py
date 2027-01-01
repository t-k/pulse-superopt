"""Stateful carry-in/carry-out 16B SIMD block scan synthesizer (`pulse-opt suggest-stateful`).

Targets 16-byte stateful block scanners with signature:
    `uint32_t fn(const uint8_t *p, uint32_t carry_in)`
returning `(carry_out << 16) | lane_mask16` where `carry_in` is masked by `& 1U`.

Supported stateful families:
  - `toggle_prefix_xor`: `st ^= (p[i] in S); mask |= (st << i);` (e.g. JSON `in_string`, CSV quotes)
  - `escape_parity`:     `mask |= (st << i); st = (p[i] in S) ? (st ^ 1U) : 0U;` (e.g. JSON `\\` escape-chain)

Verification:
  1. 16-byte stateful block equivalence (`rhs(p, carry_in) == lhs(p, carry_in)`) via F* LRAT + solver-free replay.
  2. 32-byte 2-block state-transition composition (`step(x ++ y, c0) == step(x, c0) ++ step(y, carry_mid)`) via F* LRAT + solver-free replay.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .assurance import make_assurance
from .cegis_plug import _run_bounded, publish_bundle_dir
from .fuse_scans import _neon_fullmask_pred_on_vec, _sse2_pred_on_vec
from .g1_synth import CandidateSpec, _neon_shrn_mask16_lines
from .ir_pipeline import _extract_machine_fingerprint, target_call_guard, validate_c_identifier
from .toolchain import Toolchain

STATEFUL_SCHEMA = "popt-stateful-v1"


def classify_stateful_probe(
    vals_c0: list[int],
    vals_c1: list[int],
    mixed: dict[str, int] | None,
) -> tuple[str, set[int]]:
    """Classify (stateful_kind, hit_set) from uniform carry=0/1 probes + mixed-lane probes."""
    if len(vals_c0) != 256 or len(vals_c1) != 256:
        raise ValueError("expected 256 probe entries for carry=0 and carry=1")

    # toggle_prefix_xor on uniform all-safe (0): c0 -> 0x00000, c1 -> 0x1FFFF
    # toggle_prefix_xor on uniform all-hit  (1): c0 -> 0x05555 (carry_out=0, odd lanes 0,2,4..14=1), c1 -> 0x1AAAA
    if set(vals_c0) <= {0x00000, 0x05555} and set(vals_c1) <= {0x1FFFF, 0x1AAAA}:
        hs = {b for b, v in enumerate(vals_c0) if v == 0x05555}
        if all((vals_c1[b] == (0x1AAAA if b in hs else 0x1FFFF)) for b in range(256)):
            if mixed is None or (mixed["hit_at_0_c0"] == 0x1FFFF and mixed["hit_at_1_c0"] == 0x1FFFE):
                return "toggle_prefix_xor", hs

    # escape_parity on uniform all-safe (0): c0 -> 0x00000, c1 -> 0x00001
    # escape_parity on uniform all-hit  (1): c0 -> 0x0AAAA (even lanes 0,2..=0, odd lanes 1,3..15=1, carry_out=0),
    #                                        c1 -> 0x15555 (even lanes 0,2..14=1, carry_out=1)
    if set(vals_c0) <= {0x00000, 0x0AAAA} and set(vals_c1) <= {0x00001, 0x15555}:
        hs = {b for b, v in enumerate(vals_c0) if v == 0x0AAAA}
        if all((vals_c1[b] == (0x15555 if b in hs else 0x00001)) for b in range(256)):
            if mixed is None or (mixed["hit_at_0_c0"] == 0x00002 and mixed["hit_at_1_c0"] == 0x00004):
                return "escape_parity", hs

    raise ValueError(
        f"could not classify stateful block semantics (c0_vals={sorted(set(vals_c0))[:6]}, "
        f"c1_vals={sorted(set(vals_c1))[:6]})"
    )


def _stateful_guard(fn_name: str) -> str:
    call = f"{fn_name}((const uint8_t *)0, 0U)"
    return target_call_guard(fn_name, check_return=False) + (
        f"_Static_assert(sizeof({call}) <= sizeof(uint32_t) && "
        f"__builtin_classify_type(+{call}) == __builtin_classify_type(0), "
        '"pulse-opt: expected a 32-bit or narrower integer return type");\n'
    )


def probe_stateful_block16(
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    include_dirs: list[Path] | None = None,
) -> tuple[str, set[int]]:
    """Concretely probe `uint32_t fn(const uint8_t *p, uint32_t carry_in)` on 16B blocks."""
    validate_c_identifier(fn_name, "fn_name")
    src_resolved = source_path.resolve()
    probe_c = (
        "#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n"
        + _stateful_guard(fn_name)
        + "int main(void) {\n"
        "  _Alignas(64) uint8_t buf[16];\n"
        "  uint32_t c0[256], c1[256];\n"
        "  for (unsigned b = 0; b < 256U; b++) {\n"
        "    memset(buf, (int)b, 16);\n"
        f"    c0[b] = {fn_name}(buf, 0U);\n"
        f"    c1[b] = {fn_name}(buf, 1U);\n"
        "    printf(\"%u %u\\n\", c0[b], c1[b]);\n"
        "  }\n"
        "  int safe_b = -1, hit_b = -1;\n"
        "  for (int b = 0; b < 256; b++) {\n"
        "    if (c0[b] == 0U && safe_b < 0) safe_b = b;\n"
        "    if (c0[b] != 0U && hit_b < 0) hit_b = b;\n"
        "  }\n"
        "  if (safe_b < 0 || hit_b < 0) {\n"
        "    printf(\"SAME\\n\");\n"
        "  } else {\n"
        f"    memset(buf, safe_b, 16); buf[0] = (uint8_t)hit_b; uint32_t m0 = {fn_name}(buf, 0U);\n"
        f"    memset(buf, safe_b, 16); buf[1] = (uint8_t)hit_b; uint32_t m1 = {fn_name}(buf, 0U);\n"
        "    printf(\"MIX %u %u\\n\", m0, m1);\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    inc_flags = [f"-I{src_resolved.parent}"] + [f"-I{d.resolve()}" for d in (include_dirs or [])]
    with tempfile.TemporaryDirectory(prefix="popt-state-probe-") as td:
        tmp = Path(td)
        p_c, p_bin = tmp / "probe.c", tmp / "probe"
        p_c.write_text(probe_c, encoding="utf-8")
        c_res = _run_bounded(
            tc.clang_host_flags() + ["-std=c11", *inc_flags, "-include", str(src_resolved), str(p_c), "-o", str(p_bin)],
            timeout=20,
        )
        if c_res.returncode != 0:
            raise ValueError(f"failed to compile stateful probe for {fn_name}: {(c_res.stderr or c_res.stdout).strip()[:600]}")
        r_res = _run_bounded([str(p_bin)], timeout=10)
        if r_res.returncode != 0:
            raise ValueError(f"stateful probe failed for {fn_name}: {r_res.stderr.strip()[:200]}")
        lines = [ln.strip() for ln in r_res.stdout.strip().splitlines() if ln.strip()]
        if len(lines) != 257:
            raise RuntimeError(f"expected 257 stateful probe lines, got {len(lines)}")
        vals_c0, vals_c1 = [], []
        for ln in lines[:256]:
            a, b = ln.split()
            vals_c0.append(int(a))
            vals_c1.append(int(b))
        mixed = None
        if lines[256].startswith("MIX "):
            _, m0, m1 = lines[256].split()
            mixed = {"hit_at_0_c0": int(m0), "hit_at_1_c0": int(m1)}
        return classify_stateful_probe(vals_c0, vals_c1, mixed)


def synthesize_stateful_candidates(
    state_kind: str,
    hit_set: set[int],
    *,
    arch: str,
    fn_name: str = "pulse_opt_stateful_cand",
) -> list[CandidateSpec]:
    """Synthesize branchless 16B SIMD stateful block candidates (`toggle_prefix_xor` / `escape_parity`)."""
    validate_c_identifier(fn_name, "fn_name")
    if state_kind not in ("toggle_prefix_xor", "escape_parity"):
        raise ValueError(f"unsupported stateful kind: {state_kind!r}")

    if arch == "aarch64":
        hdr = "#include <arm_neon.h>\n#include <stdint.h>\n"
        plines, pvar = _neon_fullmask_pred_on_vec("v", hit_set, "hits")
        mask_lines = (
            ["  uint8x16_t v = vld1q_u8(p);"]
            + [f"  {ln}" for ln in plines]
            + _neon_shrn_mask16_lines(pvar, "m64")
            + ["  uint32_t m = (uint32_t)m64;"]
        )
        prefix_tag = "neon16"
    elif arch == "x86_64":
        hdr = "#include <emmintrin.h>\n#include <stdint.h>\n"
        plines, mvar = _sse2_pred_on_vec("v", hit_set, "hits")
        mask_lines = (
            ["  __m128i v = _mm_loadu_si128((const __m128i *)p);"]
            + [f"  {ln}" for ln in plines]
            + [f"  uint32_t m = {mvar};"]
        )
        prefix_tag = "sse2_16"
    else:
        return []

    if state_kind == "toggle_prefix_xor":
        state_lines = [
            "  uint32_t q = m;",
            "  q ^= (q << 1);",
            "  q ^= (q << 2);",
            "  q ^= (q << 4);",
            "  q ^= (q << 8);",
            "  uint32_t out_mask = (q ^ (0U - (carry_in & 1U))) & 0xFFFFU;",
            "  uint32_t carry_out = (out_mask >> 15) & 1U;",
            "  return (carry_out << 16) | out_mask;",
        ]
        red_name = "prefix_xor"
    else:
        state_lines = [
            "  uint32_t cin = carry_in & 1U;",
            "  uint32_t bs_eff = m & ~cin;",
            "  uint32_t starts = bs_eff & ~(bs_eff << 1) & 0xFFFFU;",
            "  uint32_t e_c = bs_eff + (starts & 0x5555U);",
            "  uint32_t o_c = bs_eff + (starts & 0xAAAAU);",
            "  uint32_t esc17 = (((e_c ^ bs_eff) & 0x0AAAAU) | ((o_c ^ bs_eff) & 0x15555U) | cin);",
            "  return ((esc17 >> 16) << 16) | (esc17 & 0xFFFFU);",
        ]
        red_name = "escape_parity"

    code = (
        hdr
        + f"/* Stateful 16B block scan ({state_kind}): returns (carry_out << 16) | lane_mask16 */\n"
        + f"static inline uint32_t {fn_name}(const uint8_t *p, uint32_t carry_in) {{\n"
        + "\n".join(mask_lines + state_lines)
        + "\n}\n"
    )
    return [CandidateSpec(name=f"{prefix_tag}__{red_name}", template=prefix_tag, reduction=red_name, c_code=code)]


def suggest_stateful_scan(
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    *,
    include_dirs: list[Path] | None = None,
    out_dir: Path | None = None,
    force: bool = False,
) -> dict:
    """Synthesize and F* LRAT prove a 16B stateful carry-in/carry-out block scan + 32B 2-block composition."""
    validate_c_identifier(fn_name, "fn_name")
    src_resolved = source_path.resolve()
    if not src_resolved.is_file():
        raise FileNotFoundError(f"source file not found: {src_resolved}")
    b_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not b_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {b_tool}")

    state_kind, hit_set = probe_stateful_block16(src_resolved, fn_name, tc, include_dirs)
    raw_cands = synthesize_stateful_candidates(state_kind, hit_set, arch=tc.arch)

    inc_flags = [f"-I{src_resolved.parent}"] + [f"-I{d.resolve()}" for d in (include_dirs or [])]
    env_ns = dict(os.environ)
    env_ns["PATH"] = "/usr/bin:/bin"

    verified: list[dict] = []
    verifier_errors: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="popt-stateful-") as td:
        tmp = Path(td)
        stage = tmp / "stage"
        stage.mkdir(parents=True, exist_ok=True)

        # Compile LHS (-O3 for machine metrics, -fno-vectorize for clean scalar IR)
        lhs_wrap = tmp / "lhs_wrap.c"
        lhs_wrap.write_text(
            _stateful_guard(fn_name)
            + f"uint32_t pulse_opt_stateful(const uint8_t *p, uint32_t carry_in) {{ return {fn_name}(p, carry_in); }}\n",
            encoding="utf-8",
        )
        lhs_obj = tmp / "lhs_wrap.o"
        lhs_ll = tmp / "lhs_wrap.ll"
        try:
            subprocess.run(
                tc.clang_base_flags() + [*inc_flags, "-include", str(src_resolved), "-c", str(lhs_wrap), "-o", str(lhs_obj)],
                check=True, timeout=30, capture_output=True, text=True,
            )
            _, lhs_feat, _ = _extract_machine_fingerprint(tc.objdump, lhs_obj, "pulse_opt_stateful")
            subprocess.run(
                tc.clang_base_flags() + ["-fno-vectorize", "-fno-slp-vectorize", *inc_flags, "-include", str(src_resolved), "-S", "-emit-llvm", str(lhs_wrap), "-o", str(lhs_ll)],
                check=True, timeout=30, capture_output=True, text=True,
            )

            # Build 32B 2-block composition LHS returning 32-bit lane mask + final carry_out in bit 32
            lhs_2blk_c = tmp / "lhs_2blk.c"
            lhs_2blk_ll = tmp / "lhs_2blk.ll"
            lhs_2blk_c.write_text(
                _stateful_guard(fn_name)
                + f"uint64_t pulse_opt_stateful_2blk(const uint8_t *p, uint32_t carry_in) {{\n"
                f"  uint32_t r0 = {fn_name}(p, carry_in);\n"
                f"  uint32_t r1 = {fn_name}(p + 16U, r0 >> 16);\n"
                f"  return ((uint64_t)(r1 >> 16) << 32) | ((uint64_t)(r1 & 0xFFFFU) << 16) | (uint64_t)(r0 & 0xFFFFU);\n"
                f"}}\n",
                encoding="utf-8",
            )
            subprocess.run(
                tc.clang_base_flags() + ["-fno-vectorize", "-fno-slp-vectorize", *inc_flags, "-include", str(src_resolved), "-S", "-emit-llvm", str(lhs_2blk_c), "-o", str(lhs_2blk_ll)],
                check=True, timeout=30, capture_output=True, text=True,
            )
        except subprocess.SubprocessError as exc:
            raise ValueError(f"failed to compile stateful LHS {fn_name}: {exc}") from exc

        for idx, cand in enumerate(raw_cands):
            rhs_wrap = tmp / f"rhs_{idx}.c"
            rhs_wrap.write_text(
                f"{cand.c_code}\n"
                f"uint32_t pulse_opt_stateful(const uint8_t *p, uint32_t carry_in) {{ return pulse_opt_stateful_cand(p, carry_in); }}\n",
                encoding="utf-8",
            )
            rhs_obj = tmp / f"rhs_{idx}.o"
            rhs_ll = tmp / f"rhs_{idx}.ll"
            subprocess.run(tc.clang_base_flags() + ["-c", str(rhs_wrap), "-o", str(rhs_obj)], check=True, timeout=30)
            _, rhs_feat, _ = _extract_machine_fingerprint(tc.objdump, rhs_obj, "pulse_opt_stateful")
            subprocess.run(tc.clang_base_flags() + ["-S", "-emit-llvm", str(rhs_wrap), "-o", str(rhs_ll)], check=True, timeout=30)

            blk_bundle = stage / f"stateful_16b_{idx:02d}_{cand.name}"
            p_blk = _run_bounded(
                [
                    sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root),
                    "prove-pair", "--footprint", "lhs-implied", "--a", str(lhs_ll), "pulse_opt_stateful",
                    "--b", str(rhs_ll), "pulse_opt_stateful",
                    "--bytes", "16", "--fuel", "512", "--emit-bundle", str(blk_bundle),
                ],
                timeout=60,
            )
            if p_blk.returncode != 0 or "verdict: Equal (checked)" not in p_blk.stdout:
                verifier_errors.append({"candidate": cand.name, "stage": "block_16b", "detail": (p_blk.stderr or p_blk.stdout).strip()[-160:]})
                continue
            r_blk = _run_bounded(
                [sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(blk_bundle)],
                timeout=20, env=env_ns,
            )
            if r_blk.returncode != 0 or "verdict: Equal (replayed)" not in r_blk.stdout:
                shutil.rmtree(blk_bundle, ignore_errors=True)
                verifier_errors.append({"candidate": cand.name, "stage": "replay_16b", "detail": "replay failed"})
                continue

            from .assurance import verify_original_lhs_binding

            verify_original_lhs_binding(blk_bundle, lhs_ll, role="a", fn_name=fn_name, source_path=src_resolved)

            # 32B 2-block state-transition composition proof (includes 32-bit mask AND final carry_out in bit 32)
            rhs_2blk_c = tmp / f"rhs_2blk_{idx}.c"
            rhs_2blk_ll = tmp / f"rhs_2blk_{idx}.ll"
            rhs_2blk_c.write_text(
                f"{cand.c_code}\n"
                "uint64_t pulse_opt_stateful_2blk(const uint8_t *p, uint32_t carry_in) {\n"
                "  uint32_t r0 = pulse_opt_stateful_cand(p, carry_in);\n"
                "  uint32_t r1 = pulse_opt_stateful_cand(p + 16U, r0 >> 16);\n"
                "  return ((uint64_t)(r1 >> 16) << 32) | ((uint64_t)(r1 & 0xFFFFU) << 16) | (uint64_t)(r0 & 0xFFFFU);\n"
                "}\n",
                encoding="utf-8",
            )
            try:
                subprocess.run(tc.clang_base_flags() + ["-S", "-emit-llvm", str(rhs_2blk_c), "-o", str(rhs_2blk_ll)], check=True, timeout=30, capture_output=True, text=True)
            except subprocess.SubprocessError as exc:
                verifier_errors.append({"candidate": cand.name, "stage": "compile_2blk", "detail": str(exc)})
                continue

            comp_bundle = stage / f"stateful_32b_comp_{idx:02d}_{cand.name}"
            p_comp = _run_bounded(
                [
                    sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root),
                    "prove-pair", "--footprint", "lhs-implied", "--a", str(lhs_2blk_ll), "pulse_opt_stateful_2blk",
                    "--b", str(rhs_2blk_ll), "pulse_opt_stateful_2blk",
                    "--bytes", "32", "--fuel", "1024", "--emit-bundle", str(comp_bundle),
                ],
                timeout=90,
            )
            comp_proved = False
            comp_verdict = "not_proved"
            if (not p_comp.timed_out) and p_comp.returncode == 0 and "verdict: Equal (checked)" in p_comp.stdout:
                r_comp = _run_bounded(
                    [sys.executable, str(b_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(comp_bundle)],
                    timeout=20, env=env_ns,
                )
                if (not r_comp.timed_out) and r_comp.returncode == 0 and "verdict: Equal (replayed)" in r_comp.stdout:
                    comp_proved = True
                    comp_verdict = "Equal (checked+replayed, 32B 2-block state+carry composition)"
            if not comp_proved:
                shutil.rmtree(comp_bundle, ignore_errors=True)
                verifier_errors.append(
                    {
                        "candidate": cand.name,
                        "stage": "composition_32b",
                        "detail": (p_comp.stderr or p_comp.stdout).strip()[-160:] or "32B composition proof/replay failed",
                    }
                )
                continue

            patch_rel = f"stateful_{idx:02d}_{cand.name}.h"
            (stage / patch_rel).write_text(cand.c_code, encoding="utf-8")
            verified.append(
                {
                    "name": cand.name,
                    "state_kind": state_kind,
                    "read_footprint_bytes": 16,
                    "composition_read_footprint_bytes": 32,
                    "features": {
                        "insn_count": rhs_feat.insn_count,
                        "vec_gpr_xfers": rhs_feat.vec_gpr_xfers,
                        "branch_count": rhs_feat.branch_count,
                        "code_bytes": rhs_feat.code_bytes,
                    },
                    "insn_delta": rhs_feat.insn_count - lhs_feat.insn_count,
                    "code_bytes_delta": rhs_feat.code_bytes - lhs_feat.code_bytes,
                    "block_proof_verdict": "Equal (checked+replayed, 16B stateful block, lhs=-fno-vectorize)",
                    "composition_2block_proved": comp_proved,
                    "composition_2block_verdict": comp_verdict,
                    "c_code": cand.c_code,
                    "bundle_dir": str(out_dir / blk_bundle.name) if out_dir else None,
                    "composition_bundle_dir": str(out_dir / comp_bundle.name) if (out_dir and comp_proved) else None,
                    "patch_file": str(out_dir / patch_rel) if out_dir else None,
                }
            )

        any_comp = any(v.get("composition_2block_proved") for v in verified)
        result = {
            "schema": STATEFUL_SCHEMA,
            "cpu": tc.cpu,
            "arch": tc.arch,
            "source": str(src_resolved),
            "fn": fn_name,
            "state_kind": state_kind,
            "hit_set_size": len(hit_set),
            "lhs_features": {
                "insn_count": lhs_feat.insn_count,
                "vec_gpr_xfers": lhs_feat.vec_gpr_xfers,
                "branch_count": lhs_feat.branch_count,
                "code_bytes": lhs_feat.code_bytes,
            },
            "assurance": (
                make_assurance(
                    "certificate_checked",
                    "fixed_width_16B_stateful_and_32B_composition" if any_comp else "fixed_width_16B_stateful",
                    [
                        "carry_in masked by & 1U",
                        "read_footprint_bytes=16: p must expose 16 contiguous readable bytes per block",
                        "composition_read_footprint_bytes=32: p must expose 32 contiguous readable bytes for two blocks",
                        "lhs_ir_mode=scalar_no_vectorize (proved against -fno-vectorize -fno-slp-vectorize LHS IR)",
                    ],
                )
                if verified
                else None
            ),
            "verified_candidates": verified,
            "verifier_errors": verifier_errors,
        }
        if out_dir is not None:
            (stage / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            publish_bundle_dir(stage, out_dir, force=force)
        return result


def render_stateful_span_c(kind: str, hit_set: set[int], fn_name: str = "pulse_opt_stateful_span",
                           cpu: str = "apple-m5") -> str:
    """Emit a stream scan. Input and output cover n disjoint bytes."""
    from .hybrid_opt import _validate
    from .span_opt import _build_scalar_byte_cond

    _validate(hit_set, "first", 16, cpu, fn_name)
    # Host oracle and proof target can use different instruction sets.
    def block(arch):
        return synthesize_stateful_candidates(kind, hit_set, arch=arch, fn_name=fn_name+"_block")[0].c_code

    cond = _build_scalar_byte_cond(hit_set)
    step = (f"state ^= ({cond}); out_flags[i] = state;" if kind == "toggle_prefix_xor" else
            f"out_flags[i] = state; state = ({cond}) ? state ^ 1U : 0U;")
    return f"""#if defined(__ARM_NEON)
{block("aarch64")}
#elif defined(__SSE2__)
{block("x86_64")}
#else
#error "stateful span requires NEON or SSE2"
#endif
#include <stddef.h>
uint32_t {fn_name}(const uint8_t *p, size_t n, uint32_t carry_in, uint8_t *out_flags) {{
  uint32_t state = carry_in & 1U;
  size_t i = 0;
  for (; n - i >= 16; i += 16) {{
    uint32_t r = {fn_name}_block(p + i, state);
    for (unsigned j = 0; j < 16; ++j) out_flags[i+j] = (r >> j) & 1U;
    state = r >> 16;
  }}
  for (; i < n; ++i) {{
    uint8_t b = p[i];
    {step}
  }}
  return state;
}}
"""


def verify_stateful_span_composable(kind: str, hit_set: set[int], tc: Toolchain, out_dir: Path,
                                    cpu: str = "apple-m5") -> dict:
    import ctypes
    from .span_opt import _boundary_oracle, _build_scalar_byte_cond, _prove_generated_pair

    code = render_stateful_span_c(kind, hit_set, "scan", cpu)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=out_dir, prefix="state-"))
    bundles, verdicts, ok = {}, {}, {}
    toggle = kind == "toggle_prefix_xor"
    cond = _build_scalar_byte_cond(hit_set)
    for key, n in (("base", 16), ("composition", 32)):
        sig = "uint64_t target(const uint8_t *p, uint32_t c)"
        emit = "mask |= (uint64_t)s << i;"
        step = f"s ^= ({cond}); {emit}" if toggle else f"{emit} s = ({cond}) ? s ^ 1U : 0U;"
        lhs = f"""#include <stdint.h>
{sig} {{
  uint32_t s = c & 1U;
  uint64_t mask = 0;
#pragma clang loop unroll(full)
  for (unsigned i = 0; i < {n}; ++i) {{ uint8_t b = p[i]; {step} }}
  return mask | ((uint64_t)s << {n});
}}"""
        rhs = code + f"""
{sig} {{
  uint8_t flags[{n}];
  uint64_t mask = (uint64_t)scan(p, {n}, c, flags) << {n};
#pragma clang loop unroll(full)
  for (unsigned i = 0; i < {n}; ++i) mask |= (uint64_t)flags[i] << i;
  return mask;
}}"""
        bundle = root / key
        ok[key], verdicts[key] = _prove_generated_pair(tc, lhs, rhs, "target", n, bundle)
        if ok[key]:
            bundles[key] = str(bundle)

    def check(scan, p):
        scan.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_void_p]
        scan.restype = ctypes.c_uint32
        for carry in (0, 1):
            state = carry
            flags = []
            for b in p:
                hit = int(b in hit_set)
                flags.append(state ^ hit if toggle else state)
                state = state ^ hit if toggle else hit & (1 ^ state)
            out = ctypes.create_string_buffer(b"\xff" * len(p))
            if scan(p, len(p), carry, out) != state or out.raw != bytes(flags) + b"\0":
                return False
        return True

    lengths = [0, 1, 15, 16, 17, 31, 32, 33, 40]
    passed = _boundary_oracle(tc, code, lengths, hit_set, check)
    return dict(schema="popt-stateful-span-v1", kind=kind, width_bytes=16, c_code=code,
                proof_scope="fixed_width_composition_and_oracle_only", full_length_verified=False,
                composition_lemmas_verified=all(ok.values()) and passed == lengths,
                base_verified=ok["base"], composition_verified=ok["composition"],
                oracle_lengths_verified=passed, bundles=bundles, verdicts=verdicts)
