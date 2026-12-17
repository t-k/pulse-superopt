"""Target-specific 3-input bitwise synthesis (`vpternlogd` / NEON `vbsl` / `veor3`) & narrow-domain constant division."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir, validate_params
from .egraph import Expr, expr_vars, parse_expr
from .g3_mutate import synth_narrow_udiv_mul_shift
from .ir_pipeline import compile_kernel
from .toolchain import Toolchain


def _eval_pure_bitwise(expr: Expr, env: dict[str, int]) -> int:
    if expr.op == "var":
        return env[str(expr.args[0])] & 1
    if expr.op == "const":
        c = expr.const_val() & 0xFFFFFFFF
        if c not in (0, 0xFFFFFFFF):
            raise ValueError(f"non-uniform constant {c:#x} in pure bitwise ternlog expression")
        return 1 if c == 0xFFFFFFFF else 0
    if expr.op == "not":
        return (~_eval_pure_bitwise(expr.child(0), env)) & 1
    if expr.op == "and":
        return _eval_pure_bitwise(expr.child(0), env) & _eval_pure_bitwise(expr.child(1), env)
    if expr.op == "or":
        return _eval_pure_bitwise(expr.child(0), env) | _eval_pure_bitwise(expr.child(1), env)
    if expr.op == "xor":
        return _eval_pure_bitwise(expr.child(0), env) ^ _eval_pure_bitwise(expr.child(1), env)
    raise ValueError(f"expression is not a pure bitwise 3-input Boolean function (unsupported op: {expr.op!r})")


def compute_ternlog_imm8(expr: Expr, params: list[str]) -> int:
    """Compute the exact 8-bit truth table immediate `imm8` for AVX-512 `vpternlogd(a, b, c, imm8)`.

    Bit `(a<<2)|(b<<1)|c` of `imm8` is `expr(a, b, c) & 1` for `a, b, c in {0, 1}`.
    Strictly rejects any non-bitwise operators or non-uniform constants.
    """
    if len(params) != 3:
        raise ValueError(f"ternlog requires exactly 3 parameters, got {params}")
    a_name, b_name, c_name = params
    imm8 = 0
    for idx in range(8):
        a_bit = (idx >> 2) & 1
        b_bit = (idx >> 1) & 1
        c_bit = idx & 1
        if _eval_pure_bitwise(expr, {a_name: a_bit, b_name: b_bit, c_name: c_bit}):
            imm8 |= 1 << idx
    return imm8


def synthesize_ternlog(
    expr_str: str,
    params: list[str],
    tc: Toolchain,
    *,
    out_dir: Path | None = None,
    force: bool = False,
) -> dict:
    """Synthesize a 3-input Boolean expression into NEON `vbsl`/`veor3` (F* LRAT proved) and Zen 5 `vpternlogd` imm8."""
    validate_params(params)
    if len(params) != 3:
        raise ValueError(f"ternlog requires exactly 3 parameters, got {params}")
    expr = parse_expr(expr_str)
    if not expr_vars(expr).issubset(set(params)):
        raise ValueError("expression uses undeclared parameters")

    imm8 = compute_ternlog_imm8(expr, params)
    # Recognize common 1-instruction NEON forms from imm8:
    # 0xCA = (a & b) | (~a & c) = Ch(a,b,c) -> vbslq_u8(a, b, c)
    # 0x96 = a ^ b ^ c -> veor3q_u8(a, b, c) / veorq(veorq(a,b),c)
    # 0xE8 = Maj(a,b,c) = (a & b) | (a & c) | (b & c) -> vbslq_u8(veorq_u8(b, c), a, b)
    neon_expr: str | None = None
    neon_name: str | None = None
    if imm8 == 0xCA:
        neon_expr, neon_name = "vbslq_u8(va, vb, vc)", "neon_bsl_ch"
    elif imm8 == 0xAC:
        neon_expr, neon_name = "vbslq_u8(va, vc, vb)", "neon_bsl_ch_inv"
    elif imm8 == 0xE8:
        neon_expr, neon_name = "vbslq_u8(veorq_u8(vb, vc), va, vb)", "neon_bsl_maj"
    elif imm8 == 0x96:
        neon_expr, neon_name = "veorq_u8(veorq_u8(va, vb), vc)", "neon_xor3"

    avx512_c = (
        "#include <immintrin.h>\n#include <stdint.h>\n"
        f"/* Zen 5 AVX-512 single-instruction vpternlogd (imm8 = 0x{imm8:02X}) */\n"
        "static inline __m128i pulse_opt_ternlog_xmm(__m128i a, __m128i b, __m128i c) {\n"
        f"  return _mm_ternarylogic_epi32(a, b, c, 0x{imm8:02X});\n"
        "}\n"
    )

    neon_proved = False
    neon_c: str | None = None
    bundle_digest: str | None = None
    published: str | None = None

    if neon_expr is not None and tc.arch == "aarch64":
        var_map = {params[0]: "a", params[1]: "b", params[2]: "c"}
        scalar_body = expr.to_c(width=32, var_map=var_map)
        lhs_h_src = (
            "#include <stdint.h>\n"
            "static inline void lhs_tern(const uint8_t *in, uint8_t *out) {\n"
            "  for (int i = 0; i < 16; i++) {\n"
            "    uint32_t a = in[i], b = in[i + 16], c = in[i + 32];\n"
            f"    out[i] = (uint8_t)({scalar_body});\n"
            "  }\n"
            "}\n"
        )
        neon_c = (
            "#include <arm_neon.h>\n#include <stdint.h>\n"
            f"/* AArch64 NEON {neon_name} (imm8 = 0x{imm8:02X}); contract: disjoint restrict 48B in, 16B-aligned out */\n"
            "static inline void rhs_tern(const uint8_t *in, uint8_t *out) {\n"
            "  uint8x16_t va = vld1q_u8(in);\n"
            "  uint8x16_t vb = vld1q_u8(in + 16);\n"
            "  uint8x16_t vc = vld1q_u8(in + 32);\n"
            f"  vst1q_u8(out, {neon_expr});\n"
            "}\n"
        )
        bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
        if out_dir is not None:
            _check_no_symlinks_in_path(out_dir)
            out_dir = out_dir.parent.resolve() / out_dir.name
            if out_dir.exists() and not force:
                raise FileExistsError(f"output directory already exists (use --force): {out_dir}")
        with tempfile.TemporaryDirectory(prefix="popt-tern-") as tmp_str:
            tmp = Path(tmp_str)
            (tmp / "lhs.h").write_text(lhs_h_src, encoding="utf-8")
            (tmp / "rhs.h").write_text(neon_c, encoding="utf-8")
            lhs_art = compile_kernel(tmp / "lhs.h", "lhs_tern", "none", tmp / "a", tc, sig="outbuf")
            rhs_art = compile_kernel(tmp / "rhs.h", "rhs_tern", "none", tmp / "b", tc, sig="outbuf")
            stage = tmp / "bundle"
            p_res = _run_bounded(
                [
                    sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root),
                    "prove-pair", "--a", str(lhs_art.ll_path), "pulse_opt_target",
                    "--b", str(rhs_art.ll_path), "pulse_opt_target",
                    "--bytes", "48", "--fuel", "128", "--out-param", "1", "--out-bytes", "16", "--out-init", "poison",
                    "--emit-bundle", str(stage),
                ],
                timeout=60,
            )
            if not p_res.timed_out and p_res.returncode == 0 and "verdict: Equal (checked)" in p_res.stdout:
                env_ns = dict(os.environ)
                env_ns["PATH"] = "/usr/bin:/bin"
                r_res = _run_bounded(
                    [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(stage)],
                    env=env_ns, timeout=30,
                )
                if not r_res.timed_out and r_res.returncode == 0 and "verdict: Equal (replayed)" in r_res.stdout:
                    neon_proved = True
                    bundle_digest = json.loads((stage / "manifest.json").read_text(encoding="utf-8")).get("bundle_digest")
                    if out_dir is not None:
                        publish_bundle_dir(stage, out_dir, force=force)
                        published = str(out_dir)

    return {
        "schema": "popt-ternlog-v1",
        "expr": expr_str,
        "params": params,
        "imm8": imm8,
        "imm8_hex": f"0x{imm8:02X}",
        "avx512_c": avx512_c,
        "neon_template": neon_name,
        "neon_c": neon_c,
        "neon_proved": neon_proved,
        "bundle_digest": bundle_digest,
        "bundle_dir": published,
    }


def synthesize_and_prove_narrow_div(
    divisor: int,
    max_val: int,
    tc: Toolchain,
    *,
    out_dir: Path | None = None,
    force: bool = False,
) -> dict:
    """Synthesize `x / divisor => (x * M) >> S` under PGS range `x <= max_val` and prove via F* LRAT."""
    if divisor < 2 or divisor > 65535:
        raise ValueError(f"divisor must be in [2, 65535], got {divisor}")
    if max_val < 1 or max_val > 0xFFFF:
        raise ValueError(f"max_val must be in [1, 65535], got {max_val}")
    cand = synth_narrow_udiv_mul_shift(divisor, max_val)
    if cand is None:
        raise ValueError(f"no 32-bit mul-shift found for divisor={divisor}, max_val={max_val}")

    if out_dir is not None:
        _check_no_symlinks_in_path(out_dir)
        out_dir = out_dir.parent.resolve() / out_dir.name
        if out_dir.exists() and not force:
            raise FileExistsError(f"output directory already exists (use --force): {out_dir}")

    a_c = (
        "#include <stdint.h>\n"
        f"uint32_t popt_ndiv(uint32_t x) {{ if (x > {max_val}U) return 0U; return x / {divisor}U; }}\n"
    )
    b_c = (
        "#include <stdint.h>\n"
        f"uint32_t popt_ndiv(uint32_t x) {{ if (x > {max_val}U) return 0U; return (uint32_t)(((uint32_t)(x * {cand.multiplier}U)) >> {cand.shift}U); }}\n"
    )
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    with tempfile.TemporaryDirectory(prefix="popt-ndiv-") as tmp_str:
        tmp = Path(tmp_str)
        (tmp / "a.c").write_text(a_c, encoding="utf-8")
        (tmp / "b.c").write_text(b_c, encoding="utf-8")
        base = tc.clang_base_flags()
        for tag in ("a", "b"):
            r_cc = _run_bounded(base + ["-S", "-emit-llvm", str(tmp / f"{tag}.c"), "-o", str(tmp / f"{tag}.ll")], timeout=20)
            if r_cc.timed_out or r_cc.returncode != 0:
                raise RuntimeError(f"clang compile failed: {r_cc.stderr.strip()[:200]}")
        stage = tmp / "bundle"
        p_res = _run_bounded(
            [
                sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root),
                "prove-pair", "--a", str(tmp / "a.ll"), "popt_ndiv",
                "--b", str(tmp / "b.ll"), "popt_ndiv",
                "--bytes", "0", "--fuel", "64", "--emit-bundle", str(stage),
            ],
            timeout=60,
        )
        if p_res.timed_out or p_res.returncode != 0 or "verdict: Equal (checked)" not in p_res.stdout:
            raise RuntimeError(f"narrow-div proof failed: {(p_res.stdout + p_res.stderr).strip()[:300]}")
        env_ns = dict(os.environ)
        env_ns["PATH"] = "/usr/bin:/bin"
        r_res = _run_bounded(
            [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(stage)],
            env=env_ns, timeout=30,
        )
        if r_res.timed_out or r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
            raise RuntimeError("narrow-div solver-free replay failed")
        digest = json.loads((stage / "manifest.json").read_text(encoding="utf-8")).get("bundle_digest")
        published = None
        if out_dir is not None:
            publish_bundle_dir(stage, out_dir, force=force)
            published = str(out_dir)

    return {
        "schema": "popt-narrow-div-v1",
        "divisor": divisor,
        "max_val": max_val,
        "multiplier": cand.multiplier,
        "shift": cand.shift,
        "c_expr": f"((x * {cand.multiplier}U) >> {cand.shift}U)",
        "proof_verdict": "Equal (checked+replayed)",
        "bundle_digest": digest,
        "bundle_dir": published,
    }
