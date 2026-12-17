"""Rust frontend (`pulse-opt suggest-rust`) via `rustc --emit=llvm-ir` + PulseEquiv F* LRAT.

Supports idiomatic Rust byte-scan functions taking `&[u8]` (returning `bool`, `u32`, `usize`,
or `Option<usize>`) as well as raw `*const u8` kernels, synthesizes SWAR / NEON / SSE2 Rust
candidates, compiles both LHS and RHS with `rustc -C opt-level=3 --emit=llvm-ir`, and proves
equivalence using the exact same F*-extracted LRAT checker + solver-free replay bundle.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .assurance import make_assurance
from .cegis_plug import _run_bounded, publish_bundle_dir
from .g1_synth import _classify_mixed_probe, solve_two_nibble_lut
from .ir_pipeline import validate_c_identifier
from .toolchain import Toolchain

RUST_SUGGEST_SCHEMA = "popt-rust-suggest-v1"


@dataclass(frozen=True)
class RustCandidate:
    name: str
    template: str
    reduction: str
    rust_code: str


def _detect_rust_sig(src_text: str, fn_name: str) -> tuple[str, str]:
    """Detect `(param_kind, ret_kind)` for `fn <fn_name>(...)` in Rust source.

    Returns:
      param_kind: `"slice"` (`&[u8]`) or `"ptr"` (`*const u8`)
      ret_kind  : `"bool"` | `"option_usize"` | `"int"`
    """
    m = re.search(
        rf"\bfn\s+{re.escape(fn_name)}\s*\(([^)]*)\)\s*(?:->\s*([^{{]+))?\{{",
        src_text,
    )
    if not m:
        raise ValueError(f"Rust function `{fn_name}` not found in source")
    params = m.group(1)
    ret_raw = (m.group(2) or "").strip()
    param_kind = "ptr" if "*const u8" in params else "slice"
    if ret_raw == "bool":
        ret_kind = "bool"
    elif "Option" in ret_raw:
        ret_kind = "option_usize"
    else:
        ret_kind = "int"
    return param_kind, ret_kind


def _rust_call_expr(fn_name: str, param_kind: str, ret_kind: str, width_bytes: int) -> str:
    arg = "p" if param_kind == "ptr" else f"core::slice::from_raw_parts(p, {width_bytes})"
    call = f"{fn_name}({arg})"
    if ret_kind == "bool":
        return f"if {call} {{ 1u32 }} else {{ 0u32 }}"
    if ret_kind == "option_usize":
        return f"match {call} {{ Some(i) => i as u32, None => {width_bytes}u32 }}"
    return f"({call}) as u32"


def _synthesize_rust_candidates(kind: str, hit_set: set[int], width_bytes: int, arch: str) -> list[RustCandidate]:
    """Synthesize portable SWAR and target-SIMD Rust candidates for `width_bytes` (16B)."""
    cands: list[RustCandidate] = []
    if width_bytes != 16:
        return cands

    # 1. Constant folding for empty / full hit sets
    if not hit_set:
        cval = 16 if kind == "first_pos" else (1 if kind == "all_false" else 0)
        cands.append(
            RustCandidate(
                name=f"rust_const_{cval}",
                template="const",
                reduction=kind,
                rust_code=f"pub unsafe fn pulse_opt_cand(_p: *const u8) -> u32 {{ {cval}u32 }}\n",
            )
        )
        return cands
    if len(hit_set) == 256:
        cval = 0 if kind == "first_pos" else (16 if kind == "count_match" else (0xFFFF if kind == "match_mask" else (0 if kind == "all_false" else 1)))
        cands.append(
            RustCandidate(
                name=f"rust_const_{cval}",
                template="const",
                reduction=kind,
                rust_code=f"pub unsafe fn pulse_opt_cand(_p: *const u8) -> u32 {{ {cval}u32 }}\n",
            )
        )
        return cands

    # 2. Pure SWAR MSB check (non-ASCII `b >= 0x80`) — target-independent, 5 insns on ARM64 & x86-64
    if hit_set == set(range(0x80, 0x100)):
        if kind in ("any_true", "all_false"):
            cmp_op = "==" if kind == "all_false" else "!="
            cands.append(
                RustCandidate(
                    name="rust_swar_msb16",
                    template="swar_msb",
                    reduction=kind,
                    rust_code=(
                        "pub unsafe fn pulse_opt_cand(p: *const u8) -> u32 {\n"
                        "    let lo = core::ptr::read_unaligned(p as *const u64);\n"
                        "    let hi = core::ptr::read_unaligned(p.add(8) as *const u64);\n"
                        f"    if (((lo | hi) & 0x8080_8080_8080_8080u64) {cmp_op} 0) {{ 1u32 }} else {{ 0u32 }}\n"
                        "}\n"
                    ),
                )
            )
        elif kind == "first_pos":
            cands.append(
                RustCandidate(
                    name="rust_swar_msb_first16",
                    template="swar_msb_first",
                    reduction="first_pos",
                    rust_code=(
                        "pub unsafe fn pulse_opt_cand(p: *const u8) -> u32 {\n"
                        "    let lo = core::ptr::read_unaligned(p as *const u64) & 0x8080_8080_8080_8080u64;\n"
                        "    if lo != 0 { return (lo.trailing_zeros() >> 3) as u32; }\n"
                        "    let hi = core::ptr::read_unaligned(p.add(8) as *const u64) & 0x8080_8080_8080_8080u64;\n"
                        "    if hi != 0 { return 8u32 + (hi.trailing_zeros() >> 3) as u32; }\n"
                        "    16u32\n"
                        "}\n"
                    ),
                )
            )

    # 3. AArch64 NEON 2-nibble LUT & single/multi-eq (`memchr2/3`, JSON special, Base64, digits)
    if arch == "aarch64":
        luts = solve_two_nibble_lut(hit_set)
        if luts is not None and luts[2] == "direct":
            lo_lut, hi_lut, _ = luts
            lo_arr = ", ".join(str(x) for x in lo_lut)
            hi_arr = ", ".join(str(x) for x in hi_lut)
            if kind in ("any_true", "all_false"):
                cmp_op = "==" if kind == "all_false" else "!="
                cands.append(
                    RustCandidate(
                        name="rust_neon_two_nibble_lut_any",
                        template="neon_two_nibble_lut",
                        reduction=kind,
                        rust_code=(
                            "pub unsafe fn pulse_opt_cand(p: *const u8) -> u32 {\n"
                            "    use core::arch::aarch64::*;\n"
                            f"    let lo_tbl = vld1q_u8([{lo_arr}].as_ptr());\n"
                            f"    let hi_tbl = vld1q_u8([{hi_arr}].as_ptr());\n"
                            "    let v = vld1q_u8(p);\n"
                            "    let lo = vandq_u8(v, vdupq_n_u8(0x0F));\n"
                            "    let hi = vshrq_n_u8::<4>(v);\n"
                            "    let m = vandq_u8(vqtbl1q_u8(lo_tbl, lo), vqtbl1q_u8(hi_tbl, hi));\n"
                            f"    if vmaxvq_u8(m) {cmp_op} 0 {{ 1u32 }} else {{ 0u32 }}\n"
                            "}\n"
                        ),
                    )
                )
            elif kind == "first_pos":
                cands.append(
                    RustCandidate(
                        name="rust_neon_two_nibble_lut_first",
                        template="neon_two_nibble_lut",
                        reduction="first_pos",
                        rust_code=(
                            "pub unsafe fn pulse_opt_cand(p: *const u8) -> u32 {\n"
                            "    use core::arch::aarch64::*;\n"
                            f"    let lo_tbl = vld1q_u8([{lo_arr}].as_ptr());\n"
                            f"    let hi_tbl = vld1q_u8([{hi_arr}].as_ptr());\n"
                            "    let v = vld1q_u8(p);\n"
                            "    let lo = vandq_u8(v, vdupq_n_u8(0x0F));\n"
                            "    let hi = vshrq_n_u8::<4>(v);\n"
                            "    let m = vtstq_u8(vqtbl1q_u8(lo_tbl, lo), vqtbl1q_u8(hi_tbl, hi));\n"
                            "    let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8(m));\n"
                            "    let bits = vget_lane_u64::<0>(vreinterpret_u64_u8(nib));\n"
                            "    if bits == 0 { 16u32 } else { (bits.trailing_zeros() >> 2) as u32 }\n"
                            "}\n"
                        ),
                    )
                )
            elif kind == "count_match":
                cands.append(
                    RustCandidate(
                        name="rust_neon_two_nibble_lut_count",
                        template="neon_two_nibble_lut",
                        reduction="count_match",
                        rust_code=(
                            "pub unsafe fn pulse_opt_cand(p: *const u8) -> u32 {\n"
                            "    use core::arch::aarch64::*;\n"
                            f"    let lo_tbl = vld1q_u8([{lo_arr}].as_ptr());\n"
                            f"    let hi_tbl = vld1q_u8([{hi_arr}].as_ptr());\n"
                            "    let v = vld1q_u8(p);\n"
                            "    let lo = vandq_u8(v, vdupq_n_u8(0x0F));\n"
                            "    let hi = vshrq_n_u8::<4>(v);\n"
                            "    let m = vtstq_u8(vqtbl1q_u8(lo_tbl, lo), vqtbl1q_u8(hi_tbl, hi));\n"
                            "    vaddvq_u8(vandq_u8(m, vdupq_n_u8(1))) as u32\n"
                            "}\n"
                        ),
                    )
                )

        # Direct NEON multi-eq for small sets (`memchr1/2/3`, |S| <= 4)
        if 1 <= len(hit_set) <= 4:
            vals = sorted(hit_set)
            cmp_lines = [f"    let m0 = vceqq_u8(v, vdupq_n_u8({vals[0]}));"]
            for i, b in enumerate(vals[1:], start=1):
                cmp_lines.append(f"    let m{i} = vorrq_u8(m{i - 1}, vceqq_u8(v, vdupq_n_u8({b})));")
            last_m = f"m{len(vals) - 1}"
            if kind == "first_pos":
                cands.insert(
                    0,
                    RustCandidate(
                        name=f"rust_neon_memchr{len(vals)}_first",
                        template="neon_multi_eq",
                        reduction="first_pos",
                        rust_code=(
                            "pub unsafe fn pulse_opt_cand(p: *const u8) -> u32 {\n"
                            "    use core::arch::aarch64::*;\n"
                            "    let v = vld1q_u8(p);\n"
                            + "\n".join(cmp_lines)
                            + "\n"
                            + f"    let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8({last_m}));\n"
                            "    let bits = vget_lane_u64::<0>(vreinterpret_u64_u8(nib));\n"
                            "    if bits == 0 { 16u32 } else { (bits.trailing_zeros() >> 2) as u32 }\n"
                            "}\n"
                        ),
                    ),
                )
            elif kind in ("any_true", "all_false"):
                cmp_op = "==" if kind == "all_false" else "!="
                cands.insert(
                    0,
                    RustCandidate(
                        name=f"rust_neon_memchr{len(vals)}_any",
                        template="neon_multi_eq",
                        reduction=kind,
                        rust_code=(
                            "pub unsafe fn pulse_opt_cand(p: *const u8) -> u32 {\n"
                            "    use core::arch::aarch64::*;\n"
                            "    let v = vld1q_u8(p);\n"
                            + "\n".join(cmp_lines)
                            + "\n"
                            + f"    if vmaxvq_u8({last_m}) {cmp_op} 0 {{ 1u32 }} else {{ 0u32 }}\n"
                            "}\n"
                        ),
                    ),
                )

    return cands


def _sanitize_rustc_ll(ll_path: Path) -> None:
    """Normalize rustc ModuleID/source_filename and benign LLVM metadata for PulseEquiv."""
    txt = ll_path.read_text(encoding="utf-8")
    txt = re.sub(r"^; ModuleID = '.*'$", "; ModuleID = 'pulse_opt_target.rs'", txt, count=1, flags=re.MULTILINE)
    txt = re.sub(r'^source_filename = ".*"$', 'source_filename = "pulse_opt_target.rs"', txt, count=1, flags=re.MULTILINE)
    # Strip benign `nofree`, `personality ptr @...`, and trailing `!guid !N` metadata on `define` headers
    txt = re.sub(r"^(define\b[^\n]*\([^)\n]*)\bnofree\s+", r"\1", txt, flags=re.MULTILINE)
    txt = re.sub(r"^(define\b[^\n]*?)\s+personality\s+ptr\s+@[^\s]+", r"\1", txt, flags=re.MULTILINE)
    txt = re.sub(r"^(define\b[^\n]*?)\s+!guid\s+!\d+(\s*\{)", r"\1\2", txt, flags=re.MULTILINE)
    txt = re.sub(r",\s*!(?:alias\.scope|noalias|noundef)\s+!\d+", "", txt)
    # rustc emits `start:` immediately after `{`; PulseEquiv creates an implicit `%0` entry block.
    # Remove `start:` and rename any colliding `0:` / `%0` label inside functions that had `start:`.
    out_blocks: list[str] = []
    for chunk in re.split(r"(?=^define\b)", txt, flags=re.MULTILINE):
        if chunk.startswith("define") and re.search(r"\{\nstart:\n", chunk):
            chunk = re.sub(r"^0:", "bb_rust0:", chunk, flags=re.MULTILINE)
            chunk = re.sub(r"\blabel %0\b", "label %bb_rust0", chunk)
            chunk = re.sub(r",\s*%0\s*\]", ", %bb_rust0 ]", chunk)
            chunk = re.sub(r"\{\nstart:\n", "{\n", chunk, count=1)
            chunk = re.sub(r"\blabel %start\b", "label %0", chunk)
            chunk = re.sub(r",\s*%start\s*\]", ", %0 ]", chunk)
        out_blocks.append(chunk)
    ll_path.write_text("".join(out_blocks), encoding="utf-8")


def suggest_rust_kernel(
    source_path: Path,
    fn_name: str,
    tc: Toolchain,
    *,
    width_bytes: int = 16,
    reduction: str = "auto",
    out_dir: Path | None = None,
    force: bool = False,
    max_verify: int = 4,
) -> dict:
    """Probe, synthesize, and F* LRAT prove a Rust byte-scan kernel via `rustc --emit=llvm-ir`."""
    validate_c_identifier(fn_name, "fn_name")
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found in PATH (required for suggest-rust)")
    src_resolved = source_path.resolve()
    if not src_resolved.is_file():
        raise FileNotFoundError(f"Rust source file not found: {src_resolved}")
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {bundle_tool}")

    src_text = src_resolved.read_text(encoding="utf-8")
    param_kind, ret_kind = _detect_rust_sig(src_text, fn_name)
    call_expr = _rust_call_expr(fn_name, param_kind, ret_kind, width_bytes)

    with tempfile.TemporaryDirectory(prefix="popt-rust-") as tmp_str:
        tmp = Path(tmp_str)
        # 1. Probe 256 uniform inputs + mixed-lane disambiguation
        probe_rs = tmp / "probe.rs"
        probe_bin = tmp / "probe"
        probe_rs.write_text(
            "#![allow(dead_code, unused_variables, unused_unsafe)]\n"
            + src_text
            + "\n"
            + "fn main() {\n"
            + f"    let mut buf = [0u8; {width_bytes}];\n"
            + "    let mut vals = [0u32; 256];\n"
            + "    for b in 0..256usize {\n"
            + "        buf.fill(b as u8);\n"
            + f"        let v = unsafe {{ let p = buf.as_ptr(); {call_expr} }};\n"
            + "        vals[b] = v;\n"
            + '        println!("{}", v);\n'
            + "    }\n"
            + "    let b0 = 0usize;\n"
            + "    let mut b1 = 256usize;\n"
            + "    for b in 0..256usize { if vals[b] != vals[b0] { b1 = b; break; } }\n"
            + "    if b1 < 256 {\n"
            + f"        let run_one = |bg: u8, fg: u8, pos: usize| -> u32 {{\n"
            + f"            let mut a = [bg; {width_bytes}]; a[pos] = fg;\n"
            + f"            unsafe {{ let p = a.as_ptr(); {call_expr} }}\n"
            + "        };\n"
            + f"        let run_two = |bg: u8, fg: u8| -> u32 {{\n"
            + f"            let mut a = [bg; {width_bytes}]; a[0] = fg; a[2] = fg;\n"
            + f"            unsafe {{ let p = a.as_ptr(); {call_expr} }}\n"
            + "        };\n"
            + '        println!("MIX {} {} {} {} {} {} {} {}", b0, b1, '
            + "run_one(b0 as u8, b1 as u8, 0), run_one(b0 as u8, b1 as u8, 1), run_two(b0 as u8, b1 as u8), "
            + "run_one(b1 as u8, b0 as u8, 0), run_one(b1 as u8, b0 as u8, 1), run_two(b1 as u8, b0 as u8));\n"
            + "    }\n"
            + "}\n",
            encoding="utf-8",
        )
        c_probe = _run_bounded([rustc, "--edition=2021", "-O", str(probe_rs), "-o", str(probe_bin)], timeout=30)
        if c_probe.returncode != 0:
            raise ValueError(f"failed to compile Rust probe for {fn_name}: {c_probe.stderr.strip()[:300]}")
        r_probe = _run_bounded([str(probe_bin)], timeout=10)
        if r_probe.returncode != 0:
            raise ValueError(f"Rust probe failed for {fn_name}: {r_probe.stderr.strip()[:200]}")
        lines = r_probe.stdout.strip().splitlines()
        vals = [int(x) for x in lines[:256]]
        mix_info: dict[str, int] | None = None
        if len(lines) > 256 and lines[256].startswith("MIX "):
            parts = [int(x) for x in lines[256].split()[1:]]
            mix_info = {
                "b0": parts[0], "b1": parts[1],
                "b1_at_0": parts[2], "b1_at_1": parts[3], "b1_at_02": parts[4],
                "b0_at_0": parts[5], "b0_at_1": parts[6], "b0_at_02": parts[7],
            }
        kind, hit_set = _classify_mixed_probe(vals, mix_info, width_bytes, reduction)

        # 2. Emit LHS LLVM IR via rustc --emit=llvm-ir
        lhs_rs = tmp / "lhs.rs"
        lhs_ll = tmp / "lhs.ll"
        lhs_rs.write_text(
            "#![allow(dead_code, unused_variables, unused_unsafe)]\n"
            + src_text
            + "\n#[no_mangle]\n"
            + "pub unsafe extern \"C\" fn pulse_opt_target(p: *const u8) -> u32 {\n"
            + f"    {call_expr}\n"
            + "}\n",
            encoding="utf-8",
        )
        # Use -C opt-level=3 -C llvm-args=-vectorize-loops=false to avoid LLVM poison shufflevectors in scalar LHS
        c_lhs = _run_bounded(
            [
                rustc,
                "--edition=2021",
                "--crate-type=lib",
                "-C",
                "opt-level=3",
                "-C",
                "panic=abort",
                "-C",
                "llvm-args=-vectorize-loops=false",
                "-C",
                "llvm-args=-vectorize-slp=false",
                "--emit=llvm-ir",
                str(lhs_rs),
                "-o",
                str(lhs_ll),
            ],
            timeout=30,
        )
        if c_lhs.returncode != 0:
            raise RuntimeError(f"rustc LHS IR emission failed: {c_lhs.stderr.strip()[:300]}")
        _sanitize_rustc_ll(lhs_ll)

        # 3. Synthesize & prove Rust candidates
        cands = _synthesize_rust_candidates(kind, hit_set, width_bytes, tc.arch)
        stage = tmp / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        verified: list[dict] = []
        verifier_errors: list[str] = []
        env_ns = dict(os.environ)
        env_ns["PATH"] = "/usr/bin:/bin"

        for idx, cand in enumerate(cands[:max_verify]):
            rhs_rs = tmp / f"rhs_{idx}.rs"
            rhs_ll = tmp / f"rhs_{idx}.ll"
            rhs_rs.write_text(
                "#![allow(dead_code, unused_variables, unused_unsafe)]\n"
                + cand.rust_code.replace("pub unsafe fn pulse_opt_cand", "#[inline(always)]\nunsafe fn pulse_opt_cand")
                + "\n#[no_mangle]\n"
                + "pub unsafe extern \"C\" fn pulse_opt_target(p: *const u8) -> u32 {\n"
                + "    pulse_opt_cand(p)\n"
                + "}\n",
                encoding="utf-8",
            )
            c_rhs = _run_bounded(
                [rustc, "--edition=2021", "--crate-type=lib", "-C", "opt-level=3", "-C", "panic=abort", "--emit=llvm-ir", str(rhs_rs), "-o", str(rhs_ll)],
                timeout=30,
            )
            if c_rhs.returncode != 0:
                verifier_errors.append(f"{cand.name} compile: {c_rhs.stderr.strip().splitlines()[-1] if c_rhs.stderr else 'err'}")
                continue
            _sanitize_rustc_ll(rhs_ll)
            b_rel = f"bundle_{idx:02d}_{cand.name}"
            b_dir = stage / b_rel
            p_res = _run_bounded(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "prove-pair",
                    "--a",
                    str(lhs_ll),
                    "pulse_opt_target",
                    "--b",
                    str(rhs_ll),
                    "pulse_opt_target",
                    "--bytes",
                    str(width_bytes),
                    "--fuel",
                    str(max(256, width_bytes * 8)),
                    "--footprint",
                    "window",
                    "--emit-bundle",
                    str(b_dir),
                ],
                timeout=45,
            )
            p_out = (p_res.stdout + "\n" + p_res.stderr).strip()
            if p_res.returncode != 0 or "verdict: Equal (checked)" not in p_out:
                verifier_errors.append(f"{cand.name}: {p_out.splitlines()[-1] if p_out else f'exit={p_res.returncode}'}")
                continue
            r_res = _run_bounded(
                [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(b_dir)],
                env=env_ns,
                timeout=20,
            )
            if r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
                verifier_errors.append(f"{cand.name} replay failed")
                continue
            patch_rel = f"candidate_{idx:02d}_{cand.name}.rs"
            (stage / patch_rel).write_text(cand.rust_code, encoding="utf-8")
            verified.append(
                {
                    "name": cand.name,
                    "template": cand.template,
                    "reduction": cand.reduction,
                    "rust_code": cand.rust_code,
                    "proof_verdict": "Equal (checked+replayed, rustc LLVM IR)",
                    "bundle_dir": b_rel if out_dir else None,
                    "patch_file": patch_rel if out_dir else None,
                }
            )

        result = {
            "schema": RUST_SUGGEST_SCHEMA,
            "rustc": Path(rustc).name,
            "arch": tc.arch,
            "source": os.path.relpath(src_resolved, out_dir) if out_dir else str(src_resolved),
            "fn": fn_name,
            "param_kind": param_kind,
            "ret_kind": ret_kind,
            "width_bytes": width_bytes,
            "semantics_kind": kind,
            "hit_set_size": len(hit_set),
            "assurance": (
                make_assurance(
                    "certificate_checked",
                    f"rust_fixed_width_{width_bytes}B_kernel({tc.arch})",
                    ["footprint_mode=window (user-asserted 16B slice/pointer length)", "rustc_lhs_no_vectorize"],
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
