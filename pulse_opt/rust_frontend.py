"""Rust frontend (`pulse-opt suggest-rust`) via `rustc --emit=llvm-ir` + PulseEquiv F* LRAT.

Supports idiomatic Rust byte-scan functions taking `&[u8]` (returning `bool`, `u32`, `usize`,
or `Option<usize>`) as well as raw `*const u8` kernels, synthesizes SWAR / NEON / SSE2 Rust
candidates, compiles both LHS and RHS with `rustc -C opt-level=3 --emit=llvm-ir`, and proves
equivalence using the exact same F*-extracted LRAT checker + solver-free replay bundle.
"""

from __future__ import annotations

import hashlib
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
from .reprove import validate_safe_out_dir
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


def _detect_rust_sig(src_text: str, fn_name: str, width_bytes: int = 16) -> tuple[str, str]:
    """Detect `(param_kind, ret_kind)` for `fn <fn_name>[<...>](...)` in Rust source.

    Distinguishes `&[u8]`, `&[u8; W]`, and `*const u8` (including lifetime parameters such as
    `fn f<'a>(s: &'a [u8]) -> bool`). Rejects `&str` (arbitrary-byte probes include invalid
    UTF-8, so constructing `&str` via `from_utf8_unchecked` would be UB) and `self` methods.
    Strictly limits return types to `bool`, `u32`, or `Option<usize>` so 64-bit return
    values (`u64`/`i64`/`usize`) are never silently truncated to `u32`.
    """
    m = re.search(
        rf"\bfn\s+{re.escape(fn_name)}\s*(?:<[^>]*>)?\s*\(([^)]*)\)\s*(?:->\s*([^{{]+?))?\s*(?:\bwhere\b[^{{]*)?\{{",
        src_text,
    )
    if not m:
        raise ValueError(f"Rust function `{fn_name}` not found in source")
    params_clean = re.sub(r"//.*", "", m.group(1)).strip()
    ret_raw = (m.group(2) or "").strip()

    if re.search(r"&\s*(?:'[A-Za-z_]\w*\s+)?(?:mut\s+)?self\b|^\s*(?:mut\s+)?self\s*(?:,|$)", params_clean):
        raise ValueError(
            f"Rust method `{fn_name}` with a `self` receiver is not supported directly; "
            "extract a free function taking `&[u8]`, `&[u8; N]`, or `*const u8`"
        )

    param_parts = [p.strip() for p in params_clean.split(",") if p.strip()]
    if len(param_parts) != 1 or ":" not in param_parts[0]:
        raise ValueError(
            f"unsupported Rust parameter list {params_clean!r} for `{fn_name}` "
            f"(supported: single parameter of type `&[u8]`, `&[u8; {width_bytes}]`, or `*const u8`)"
        )
    ty_norm = re.sub(r"\s+", " ", param_parts[0].split(":", 1)[1].strip())
    if re.fullmatch(r"\*\s*const\s+u8", ty_norm):
        param_kind = "ptr"
    elif re.fullmatch(r"&\s*(?:'[A-Za-z_]\w*\s+)?str", ty_norm):
        raise ValueError(
            f"unsupported Rust parameter type `{ty_norm}` for `{fn_name}`: "
            "pulse-opt probes and proves equivalence over arbitrary raw bytes (including invalid UTF-8), "
            "so constructing `&str` via `from_utf8_unchecked` would be undefined behavior; "
            "extract or wrap a `&[u8]` function (e.g. calling `.as_bytes()` at the caller)"
        )
    elif (arr_m := re.fullmatch(r"&\s*(?:'[A-Za-z_]\w*\s+)?\[\s*u8\s*;\s*(\d+)\s*\]", ty_norm)):
        arr_len = int(arr_m.group(1))
        if arr_len != width_bytes:
            raise ValueError(
                f"Rust fixed-array parameter length {arr_len} in `{ty_norm}` does not match "
                f"width {width_bytes}B for `{fn_name}`"
            )
        param_kind = "array_ref"
    elif re.fullmatch(r"&\s*(?:'[A-Za-z_]\w*\s+)?\[\s*u8\s*\]", ty_norm):
        param_kind = "slice"
    else:
        raise ValueError(
            f"unsupported Rust parameter type `{ty_norm}` for `{fn_name}` "
            f"(supported: `&[u8]`, `&[u8; {width_bytes}]`, `*const u8`)"
        )

    if ret_raw == "bool":
        ret_kind = "bool"
    elif ret_raw == "u32":
        ret_kind = "u32"
    elif re.fullmatch(r"Option\s*<\s*usize\s*>", ret_raw):
        ret_kind = "option_usize"
    else:
        raise ValueError(
            f"unsupported Rust return type {ret_raw!r} for `{fn_name}` "
            "(supported: bool, u32, Option<usize>; refusing silent u64/usize truncation)"
        )
    return param_kind, ret_kind


def _rust_call_expr(fn_name: str, param_kind: str, ret_kind: str, width_bytes: int, *, abi: str = "") -> str:
    if param_kind == "ptr":
        arg = "p"
    elif param_kind == "array_ref":
        arg = f"&*(p as *const [::core::primitive::u8; {width_bytes}])"
    else:
        arg = f"::core::slice::from_raw_parts(p, {width_bytes})"
    byte = "::core::primitive::u8"
    arg_ty = {"ptr": f"*const {byte}", "array_ref": f"&[{byte}; {width_bytes}]"}.get(param_kind, f"&[{byte}]")
    ret_ty = ("::core::option::Option<::core::primitive::usize>" if ret_kind == "option_usize"
              else f"::core::primitive::{ret_kind}")
    # Safe functions also coerce to unsafe pointers. Use the checked pointer for both builds.
    call = f"__popt_fn({arg})"
    if ret_kind == "bool":
        call = f"if {call} {{ 1u32 }} else {{ 0u32 }}"
    elif ret_kind == "option_usize":
        call = f"match {call} {{ ::core::option::Option::Some(i) if i < {width_bytes} => i as ::core::primitive::u32, _ => {width_bytes}u32 }}"
    return f"{{ let __popt_fn: unsafe {abi}fn({arg_ty}) -> {ret_ty} = super::{fn_name}; {call} }}"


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
                        f"    if ((lo | hi) & 0x8080_8080_8080_8080u64) {cmp_op} 0 {{ 1u32 }} else {{ 0u32 }}\n"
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
        if luts is not None:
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


_EH_INSN_RE = re.compile(r"\b(?:invoke|landingpad|resume|catchswitch|catchpad|cleanuppad)\b")

_LLVM_ALIAS_LINE_RE = re.compile(
    r'^@(?P<name>"[^"]+"|[A-Za-z0-9_.$-]+)\s*=\s*(?:[^\n]*?\s+)?alias\s+[^,\n]+,\s*(?:bitcast\s*\(\s*)?ptr\s+@(?P<target>"[^"]+"|[A-Za-z0-9_.$-]+)\s*\)?\s*$',
    flags=re.MULTILINE,
)

_NEON_REDUCE_REWRITES: tuple[tuple[str, str, str], ...] = (
    ("@llvm.aarch64.neon.umaxv.i8.v16i8", "@llvm.vector.reduce.umax.v16i8", "rewrite_neon_umaxv"),
    ("@llvm.aarch64.neon.uaddv.i8.v16i8", "@llvm.vector.reduce.add.v16i8", "rewrite_neon_uaddv"),
)


_RANGE_MD_DEF_RE = re.compile(
    r"^!(\d+)\s*=\s*!\{\s*i(\d+)\s+(-?\d+)\s*,\s*i(\d+)\s+(-?\d+)\s*\}\s*$"
)
_CTTZ_CTLZ_CALL_RE = re.compile(
    r"@llvm\.(?:cttz|ctlz)\.i(\d+)\s*\([^,)]+,\s*i1(?:\s+(?:immarg|noundef))*\s+(true|false|0|1)\s*\)"
)


def _strip_safe_intrinsic_range(txt: str) -> tuple[str, bool]:
    """Strip `!range !N` metadata ONLY on `@llvm.cttz.iW` / `@llvm.ctlz.iW` calls whose
    resolved `!N = !{iW lo, iW hi}` metadata covers the intrinsic's full natural range:
      - `is_zero_poison == false` (`0`): `lo == 0` and `hi == W + 1` (`[0, W+1)`)
      - `is_zero_poison == true` (`1`): `lo == 0` and `W <= hi < 2^W` (`[0, W)` or wider, non-wrapping)

    Narrower ranges (e.g. `!{i32 0, i32 8}`), unresolved/ambiguous `!N`, type mismatches,
    `load` ranges, and arbitrary function call `!range` metadata are strictly preserved.
    """
    md_defs: dict[int, tuple[int, int, int] | None] = {}
    for raw_line in txt.splitlines():
        code_line = raw_line.split(";", 1)[0].strip()
        if not code_line.startswith("!"):
            continue
        dm = _RANGE_MD_DEF_RE.match(code_line)
        if not dm:
            continue
        md_id = int(dm.group(1))
        w1 = int(dm.group(2))
        lo = int(dm.group(3))
        w2 = int(dm.group(4))
        hi = int(dm.group(5))
        if md_id in md_defs or w1 != w2 or w1 <= 0:
            md_defs[md_id] = None
        else:
            md_defs[md_id] = (w1, lo, hi)

    changed = False
    out_lines: list[str] = []
    for line in txt.splitlines(keepends=True):
        code = line.split(";", 1)[0]
        stripped = code.lstrip()
        if (
            stripped
            and not stripped.startswith("declare")
            and re.search(r"\bcall\b", code)
        ):
            cm = _CTTZ_CTLZ_CALL_RE.search(code)
            if cm:
                rm = re.search(r",\s*!range\s+!(\d+)\b", code[cm.end():])
                if rm:
                    width = int(cm.group(1))
                    is_zero_poison = cm.group(2) in ("true", "1")
                    md_id = int(rm.group(1))
                    info = md_defs.get(md_id)
                    if info is not None:
                        mw, lo, hi = info
                        if mw == width and lo == 0:
                            covers_natural = (
                                (width <= hi < (1 << width))
                                if is_zero_poison
                                else (hi == width + 1)
                            )
                            if covers_natural:
                                r_start = cm.end() + rm.start()
                                r_end = cm.end() + rm.end()
                                comment = line[len(code):]
                                new_code = code[:r_start] + code[r_end:]
                                if new_code != code:
                                    changed = True
                                    line = new_code + comment
        out_lines.append(line)
    return "".join(out_lines), changed


def _rewrite_neon_reductions(txt: str) -> tuple[str, list[str]]:
    """Rewrite legacy AArch64 NEON reduction intrinsics emitted by rustc 1.75 / LLVM 17."""
    applied: list[str] = []
    for old_name, new_name, tag in _NEON_REDUCE_REWRITES:
        pat = re.compile(rf"{re.escape(old_name)}(?![A-Za-z0-9_.])")
        if not pat.search(txt):
            continue
        new_decl_pat = re.compile(rf"^declare\b[^\n]*{re.escape(new_name)}(?![A-Za-z0-9_.])", flags=re.MULTILINE)
        has_new_decl = bool(new_decl_pat.search(txt))
        if has_new_decl:
            old_decl_pat = re.compile(
                rf"^declare\b[^\n]*{re.escape(old_name)}(?![A-Za-z0-9_.])[^\n]*\n?",
                flags=re.MULTILINE,
            )
            txt = old_decl_pat.sub("", txt)
        txt = pat.sub(new_name, txt)
        applied.append(tag)
    return txt, applied


def _resolve_target_alias(txt: str, target_sym: str = "pulse_opt_target") -> tuple[str, bool]:
    """Materialize a real `define ... @pulse_opt_target` when LLVM MergeFunctions aliases it."""
    if re.search(rf"^define\b[^\n]*@{re.escape(target_sym)}\s*\(", txt, flags=re.MULTILINE):
        return txt, False
    alias_map: dict[str, str] = {}
    target_alias_match: re.Match[str] | None = None
    for am in _LLVM_ALIAS_LINE_RE.finditer(txt):
        alias_map[am.group("name")] = am.group("target")
        if am.group("name") == target_sym:
            target_alias_match = am
    if target_alias_match is None:
        return txt, False

    cur = alias_map[target_sym]
    visited = {target_sym}
    while cur in alias_map:
        if cur in visited:
            raise ValueError(f"cyclic LLVM alias chain while resolving @{target_sym}")
        visited.add(cur)
        cur = alias_map[cur]

    def_pat = re.compile(rf"^define\b[^\n]*@{re.escape(cur)}\s*\(", flags=re.MULTILINE)
    def_m = def_pat.search(txt)
    if not def_m:
        raise ValueError(f"alias @{target_sym} points to missing definition @{cur}")
    end_m = re.search(r"^\}", txt[def_m.start():], flags=re.MULTILINE)
    if not end_m:
        raise ValueError(f"unterminated definition body for alias target @{cur}")
    def_end = def_m.start() + end_m.end()
    orig_def = txt[def_m.start():def_end]
    cloned_def = re.sub(
        rf"@{re.escape(cur)}(?=\s*\()",
        f"@{target_sym}",
        orig_def,
        count=1,
    )
    # Remove only the target alias line and place the materialized definition in its place.
    a_start, a_end = target_alias_match.start(), target_alias_match.end()
    if a_end < len(txt) and txt[a_end] == "\n":
        a_end += 1
    txt = txt[:a_start] + cloned_def + "\n\n" + txt[a_end:]
    return txt, True


def _sanitize_rustc_ll(ll_path: Path) -> tuple[str, str, list[str]]:
    """Normalize rustc ModuleID/source_filename and benign LLVM metadata for PulseEquiv.

    Fail-closed checks:
    - Refuses any IR containing exception-handling instructions (`invoke`, `landingpad`, etc.).
    - Refuses label rewriting if a fresh block name collides with existing labels.
    - Matches `%start` / `%0` strictly on whole LLVM identifier boundaries.
    Returns `(raw_sha256, sanitized_sha256, applied_transforms)`.
    """
    raw_txt = ll_path.read_text(encoding="utf-8")
    raw_sha = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
    if _EH_INSN_RE.search(raw_txt):
        raise ValueError("refusing rustc LLVM IR containing exception-handling instructions (invoke/landingpad/resume)")

    applied: list[str] = []
    txt = re.sub(r"^; ModuleID = '.*'$", "; ModuleID = 'pulse_opt_target.rs'", raw_txt, count=1, flags=re.MULTILINE)
    txt = re.sub(r'^source_filename = ".*"$', 'source_filename = "pulse_opt_target.rs"', txt, count=1, flags=re.MULTILINE)

    txt, resolved_alias = _resolve_target_alias(txt, "pulse_opt_target")
    if resolved_alias:
        applied.append("resolve_target_alias")

    txt, stripped_range = _strip_safe_intrinsic_range(txt)
    if stripped_range:
        applied.append("strip_cttz_ctlz_range_md")

    txt, neon_tags = _rewrite_neon_reductions(txt)
    applied.extend(neon_tags)

    # Strip benign `nofree`, `personality ptr @...` (safe only because EH insns were rejected above), and `!guid !N`
    t2 = re.sub(r"^(define\b[^\n]*\([^)\n]*\bptr\s+[^)\n]*)\bnofree\s+", r"\1", txt, flags=re.MULTILINE)
    if t2 != txt:
        applied.append("strip_ptr_nofree")
        txt = t2
    t2 = re.sub(r"^(define\b[^\n]*?)\s+personality\s+ptr\s+@[^\s]+", r"\1", txt, flags=re.MULTILINE)
    if t2 != txt:
        applied.append("strip_personality_no_eh")
        txt = t2
    t2 = re.sub(r"^(define\b[^\n]*?)\s+!guid\s+!\d+(\s*\{)", r"\1\2", txt, flags=re.MULTILINE)
    if t2 != txt:
        applied.append("strip_guid_md")
        txt = t2
    t2 = re.sub(r",\s*!(?:alias\.scope|noalias|noundef)\s+!\d+", "", txt)
    if t2 != txt:
        applied.append("strip_alias_noundef_md")
        txt = t2

    # rustc emits `start:` immediately after `{`; PulseEquiv creates an implicit `%0` entry block.
    out_blocks: list[str] = []
    renamed_start = False
    for chunk in re.split(r"(?=^define\b)", txt, flags=re.MULTILINE):
        if chunk.startswith("define") and re.search(r"\{\nstart:\n", chunk):
            renamed_start = True
            has_label_0 = bool(re.search(r"^0:", chunk, flags=re.MULTILINE))
            if has_label_0:
                if re.search(r"(?:^bb_rust0:|%bb_rust0(?![A-Za-z0-9_.$-]))", chunk, flags=re.MULTILINE):
                    raise ValueError("label collision on `bb_rust0` while normalizing rustc entry block")
                chunk = re.sub(r"^0:", "bb_rust0:", chunk, flags=re.MULTILINE)
                chunk = re.sub(r"\blabel %0(?![A-Za-z0-9_.$-])", "label %bb_rust0", chunk)
                chunk = re.sub(r",\s*%0(?![A-Za-z0-9_.$-])\s*\]", ", %bb_rust0 ]", chunk)
            chunk = re.sub(r"\{\nstart:\n", "{\n", chunk, count=1)
            chunk = re.sub(r"\blabel %start(?![A-Za-z0-9_.$-])", "label %0", chunk)
            chunk = re.sub(r",\s*%start(?![A-Za-z0-9_.$-])\s*\]", ", %0 ]", chunk)
        out_blocks.append(chunk)
    if renamed_start:
        applied.append("normalize_start_entry_label")
    txt = "".join(out_blocks)
    san_sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    ll_path.write_text(txt, encoding="utf-8")
    return raw_sha, san_sha, applied


def _rust_target_flags(rustc: str, tc: Toolchain) -> list[str]:
    if tc.arch not in ("aarch64", "x86_64"):
        raise ValueError(f"unsupported Rust architecture: {tc.arch}")
    triple = f"{tc.arch}-apple-darwin" if sys.platform == "darwin" else f"{tc.arch}-unknown-linux-gnu"
    target = ["--target", triple]
    # LLVM may warn and silently ignore an unknown CPU.
    cpus = _run_bounded([rustc, *target, "--print", "target-cpus"], timeout=30)
    if cpus.returncode != 0 or cpus.timed_out:
        raise RuntimeError(f"rustc cannot query target {triple}: {cpus.stderr[:300]}")
    supported = {line.split()[0] for line in cpus.stdout.splitlines() if line[:1].isspace() and line.strip()}
    aliases = {"apple-m1": "apple-a14", "apple-m2": "apple-a15", "apple-m3": "apple-a16"}
    if tc.cpu not in supported and aliases.get(tc.cpu) not in supported:
        raise ValueError(f"unsupported rustc CPU {tc.cpu} for {triple}")
    return [*target, "-C", f"target-cpu={tc.cpu}"]


def _check_rust_triple(path: Path, arch: str) -> None:
    triples = re.findall(r'^target triple = "([^"]+)"$', path.read_text(encoding="utf-8"), re.MULTILINE)
    allowed = ("aarch64", "arm64") if arch == "aarch64" else ("x86_64",)
    if len(triples) != 1 or triples[0].partition("-")[0] not in allowed:
        raise ValueError(f"rustc IR target triple mismatch: expected {arch}, got {triples}")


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
    if out_dir is not None:
        out_dir = validate_safe_out_dir(out_dir, [source_path])
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found in PATH (required for suggest-rust)")
    src_resolved = source_path.resolve()
    if not src_resolved.is_file():
        raise FileNotFoundError(f"Rust source file not found: {src_resolved}")
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {bundle_tool}")

    data = src_resolved.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    src_text = data.decode("utf-8")
    # Reject location-sensitive invocations even with comments between tokens.
    macro = re.search(
        r"\b(line|column|file|module_path|include|include_str|include_bytes|env|option_env)\b"
        r"(?=\s*(?:!|/\*|//|as\b))", src_text,
    )
    if macro:
        raise ValueError(f"unsupported location-dependent Rust macro: {macro.group(1)}!")
    location = re.search(r"\b(Location|track_caller|CARGO_MANIFEST_DIR|OUT_DIR)\b", src_text)
    if location:
        raise ValueError(f"unsupported location-dependent Rust token: {location.group()}")
    param_kind, ret_kind = _detect_rust_sig(src_text, fn_name, width_bytes=width_bytes)
    proof_flags = _rust_target_flags(rustc, tc)
    abi = 'extern "C" ' if re.search(rf'extern\s+"C"\s+fn\s+{re.escape(fn_name)}\b', src_text) else ""
    call_expr = _rust_call_expr(fn_name, param_kind, ret_kind, width_bytes, abi=abi)

    with tempfile.TemporaryDirectory(prefix="popt-rust-") as tmp_str:
        tmp = Path(tmp_str)
        # An empty replacement preserves a bare filename without a leading "./".
        logical_parent = "" if source_path.parent == Path(".") else str(source_path.parent)

        def source_flags(source: Path) -> list[str]:
            return [f"--remap-path-prefix={source.parent}={logical_parent}",
                    f"--emit=dep-info={source.parent / 'inputs.d'}"]

        dependencies = {}

        def protect_inputs(source: Path, expected: set[Path] | None = None) -> set[Path]:
            # rustc lists dependencies in the first rule and escapes spaces with a backslash.
            rule = (source.parent / "inputs.d").read_text().splitlines()[0]
            _, sep, body = rule.partition(": ")
            if not sep or not body:
                raise ValueError("cannot determine Rust dependencies")
            paths = [Path(word.replace(r"\ ", " ")) for word in re.split(r"(?<!\\) +", body)]
            if out_dir is not None:
                validate_safe_out_dir(out_dir, paths)
            external = set(paths) - {source}
            if expected is not None and external != expected:
                raise RuntimeError("Rust dependency changed during compilation")
            for path in external:
                current = hashlib.sha256(path.read_bytes()).digest()
                if dependencies.setdefault(path, current) != current:
                    raise RuntimeError(f"Rust dependency changed during proof: {path}")
            return external

        def scan_inputs(source: Path, flags: list[str]) -> set[Path]:
            scan = _run_bounded([rustc, "--edition=2021", *flags, *source_flags(source), str(source)], timeout=30)
            if scan.returncode or scan.timed_out:
                raise ValueError(f"cannot determine Rust dependencies: {scan.stderr[:300]}")
            return protect_inputs(source)

        # 1. Probe 256 uniform inputs + mixed-lane disambiguation
        probe_rs = tmp / "probe_src" / source_path.name
        probe_rs.parent.mkdir()
        probe_bin = tmp / "probe"
        probe_rs.write_text(
            src_text
            + "\n"
            + "fn main() { __popt_wrap::run() }\nmod __popt_wrap {\npub fn run() {\n"
            + f"    let mut buf = [0u8; {width_bytes}];\n"
            + "    let mut vals = [0u32; 256];\n"
            + "    for b in 0..256usize {\n"
            + "        buf.fill(b as ::core::primitive::u8);\n"
            + f"        let v = unsafe {{ let p = buf.as_ptr(); {call_expr} }};\n"
            + "        vals[b] = v;\n"
            + '        ::std::println!("{}", v);\n'
            + "    }\n"
            + "    let b0 = 0usize;\n"
            + "    let mut b1 = 256usize;\n"
            + "    for b in 0..256usize { if vals[b] != vals[b0] { b1 = b; break; } }\n"
            + "    if b1 < 256 {\n"
            + f"        let run_one = |bg: ::core::primitive::u8, fg: ::core::primitive::u8, pos: ::core::primitive::usize| -> ::core::primitive::u32 {{\n"
            + f"            let mut a = [bg; {width_bytes}]; a[pos] = fg;\n"
            + f"            unsafe {{ let p = a.as_ptr(); {call_expr} }}\n"
            + "        };\n"
            + f"        let run_two = |bg: ::core::primitive::u8, fg: ::core::primitive::u8| -> ::core::primitive::u32 {{\n"
            + f"            let mut a = [bg; {width_bytes}]; a[0] = fg; a[2] = fg;\n"
            + f"            unsafe {{ let p = a.as_ptr(); {call_expr} }}\n"
            + "        };\n"
            + '        ::std::println!("MIX {} {} {} {} {} {} {} {}", b0, b1, '
            + "run_one(b0 as ::core::primitive::u8, b1 as ::core::primitive::u8, 0), run_one(b0 as ::core::primitive::u8, b1 as ::core::primitive::u8, 1), run_two(b0 as ::core::primitive::u8, b1 as ::core::primitive::u8), "
            + "run_one(b1 as ::core::primitive::u8, b0 as ::core::primitive::u8, 0), run_one(b1 as ::core::primitive::u8, b0 as ::core::primitive::u8, 1), run_two(b1 as ::core::primitive::u8, b0 as ::core::primitive::u8));\n"
            + "    }\n"
            + "}\n}\n",
            encoding="utf-8",
        )
        probe_inputs = scan_inputs(probe_rs, ["-O"])
        c_probe = _run_bounded([rustc, "-A", "warnings", "--edition=2021", "-O", "--emit=link", *source_flags(probe_rs), str(probe_rs), "-o", str(probe_bin)], timeout=30)
        if c_probe.returncode != 0:
            raise ValueError(f"failed to compile Rust probe for {fn_name}: {c_probe.stderr.strip()[:300]}")
        protect_inputs(probe_rs, probe_inputs)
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
        lhs_rs = tmp / "lhs_src" / source_path.name
        lhs_rs.parent.mkdir()
        lhs_ll = tmp / "lhs.ll"
        lhs_rs.write_text(
            src_text
            + "\nmod __popt_wrap {\n#[no_mangle]\n"
            + "pub unsafe extern \"C\" fn pulse_opt_target(p: *const ::core::primitive::u8) -> ::core::primitive::u32 {\n"
            + f"    {call_expr}\n"
            + "}\n}\n",
            encoding="utf-8",
        )
        # Use -C opt-level=3 -C llvm-args=-vectorize-loops=false to avoid LLVM poison shufflevectors in scalar LHS
        lhs_inputs = scan_inputs(lhs_rs, [*proof_flags, "--crate-type=lib", "-O", "-C", "panic=abort"])
        c_lhs = _run_bounded(
            [
                rustc, *proof_flags, "-A", "warnings",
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
                *source_flags(lhs_rs),
                str(lhs_rs),
                "-o",
                str(lhs_ll),
            ],
            timeout=30,
        )
        if c_lhs.returncode != 0 or c_lhs.timed_out:
            raise RuntimeError(f"rustc LHS IR emission failed for {tc.arch}/{tc.cpu}: {c_lhs.stderr.strip()[:300]}")
        protect_inputs(lhs_rs, lhs_inputs)
        _check_rust_triple(lhs_ll, tc.arch)
        lhs_raw_sha, lhs_san_sha, lhs_transforms = _sanitize_rustc_ll(lhs_ll)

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
                cand.rust_code.replace("pub unsafe fn pulse_opt_cand", "#[inline(always)]\nunsafe fn pulse_opt_cand")
                + "\n#[no_mangle]\n"
                + "pub unsafe extern \"C\" fn pulse_opt_target(p: *const u8) -> u32 {\n"
                + "    pulse_opt_cand(p)\n"
                + "}\n",
                encoding="utf-8",
            )
            c_rhs = _run_bounded(
                [rustc, *proof_flags, "-A", "warnings", "--edition=2021", "--crate-type=lib", "-C", "opt-level=3", "-C", "panic=abort", "--emit=llvm-ir", str(rhs_rs), "-o", str(rhs_ll)],
                timeout=30,
            )
            if c_rhs.returncode != 0:
                verifier_errors.append(f"{cand.name} compile: {c_rhs.stderr.strip().splitlines()[-1] if c_rhs.stderr else 'err'}")
                continue
            _check_rust_triple(rhs_ll, tc.arch)
            rhs_raw_sha, rhs_san_sha, rhs_transforms = _sanitize_rustc_ll(rhs_ll)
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

            from .assurance import verify_original_lhs_binding

            lhs_binding = verify_original_lhs_binding(
                b_dir, lhs_ll, role="a", fn_name=fn_name
            )
            lhs_binding["source_sha256"] = digest
            patch_rel = f"candidate_{idx:02d}_{cand.name}.rs"
            (stage / patch_rel).write_text(cand.rust_code, encoding="utf-8")
            verified.append(
                {
                    "name": cand.name,
                    "template": cand.template,
                    "reduction": cand.reduction,
                    "lhs_origin": "original_function",
                    "lhs_binding": lhs_binding,
                    "rust_code": cand.rust_code,
                    "proof_verdict": "Equal (checked+replayed, rustc LLVM IR)",
                    "rhs_ir_sha256_raw": rhs_raw_sha,
                    "rhs_ir_sha256_sanitized": rhs_san_sha,
                    "rhs_ir_sanitized_transforms": rhs_transforms,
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
            "lhs_ir_sha256_raw": lhs_raw_sha,
            "lhs_ir_sha256_sanitized": lhs_san_sha,
            "ir_sanitized_transforms": lhs_transforms,
            "assurance": (
                make_assurance(
                    "certificate_checked",
                    f"rust_fixed_width_{width_bytes}B_kernel({tc.arch})",
                    [
                        f"footprint_mode=window (user-asserted {width_bytes}B slice/pointer length)",
                        f"return_projection={ret_kind}->u32"
                        + (f" (Option<usize> Some(i<W)->i, None/out-of-range->{width_bytes})" if ret_kind == "option_usize" else ""),
                        f"rustc_ir_sanitized_tcb={','.join(lhs_transforms) or 'none'}",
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
        for path, expected in dependencies.items():
            if not path.is_file() or hashlib.sha256(path.read_bytes()).digest() != expected:
                raise RuntimeError(f"Rust dependency changed during proof: {path}")
        if hashlib.sha256(src_resolved.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"source changed during proof: {src_resolved}")
        if out_dir is not None:
            publish_bundle_dir(stage, out_dir, force=force)
        return result


def _strip_two_slice_comments(source: str) -> str:
    # Rust block comments nest. Preserve token separation across each comment.
    parts = []
    start = 0
    tokens = re.compile(r'//[^\n]*|/\*|r(\#*)".*?"\1|"(?:\\.|[^"\\])*"', re.S)
    delimiters = re.compile(r"/\*|\*/")
    while match := tokens.search(source, start):
        parts.append(source[start:match.start()])
        start = match.end()
        if match[0] == "/*":
            depth = 1
            for token in delimiters.finditer(source, start):
                depth += 1 if token[0] == "/*" else -1
                if not depth:
                    start = token.end()
                    break
            else:
                raise ValueError("unterminated Rust comment")
        elif not match[0].startswith("//"):
            parts.append(match[0])
    return " ".join([*parts, source[start:]])


def suggest_rust_two_slice(source_path: Path, fn_name: str, op: str = "bytes_eq",
                           width_bytes: int = 16, *, tc: Toolchain, out_dir: Path) -> dict:
    """Check two fixed-size Rust slices under disjoint and identical mappings."""
    from .build_driver import _replay_and_bind_bundle

    validate_c_identifier(fn_name, "fn_name")
    if source_path.is_symlink():
        raise ValueError("refusing symlink Rust source")
    out = validate_safe_out_dir(out_dir, [source_path])
    source = source_path.read_text(encoding="utf-8")
    if op not in ("bytes_eq", "ascii_ieq", "first_diff") or width_bytes not in (8, 16):
        raise ValueError("unsupported two-slice operation or width")
    ret = "usize" if op == "first_diff" else "bool"
    param = r"[A-Za-z_]\w*\s*:\s*&\s*\[\s*u8\s*\]"
    sig = rf"\bfn\s+{fn_name}\s*\(\s*{param}\s*,\s*{param}\s*,?\s*\)\s*->\s*{ret}\s*\{{"
    tokens = _strip_two_slice_comments(source)
    if len(re.findall(sig, tokens)) != 1 or re.search(r"\b(?:mod|track_caller)\b|\b\w+\s*!(?!=)", tokens):
        raise ValueError(f"expected standalone fn {fn_name}(&[u8], &[u8]) -> {ret}")
    w = width_bytes
    word = f"u{w * 8}"
    expr = "x == y" if ret == "bool" else "((x ^ y).trailing_zeros() / 8) as usize"
    fold = ""
    if op == "ascii_ieq":
        # The two sums fit in each byte and differ in bit seven exactly for 65..90.
        ones = int.from_bytes(b"\x01" * w, "little")
        fold = f"""
    fn fold(x: {word}) -> {word} {{
        let low = x & {127 * ones:#x};
        let upper = ((low + {63 * ones:#x}) ^ (low + {37 * ones:#x})) & !x & {128 * ones:#x};
        x | (upper >> 2)
    }}
    let (x, y) = (fold(x), fold(y));"""
    code = f"""#[inline(always)]
pub fn pulse_opt_cand(a: &[u8], b: &[u8]) -> {ret} {{
    let x = {word}::from_le_bytes(a.try_into().unwrap());
    let y = {word}::from_le_bytes(b.try_into().unwrap());{fold}
    {expr}
}}
"""
    result: dict = dict(schema="popt-rust-two-slice-v1", fn=fn_name, op=op, width_bytes=w,
                  verified=False, proof_scope="fixed_width_rust_two_slice_lrat",
                  full_length_verified=False, rust_code=code, bundle_dir=None,
                  assumptions=[f"both slices exactly {w} bytes", "One 16-byte aligned input region with adjacent disjoint slices (a then b) or identical slices",
                               "standalone Rust source, edition 2021, panic=abort, noalias-to-md conversion disabled"])
    rustc = shutil.which("rustc")
    if not rustc:
        return dict(result, error="rustc unavailable")
    flags = _rust_target_flags(rustc, tc)
    tool = [sys.executable, str(tc.pulse_equiv_root / "tools/pequiv-bundle.py"),
            "--root", str(tc.pulse_equiv_root)]
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "proofs"
        stage.mkdir()
        for layout, offset in (("disjoint", w), ("identical", 0)):
            n = w + offset
            paths = []
            for side, body, name in (("lhs", source, fn_name), ("rhs", code, "pulse_opt_cand")):
                rs = Path(tmp) / f"{layout}_{side}.rs"
                ll = rs.with_suffix(".ll")
                rs.write_text(body + f"""
#[no_mangle]
pub unsafe extern "C" fn pulse_opt_target(p: *const u8) -> {('u64' if ret == 'usize' else 'u32')} {{
    let s = ::core::slice::from_raw_parts(p, {n});
    {name}(&s[..{w}], &s[{offset}..]) as _
}}
""", encoding="utf-8")
                dep = rs.with_suffix(".d")
                compiled = _run_bounded([rustc, *flags, "--edition=2021", "--crate-type=lib",
                                         "-C", "llvm-args=-enable-noalias-to-md-conversion=false",
                                         "-C", "opt-level=3", "-C", "panic=abort", f"--emit=llvm-ir={ll},dep-info={dep}",
                                         str(rs)], timeout=30)
                if compiled.timed_out or compiled.returncode:
                    return dict(result, error=compiled.stderr[:600])
                rule = dep.read_text().partition("\n")[0]
                if rule.partition(": ")[2].replace(r"\ ", " ") != str(rs):
                    raise ValueError("expected a standalone Rust source without external dependencies")
                _check_rust_triple(ll, tc.arch)
                _, _, transforms = _sanitize_rustc_ll(ll)
                result["assumptions"].extend(t for t in transforms if t not in result["assumptions"])
                paths.append(ll)
            bundle = stage / layout
            proof = _run_bounded(tool + ["prove-pair", "--a", str(paths[0]), "pulse_opt_target",
                                         "--b", str(paths[1]), "pulse_opt_target", "--bytes", str(n),
                                         "--fuel", "1024", "--footprint", "window",
                                         "--emit-bundle", str(bundle)], timeout=45)
            if (proof.timed_out or proof.returncode or "verdict: Equal (checked)" not in proof.stdout
                    or not _replay_and_bind_bundle(bundle, *paths, "window", tc, width_bytes=n)):
                return dict(result, error=f"{layout}: proof or replay failed " + (proof.stdout + proof.stderr)[-500:])
        if source_path.read_text(encoding="utf-8") != source:
            raise ValueError("Rust source changed during proof")
        publish_bundle_dir(stage, out, force=False)
        return dict(result, verified=True, bundle_dir=str(out))
