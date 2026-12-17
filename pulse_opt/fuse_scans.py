"""Proved multi-scan fusion (`pulse-opt fuse-scans`).

Fuses 2 to 4 read-only byte-scan predicates operating on the same buffer `const uint8_t *p`
into a single-pass SIMD kernel that loads each vector chunk ONCE and returns a packed
bitmask `uint32_t` where bit `i` equals `(scan_i(p) != 0U)`.

Product-state projection verification:
- For every constituent scan `i in 0..k-1`, formally proves:
      ((fused_scan(p) >> i) & 1U) == (scan_i(p) != 0U)
  via PulseEquiv F* LRAT (`prove-pair`) and solver-free replay (`replay-pair`).
- Measures fused machine-code instructions/bytes against the sum of separate kernels.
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
from .cegis_plug import _ProcResult, _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .g1_synth import extract_byte_truth_table
from .ir_pipeline import compile_kernel, validate_c_identifier
from .toolchain import Toolchain

FUSE_SCHEMA = "popt-fuse-scans-v1"


def _safe_write_text(dest: Path, content: str) -> None:
    _check_no_symlinks_in_path(dest)
    if dest.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {dest}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, dest)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _decompose_intervals(hit_set: set[int]) -> list[tuple[int, int]]:
    """Decompose a byte set into sorted maximal closed intervals `[(lo, hi), ...]`."""
    if not hit_set:
        return []
    vals = sorted(hit_set)
    out: list[tuple[int, int]] = []
    lo = hi = vals[0]
    for v in vals[1:]:
        if v == hi + 1:
            hi = v
        else:
            out.append((lo, hi))
            lo = hi = v
    out.append((lo, hi))
    return out


def _neon_pred_on_vec(var: str, hit_set: set[int], tmp_prefix: str) -> tuple[list[str], str]:
    """Generate NEON expressions computing a nonzero lane mask on `uint8x16_t <var>`."""
    if not hit_set:
        return [f"uint8x16_t {tmp_prefix} = vdupq_n_u8(0);"], tmp_prefix
    if hit_set == set(range(0x80, 0x100)):
        return [f"uint8x16_t {tmp_prefix} = vandq_u8({var}, vdupq_n_u8(0x80));"], tmp_prefix
    intervals = _decompose_intervals(hit_set)
    lines: list[str] = []
    terms: list[str] = []
    for idx, (lo, hi) in enumerate(intervals):
        t = f"{tmp_prefix}_{idx}"
        if lo == hi:
            lines.append(f"uint8x16_t {t} = vceqq_u8({var}, vdupq_n_u8({lo}U));")
        elif lo == 0:
            lines.append(f"uint8x16_t {t} = vcleq_u8({var}, vdupq_n_u8({hi}U));")
        elif hi == 255:
            lines.append(f"uint8x16_t {t} = vcgeq_u8({var}, vdupq_n_u8({lo}U));")
        else:
            span = hi - lo
            lines.append(
                f"uint8x16_t {t} = vcleq_u8(vsubq_u8({var}, vdupq_n_u8({lo}U)), vdupq_n_u8({span}U));"
            )
        terms.append(t)
    acc = terms[0]
    for idx, t in enumerate(terms[1:], start=1):
        nxt = f"{tmp_prefix}_or_{idx}"
        lines.append(f"uint8x16_t {nxt} = vorrq_u8({acc}, {t});")
        acc = nxt
    return lines, acc


def _sse2_pred_on_vec(var: str, hit_set: set[int], tmp_prefix: str) -> tuple[list[str], str]:
    """Generate pure SSE2 expressions computing a 16-bit mask (`uint32_t`) on `__m128i <var>`."""
    if not hit_set:
        return [f"uint32_t {tmp_prefix} = 0U;"], tmp_prefix
    if hit_set == set(range(0x80, 0x100)):
        return [f"uint32_t {tmp_prefix} = (uint32_t)_mm_movemask_epi8({var});"], tmp_prefix
    intervals = _decompose_intervals(hit_set)
    lines: list[str] = []
    terms: list[str] = []
    for idx, (lo, hi) in enumerate(intervals):
        t = f"{tmp_prefix}_{idx}"
        if lo == hi:
            lines.append(f"__m128i {t} = _mm_cmpeq_epi8({var}, _mm_set1_epi8((char){lo}U));")
        else:
            span = hi - lo
            shifted = f"{tmp_prefix}_sh_{idx}"
            lines.append(f"__m128i {shifted} = _mm_sub_epi8({var}, _mm_set1_epi8((char){lo}U));")
            lines.append(
                f"__m128i {t} = _mm_cmpeq_epi8(_mm_min_epu8({shifted}, _mm_set1_epi8((char){span}U)), {shifted});"
            )
        terms.append(t)
    acc = terms[0]
    for idx, t in enumerate(terms[1:], start=1):
        nxt = f"{tmp_prefix}_or_{idx}"
        lines.append(f"__m128i {nxt} = _mm_or_si128({acc}, {t});")
        acc = nxt
    out_m = f"{tmp_prefix}_mask"
    lines.append(f"uint32_t {out_m} = (uint32_t)_mm_movemask_epi8({acc});")
    return lines, out_m


def _avx2_pred_on_vec(var: str, hit_set: set[int], tmp_prefix: str) -> tuple[list[str], str]:
    """Generate pure AVX2 expressions computing a 32-bit mask (`uint32_t`) on `__m256i <var>`."""
    if not hit_set:
        return [f"uint32_t {tmp_prefix} = 0U;"], tmp_prefix
    if hit_set == set(range(0x80, 0x100)):
        return [f"uint32_t {tmp_prefix} = (uint32_t)_mm256_movemask_epi8({var});"], tmp_prefix
    intervals = _decompose_intervals(hit_set)
    lines: list[str] = []
    terms: list[str] = []
    for idx, (lo, hi) in enumerate(intervals):
        t = f"{tmp_prefix}_{idx}"
        if lo == hi:
            lines.append(f"__m256i {t} = _mm256_cmpeq_epi8({var}, _mm256_set1_epi8((char){lo}U));")
        else:
            span = hi - lo
            shifted = f"{tmp_prefix}_sh_{idx}"
            lines.append(f"__m256i {shifted} = _mm256_sub_epi8({var}, _mm256_set1_epi8((char){lo}U));")
            lines.append(
                f"__m256i {t} = _mm256_cmpeq_epi8(_mm256_min_epu8({shifted}, _mm256_set1_epi8((char){span}U)), {shifted});"
            )
        terms.append(t)
    acc = terms[0]
    for idx, t in enumerate(terms[1:], start=1):
        nxt = f"{tmp_prefix}_or_{idx}"
        lines.append(f"__m256i {nxt} = _mm256_or_si256({acc}, {t});")
        acc = nxt
    out_m = f"{tmp_prefix}_mask"
    lines.append(f"uint32_t {out_m} = (uint32_t)_mm256_movemask_epi8({acc});")
    return lines, out_m


def _avx512_pred_on_vec(var: str, hit_set: set[int], tmp_prefix: str) -> tuple[list[str], str]:
    """Generate AVX-512BW expressions computing a 64-bit mask (`uint64_t`) on `__m512i <var>`."""
    if not hit_set:
        return [f"uint64_t {tmp_prefix} = 0ULL;"], tmp_prefix
    if hit_set == set(range(0x80, 0x100)):
        return [f"uint64_t {tmp_prefix} = (uint64_t)_mm512_movepi8_mask({var});"], tmp_prefix
    intervals = _decompose_intervals(hit_set)
    lines: list[str] = []
    terms: list[str] = []
    for idx, (lo, hi) in enumerate(intervals):
        t = f"{tmp_prefix}_{idx}"
        if lo == hi:
            lines.append(f"uint64_t {t} = (uint64_t)_mm512_cmpeq_epi8_mask({var}, _mm512_set1_epi8((char){lo}U));")
        elif lo == 0:
            lines.append(f"uint64_t {t} = (uint64_t)_mm512_cmple_epu8_mask({var}, _mm512_set1_epi8((char){hi}U));")
        elif hi == 255:
            lines.append(f"uint64_t {t} = (uint64_t)_mm512_cmpge_epu8_mask({var}, _mm512_set1_epi8((char){lo}U));")
        else:
            lines.append(
                f"uint64_t {t} = (uint64_t)(_mm512_cmpge_epu8_mask({var}, _mm512_set1_epi8((char){lo}U)) & "
                f"_mm512_cmple_epu8_mask({var}, _mm512_set1_epi8((char){hi}U)));"
            )
        terms.append(t)
    expr = " | ".join(terms)
    out_m = f"{tmp_prefix}_mask"
    lines.append(f"uint64_t {out_m} = ({expr});")
    return lines, out_m


def _build_fused_kernel_c(
    fused_name: str,
    hit_sets: list[set[int]],
    arch: str,
    cpu: str,
    width_bytes: int,
) -> tuple[str, str]:
    """Synthesize a single-pass shared-load SIMD fused scan kernel returning a packed uint32_t bitmask."""
    body: list[str] = []
    body.append("uint32_t _res = 0U;")

    if arch == "aarch64":
        hdr = "#include <arm_neon.h>\n#include <stdint.h>\n"
        n_chunks = width_bytes // 16
        for c in range(n_chunks):
            body.append(f"uint8x16_t v{c} = vld1q_u8(p + {c * 16}U);")
        for i, hs in enumerate(hit_sets):
            chunk_masks: list[str] = []
            for c in range(n_chunks):
                ls, mvar = _neon_pred_on_vec(f"v{c}", hs, f"p{i}_c{c}")
                body.extend(ls)
                chunk_masks.append(mvar)
            acc = chunk_masks[0]
            for c_idx, cm in enumerate(chunk_masks[1:], start=1):
                nxt = f"p{i}_agg_{c_idx}"
                body.append(f"uint8x16_t {nxt} = vorrq_u8({acc}, {cm});")
                acc = nxt
            body.append(f"if (vmaxvq_u8({acc}) != 0U) {{ _res |= (1U << {i}U); }}")
        variant = f"neon_{width_bytes}b_fused"
    else:
        use_avx512 = width_bytes == 64 and cpu in ("znver5", "znver4", "skylake-avx512", "icelake-client", "sapphirerapids")
        use_avx2 = (width_bytes >= 32) and not use_avx512 and cpu not in ("x86-64", "x86-64-v2")
        if use_avx512:
            hdr = "#include <immintrin.h>\n#include <stdint.h>\n"
            body.append("__m512i v0 = _mm512_loadu_si512((const void *)p);")
            for i, hs in enumerate(hit_sets):
                ls, mvar = _avx512_pred_on_vec("v0", hs, f"p{i}")
                body.extend(ls)
                body.append(f"if ({mvar} != 0ULL) {{ _res |= (1U << {i}U); }}")
            variant = "avx512_zmm64_fused"
        elif use_avx2:
            hdr = "#include <immintrin.h>\n#include <stdint.h>\n"
            n_chunks = width_bytes // 32
            for c in range(n_chunks):
                body.append(f"__m256i v{c} = _mm256_loadu_si256((const __m256i *)(const void *)(p + {c * 32}U));")
            for i, hs in enumerate(hit_sets):
                chunk_masks = []
                for c in range(n_chunks):
                    ls, mvar = _avx2_pred_on_vec(f"v{c}", hs, f"p{i}_c{c}")
                    body.extend(ls)
                    chunk_masks.append(mvar)
                combined = " | ".join(chunk_masks)
                body.append(f"if (({combined}) != 0U) {{ _res |= (1U << {i}U); }}")
            variant = f"avx2_ymm{width_bytes}_fused"
        else:
            hdr = "#include <emmintrin.h>\n#include <stdint.h>\n"
            n_chunks = width_bytes // 16
            for c in range(n_chunks):
                body.append(f"__m128i v{c} = _mm_loadu_si128((const __m128i *)(const void *)(p + {c * 16}U));")
            for i, hs in enumerate(hit_sets):
                chunk_masks = []
                for c in range(n_chunks):
                    ls, mvar = _sse2_pred_on_vec(f"v{c}", hs, f"p{i}_c{c}")
                    body.extend(ls)
                    chunk_masks.append(mvar)
                combined = " | ".join(chunk_masks)
                body.append(f"if (({combined}) != 0U) {{ _res |= (1U << {i}U); }}")
            variant = f"sse2_xmm{width_bytes}_fused"

    body.append("return _res;")
    indented = "\n".join(f"  {ln}" for ln in body)
    c_code = f"{hdr}static inline uint32_t {fused_name}(const uint8_t *p) {{\n{indented}\n}}\n"
    return c_code, variant


def fuse_byte_scans(
    source_path: Path,
    fn_names: list[str],
    tc: Toolchain,
    *,
    width_bytes: int = 16,
    evidence: str = "lhs-implied",
    fused_name: str = "popt_fused_scan",
    include_dirs: list[Path] | None = None,
    out_dir: Path | None = None,
    force: bool = False,
) -> dict:
    """Fuse 2..4 read-only byte-scan predicates into a single-pass SIMD kernel and prove all projections via F* LRAT."""
    source_path = source_path.resolve()
    if not source_path.is_file():
        raise ValueError(f"source file not found: {source_path}")
    if len(fn_names) < 2 or len(fn_names) > 4:
        raise ValueError(f"fuse-scans requires 2 to 4 functions, got {len(fn_names)}")
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    validate_c_identifier(fused_name, "fused_name")
    for fn in fn_names:
        validate_c_identifier(fn, "fn_name")
    if out_dir is not None:
        _check_no_symlinks_in_path(out_dir)

    fp_mode = "lhs-implied" if evidence == "lhs-implied" else "window"
    eff_includes = [source_path.parent] + list(include_dirs or [])

    # 1. Extract truth tables for each constituent predicate
    hit_sets: list[set[int]] = []
    fn_kinds: list[str] = []
    for fn in fn_names:
        kind, hs = extract_byte_truth_table(
            source_path,
            fn,
            "none",
            tc,
            include_dirs=eff_includes,
            width_bytes=width_bytes,
        )
        if kind != "any_true":
            raise ValueError(f"fuse-scans expects boolean any_true predicates, but {fn!r} has kind={kind!r}")
        hit_sets.append(hs)
        fn_kinds.append(kind)

    # 2. Synthesize single-pass fused kernel
    fused_c, variant = _build_fused_kernel_c(fused_name, hit_sets, tc.arch, tc.cpu, width_bytes)

    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    projections: list[dict] = []
    staged_bundles: list[tuple[int, str, Path]] = []
    all_proved = True
    separate_total_insns = 0
    separate_total_bytes = 0

    with tempfile.TemporaryDirectory(prefix="popt-fuse-") as tmp_str:
        tmp = Path(tmp_str)
        fused_h = tmp / "fused.h"
        fused_h.write_text(fused_c, encoding="utf-8")

        # Measure fused kernel standalone machine code
        fused_art = compile_kernel(
            source_path=fused_h,
            fn_name=fused_name,
            use_site="none",
            out_dir=tmp / "fused_art",
            toolchain=tc,
            wrapper_sym="pulse_opt_target",
        )
        fused_insns = fused_art.features.insn_count
        fused_bytes = fused_art.features.code_bytes

        # 3. Independently prove each projection: ((fused(p) >> i) & 1U) == (fn_i(p) != 0U)
        for i, fn in enumerate(fn_names):
            lhs_art = compile_kernel(
                source_path=source_path,
                fn_name=fn,
                use_site="ne0",
                out_dir=tmp / f"lhs_{i}",
                toolchain=tc,
                include_dirs=eff_includes,
                wrapper_sym="pulse_opt_target",
            )
            separate_total_insns += lhs_art.features.insn_count
            separate_total_bytes += lhs_art.features.code_bytes

            proj_h = tmp / f"proj_{i}.h"
            proj_h.write_text(
                f"{fused_c}\nstatic inline uint32_t _popt_proj_{i}(const uint8_t *p) {{\n"
                f"  return ({fused_name}(p) >> {i}U) & 1U;\n"
                f"}}\n",
                encoding="utf-8",
            )
            rhs_art = compile_kernel(
                source_path=proj_h,
                fn_name=f"_popt_proj_{i}",
                use_site="none",
                out_dir=tmp / f"rhs_{i}",
                toolchain=tc,
                wrapper_sym="pulse_opt_target",
            )

            staged = tmp / f"bundle_proj_{i}_{fn}"
            p_res = _run_bounded(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "prove-pair",
                    "--a",
                    str(lhs_art.ll_path),
                    lhs_art.wrapper_symbol,
                    "--b",
                    str(rhs_art.ll_path),
                    rhs_art.wrapper_symbol,
                    "--bytes",
                    str(width_bytes),
                    "--fuel",
                    str(max(64, width_bytes * 4)),
                    "--footprint",
                    fp_mode,
                    "--emit-bundle",
                    str(staged),
                ],
                timeout=30,
            )
            p_out = (p_res.stdout + "\n" + p_res.stderr).strip()
            proved = (not p_res.timed_out) and p_res.returncode == 0 and ("verdict: Equal (checked)" in p_out)
            replayed = False
            pub_path: str | None = None
            if proved:
                r_res = _run_bounded(
                    [
                        sys.executable,
                        str(bundle_tool),
                        "--root",
                        str(tc.pulse_equiv_root),
                        "replay-pair",
                        "--bundle",
                        str(staged),
                    ],
                    timeout=20,
                    env=env_nosolver,
                )
                replayed = (not r_res.timed_out) and r_res.returncode == 0 and ("verdict: Equal (replayed)" in r_res.stdout)
                if replayed:
                    staged_bundles.append((i, fn, staged))

            ok = proved and replayed
            if not ok:
                all_proved = False
            projections.append(
                {
                    "bit_index": i,
                    "fn_name": fn,
                    "hit_set_size": len(hit_sets[i]),
                    "lhs_insns": lhs_art.features.insn_count,
                    "lhs_bytes": lhs_art.features.code_bytes,
                    "verified": ok,
                    "proof_verdict": "Equal (checked+replayed)" if ok else (
                        "replay_failed" if proved else (p_out.splitlines()[-1] if p_out else f"exit={p_res.returncode}")
                    ),
                    "bundle_dir": None,
                }
            )

        # Publish all projection bundles ONLY after every projection is proved & replayed
        if out_dir is not None and all_proved:
            out_dir.mkdir(parents=True, exist_ok=True)
            hp_chk = out_dir / f"{fused_name}.h"
            rep_chk = out_dir / "fuse_report.json"
            for p_chk in (hp_chk, rep_chk):
                _check_no_symlinks_in_path(p_chk)
                if p_chk.is_symlink():
                    raise ValueError(f"refusing to overwrite symlink: {p_chk}")
                if p_chk.exists() and not force:
                    raise FileExistsError(f"output file already exists (use --force): {p_chk}")
            for i, fn, staged in staged_bundles:
                published = publish_bundle_dir(staged, out_dir / f"bundle_proj_{i}_{fn}", force=force)
                projections[i]["bundle_dir"] = str(published)

    # Generate optional arbitrary-length single-pass span wrapper (block-proved + scalar tail)
    bit_macros = "\n".join(
        f"#define {fused_name.upper()}_BIT_{fn.upper()} (1U << {i}U)" for i, fn in enumerate(fn_names)
    )
    all_bits_mask = (1 << len(fn_names)) - 1
    tail_checks: list[str] = []
    for i, hs in enumerate(hit_sets):
        ivs = _decompose_intervals(hs)
        if not ivs:
            continue
        conds = []
        for lo, hi in ivs:
            if lo == hi:
                conds.append(f"b == {lo}U")
            elif lo == 0:
                conds.append(f"b <= {hi}U")
            elif hi == 255:
                conds.append(f"b >= {lo}U")
            else:
                conds.append(f"(b >= {lo}U && b <= {hi}U)")
        expr_tail = " || ".join(f"({c})" for c in conds) if len(conds) > 1 else conds[0]
        tail_checks.append(f"    if ({expr_tail}) {{ acc |= (1U << {i}U); }}")
    tail_body = "\n".join(tail_checks)
    span_wrapper_c = (
        f"/* Auto-generated by pulse-opt fuse-scans (all {len(fn_names)} block projections F* LRAT proved) */\n"
        f"#pragma once\n"
        f"#include <stddef.h>\n"
        f"{fused_c}\n"
        f"{bit_macros}\n\n"
        f"/* Single-pass arbitrary-length fused scan ({width_bytes}B SIMD blocks + scalar tail). */\n"
        f"static inline uint32_t {fused_name}_span(const uint8_t *p, size_t len) {{\n"
        f"  uint32_t acc = 0U;\n"
        f"  size_t i = 0U;\n"
        f"  while (len - i >= {width_bytes}U) {{\n"
        f"    acc |= {fused_name}(p + i);\n"
        f"    if (acc == {all_bits_mask}U) {{ return acc; }}\n"
        f"    i += {width_bytes}U;\n"
        f"  }}\n"
        f"  while (i < len) {{\n"
        f"    uint8_t b = p[i];\n"
        f"{tail_body}\n"
        f"    if (acc == {all_bits_mask}U) {{ return acc; }}\n"
        f"    i++;\n"
        f"  }}\n"
        f"  return acc;\n"
        f"}}\n"
    )

    header_path: str | None = None
    if out_dir is not None and all_proved:
        out_dir.mkdir(parents=True, exist_ok=True)
        hp = out_dir / f"{fused_name}.h"
        _safe_write_text(hp, span_wrapper_c)
        header_path = str(hp)

    result = {
        "schema": FUSE_SCHEMA,
        "cpu": tc.cpu,
        "arch": tc.arch,
        "width_bytes": width_bytes,
        "evidence": evidence,
        "footprint_mode": fp_mode,
        "fused_name": fused_name,
        "variant": variant,
        "verified": all_proved,
        "proof_scope": "fixed_width_block_projections_proved",
        "assurance": (
            make_assurance(
                "certificate_checked",
                f"fixed_width_{width_bytes}B_all_{len(fn_names)}_projections",
                [f"footprint_mode={fp_mode}", "scalar_tail_for_arbitrary_len_span"],
            )
            if all_proved
            else None
        ),
        "assumption_notice": (
            f"All {len(fn_names)} fixed-width ({width_bytes}B) projections ((fused(p) >> i) & 1) == (fn_i(p) != 0) "
            f"are F* LRAT proved under footprint_mode={fp_mode}; `{fused_name}_span` applies the proved "
            f"{width_bytes}B block kernel plus a scalar tail loop."
        ),
        "separate_total_insns": separate_total_insns,
        "separate_total_bytes": separate_total_bytes,
        "fused_insns": fused_insns,
        "fused_bytes": fused_bytes,
        "insn_delta": fused_insns - separate_total_insns,
        "bytes_delta": fused_bytes - separate_total_bytes,
        "projections": projections,
        "fused_c": fused_c,
        "header_path": header_path,
    }
    if out_dir is not None and all_proved:
        _safe_write_text(out_dir / "fuse_report.json", json.dumps(result, indent=2))
    return result


FUSE_MASKS_SCHEMA = "popt-fuse-masks-v1"


def _neon_fullmask_pred_on_vec(var: str, hit_set: set[int], tmp_prefix: str) -> tuple[list[str], str]:
    """Generate NEON expressions computing exact `0x00/0xFF` lane masks on `uint8x16_t <var>`."""
    from .g1_synth import solve_two_nibble_lut

    if not hit_set:
        return [f"uint8x16_t {tmp_prefix} = vdupq_n_u8(0);"], tmp_prefix
    if len(hit_set) == 256:
        return [f"uint8x16_t {tmp_prefix} = vdupq_n_u8(0xFFU);"], tmp_prefix
    if hit_set == set(range(0x80, 0x100)):
        return [f"uint8x16_t {tmp_prefix} = vcgeq_u8({var}, vdupq_n_u8(0x80U));"], tmp_prefix
    intervals = _decompose_intervals(hit_set)
    if len(intervals) <= 3:
        return _neon_pred_on_vec(var, hit_set, tmp_prefix)
    two_nib = solve_two_nibble_lut(hit_set)
    if two_nib is not None:
        lo_lut, hi_lut, _ = two_nib
        lo_vals = ", ".join(f"{x}U" for x in lo_lut)
        hi_vals = ", ".join(f"{x}U" for x in hi_lut)
        lines = [
            f"static const uint8_t {tmp_prefix}_lo_lut[16] = {{{lo_vals}}};",
            f"static const uint8_t {tmp_prefix}_hi_lut[16] = {{{hi_vals}}};",
            f"uint8x16_t {tmp_prefix}_mlo = vqtbl1q_u8(vld1q_u8({tmp_prefix}_lo_lut), vandq_u8({var}, vdupq_n_u8(0x0FU)));",
            f"uint8x16_t {tmp_prefix}_mhi = vqtbl1q_u8(vld1q_u8({tmp_prefix}_hi_lut), vshrq_n_u8({var}, 4));",
            f"uint8x16_t {tmp_prefix} = vtstq_u8({tmp_prefix}_mlo, {tmp_prefix}_mhi);",
        ]
        return lines, tmp_prefix
    return _neon_pred_on_vec(var, hit_set, tmp_prefix)


def _generate_fused_masks_c(
    fn_names: list[str],
    hit_sets: list[set[int]],
    fused_name: str,
    arch: str,
) -> tuple[str, str]:
    """Generate a single-load 16B multi-mask SIMD function returning packed `uint64_t` (16 bits per mask)."""
    from .g1_synth import _neon_shrn_mask16_lines

    if arch == "aarch64":
        lines = ["  uint8x16_t v = vld1q_u8(p);"]
        pack_terms: list[str] = []
        for idx, hs in enumerate(hit_sets):
            plines, pvar = _neon_fullmask_pred_on_vec("v", hs, f"h{idx}")
            for pl in plines:
                lines.append(f"  {pl}")
            for ml in _neon_shrn_mask16_lines(pvar, f"m{idx}"):
                lines.append(ml)
            pack_terms.append(f"(m{idx} << {idx * 16}U)" if idx > 0 else f"m{idx}")
        lines.append(f"  return {' | '.join(pack_terms)};")
        code = (
            "#include <arm_neon.h>\n"
            "#include <stdint.h>\n"
            f"/* Single-load 16B multi-mask fusion ({len(fn_names)} x 16-bit masks packed into uint64_t) */\n"
            f"static inline uint64_t {fused_name}(const uint8_t *p) {{\n"
            + "\n".join(lines)
            + "\n}\n"
        )
        return code, "neon16_fused_masks"

    if arch == "x86_64":
        lines = ["  __m128i v = _mm_loadu_si128((const __m128i *)p);"]
        pack_terms = []
        for idx, hs in enumerate(hit_sets):
            plines, mvar = _sse2_pred_on_vec("v", hs, f"h{idx}")
            for pl in plines:
                lines.append(f"  {pl}")
            pack_terms.append(f"(((uint64_t){mvar}) << {idx * 16}U)" if idx > 0 else f"((uint64_t){mvar})")
        lines.append(f"  return {' | '.join(pack_terms)};")
        code = (
            "#include <emmintrin.h>\n"
            "#include <stdint.h>\n"
            f"/* Single-load 16B multi-mask fusion ({len(fn_names)} x 16-bit masks packed into uint64_t) */\n"
            f"static inline uint64_t {fused_name}(const uint8_t *p) {{\n"
            + "\n".join(lines)
            + "\n}\n"
        )
        return code, "sse2_16_fused_masks"

    raise ValueError(f"unsupported arch for fuse-masks: {arch!r}")


def fuse_masks(
    source_path: Path,
    fn_names: list[str],
    tc: Toolchain,
    *,
    width_bytes: int = 16,
    fused_name: str = "pulse_opt_fused_masks",
    include_dirs: list[Path] | None = None,
    out_dir: Path | None = None,
    force: bool = False,
    evidence: str = "lhs-implied",
) -> dict:
    """Fuse 2..4 16B lane-mask functions into one single-load `uint64_t` kernel and F* LRAT prove every 16-bit projection."""
    if len(fn_names) < 2 or len(fn_names) > 4:
        raise ValueError(f"fuse-scans --mode mask requires 2 to 4 functions (got {len(fn_names)})")
    if width_bytes != 16:
        raise ValueError(f"fuse-scans --mode mask currently supports --bytes 16 (got {width_bytes})")
    validate_c_identifier(fused_name, "fused_name")
    for fn in fn_names:
        validate_c_identifier(fn, "fn_name")
    if evidence not in ("lhs-implied", "user-asserted"):
        raise ValueError(f"unsupported evidence {evidence!r}")
    fp_mode = "lhs-implied" if evidence == "lhs-implied" else "window"

    source_path = source_path.resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"source file not found: {source_path}")
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {bundle_tool}")

    eff_includes = list(include_dirs or [])
    hit_sets: list[set[int]] = []
    for fn in fn_names:
        kind, hs = extract_byte_truth_table(
            source_path, fn, "none", tc, eff_includes, width_bytes=width_bytes, reduction="mask"
        )
        if kind != "match_mask":
            raise ValueError(f"{fn} did not classify as match_mask (got {kind!r})")
        hit_sets.append(hs)

    fused_c, variant = _generate_fused_masks_c(fn_names, hit_sets, fused_name, tc.arch)

    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    projections: list[dict] = []
    separate_total_insns = 0
    separate_total_bytes = 0
    all_proved = True

    with tempfile.TemporaryDirectory(prefix="popt-fuse-masks-") as td:
        tmp = Path(td)
        # Measure fused kernel via a uint64_t wrapper
        fused_wrap_c = tmp / "fused_wrap.c"
        fused_wrap_c.write_text(
            f"{fused_c}\nuint64_t pulse_opt_fused_entry(const uint8_t *p) {{ return {fused_name}(p); }}\n",
            encoding="utf-8",
        )
        fused_obj = tmp / "fused_wrap.o"
        try:
            subprocess.run(
                tc.clang_base_flags() + ["-c", str(fused_wrap_c), "-o", str(fused_obj)],
                check=True, timeout=30, capture_output=True, text=True,
            )
        except subprocess.SubprocessError as exc:
            raise RuntimeError(f"failed to compile fused multi-mask wrapper: {exc}") from exc
        from .ir_pipeline import _extract_machine_fingerprint
        _, f_feat, _ = _extract_machine_fingerprint(tc.objdump, fused_obj, "pulse_opt_fused_entry")
        fused_insns = f_feat.insn_count
        fused_bytes = f_feat.code_bytes

        staged_bundles: list[tuple[int, str, Path]] = []
        for i, fn in enumerate(fn_names):
            lhs_art = compile_kernel(
                source_path=source_path,
                fn_name=fn,
                use_site="none",
                out_dir=tmp / f"lhs_{i}",
                toolchain=tc,
                include_dirs=eff_includes,
                wrapper_sym="pulse_opt_target",
            )
            separate_total_insns += lhs_art.features.insn_count
            separate_total_bytes += lhs_art.features.code_bytes

            proj_h = tmp / f"proj_{i}.h"
            proj_h.write_text(
                f"{fused_c}\nstatic inline uint32_t _popt_mask_proj_{i}(const uint8_t *p) {{\n"
                f"  return (uint32_t)(({fused_name}(p) >> {i * 16}U) & 0xFFFFULL);\n"
                f"}}\n",
                encoding="utf-8",
            )
            rhs_art = compile_kernel(
                source_path=proj_h,
                fn_name=f"_popt_mask_proj_{i}",
                use_site="none",
                out_dir=tmp / f"rhs_{i}",
                toolchain=tc,
                wrapper_sym="pulse_opt_target",
            )

            staged = tmp / f"bundle_mask_proj_{i}_{fn}"
            lhs_ll_used = lhs_art.ll_path
            lhs_ir_mode = "o3"

            def _run_prove_mask(lhs_ll_arg: str) -> _ProcResult:
                shutil.rmtree(staged, ignore_errors=True)
                return _run_bounded(
                    [
                        sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root),
                        "prove-pair", "--a", str(lhs_ll_arg), lhs_art.wrapper_symbol,
                        "--b", str(rhs_art.ll_path), rhs_art.wrapper_symbol,
                        "--bytes", str(width_bytes), "--fuel", "256",
                        "--footprint", fp_mode, "--emit-bundle", str(staged),
                    ],
                    timeout=45,
                )

            assert lhs_ll_used is not None
            p_res = _run_prove_mask(lhs_ll_used)
            p_out = (p_res.stdout + "\n" + p_res.stderr).strip()
            if p_res.returncode != 0 and "'poison' operands are not supported" in p_out and "a.ll" in p_out:
                lhs_nv = compile_kernel(
                    source_path=source_path,
                    fn_name=fn,
                    use_site="none",
                    out_dir=tmp / f"lhs_nv_{i}",
                    toolchain=tc,
                    include_dirs=eff_includes,
                    wrapper_sym="pulse_opt_target",
                    extra_flags=["-fno-vectorize", "-fno-slp-vectorize"],
                )
                lhs_ll_used = lhs_nv.ll_path
                lhs_ir_mode = "scalar_no_vectorize"
                assert lhs_ll_used is not None
                p_res = _run_prove_mask(lhs_ll_used)
                p_out = (p_res.stdout + "\n" + p_res.stderr).strip()

            proved = (not p_res.timed_out) and p_res.returncode == 0 and ("verdict: Equal (checked)" in p_out)
            replayed = False
            if proved:
                r_res = _run_bounded(
                    [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(staged)],
                    timeout=20, env=env_nosolver,
                )
                replayed = (not r_res.timed_out) and r_res.returncode == 0 and ("verdict: Equal (replayed)" in r_res.stdout)
                if replayed:
                    staged_bundles.append((i, fn, staged))

            ok = proved and replayed
            if not ok:
                all_proved = False
            projections.append(
                {
                    "lane_shift": i * 16,
                    "fn_name": fn,
                    "hit_set_size": len(hit_sets[i]),
                    "lhs_insns": lhs_art.features.insn_count,
                    "lhs_bytes": lhs_art.features.code_bytes,
                    "lhs_ir_mode": lhs_ir_mode,
                    "verified": ok,
                    "proof_verdict": (
                        "Equal (checked+replayed)" if (ok and lhs_ir_mode == "o3")
                        else "Equal (checked+replayed, lhs=-fno-vectorize)" if ok
                        else ("replay_failed" if proved else (p_out.splitlines()[-1] if p_out else f"exit={p_res.returncode}"))
                    ),
                    "bundle_dir": None,
                }
            )

        header_path: str | None = None
        if out_dir is not None and all_proved:
            out_dir.mkdir(parents=True, exist_ok=True)
            hp_chk = out_dir / f"{fused_name}.h"
            rep_chk = out_dir / "fuse_masks_report.json"
            for p_chk in (hp_chk, rep_chk):
                _check_no_symlinks_in_path(p_chk)
                if p_chk.is_symlink():
                    raise ValueError(f"refusing to overwrite symlink: {p_chk}")
                if p_chk.exists() and not force:
                    raise FileExistsError(f"output file already exists (use --force): {p_chk}")
            for i, fn, staged in staged_bundles:
                published = publish_bundle_dir(staged, out_dir / f"bundle_mask_proj_{i}_{fn}", force=force)
                projections[i]["bundle_dir"] = str(published)
            shift_macros = "\n".join(
                f"#define {fused_name.upper()}_SHIFT_{i}_{fn.upper()} ({i * 16}U)" for i, fn in enumerate(fn_names)
            )
            full_hdr = f"#pragma once\n{fused_c}\n{shift_macros}\n"
            _safe_write_text(hp_chk, full_hdr)
            header_path = str(hp_chk)

    any_nv = any(p.get("lhs_ir_mode") == "scalar_no_vectorize" for p in projections)
    result = {
        "schema": FUSE_MASKS_SCHEMA,
        "mode": "mask",
        "cpu": tc.cpu,
        "arch": tc.arch,
        "width_bytes": width_bytes,
        "evidence": evidence,
        "footprint_mode": fp_mode,
        "fused_name": fused_name,
        "variant": variant,
        "verified": all_proved,
        "assurance": (
            make_assurance(
                "certificate_checked",
                f"fixed_width_16B_all_{len(fn_names)}_mask_projections",
                [f"footprint_mode={fp_mode}"]
                + (["lhs_ir_mode=scalar_no_vectorize"] if any_nv else []),
            )
            if all_proved
            else None
        ),
        "separate_total_insns": separate_total_insns,
        "separate_total_bytes": separate_total_bytes,
        "fused_insns": fused_insns,
        "fused_bytes": fused_bytes,
        "insn_delta": fused_insns - separate_total_insns,
        "bytes_delta": fused_bytes - separate_total_bytes,
        "projections": projections,
        "fused_c": fused_c,
        "header_path": header_path,
    }
    if out_dir is not None and all_proved:
        _safe_write_text(out_dir / "fuse_masks_report.json", json.dumps(result, indent=2))
    return result
