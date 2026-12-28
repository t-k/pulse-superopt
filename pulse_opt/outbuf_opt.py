"""Output-buffer SIMD transformation synthesizer (`pulse-opt suggest-transform`).

Targets lane-wise byte transformations with signature `void fn(const uint8_t *in, uint8_t *out)`
of width 16, 32, or 64 bytes (e.g., `ascii_tolower`, `ascii_toupper`, `xor_mask`, `const_fill`),
synthesizes AArch64 NEON and AMD Zen 5 AVX-512 candidates, and proves soundness via F*-extracted
PulseEquiv LRAT with `--out-param 1 --out-bytes N --out-init poison` + solver-free replay.
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .reprove import validate_safe_out_dir
from .build_driver import _check_proof_bundle
from .span_opt import _CSource
from .cegis_plug import _run_bounded, publish_bundle_dir
from .g1_synth import AVX2_CPUS, AVX512_CPUS, CandidateSpec
from .ir_pipeline import check_direct_target, compare_artifacts, compile_kernel, outbuf_call_guard, validate_c_identifier, wrapper_macro_guard
from .toolchain import Toolchain, prove_subprocess_env


@dataclass(frozen=True)
class TransformSpec:
    kind: str  # "const_fill", "xor_mask", "or_mask", "and_mask", "range_add"
    params: dict[str, Any]


def probe_byte_transform_table(
    source_path: Path,
    fn_name: str,
    width_bytes: int,
    tc: Toolchain,
    include_dirs: list[Path] | None = None,
    *, original_source: Path | None = None, overlay: list[str] | None = None,
) -> list[int]:
    """Concretely evaluate a trusted local `void fn(const uint8_t *in, uint8_t *out)` on all 256 bytes."""
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    validate_c_identifier(fn_name, "fn_name")
    probe_c = (
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <string.h>\n"
        + wrapper_macro_guard("main", "inb", "outb", "b", "i", "printf", "__builtin_memset", "_Alignas")
        + outbuf_call_guard(fn_name)
        + "int main(void) {\n"
        f"  _Alignas(64) uint8_t inb[{width_bytes}];\n"
        f"  _Alignas(64) uint8_t outb[{width_bytes}];\n"
        "  for (unsigned b = 0; b < 256U; b++) {\n"
        f"    __builtin_memset(inb, (int)b, {width_bytes});\n"
        f"    __builtin_memset(outb, 0xA5, {width_bytes});\n"
        f"    {fn_name}(inb, outb);\n"
        f"    for (int i = 1; i < {width_bytes}; i++) {{\n"
        "      if (outb[i] != outb[0]) { fprintf(stderr, \"non-uniform lane output\\n\"); return 2; }\n"
        "    }\n"
        "    printf(\"%u\\n\", (unsigned)outb[0]);\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="popt-xform-probe-") as tmp_str:
        tmp = Path(tmp_str)
        src_c = tmp / "probe.c"
        exe = tmp / "probe"
        src_c.write_text(probe_c, encoding="utf-8")
        inc_flags = list(overlay or []) + [f"-I{d.resolve()}" for d in (include_dirs or [])]
        if original_source is not None:
            inc_flags.extend(["-include", str(original_source.resolve())])
        base = tc.clang_host_flags() + inc_flags + ["-include", str(source_path.resolve())]
        res_c = _run_bounded(base + [str(src_c), "-o", str(exe)], timeout=20)
        if res_c.timed_out or res_c.returncode != 0:
            raise RuntimeError(f"transform probe compile failed: {res_c.stderr.strip()[:600]}")
        check_direct_target(base, str(src_c), "main", fn_name, probe=True)
        res_r = _run_bounded([str(exe)], timeout=10)
        if res_r.timed_out or res_r.returncode != 0:
            raise RuntimeError(f"transform probe failed: {res_r.stderr.strip()[:200]}")
        vals = [int(x) for x in res_r.stdout.strip().splitlines()]
        if len(vals) != 256:
            raise RuntimeError(f"expected 256 output entries, got {len(vals)}")
        return vals


def classify_byte_transform(table: list[int]) -> TransformSpec | None:
    """Classify a 256-entry byte->byte map into a SIMD-synthesizable transform family."""
    if len(table) != 256:
        return None
    if len(set(table)) == 1:
        return TransformSpec("const_fill", {"k": table[0]})
    # Check bitwise XOR / OR / AND with constant mask
    k_xor = table[0]
    if all(((b ^ k_xor) & 0xFF) == table[b] for b in range(256)):
        return TransformSpec("xor_mask", {"k": k_xor})
    k_or = table[0]
    if all(((b | k_or) & 0xFF) == table[b] for b in range(256)):
        return TransformSpec("or_mask", {"k": k_or})
    k_and = table[255]
    if all(((b & k_and) & 0xFF) == table[b] for b in range(256)):
        return TransformSpec("and_mask", {"k": k_and})

    # Check affine range-add: c in [lo, hi] -> (c + delta) & 0xFF, else c
    changed = [b for b in range(256) if table[b] != b]
    if changed:
        lo, hi = changed[0], changed[-1]
        if changed == list(range(lo, hi + 1)):
            delta = (table[lo] - lo) & 0xFF
            if all(((b + delta) & 0xFF) == table[b] for b in changed):
                return TransformSpec("range_add", {"lo": lo, "hi": hi, "delta": delta})

        # Check multi-range affine add (up to 4 disjoint ranges, e.g. swapcase / ROT13)
        ranges: list[tuple[int, int, int]] = []
        r_lo = changed[0]
        r_hi = changed[0]
        r_delta = (table[r_lo] - r_lo) & 0xFF
        for b in changed[1:]:
            d = (table[b] - b) & 0xFF
            if b == r_hi + 1 and d == r_delta:
                r_hi = b
            else:
                ranges.append((r_lo, r_hi, r_delta))
                r_lo = r_hi = b
                r_delta = d
        ranges.append((r_lo, r_hi, r_delta))
        if 2 <= len(ranges) <= 4:
            return TransformSpec("multi_range_add", {"ranges": ranges})

    # Check 16-entry nibble LUT (low nibble `b & 0x0F` or high nibble `b >> 4`)
    if all(table[b] == table[b & 0x0F] for b in range(256)):
        return TransformSpec("low_nibble_lut16", {"lut": [table[i] for i in range(16)]})
    if all(table[b] == table[b & 0xF0] for b in range(256)):
        return TransformSpec("high_nibble_lut16", {"lut": [table[i << 4] for i in range(16)]})

    # Check piecewise-affine with constant default (up to 3 disjoint intervals, e.g. Hex char -> nibble)
    counts: dict[int, int] = {}
    for v in table:
        counts[v] = counts.get(v, 0) + 1
    default_val = max(counts, key=lambda k: counts[k])
    non_def = [b for b in range(256) if table[b] != default_val]
    if non_def:
        pw_ranges: list[tuple[int, int, int]] = []
        r_lo = r_hi = non_def[0]
        r_delta = (table[r_lo] - r_lo) & 0xFF
        for b in non_def[1:]:
            d = (table[b] - b) & 0xFF
            if (b == r_hi + 1 and d == r_delta) or (
                b == r_hi + 2 and d == r_delta and ((r_hi + 1 + r_delta) & 0xFF) == default_val
            ):
                r_hi = b
            else:
                pw_ranges.append((r_lo, r_hi, r_delta))
                r_lo = r_hi = b
                r_delta = d
        pw_ranges.append((r_lo, r_hi, r_delta))
        if 1 <= len(pw_ranges) <= 3:
            # Exhaustive 256-entry reconstruction check before accepting
            ok = True
            for b in range(256):
                pred = default_val
                for lo, hi, delta in pw_ranges:
                    if lo <= b <= hi:
                        pred = (b + delta) & 0xFF
                        break
                if pred != table[b]:
                    ok = False
                    break
            if ok:
                return TransformSpec(
                    "piecewise_affine_default",
                    {"default": default_val, "ranges": pw_ranges},
                )
    return None


def synthesize_transform_candidates(
    spec: TransformSpec,
    width_bytes: int,
    arch: str,
    cpu: str | None = None,
    fn_name: str = "pulse_opt_cand",
) -> list[CandidateSpec]:
    """Synthesize NEON (AArch64) or AVX-512 (Zen 5) output-buffer transform candidates."""
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    validate_c_identifier(fn_name, "fn_name")
    cands: list[CandidateSpec] = []

    if arch == "aarch64":
        n_vecs = width_bytes // 16
        if spec.kind == "const_fill":
            k = spec.params["k"]
            stores = "\n".join(f"  vst1q_u8(out + {i * 16}, vk);" for i in range(n_vecs))
            code = (
                "#include <arm_neon.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                f"  (void)in;\n  uint8x16_t vk = vdupq_n_u8({k}U);\n{stores}\n}}\n"
            )
            cands.append(CandidateSpec(f"neon{width_bytes}_const_fill", "const_fill", "neon_store", code))
        elif spec.kind in ("xor_mask", "or_mask", "and_mask"):
            k = spec.params["k"]
            vop = {"xor_mask": "veorq_u8", "or_mask": "vorrq_u8", "and_mask": "vandq_u8"}[spec.kind]
            body = "\n".join(
                f"  vst1q_u8(out + {i * 16}, {vop}(vld1q_u8(in + {i * 16}), vk));" for i in range(n_vecs)
            )
            code = (
                "#include <arm_neon.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                f"  uint8x16_t vk = vdupq_n_u8({k}U);\n{body}\n}}\n"
            )
            cands.append(CandidateSpec(f"neon{width_bytes}_{spec.kind}", spec.kind, "neon_store", code))
        elif spec.kind == "range_add":
            lo, hi, delta = spec.params["lo"], spec.params["hi"], spec.params["delta"]
            span = hi - lo
            lines = [
                f"  uint8x16_t vlo = vdupq_n_u8({lo}U);",
                f"  uint8x16_t vspan = vdupq_n_u8({span}U);",
                f"  uint8x16_t vdelta = vdupq_n_u8({delta}U);",
            ]
            for i in range(n_vecs):
                lines.append(f"  uint8x16_t v{i} = vld1q_u8(in + {i * 16});")
                lines.append(f"  uint8x16_t m{i} = vcleq_u8(vsubq_u8(v{i}, vlo), vspan);")
                lines.append(f"  vst1q_u8(out + {i * 16}, vaddq_u8(v{i}, vandq_u8(m{i}, vdelta)));")
            code = (
                "#include <arm_neon.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                + "\n".join(lines)
                + "\n}\n"
            )
            cands.append(CandidateSpec(f"neon{width_bytes}_range_add", "range_add", "neon_store", code))
        elif spec.kind == "multi_range_add":
            ranges = spec.params["ranges"]
            lines: list[str] = []
            for r_idx, (lo, hi, delta) in enumerate(ranges):
                lines.append(f"  uint8x16_t vlo{r_idx} = vdupq_n_u8({lo}U);")
                lines.append(f"  uint8x16_t vspan{r_idx} = vdupq_n_u8({hi - lo}U);")
                lines.append(f"  uint8x16_t vdelta{r_idx} = vdupq_n_u8({delta}U);")
            for i in range(n_vecs):
                lines.append(f"  uint8x16_t v{i} = vld1q_u8(in + {i * 16});")
                lines.append(f"  uint8x16_t acc{i} = v{i};")
                for r_idx in range(len(ranges)):
                    lines.append(f"  uint8x16_t m{i}_{r_idx} = vcleq_u8(vsubq_u8(v{i}, vlo{r_idx}), vspan{r_idx});")
                    lines.append(f"  acc{i} = vaddq_u8(acc{i}, vandq_u8(m{i}_{r_idx}, vdelta{r_idx}));")
                lines.append(f"  vst1q_u8(out + {i * 16}, acc{i});")
            code = (
                "#include <arm_neon.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                + "\n".join(lines)
                + "\n}\n"
            )
            cands.append(CandidateSpec(f"neon{width_bytes}_multi_range_add", "multi_range_add", "neon_store", code))
        elif spec.kind in ("low_nibble_lut16", "high_nibble_lut16"):
            lut_vals = ", ".join(f"{x}U" for x in spec.params["lut"])
            idx_expr = (
                lambda vname: f"vandq_u8({vname}, vdupq_n_u8(0x0FU))"
                if spec.kind == "low_nibble_lut16"
                else f"vshrq_n_u8({vname}, 4)"
            )
            lines = [
                f"  static const uint8_t lut_data[16] = {{{lut_vals}}};",
                "  uint8x16_t lut = vld1q_u8(lut_data);",
            ]
            for i in range(n_vecs):
                lines.append(f"  uint8x16_t v{i} = vld1q_u8(in + {i * 16});")
                lines.append(f"  vst1q_u8(out + {i * 16}, vqtbl1q_u8(lut, {idx_expr(f'v{i}')}));")
            code = (
                "#include <arm_neon.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                + "\n".join(lines)
                + "\n}\n"
            )
            cands.append(CandidateSpec(f"neon{width_bytes}_{spec.kind}", spec.kind, "neon_tbl", code))
        elif spec.kind == "piecewise_affine_default":
            default_val = spec.params["default"]
            ranges = spec.params["ranges"]
            lines = [f"  uint8x16_t vdef = vdupq_n_u8({default_val}U);"]
            for r_idx, (lo, hi, delta) in enumerate(ranges):
                lines.append(f"  uint8x16_t vlo{r_idx} = vdupq_n_u8({lo}U);")
                lines.append(f"  uint8x16_t vspan{r_idx} = vdupq_n_u8({hi - lo}U);")
                lines.append(f"  uint8x16_t vdelta{r_idx} = vdupq_n_u8({delta}U);")
            for i in range(n_vecs):
                lines.append(f"  uint8x16_t v{i} = vld1q_u8(in + {i * 16});")
                lines.append(f"  uint8x16_t res{i} = vdef;")
                for r_idx in range(len(ranges)):
                    lines.append(f"  uint8x16_t m{i}_{r_idx} = vcleq_u8(vsubq_u8(v{i}, vlo{r_idx}), vspan{r_idx});")
                    lines.append(f"  res{i} = vbslq_u8(m{i}_{r_idx}, vaddq_u8(v{i}, vdelta{r_idx}), res{i});")
                lines.append(f"  vst1q_u8(out + {i * 16}, res{i});")
            code = (
                "#include <arm_neon.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                + "\n".join(lines)
                + "\n}\n"
            )
            cands.append(CandidateSpec(f"neon{width_bytes}_piecewise_affine_default", "piecewise_affine_default", "neon_bsl", code))
        return cands

    if arch == "x86_64" and (cpu in AVX512_CPUS or cpu is None):
        if width_bytes == 16:
            pref, vty, mty = "_mm", "__m128i", "__mmask16"
            ld = "_mm_loadu_si128((const __m128i *)in)"
            st = "_mm_storeu_si128((__m128i *)out, res)"
            tag = "avx512_xmm16"
        elif width_bytes == 32:
            pref, vty, mty = "_mm256", "__m256i", "__mmask32"
            ld = "_mm256_loadu_si256((const __m256i *)in)"
            st = "_mm256_storeu_si256((__m256i *)out, res)"
            tag = "avx512_ymm32"
        else:
            pref, vty, mty = "_mm512", "__m512i", "__mmask64"
            ld = "_mm512_loadu_si512((const void *)in)"
            st = "_mm512_storeu_si512((void *)out, res)"
            tag = "avx512_zmm64"

        if spec.kind == "const_fill":
            k = spec.params["k"]
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                f"  (void)in;\n  {vty} res = {pref}_set1_epi8((char){k}U);\n  {st};\n}}\n"
            )
            cands.append(CandidateSpec(f"{tag}_const_fill", "const_fill", "avx512_store", code))
        elif spec.kind in ("xor_mask", "or_mask", "and_mask"):
            k = spec.params["k"]
            suf = {16: "si128", 32: "si256", 64: "si512"}[width_bytes]
            op_n = {"xor_mask": "xor", "or_mask": "or", "and_mask": "and"}[spec.kind]
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                f"  {vty} v = {ld};\n"
                f"  {vty} res = {pref}_{op_n}_{suf}(v, {pref}_set1_epi8((char){k}U));\n"
                f"  {st};\n}}\n"
            )
            cands.append(CandidateSpec(f"{tag}_{spec.kind}", spec.kind, "avx512_store", code))
        elif spec.kind == "range_add":
            lo, hi, delta = spec.params["lo"], spec.params["hi"], spec.params["delta"]
            span = hi - lo
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                f"  {vty} v = {ld};\n"
                f"  {vty} shifted = {pref}_sub_epi8(v, {pref}_set1_epi8((char){lo}U));\n"
                f"  {mty} m = {pref}_cmple_epu8_mask(shifted, {pref}_set1_epi8((char){span}U));\n"
                f"  {vty} res = {pref}_mask_add_epi8(v, m, v, {pref}_set1_epi8((char){delta}U));\n"
                f"  {st};\n}}\n"
            )
            cands.append(CandidateSpec(f"{tag}_range_add", "range_add", "avx512_mask_add", code))
        elif spec.kind == "multi_range_add":
            ranges = spec.params["ranges"]
            lines = [f"  {vty} v = {ld};", f"  {vty} res = v;"]
            for r_idx, (lo, hi, delta) in enumerate(ranges):
                lines.append(f"  {mty} m{r_idx} = {pref}_cmple_epu8_mask({pref}_sub_epi8(v, {pref}_set1_epi8((char){lo}U)), {pref}_set1_epi8((char){hi - lo}U));")
                lines.append(f"  res = {pref}_mask_add_epi8(res, m{r_idx}, res, {pref}_set1_epi8((char){delta}U));")
            lines.append(f"  {st};")
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                + "\n".join(lines)
                + "\n}\n"
            )
            cands.append(CandidateSpec(f"{tag}_multi_range_add", "multi_range_add", "avx512_mask_add", code))
        elif spec.kind == "piecewise_affine_default":
            default_val = spec.params["default"]
            ranges = spec.params["ranges"]
            lines = [f"  {vty} v = {ld};", f"  {vty} res = {pref}_set1_epi8((char){default_val}U);"]
            for r_idx, (lo, hi, delta) in enumerate(ranges):
                lines.append(
                    f"  {mty} m{r_idx} = {pref}_cmple_epu8_mask({pref}_sub_epi8(v, {pref}_set1_epi8((char){lo}U)), {pref}_set1_epi8((char){hi - lo}U));"
                )
                lines.append(f"  res = {pref}_mask_add_epi8(res, m{r_idx}, v, {pref}_set1_epi8((char){delta}U));")
            lines.append(f"  {st};")
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                + "\n".join(lines)
                + "\n}\n"
            )
            cands.append(CandidateSpec(f"{tag}_piecewise_affine_default", "piecewise_affine_default", "avx512_mask_add", code))

    # Pure SSE2 (16B) / AVX2 (32B) output-buffer transforms (no AVX-512 required; works on x86-64-v3)
    if arch == "x86_64" and width_bytes in (16, 32):
        if width_bytes == 32 and cpu is not None and cpu not in AVX2_CPUS:
            return cands
        if width_bytes == 16:
            pref, vty, suf = "_mm", "__m128i", "si128"
            ld = "_mm_loadu_si128((const __m128i *)in)"
            st = "_mm_storeu_si128((__m128i *)out, res)"
            tag = "sse2_xmm16"
        else:
            pref, vty, suf = "_mm256", "__m256i", "si256"
            ld = "_mm256_loadu_si256((const __m256i *)in)"
            st = "_mm256_storeu_si256((__m256i *)out, res)"
            tag = "avx2_ymm32"

        if spec.kind == "const_fill":
            k = spec.params["k"]
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                f"  (void)in;\n  {vty} res = {pref}_set1_epi8((char){k}U);\n  {st};\n}}\n"
            )
            cands.append(CandidateSpec(f"{tag}_const_fill", "const_fill", f"{tag}_store", code))
        elif spec.kind in ("xor_mask", "or_mask", "and_mask"):
            k = spec.params["k"]
            op_n = {"xor_mask": "xor", "or_mask": "or", "and_mask": "and"}[spec.kind]
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                f"  {vty} v = {ld};\n"
                f"  {vty} res = {pref}_{op_n}_{suf}(v, {pref}_set1_epi8((char){k}U));\n"
                f"  {st};\n}}\n"
            )
            cands.append(CandidateSpec(f"{tag}_{spec.kind}", spec.kind, f"{tag}_store", code))
        elif spec.kind == "range_add":
            lo, hi, delta = spec.params["lo"], spec.params["hi"], spec.params["delta"]
            span = hi - lo
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                f"  {vty} v = {ld};\n"
                f"  {vty} shifted = {pref}_sub_epi8(v, {pref}_set1_epi8((char){lo}U));\n"
                f"  {vty} vspan = {pref}_set1_epi8((char){span}U);\n"
                f"  {vty} m = {pref}_cmpeq_epi8({pref}_max_epu8(shifted, vspan), vspan);\n"
                f"  {vty} res = {pref}_add_epi8(v, {pref}_and_{suf}(m, {pref}_set1_epi8((char){delta}U)));\n"
                f"  {st};\n}}\n"
            )
            cands.append(CandidateSpec(f"{tag}_range_add", "range_add", f"{tag}_store", code))
        elif spec.kind == "multi_range_add":
            ranges = spec.params["ranges"]
            lines = [f"  {vty} v = {ld};", f"  {vty} res = v;"]
            for r_idx, (lo, hi, delta) in enumerate(ranges):
                lines.append(f"  {vty} s{r_idx} = {pref}_sub_epi8(v, {pref}_set1_epi8((char){lo}U));")
                lines.append(f"  {vty} sp{r_idx} = {pref}_set1_epi8((char){hi - lo}U);")
                lines.append(f"  {vty} m{r_idx} = {pref}_cmpeq_epi8({pref}_max_epu8(s{r_idx}, sp{r_idx}), sp{r_idx});")
                lines.append(f"  res = {pref}_add_epi8(res, {pref}_and_{suf}(m{r_idx}, {pref}_set1_epi8((char){delta}U)));")
            lines.append(f"  {st};")
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                + "\n".join(lines)
                + "\n}\n"
            )
            cands.append(CandidateSpec(f"{tag}_multi_range_add", "multi_range_add", f"{tag}_store", code))
        elif spec.kind == "piecewise_affine_default":
            default_val = spec.params["default"]
            ranges = spec.params["ranges"]
            lines = [f"  {vty} v = {ld};", f"  {vty} res = {pref}_set1_epi8((char){default_val}U);"]
            for r_idx, (lo, hi, delta) in enumerate(ranges):
                lines.append(f"  {vty} s{r_idx} = {pref}_sub_epi8(v, {pref}_set1_epi8((char){lo}U));")
                lines.append(f"  {vty} sp{r_idx} = {pref}_set1_epi8((char){hi - lo}U);")
                lines.append(f"  {vty} m{r_idx} = {pref}_cmpeq_epi8({pref}_max_epu8(s{r_idx}, sp{r_idx}), sp{r_idx});")
                lines.append(f"  {vty} val{r_idx} = {pref}_add_epi8(v, {pref}_set1_epi8((char){delta}U));")
                lines.append(f"  res = {pref}_or_{suf}({pref}_and_{suf}(m{r_idx}, val{r_idx}), {pref}_andnot_{suf}(m{r_idx}, res));")
            lines.append(f"  {st};")
            code = (
                "#include <immintrin.h>\n#include <stdint.h>\n"
                f"/* Contract: disjoint {width_bytes}-byte in/out buffers (restrict), 16-byte aligned out */\n"
                f"static inline void {fn_name}(const uint8_t *in, uint8_t *out) {{\n"
                + "\n".join(lines)
                + "\n}\n"
            )
            cands.append(CandidateSpec(f"{tag}_piecewise_affine_default", "piecewise_affine_default", f"{tag}_select", code))
    return cands


def _summarize_verifier_output(out_txt: str, returncode: int, timed_out: bool) -> str:
    if timed_out:
        return "timed out"
    lines = [ln.strip() for ln in out_txt.splitlines() if ln.strip()]
    if not lines:
        return f"exit={returncode}"
    for key in ("noalias", "unsupported", "rejected", "proof: 0 steps", "error:"):
        for ln in lines:
            if key in ln.lower():
                return ln[:200]
    return lines[-1][:200]


def suggest_transform(
    source_path: Path,
    fn_name: str,
    width_bytes: int,
    tc: Toolchain,
    *,
    include_dirs: list[Path] | None = None,
    out_dir: Path | None = None,
    force: bool = False,
    adapter_target: str | None = None,
    original_source: Path | None = None,
) -> dict:
    """Synthesize and formally prove SIMD output-buffer transformations via F* LRAT (`--out-bytes`)."""
    if out_dir is not None:
        inputs = [source_path, *(include_dirs or [])]
        if original_source is not None:
            inputs.append(original_source)
        out_dir = validate_safe_out_dir(out_dir, inputs)
    with tempfile.TemporaryDirectory(prefix="popt-xform-input-") as directory:
        snapshot = _CSource(original_source or source_path, Path(directory), tc, include_dirs, out_dir,
                            adapter=source_path if original_source else None)
        result = _suggest_transform(
            source_path if original_source else snapshot.path, fn_name, width_bytes, tc,
            snapshot=snapshot, include_dirs=include_dirs, out_dir=out_dir, force=force,
            adapter_target=adapter_target, original_source=snapshot.path if original_source else None,
        )
        snapshot.check()
        return result


def _suggest_transform(
    source_path: Path, fn_name: str, width_bytes: int, tc: Toolchain, *,
    snapshot: _CSource, include_dirs: list[Path] | None, out_dir: Path | None,
    force: bool, adapter_target: str | None, original_source: Path | None,
) -> dict:
    table = probe_byte_transform_table(
        source_path, fn_name, width_bytes, tc, include_dirs=include_dirs, original_source=original_source,
        overlay=snapshot.overlay,
    )
    spec = classify_byte_transform(table)
    if spec is None:
        return {
            "schema": "popt-transform-v1",
            "fn": fn_name,
            "width_bytes": width_bytes,
            "verified_candidates": [],
            "verifier_errors": [],
        }

    cands = synthesize_transform_candidates(spec, width_bytes, arch=tc.arch, cpu=tc.cpu)
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    env_prove = prove_subprocess_env()
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    verified = []
    verifier_errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="popt-xform-") as tmp_str:
        tmp = Path(tmp_str)
        lhs_art = compile_kernel(
            source_path=snapshot.kernel_input,
            adapter_target=adapter_target,
            # Append the adapter after the driver's source include without adding its directory to -I.
            extra_flags=snapshot.kernel_flags + (["-include", str(source_path.resolve())] if original_source else []),
            fn_name=fn_name,
            use_site="none",
            out_dir=tmp / "lhs",
            toolchain=tc,
            include_dirs=include_dirs,
            sig="outbuf",
            wrapper_sym="pulse_opt_target",
        )
        for idx, cand in enumerate(cands):
            c_hdr = tmp / f"cand_{idx}.h"
            c_hdr.write_text(cand.c_code, encoding="utf-8")
            rhs_art = compile_kernel(
                source_path=c_hdr,
                include_dirs=include_dirs,
                fn_name="pulse_opt_cand",
                use_site="none",
                out_dir=tmp / f"rhs_{idx}",
                toolchain=tc,
                sig="outbuf",
                wrapper_sym="pulse_opt_target",
            )
            cmp = compare_artifacts(lhs_art, rhs_art)
            staged = tmp / f"bundle_{idx}"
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
                    "--out-param",
                    "1",
                    "--out-bytes",
                    str(width_bytes),
                    "--out-init",
                    "poison",
                    "--fuel",
                    str(max(128, width_bytes * 10)),
                    "--emit-bundle",
                    str(staged),
                ],
                timeout=30,
                env=env_prove,
            )
            out_txt = (p_res.stdout + "\n" + p_res.stderr).strip()
            if p_res.timed_out or p_res.returncode != 0 or "verdict: Equal (checked)" not in out_txt:
                verifier_errors.append(f"{cand.name}: {_summarize_verifier_output(out_txt, p_res.returncode, p_res.timed_out)}")
                continue
            r_res = _run_bounded(
                [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(staged)],
                timeout=15,
                env=env_nosolver,
            )
            if r_res.timed_out or r_res.returncode != 0 or "verdict: Equal (replayed)" not in r_res.stdout:
                r_txt = (r_res.stdout + "\n" + r_res.stderr).strip()
                verifier_errors.append(f"{cand.name} replay: {_summarize_verifier_output(r_txt, r_res.returncode, r_res.timed_out)}")
                continue

            from .assurance import verify_original_lhs_binding

            assert lhs_art.ll_path is not None and rhs_art.ll_path is not None
            _check_proof_bundle(staged, Path(lhs_art.ll_path), Path(rhs_art.ll_path), lhs_art.wrapper_symbol,
                                rhs_art.wrapper_symbol, width_bytes, "none", 1, width_bytes, "poison")
            snapshot.check_candidate_macros(tc, cand.c_code)
            lhs_binding = verify_original_lhs_binding(
                staged, Path(lhs_art.ll_path), role="a", fn_name=adapter_target or fn_name, source_path=snapshot.frozen
            )
            if original_source is not None:
                lhs_binding["source_path"] = str(snapshot.original)

            snapshot.check()
            pub_path = None
            if out_dir is not None:
                pub = publish_bundle_dir(staged, out_dir / f"bundle_{idx:02d}_{cand.name}", force=force)
                pub_path = str(pub)
            verified.append(
                {
                    "name": cand.name,
                    "transform_kind": spec.kind,
                    "lhs_origin": "original_function",
                    "lhs_binding": lhs_binding,
                    "features": {
                        "insn_count": rhs_art.features.insn_count,
                        "code_bytes": rhs_art.features.code_bytes,
                        "avx512_insns": rhs_art.features.avx512_insns,
                    },
                    "comparison": cmp,
                    "bundle_dir": pub_path,
                    "c_code": cand.c_code,
                    "proof_verdict": "Equal (checked+replayed)",
                }
            )
        return {
            "schema": "popt-transform-v1",
            "cpu": tc.cpu,
            "fn": fn_name,
            "width_bytes": width_bytes,
            "contract": (
                f"disjoint {width_bytes}-byte input/output buffers (restrict, "
                "16-byte aligned output per PulseEquiv --out-param 1)"
            ),
            "transform_kind": spec.kind,
            "lhs_features": {
                "insn_count": lhs_art.features.insn_count,
                "code_bytes": lhs_art.features.code_bytes,
            },
            "verified_candidates": verified,
            "verifier_errors": verifier_errors,
        }
