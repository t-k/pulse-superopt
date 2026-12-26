"""G1 synthesizer: 256-entry truth-table solver x reduction x use-site fusion for 16-byte kernels."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .ir_pipeline import USE_SITE_EXPRESSIONS, target_call_guard, validate_c_identifier
from .toolchain import Toolchain


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    template: str
    reduction: str
    c_code: str


REDUCTION_CHOICES = ("auto", "any", "first", "count", "mask")


def _classify_mixed_probe(
    vals: list[int],
    mixed: dict[str, int] | None,
    width_bytes: int,
    reduction: str,
) -> tuple[str, set[int]]:
    """Classify (kind, hit_set) from 256 uniform values + 6 mixed probes (disambiguates first(P) vs count(!P))."""
    uniq = set(vals)
    full_mask = (1 << width_bytes) - 1 if width_bytes <= 32 else -1

    # Degenerate constant function (all 256 uniform outputs identical)
    if len(uniq) == 1:
        v = next(iter(uniq))
        if reduction == "count":
            if v == 0:
                return "count_match", set()
            if v == width_bytes:
                return "count_match", set(range(256))
            raise ValueError(f"constant output {v} incompatible with --reduction count (width={width_bytes})")
        if reduction == "mask":
            if width_bytes > 32:
                raise ValueError("match_mask currently supports 16B and 32B widths (uint32_t return)")
            if v == 0:
                return "match_mask", set()
            if v == full_mask:
                return "match_mask", set(range(256))
            raise ValueError(f"constant output {v} incompatible with --reduction mask (width={width_bytes})")
        if reduction == "first":
            if v == width_bytes:
                return "first_pos", set()
            if v == 0:
                return "first_pos", set(range(256))
            raise ValueError(f"constant output {v} incompatible with --reduction first (width={width_bytes})")
        if reduction == "any":
            if v in (0, 1):
                return "any_true", (set(range(256)) if v == 1 else set())
            raise ValueError(f"constant output {v} incompatible with --reduction any")
        # auto
        if v == width_bytes:
            return "first_pos", set()
        if v in (0, 1):
            return "any_true", (set(range(256)) if v == 1 else set())
        if width_bytes <= 32 and v == full_mask:
            return "match_mask", set(range(256))
        raise ValueError(f"unsupported constant output {v} for width={width_bytes}")

    if mixed is None:
        raise RuntimeError("mixed probe results missing for non-constant function")

    b0 = mixed["b0"]
    b1 = mixed["b1"]
    v0 = vals[b0]
    v1 = vals[b1]

    def _check_hypothesis(cand_kind: str) -> set[int] | None:
        # Try both orientations: hit_b = b1 (safe_b = b0) and hit_b = b0 (safe_b = b1).
        for hit_is_b1 in (True, False):
            v_safe, v_hit = (v0, v1) if hit_is_b1 else (v1, v0)
            s_at0 = mixed["b1_at_0"] if hit_is_b1 else mixed["b0_at_0"]
            s_at1 = mixed["b1_at_1"] if hit_is_b1 else mixed["b0_at_1"]
            s_two = mixed["b1_at_02"] if hit_is_b1 else mixed["b0_at_02"]
            if cand_kind == "first_pos":
                if uniq == {0, width_bytes} and v_safe == width_bytes and v_hit == 0:
                    if s_at0 == 0 and s_at1 == 1 and s_two == 0:
                        return {b for b, v in enumerate(vals) if v == 0}
            elif cand_kind == "count_match":
                if uniq == {0, width_bytes} and v_safe == 0 and v_hit == width_bytes:
                    if s_at0 == 1 and s_at1 == 1 and s_two == 2:
                        return {b for b, v in enumerate(vals) if v == width_bytes}
            elif cand_kind == "match_mask":
                if width_bytes <= 32 and uniq == {0, full_mask} and v_safe == 0 and v_hit == full_mask:
                    if s_at0 == 1 and s_at1 == 2 and s_two == 5:
                        return {b for b, v in enumerate(vals) if v == full_mask}
            elif cand_kind == "any_true":
                if uniq == {0, 1} and v_safe == 0 and v_hit == 1:
                    if s_at0 == 1 and s_at1 == 1 and s_two == 1:
                        return {b for b, v in enumerate(vals) if v == 1}
            elif cand_kind == "all_false":
                if uniq == {0, 1} and v_safe == 1 and v_hit == 0:
                    if s_at0 == 0 and s_at1 == 0 and s_two == 0:
                        return {b for b, v in enumerate(vals) if v == 0}
        return None

    if reduction == "first":
        order = ("first_pos",)
    elif reduction == "count":
        order = ("count_match",)
    elif reduction == "mask":
        if width_bytes > 32:
            raise ValueError("match_mask currently supports 16B and 32B widths (uint32_t return)")
        order = ("match_mask",)
    elif reduction == "any":
        order = ("any_true", "all_false")
    else:
        order = ("first_pos", "count_match", "match_mask", "any_true", "all_false")

    for cand_kind in order:
        hs = _check_hypothesis(cand_kind)
        if hs is not None:
            return cand_kind, hs

    raise ValueError(
        f"could not classify function semantics under reduction={reduction!r} "
        f"(uniform outputs={sorted(uniq)}, mixed={mixed})"
    )


def extract_byte_truth_table(
    source_path: Path,
    fn_name: str,
    use_site: str,
    toolchain: Toolchain,
    include_dirs: list[Path] | None = None,
    extra_flags: list[str] | None = None,
    width_bytes: int = 16,
    reduction: str = "auto",
) -> tuple[str, set[int]]:
    """Concretely evaluate LHS on all 256 uniform byte values plus mixed-lane probes."""
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    if reduction not in REDUCTION_CHOICES:
        raise ValueError(f"unsupported reduction {reduction!r} (expected one of {REDUCTION_CHOICES})")
    validate_c_identifier(fn_name, "fn_name")
    if use_site not in USE_SITE_EXPRESSIONS:
        raise ValueError(f"unsupported use_site: {use_site!r}")
    if use_site != "none" and reduction not in ("auto", "any"):
        raise ValueError(f"--reduction {reduction!r} requires --use-site none (got --use-site {use_site!r})")
    expr = USE_SITE_EXPRESSIONS[use_site].format(fn=fn_name)

    probe_c = (
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <string.h>\n"
        f"{target_call_guard(fn_name, check_return=use_site == 'none')}"
        f"static uint32_t probe_eval(const uint8_t *p) {{ return {expr}; }}\n"
        "int main(void) {\n"
        f"  _Alignas(64) uint8_t buf[{width_bytes}];\n"
        "  uint32_t vals[256];\n"
        "  for (unsigned b = 0; b < 256U; b++) {\n"
        f"    memset(buf, (int)b, {width_bytes});\n"
        "    vals[b] = probe_eval(buf);\n"
        "    printf(\"%u\\n\", vals[b]);\n"
        "  }\n"
        "  int b0 = 0, b1 = -1;\n"
        "  for (int b = 1; b < 256; b++) {\n"
        "    if (vals[b] != vals[b0]) { b1 = b; break; }\n"
        "  }\n"
        "  if (b1 < 0) {\n"
        "    printf(\"SAME\\n\");\n"
        "  } else {\n"
        f"    memset(buf, b0, {width_bytes}); buf[0] = (uint8_t)b1; uint32_t r1 = probe_eval(buf);\n"
        f"    memset(buf, b0, {width_bytes}); buf[1] = (uint8_t)b1; uint32_t r2 = probe_eval(buf);\n"
        f"    memset(buf, b0, {width_bytes}); buf[0] = (uint8_t)b1; buf[2] = (uint8_t)b1; uint32_t r3 = probe_eval(buf);\n"
        f"    memset(buf, b1, {width_bytes}); buf[0] = (uint8_t)b0; uint32_t r4 = probe_eval(buf);\n"
        f"    memset(buf, b1, {width_bytes}); buf[1] = (uint8_t)b0; uint32_t r5 = probe_eval(buf);\n"
        f"    memset(buf, b1, {width_bytes}); buf[0] = (uint8_t)b0; buf[2] = (uint8_t)b0; uint32_t r6 = probe_eval(buf);\n"
        "    printf(\"MIX %d %d %u %u %u %u %u %u\\n\", b0, b1, r1, r2, r3, r4, r5, r6);\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="popt-probe-") as tmp_str:
        tmp = Path(tmp_str)
        src_c = tmp / "probe.c"
        bin_p = tmp / "probe"
        src_c.write_text(probe_c, encoding="utf-8")

        inc_flags = [f"-I{source_path.resolve().parent}"]
        for d in include_dirs or []:
            inc_flags.append(f"-I{d.resolve()}")
        cmd = (
            toolchain.clang_host_flags()
            + inc_flags
            + (extra_flags or [])
            + ["-include", str(source_path.resolve()), str(src_c), "-o", str(bin_p)]
        )
        subprocess.run(cmd, check=True, timeout=30)
        out = subprocess.check_output([str(bin_p)], text=True, timeout=10)

    lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    if len(lines) != 257:
        raise RuntimeError(f"expected 257 probe output lines, got {len(lines)}")
    vals = [int(x) for x in lines[:256]]
    mixed: dict[str, int] | None = None
    if lines[256].startswith("MIX "):
        parts = [int(x) for x in lines[256].split()[1:]]
        mixed = {
            "b0": parts[0],
            "b1": parts[1],
            "b1_at_0": parts[2],
            "b1_at_1": parts[3],
            "b1_at_02": parts[4],
            "b0_at_0": parts[5],
            "b0_at_1": parts[6],
            "b0_at_02": parts[7],
        }

    uniq = set(vals)
    if use_site == "none":
        return _classify_mixed_probe(vals, mixed, width_bytes, reduction)

    if use_site in ("ne16", "lt16", "ne0"):
        if not (uniq <= {0, 1}):
            raise ValueError(f"expected boolean outputs for {use_site}, got {sorted(uniq)}")
        hit_set = {b for b, v in enumerate(vals) if v == 1}
        return "any_true", hit_set

    # use_site in ("eq16", "eq0"): returns 1 when NO byte hits, 0 when any byte hits.
    if not (uniq <= {0, 1}):
        raise ValueError(f"expected boolean outputs for {use_site}, got {sorted(uniq)}")
    hit_set = {b for b, v in enumerate(vals) if v == 0}
    return "all_false", hit_set


def _intervals_of_set(s: set[int]) -> list[tuple[int, int]]:
    if not s:
        return []
    ordered = sorted(s)
    intervals: list[tuple[int, int]] = []
    lo = hi = ordered[0]
    for b in ordered[1:]:
        if b == hi + 1:
            hi = b
        else:
            intervals.append((lo, hi))
            lo = hi = b
    intervals.append((lo, hi))
    return intervals


def _decompose_cmp_terms(hit_set: set[int]) -> list[tuple[str, int, int]]:
    """Decompose `hit_set` into minimal unsigned/signed-int8 comparison terms.

    Each term is one of:
      - `("s_lt", K, 0)`: `(int8_t)b < K` (`-127 <= K <= 127`)
      - `("s_gt", K, 0)`: `(int8_t)b > K` (`-128 <= K <= 125`)
      - `("u_range", lo, hi)`: `lo <= b <= hi` (`0 <= lo <= hi <= 255`)

    Fuses signed wraparound intervals `[0..K-1] U [128..255]` (`1 <= K <= 127`) into
    a single `s_lt` term and `[0..127] U [lo..255]` (`129 <= lo <= 255`) into a single
    `s_gt` term, and lowers `[0..127]`, `[lo..127]`, and `[128..hi]` to 1-op signed compares.
    """
    if not hit_set or len(hit_set) == 256:
        return []
    ivs = _intervals_of_set(hit_set)
    terms: list[tuple[str, int, int]] = []
    if len(ivs) >= 2 and ivs[0][0] == 0 and ivs[0][1] <= 126 and ivs[-1] == (128, 255):
        terms.append(("s_lt", ivs[0][1] + 1, 0))
        rem = ivs[1:-1]
    elif len(ivs) >= 2 and ivs[0] == (0, 127) and ivs[-1][0] >= 129 and ivs[-1][1] == 255:
        terms.append(("s_gt", ivs[-1][0] - 257, 0))
        rem = ivs[1:-1]
    else:
        rem = ivs
    for lo, hi in rem:
        if lo == 128 and lo < hi < 255:
            terms.append(("s_lt", hi - 255, 0))
        elif hi == 127 and lo < hi:
            terms.append(("s_gt", lo - 1, 0))
        else:
            terms.append(("u_range", lo, hi))
    return terms


def _neon_interval_expr(lo: int, hi: int) -> str:
    if lo == hi:
        if lo == 0:
            return "vceqzq_u8(v)"
        return f"vceqq_u8(v, vdupq_n_u8({lo}U))"
    if lo == 0 and hi < 255:
        return f"vcltq_u8(v, vdupq_n_u8({hi + 1}U))"
    if hi == 255 and lo > 0:
        if lo == 0x80:
            return "vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(0))"
        return f"vcgeq_u8(v, vdupq_n_u8({lo}U))"
    # Unsigned wrap-around range check: (uint8_t)(v - lo) <= (hi - lo)
    span = hi - lo
    return f"vcleq_u8(vsubq_u8(v, vdupq_n_u8({lo}U)), vdupq_n_u8({span}U))"


def _neon_term_expr(tag: str, a: int, b: int) -> str:
    if tag == "s_lt":
        return f"vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8({a}))"
    if tag == "s_gt":
        return f"vcgtq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8({a}))"
    return _neon_interval_expr(a, b)


def solve_single_cmp(hit_set: set[int]) -> str | None:
    """Solve single-comparison NEON classifier (including signed wraparound & affine shift/xor) over 256 bytes."""
    if not hit_set or len(hit_set) == 256:
        return None
    terms = _decompose_cmp_terms(hit_set)
    if len(terms) == 1:
        return _neon_term_expr(*terms[0])
    ivs = _intervals_of_set(hit_set)
    # Try wrapping interval [lo..255] U [0..hi] -> (v - lo) <= span
    if len(ivs) == 2 and ivs[0][0] == 0 and ivs[1][1] == 255:
        lo = ivs[1][0]
        span = (255 - lo) + 1 + ivs[0][1]
        return f"vcleq_u8(vsubq_u8(v, vdupq_n_u8({lo}U)), vdupq_n_u8({span}U))"
    # Try XOR-shifted interval: (b ^ c) < k
    k = len(hit_set)
    for c in range(1, 256):
        if all(((b ^ c) < k) == (b in hit_set) for b in range(256)):
            return f"vcltq_u8(veorq_u8(v, vdupq_n_u8({c}U)), vdupq_n_u8({k}U))"
    return None


def solve_multi_cmp_or(hit_set: set[int], max_terms: int = 3) -> str | None:
    """Decompose hit_set into up to `max_terms` NEON signed/unsigned comparisons combined with vorrq_u8."""
    if not hit_set:
        return None
    if len(hit_set) == 256:
        return _neon_interval_expr(0, 255)
    terms = _decompose_cmp_terms(hit_set)
    if not terms or len(terms) > max_terms:
        return None
    exprs = [_neon_term_expr(*t) for t in terms]
    acc = exprs[0]
    for e in exprs[1:]:
        acc = f"vorrq_u8({acc}, {e})"
    return acc


def solve_nibble_cmeq_lut(hit_set: set[int]) -> tuple[list[int], str] | None:
    """Solve single-TBL exact match `vceqq_u8(vqtbl1q_u8(lut, v & 0x0f), v)` when each low nibble has <=1 hit."""
    if not hit_set or len(hit_set) > 16:
        return None
    # Each unused slot `lo` stores a byte whose low nibble != lo, so `lut[b & 0x0f] == b` is impossible.
    lut = [lo ^ 1 for lo in range(16)]
    seen = [False] * 16
    for b in sorted(hit_set):
        lo = b & 0x0F
        if seen[lo]:
            return None
        seen[lo] = True
        lut[lo] = b
    # Verify exact 256-entry truth table match.
    for b in range(256):
        pred = lut[b & 0x0F] == b
        if pred != (b in hit_set):
            return None
    vals = ", ".join(f"{x}U" for x in lut)
    code = (
        f"  static const uint8_t lut_data[16] = {{{vals}}};\n"
        "  uint8x16_t lut = vld1q_u8(lut_data);\n"
        "  uint8x16_t hits = vceqq_u8(vqtbl1q_u8(lut, vandq_u8(v, vdupq_n_u8(0x0FU))), v);\n"
    )
    return lut, code


def solve_two_nibble_lut(hit_set: set[int]) -> tuple[list[int], list[int], str] | None:
    """Solve simdjson-style 2-nibble bitmask LUT `vtstq_u8(tbl(lo_lut, v & 0xf), tbl(hi_lut, v >> 4))`.

    Handles arbitrary byte sets (e.g. hex, isalnum, URL/CSV/base64, JSON structural chars)
    whose 16 high-nibble rows contain at most 8 distinct non-empty low-nibble patterns.
    """
    if not hit_set or len(hit_set) == 256:
        return None
    row_patterns: dict[frozenset[int], int] = {}
    hi_lut = [0] * 16
    lo_lut = [0] * 16
    for hi in range(16):
        row = frozenset(lo for lo in range(16) if ((hi << 4) | lo) in hit_set)
        if not row:
            continue
        bit_idx = row_patterns.get(row)
        if bit_idx is None:
            if len(row_patterns) >= 8:
                return None
            bit_idx = len(row_patterns)
            row_patterns[row] = bit_idx
            bit = 1 << bit_idx
            for lo in row:
                lo_lut[lo] |= bit
        hi_lut[hi] = 1 << bit_idx
    # Exhaustive 256-entry verification before emitting candidate
    for b in range(256):
        pred = ((lo_lut[b & 0x0F] & hi_lut[b >> 4]) != 0)
        if pred != (b in hit_set):
            return None
    lo_vals = ", ".join(f"{x}U" for x in lo_lut)
    hi_vals = ", ".join(f"{x}U" for x in hi_lut)
    code = (
        f"  static const uint8_t lo_lut[16] = {{{lo_vals}}};\n"
        f"  static const uint8_t hi_lut[16] = {{{hi_vals}}};\n"
        "  uint8x16_t mlo = vqtbl1q_u8(vld1q_u8(lo_lut), vandq_u8(v, vdupq_n_u8(0x0FU)));\n"
        "  uint8x16_t mhi = vqtbl1q_u8(vld1q_u8(hi_lut), vshrq_n_u8(v, 4));\n"
        "  uint8x16_t hits = vtstq_u8(mlo, mhi);\n"
    )
    return lo_lut, hi_lut, code


def _x86_interval_expr(lo: int, hi: int, prefix: str = "_mm") -> str:
    zero = f"{prefix}_setzero_si256()" if prefix == "_mm256" else f"{prefix}_setzero_si128()"
    if lo == hi:
        if lo == 0:
            return f"{prefix}_cmpeq_epi8(v, {zero})"
        return f"{prefix}_cmpeq_epi8(v, {prefix}_set1_epi8((char){lo}U))"
    if lo == 0 and hi == 0x1F:
        return f"{prefix}_cmpeq_epi8({prefix}_and_si256(v, {prefix}_set1_epi8((char)0xE0U)), {zero})" if prefix == "_mm256" else f"{prefix}_cmpeq_epi8({prefix}_and_si128(v, {prefix}_set1_epi8((char)0xE0U)), {zero})"
    if lo == 0x80 and hi == 0xFF:
        return "v"  # MSB already set -> movemask directly reads bit 7
    if lo == 0 and hi < 255:
        return f"{prefix}_cmpeq_epi8({prefix}_max_epu8(v, {prefix}_set1_epi8((char){hi}U)), {prefix}_set1_epi8((char){hi}U))"
    if hi == 255 and lo > 0:
        return f"{prefix}_cmpeq_epi8({prefix}_min_epu8(v, {prefix}_set1_epi8((char){lo}U)), {prefix}_set1_epi8((char){lo}U))"
    # Arbitrary unsigned interval [lo, hi] <=> (uint8_t)(v - lo) <= (hi - lo)
    span = hi - lo
    shifted = f"{prefix}_sub_epi8(v, {prefix}_set1_epi8((char){lo}U))"
    return f"{prefix}_cmpeq_epi8({prefix}_max_epu8({shifted}, {prefix}_set1_epi8((char){span}U)), {prefix}_set1_epi8((char){span}U))"


def _x86_term_expr(tag: str, a: int, b: int, prefix: str = "_mm") -> str:
    if tag == "s_lt":
        return f"{prefix}_cmpgt_epi8({prefix}_set1_epi8((char)({a})), v)"
    if tag == "s_gt":
        return f"{prefix}_cmpgt_epi8(v, {prefix}_set1_epi8((char)({a})))"
    return _x86_interval_expr(a, b, prefix=prefix)


def _synthesize_x86_candidates(kind: str, hit_set: set[int], fn_name: str) -> list[CandidateSpec]:
    cands: list[CandidateSpec] = []
    terms = _decompose_cmp_terms(hit_set)
    if not terms or len(terms) > 3:
        return cands
    exprs = [_x86_term_expr(*t) for t in terms]
    acc = exprs[0]
    for e in exprs[1:]:
        acc = f"_mm_or_si128({acc}, {e})"

    cname = "x86_single_cmp" if len(terms) == 1 else "x86_multi_cmp_or"
    if kind in ("any_true", "all_false"):
        cmp_op = "!= 0" if kind == "any_true" else "== 0"
        code = (
            "#include <emmintrin.h>\n"
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  __m128i v = _mm_loadu_si128((const __m128i *)p);\n"
            f"  __m128i hits = {acc};\n"
            f"  return (_mm_movemask_epi8(hits) {cmp_op}) ? 1U : 0U;\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"{cname}__x86_movemask", template=cname, reduction="x86_movemask", c_code=code))
    elif kind == "first_pos":
        code = (
            "#include <emmintrin.h>\n"
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  __m128i v = _mm_loadu_si128((const __m128i *)p);\n"
            f"  __m128i hits = {acc};\n"
            "  int m = _mm_movemask_epi8(hits);\n"
            "  return m == 0 ? 16U : (uint32_t)__builtin_ctz((unsigned int)m);\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"{cname}__x86_first_pos", template=cname, reduction="x86_first_pos", c_code=code))
    elif kind == "count_match":
        code = (
            "#include <emmintrin.h>\n"
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  __m128i v = _mm_loadu_si128((const __m128i *)p);\n"
            f"  __m128i hits = {acc};\n"
            "  return (uint32_t)__builtin_popcount((unsigned int)_mm_movemask_epi8(hits));\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"{cname}__x86_count_popcnt", template=cname, reduction="x86_count_popcnt", c_code=code))
    elif kind == "match_mask":
        code = (
            "#include <emmintrin.h>\n"
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  __m128i v = _mm_loadu_si128((const __m128i *)p);\n"
            f"  __m128i hits = {acc};\n"
            "  return (uint32_t)_mm_movemask_epi8(hits);\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"{cname}__x86_match_mask", template=cname, reduction="x86_match_mask", c_code=code))
    return cands


AVX512_CPUS = {"znver5", "znver4", "x86-64-v4", "sapphirerapids", "icelake-server", "skylake-avx512"}
AVX2_CPUS = AVX512_CPUS | {"x86-64-v3", "znver3", "znver2", "znver1", "skylake", "haswell", "broadwell"}


def _x86_avx512_interval_mask_expr(lo: int, hi: int) -> str:
    if lo == hi:
        return f"_mm_cmpeq_epi8_mask(v, _mm_set1_epi8((char){lo}U))"
    if lo == 0 and hi < 255:
        return f"_mm_cmplt_epu8_mask(v, _mm_set1_epi8((char){hi + 1}U))"
    if hi == 255 and lo > 0:
        if lo == 0x80:
            return "_mm_movepi8_mask(v)"
        return f"_mm_cmpge_epu8_mask(v, _mm_set1_epi8((char){lo}U))"
    span = hi - lo
    return f"_mm_cmple_epu8_mask(_mm_sub_epi8(v, _mm_set1_epi8((char){lo}U)), _mm_set1_epi8((char){span}U))"


def _x86_avx512_term_mask_expr(tag: str, a: int, b: int, prefix: str = "_mm") -> str:
    if tag == "s_lt":
        return f"{prefix}_cmplt_epi8_mask(v, {prefix}_set1_epi8((char)({a})))"
    if tag == "s_gt":
        return f"{prefix}_cmpgt_epi8_mask(v, {prefix}_set1_epi8((char)({a})))"
    return _x86_avx512_wide_interval_mask_expr(a, b, prefix)


def _synthesize_x86_avx512_candidates(kind: str, hit_set: set[int], fn_name: str) -> list[CandidateSpec]:
    """Synthesize AVX-512BW/VL (Zen 5 / x86-64-v4) k-mask candidates."""
    cands: list[CandidateSpec] = []
    terms = _decompose_cmp_terms(hit_set)
    if not terms or len(terms) > 3:
        return cands
    exprs = [_x86_avx512_term_mask_expr(*t, prefix="_mm") for t in terms]
    acc = " | ".join(exprs)
    cname = "x86_avx512_single_mask" if len(terms) == 1 else "x86_avx512_multi_mask"
    if kind in ("any_true", "all_false"):
        cmp_op = "!= 0" if kind == "any_true" else "== 0"
        code = (
            "#include <immintrin.h>\n"
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  __m128i v = _mm_loadu_si128((const __m128i *)p);\n"
            f"  __mmask16 m = (__mmask16)({acc});\n"
            f"  return (m {cmp_op}) ? 1U : 0U;\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"{cname}__avx512_kortest", template=cname, reduction="avx512_kortest", c_code=code))
    elif kind == "first_pos":
        code = (
            "#include <immintrin.h>\n"
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  __m128i v = _mm_loadu_si128((const __m128i *)p);\n"
            f"  __mmask16 m = (__mmask16)({acc});\n"
            "  return m == 0 ? 16U : (uint32_t)__builtin_ctz((unsigned int)m);\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"{cname}__avx512_first_pos", template=cname, reduction="avx512_first_pos", c_code=code))
    elif kind == "count_match":
        code = (
            "#include <immintrin.h>\n"
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  __m128i v = _mm_loadu_si128((const __m128i *)p);\n"
            f"  __mmask16 m = (__mmask16)({acc});\n"
            "  return (uint32_t)__builtin_popcount((unsigned int)m);\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"{cname}__avx512_count_popcnt", template=cname, reduction="avx512_count_popcnt", c_code=code))
    elif kind == "match_mask":
        code = (
            "#include <immintrin.h>\n"
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  __m128i v = _mm_loadu_si128((const __m128i *)p);\n"
            f"  __mmask16 m = (__mmask16)({acc});\n"
            "  return (uint32_t)m;\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"{cname}__avx512_match_mask", template=cname, reduction="avx512_match_mask", c_code=code))
    return cands


def _x86_avx512_wide_interval_mask_expr(lo: int, hi: int, prefix: str) -> str:
    if lo == hi:
        return f"{prefix}_cmpeq_epi8_mask(v, {prefix}_set1_epi8((char){lo}U))"
    if lo == 0 and hi < 255:
        return f"{prefix}_cmplt_epu8_mask(v, {prefix}_set1_epi8((char){hi + 1}U))"
    if hi == 255 and lo > 0:
        if lo == 0x80:
            return f"{prefix}_movepi8_mask(v)"
        return f"{prefix}_cmpge_epu8_mask(v, {prefix}_set1_epi8((char){lo}U))"
    span = hi - lo
    return f"{prefix}_cmple_epu8_mask({prefix}_sub_epi8(v, {prefix}_set1_epi8((char){lo}U)), {prefix}_set1_epi8((char){span}U))"


_VALID_KINDS = ("any_true", "all_false", "first_pos", "count_match", "match_mask")


def _neon_wide_classifiers(hit_set: set[int], n_vecs: int) -> list[tuple[str, str]]:
    """Build per-chunk NEON lane classifiers (`h0`, `h1`, ...) WITHOUT premature OR-combining."""
    out: list[tuple[str, str]] = []
    single = solve_single_cmp(hit_set)
    if single is not None:
        lines = []
        for idx in range(n_vecs):
            v_expr = re.sub(r"\bv\b", f"v{idx}", single)
            lines.append(f"  uint8x16_t v{idx} = vld1q_u8(p + {idx * 16});")
            lines.append(f"  uint8x16_t h{idx} = {v_expr};")
        out.append(("single", "\n".join(lines)))
    multi = solve_multi_cmp_or(hit_set, max_terms=3)
    if multi is not None and multi != single:
        lines = []
        for idx in range(n_vecs):
            v_expr = re.sub(r"\bv\b", f"v{idx}", multi)
            lines.append(f"  uint8x16_t v{idx} = vld1q_u8(p + {idx * 16});")
            lines.append(f"  uint8x16_t h{idx} = {v_expr};")
        out.append(("multi", "\n".join(lines)))
    two_nib = solve_two_nibble_lut(hit_set)
    if two_nib is not None:
        lo_lut, hi_lut, _ = two_nib
        lo_vals = ", ".join(f"{x}U" for x in lo_lut)
        hi_vals = ", ".join(f"{x}U" for x in hi_lut)
        lines = [
            f"  static const uint8_t lo_lut_arr[16] = {{{lo_vals}}};",
            f"  static const uint8_t hi_lut_arr[16] = {{{hi_vals}}};",
            "  uint8x16_t lo_tbl = vld1q_u8(lo_lut_arr);",
            "  uint8x16_t hi_tbl = vld1q_u8(hi_lut_arr);",
            "  uint8x16_t lo_mask = vdupq_n_u8(0x0FU);",
        ]
        for idx in range(n_vecs):
            lines.append(f"  uint8x16_t v{idx} = vld1q_u8(p + {idx * 16});")
            lines.append(
                f"  uint8x16_t h{idx} = vtstq_u8(vqtbl1q_u8(lo_tbl, vandq_u8(v{idx}, lo_mask)), "
                f"vqtbl1q_u8(hi_tbl, vshrq_n_u8(v{idx}, 4)));"
            )
        out.append(("lut", "\n".join(lines)))
    return out


def _neon_shrn_mask16_lines(h_var: str, out_var: str) -> list[str]:
    """Emit F* LRAT-provable 16-bit dense mask extraction from 16-lane `0x00/0xFF` vector via `vshrn_n_u16`."""
    return [
        f"  uint64_t {out_var} = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8({h_var}), 4)), 0) & 0x1111111111111111ULL;",
        f"  {out_var} = ({out_var} | ({out_var} >> 3)) & 0x0303030303030303ULL;",
        f"  {out_var} = ({out_var} | ({out_var} >> 6)) & 0x000F000F000F000FULL;",
        f"  {out_var} = ({out_var} | ({out_var} >> 12)) & 0x000000FF000000FFULL;",
        f"  {out_var} = ({out_var} | ({out_var} >> 24)) & 0xFFFFULL;",
    ]


def _synthesize_wide_candidates(
    kind: str, hit_set: set[int], fn_name: str, arch: str, cpu: str | None, width_bytes: int
) -> list[CandidateSpec]:
    """Synthesize 32-byte and 64-byte SIMD/SWAR candidates (any_true, all_false, first_pos, count_match, match_mask)."""
    if kind not in _VALID_KINDS:
        return []
    if kind == "match_mask" and width_bytes > 32:
        return []
    cands: list[CandidateSpec] = []
    is_msb_only = hit_set == set(range(0x80, 0x100))

    if is_msb_only and kind in ("any_true", "all_false"):
        n_words = width_bytes // 8
        cmp_op = "!= 0ULL" if kind == "any_true" else "== 0ULL"
        loads = "\n".join(f"  uint64_t w{i}; memcpy(&w{i}, p + {i * 8}, 8);" for i in range(n_words))
        or_expr = " | ".join(f"w{i}" for i in range(n_words))
        code = (
            "#include <stdint.h>\n"
            "#include <string.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            f"{loads}\n"
            f"  return ((({or_expr}) & 0x8080808080808080ULL) {cmp_op}) ? 1U : 0U;\n"
            "}\n"
        )
        cands.append(CandidateSpec(name=f"swar{width_bytes}_msb__any_swar", template=f"swar{width_bytes}_msb", reduction="any_swar", c_code=code))

    if arch == "x86_64":
        terms = _decompose_cmp_terms(hit_set)
        if (cpu in AVX512_CPUS or cpu is None) and terms and len(terms) <= 4:
            if width_bytes == 32:
                prefix, vtype, mtype, load_fn, zero_lit = "_mm256", "__m256i", "__mmask32", "_mm256_loadu_si256((const __m256i *)p)", "0U"
                tag = "avx512_ymm32"
                ctz_expr = "m == 0U ? 32U : (uint32_t)__builtin_ctz((unsigned int)m)"
                popcnt_expr = "(uint32_t)__builtin_popcount((unsigned int)m)"
            else:
                prefix, vtype, mtype, load_fn, zero_lit = "_mm512", "__m512i", "__mmask64", "_mm512_loadu_si512((const void *)p)", "0ULL"
                tag = "avx512_zmm64"
                ctz_expr = "m == 0ULL ? 64U : (uint32_t)__builtin_ctzll((unsigned long long)m)"
                popcnt_expr = "(uint32_t)__builtin_popcountll((unsigned long long)m)"
            exprs = [_x86_avx512_term_mask_expr(*t, prefix=prefix) for t in terms]
            acc = " | ".join(exprs)
            if kind == "first_pos":
                ret_line = f"  return {ctz_expr};"
                red_name = "avx512_first_pos"
            elif kind == "count_match":
                ret_line = f"  return {popcnt_expr};"
                red_name = "avx512_count_popcnt"
            elif kind == "match_mask":
                ret_line = "  return (uint32_t)m;"
                red_name = "avx512_match_mask"
            else:
                cmp_op = f"!= {zero_lit}" if kind == "any_true" else f"== {zero_lit}"
                ret_line = f"  return (m {cmp_op}) ? 1U : 0U;"
                red_name = "avx512_kortest"
            code = (
                "#include <immintrin.h>\n"
                "#include <stdint.h>\n"
                f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                f"  {vtype} v = {load_fn};\n"
                f"  {mtype} m = ({mtype})({acc});\n"
                f"{ret_line}\n"
                "}\n"
            )
            cands.append(CandidateSpec(name=f"{tag}__{red_name}", template=tag, reduction=red_name, c_code=code))

        # Pure AVX2 (no AVX-512 required, gated to AVX2-capable CPUs) for 32-byte width
        if width_bytes == 32 and (cpu in AVX2_CPUS or cpu is None) and terms and len(terms) <= 4:
            avx2_exprs = [_x86_term_expr(*t, prefix="_mm256") for t in terms]
            acc2 = avx2_exprs[0]
            for e2 in avx2_exprs[1:]:
                acc2 = f"_mm256_or_si256({acc2}, {e2})"
            if kind == "first_pos":
                ret_line2 = "  uint32_t m = (uint32_t)_mm256_movemask_epi8(hits);\n  return m == 0U ? 32U : (uint32_t)__builtin_ctz(m);"
                red2 = "x86_first_pos"
            elif kind == "count_match":
                ret_line2 = "  return (uint32_t)__builtin_popcount((unsigned int)_mm256_movemask_epi8(hits));"
                red2 = "x86_count_popcnt"
            elif kind == "match_mask":
                ret_line2 = "  return (uint32_t)_mm256_movemask_epi8(hits);"
                red2 = "x86_match_mask"
            else:
                cmp_op2 = "!= 0" if kind == "any_true" else "== 0"
                ret_line2 = f"  return (_mm256_movemask_epi8(hits) {cmp_op2}) ? 1U : 0U;"
                red2 = "x86_movemask"
            code2 = (
                "#include <immintrin.h>\n"
                "#include <stdint.h>\n"
                f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                "  __m256i v = _mm256_loadu_si256((const __m256i *)p);\n"
                f"  __m256i hits = {acc2};\n"
                f"{ret_line2}\n"
                "}\n"
            )
            cands.append(CandidateSpec(name=f"x86_avx2_ymm32__{red2}", template="x86_avx2_ymm32", reduction=red2, c_code=code2))
        return cands

    if arch == "aarch64":
        n_vecs = width_bytes // 16
        for cls_tag, cls_body in _neon_wide_classifiers(hit_set, n_vecs):
            if kind == "first_pos":
                lines = [cls_body]
                for idx in range(n_vecs):
                    lines.append(
                        f"  uint64_t m{idx} = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(h{idx}), 4)), 0);"
                    )
                lines.append(f"  uint32_t res = {width_bytes}U;")
                for idx in range(n_vecs - 1, -1, -1):
                    lines.append(
                        f"  res = (m{idx} != 0ULL) ? ({idx * 16}U + (uint32_t)(__builtin_ctzll(m{idx}) >> 2)) : res;"
                    )
                lines.append("  return res;")
                code = (
                    "#include <arm_neon.h>\n"
                    "#include <stdint.h>\n"
                    f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                    + "\n".join(lines)
                    + "\n}\n"
                )
                cands.append(
                    CandidateSpec(
                        name=f"neon{width_bytes}_{cls_tag}__first_pos",
                        template=f"neon{width_bytes}_{cls_tag}",
                        reduction="first_pos",
                        c_code=code,
                    )
                )
            elif kind == "count_match":
                # Keep chunks separate and sum normalized 0/1 lanes before vaddvq_u8 (no OR collapse).
                lines_addv = [cls_body, "  uint8x16_t ones = vdupq_n_u8(1U);"]
                for idx in range(n_vecs):
                    lines_addv.append(f"  uint8x16_t c{idx} = vandq_u8(h{idx}, ones);")
                acc_c = "c0"
                for idx in range(1, n_vecs):
                    acc_c = f"vaddq_u8({acc_c}, c{idx})"
                lines_addv.append(f"  return (uint32_t)vaddvq_u8({acc_c});")
                code_addv = (
                    "#include <arm_neon.h>\n"
                    "#include <stdint.h>\n"
                    f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                    + "\n".join(lines_addv)
                    + "\n}\n"
                )
                cands.append(
                    CandidateSpec(
                        name=f"neon{width_bytes}_{cls_tag}__count_addv",
                        template=f"neon{width_bytes}_{cls_tag}",
                        reduction="count_addv",
                        c_code=code_addv,
                    )
                )

                lines_pop = [cls_body]
                pop_terms = []
                for idx in range(n_vecs):
                    lines_pop.append(
                        f"  uint64_t m{idx} = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(h{idx}), 4)), 0);"
                    )
                    pop_terms.append(f"((uint32_t)__builtin_popcountll(m{idx}) >> 2)")
                lines_pop.append(f"  return {' + '.join(pop_terms)};")
                code_pop = (
                    "#include <arm_neon.h>\n"
                    "#include <stdint.h>\n"
                    f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                    + "\n".join(lines_pop)
                    + "\n}\n"
                )
                cands.append(
                    CandidateSpec(
                        name=f"neon{width_bytes}_{cls_tag}__count_shrn_popcnt",
                        template=f"neon{width_bytes}_{cls_tag}",
                        reduction="count_shrn_popcnt",
                        c_code=code_pop,
                    )
                )
            elif kind == "match_mask" and n_vecs == 2:
                lines_mm = [cls_body]
                lines_mm.extend(_neon_shrn_mask16_lines("h0", "m0"))
                lines_mm.extend(_neon_shrn_mask16_lines("h1", "m1"))
                lines_mm.append("  return (uint32_t)(m0 | (m1 << 16));")
                code_mm = (
                    "#include <arm_neon.h>\n"
                    "#include <stdint.h>\n"
                    f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                    + "\n".join(lines_mm)
                    + "\n}\n"
                )
                cands.append(
                    CandidateSpec(
                        name=f"neon{width_bytes}_{cls_tag}__match_mask_shrn",
                        template=f"neon{width_bytes}_{cls_tag}",
                        reduction="match_mask_shrn",
                        c_code=code_mm,
                    )
                )
            elif kind in ("any_true", "all_false"):
                cmp32 = "!= 0U" if kind == "any_true" else "== 0U"
                cmp64 = "!= 0ULL" if kind == "any_true" else "== 0ULL"
                or_line = (
                    "  uint8x16_t hits = vorrq_u8(h0, h1);"
                    if n_vecs == 2
                    else "  uint8x16_t hits = vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3));"
                )
                code_umaxv = (
                    "#include <arm_neon.h>\n"
                    "#include <stdint.h>\n"
                    f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                    f"{cls_body}\n"
                    f"{or_line}\n"
                    f"  return (vmaxvq_u8(hits) {cmp32}) ? 1U : 0U;\n"
                    "}\n"
                )
                cands.append(
                    CandidateSpec(
                        name=f"neon{width_bytes}_{cls_tag}__any_umaxv",
                        template=f"neon{width_bytes}_{cls_tag}",
                        reduction="any_umaxv",
                        c_code=code_umaxv,
                    )
                )
                code_shrn = (
                    "#include <arm_neon.h>\n"
                    "#include <stdint.h>\n"
                    f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                    f"{cls_body}\n"
                    f"{or_line}\n"
                    "  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);\n"
                    "  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);\n"
                    f"  return (mask {cmp64}) ? 1U : 0U;\n"
                    "}\n"
                )
                cands.append(
                    CandidateSpec(
                        name=f"neon{width_bytes}_{cls_tag}__any_shrn",
                        template=f"neon{width_bytes}_{cls_tag}",
                        reduction="any_shrn",
                        c_code=code_shrn,
                    )
                )
    return cands


def synthesize_candidates(
    kind: str,
    hit_set: set[int],
    fn_name: str = "pulse_opt_cand",
    arch: str = "aarch64",
    cpu: str | None = None,
    width_bytes: int = 16,
) -> list[CandidateSpec]:
    """Generate candidate C implementations from (semantics kind, 256-entry hit set, target arch, width_bytes)."""
    if width_bytes not in (16, 32, 64):
        raise ValueError(f"width_bytes must be 16, 32, or 64, got {width_bytes}")
    if kind not in _VALID_KINDS:
        raise ValueError(f"unsupported synthesis kind: {kind!r} (expected one of {_VALID_KINDS})")
    if kind == "match_mask" and width_bytes > 32:
        raise ValueError("match_mask currently supports 16B and 32B widths (uint32_t return)")
    validate_c_identifier(fn_name, "fn_name")
    cands: list[CandidateSpec] = []
    if not hit_set or len(hit_set) == 256:
        if kind == "any_true":
            val = "0U" if not hit_set else "1U"
        elif kind == "all_false":
            val = "1U" if not hit_set else "0U"
        elif kind == "first_pos":
            val = f"{width_bytes}U" if not hit_set else "0U"
        elif kind == "count_match":
            val = "0U" if not hit_set else f"{width_bytes}U"
        elif kind == "match_mask":
            val = "0U" if not hit_set else (f"0x{(1 << width_bytes) - 1:X}U")
        else:
            raise ValueError(f"unsupported synthesis kind: {kind!r}")
        code = (
            "#include <stdint.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{ (void)p; return {val}; }}\n"
        )
        cands.append(CandidateSpec(name=f"const_{val}__const", template="const", reduction="const", c_code=code))
        return cands

    if width_bytes in (32, 64):
        return _synthesize_wide_candidates(kind, hit_set, fn_name, arch, cpu, width_bytes)

    is_msb_only = hit_set == set(range(0x80, 0x100))

    # 1. Pure GPR SWAR for MSB-only presence checks (portable across AArch64 & x86-64)
    if is_msb_only and kind in ("any_true", "all_false"):
        cmp_op = "!= 0ULL" if kind == "any_true" else "== 0ULL"
        code = (
            "#include <stdint.h>\n"
            "#include <string.h>\n"
            f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
            "  uint64_t a, b;\n"
            "  memcpy(&a, p, 8);\n"
            "  memcpy(&b, p + 8, 8);\n"
            f"  return (((a | b) & 0x8080808080808080ULL) {cmp_op}) ? 1U : 0U;\n"
            "}\n"
        )
        cands.append(CandidateSpec(name="swar_msb__any_swar", template="swar_msb", reduction="any_swar", c_code=code))

    if arch == "x86_64":
        if cpu in AVX512_CPUS or (cpu is None):
            cands.extend(_synthesize_x86_avx512_candidates(kind, hit_set, fn_name))
        cands.extend(_synthesize_x86_candidates(kind, hit_set, fn_name))
        return cands

    # Collect lane-classifier snippets (each defines `uint8x16_t hits`)
    classifiers: list[tuple[str, str]] = []
    single = solve_single_cmp(hit_set)
    if single is not None:
        classifiers.append(("single_cmp", f"  uint8x16_t hits = {single};\n"))
    multi = solve_multi_cmp_or(hit_set, max_terms=3)
    if multi is not None and multi != single:
        classifiers.append(("multi_cmp_or", f"  uint8x16_t hits = {multi};\n"))
    lut_res = solve_nibble_cmeq_lut(hit_set)
    if lut_res is not None:
        classifiers.append(("nibble_lut", lut_res[1]))
    two_nib = solve_two_nibble_lut(hit_set)
    if two_nib is not None:
        classifiers.append(("two_nibble_lut", two_nib[2]))

    # Pair each lane classifier with reductions appropriate for `kind`
    for cname, cbody in classifiers:
        if kind in ("any_true", "all_false"):
            cmp32 = "!= 0U" if kind == "any_true" else "== 0U"
            cmp64 = "!= 0ULL" if kind == "any_true" else "== 0ULL"
            umaxv_code = (
                "#include <arm_neon.h>\n"
                "#include <stdint.h>\n"
                f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                "  uint8x16_t v = vld1q_u8(p);\n"
                f"{cbody}"
                f"  return vmaxvq_u32(vreinterpretq_u32_u8(hits)) {cmp32} ? 1U : 0U;\n"
                "}\n"
            )
            cands.append(CandidateSpec(name=f"{cname}__any_umaxv", template=cname, reduction="any_umaxv", c_code=umaxv_code))

            shrn_code = (
                "#include <arm_neon.h>\n"
                "#include <stdint.h>\n"
                f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                "  uint8x16_t v = vld1q_u8(p);\n"
                f"{cbody}"
                "  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);\n"
                "  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);\n"
                f"  return mask {cmp64} ? 1U : 0U;\n"
                "}\n"
            )
            cands.append(CandidateSpec(name=f"{cname}__any_shrn", template=cname, reduction="any_shrn", c_code=shrn_code))
        elif kind == "first_pos":
            fpos_code = (
                "#include <arm_neon.h>\n"
                "#include <stdint.h>\n"
                f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                "  uint8x16_t v = vld1q_u8(p);\n"
                f"{cbody}"
                "  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);\n"
                "  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);\n"
                "  return mask == 0ULL ? 16U : (uint32_t)(__builtin_ctzll(mask) >> 2);\n"
                "}\n"
            )
            cands.append(CandidateSpec(name=f"{cname}__first_pos", template=cname, reduction="first_pos", c_code=fpos_code))
        elif kind == "count_match":
            addv_code = (
                "#include <arm_neon.h>\n"
                "#include <stdint.h>\n"
                f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                "  uint8x16_t v = vld1q_u8(p);\n"
                f"{cbody}"
                "  return (uint32_t)vaddvq_u8(vandq_u8(hits, vdupq_n_u8(1U)));\n"
                "}\n"
            )
            cands.append(CandidateSpec(name=f"{cname}__count_addv", template=cname, reduction="count_addv", c_code=addv_code))
            pop_code = (
                "#include <arm_neon.h>\n"
                "#include <stdint.h>\n"
                f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                "  uint8x16_t v = vld1q_u8(p);\n"
                f"{cbody}"
                "  uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);\n"
                "  uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);\n"
                "  return (uint32_t)(__builtin_popcountll(mask) >> 2);\n"
                "}\n"
            )
            cands.append(CandidateSpec(name=f"{cname}__count_shrn_popcnt", template=cname, reduction="count_shrn_popcnt", c_code=pop_code))
        elif kind == "match_mask":
            mm_lines = "\n".join(_neon_shrn_mask16_lines("hits", "m"))
            mm_code = (
                "#include <arm_neon.h>\n"
                "#include <stdint.h>\n"
                f"static inline uint32_t {fn_name}(const uint8_t *p) {{\n"
                "  uint8x16_t v = vld1q_u8(p);\n"
                f"{cbody}"
                f"{mm_lines}\n"
                "  return (uint32_t)m;\n"
                "}\n"
            )
            cands.append(CandidateSpec(name=f"{cname}__match_mask_shrn", template=cname, reduction="match_mask_shrn", c_code=mm_code))

    return cands
