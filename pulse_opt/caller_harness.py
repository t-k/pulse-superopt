"""Caller-side verification checklist & CBMC harness generator for pulse-superopt.

PulseEquiv proves fixed-width W-byte kernel equivalence. Callers remain responsible
for buffer-length guards (remaining >= W), pointer advancement, scalar tail handling,
and end-to-end performance confirmation (`pulse-opt bench-caller`).
"""

from __future__ import annotations

from .ir_pipeline import validate_c_identifier


def _hit_set_to_c_expr(hit_set: set[int]) -> str:
    """Render a compact, portable C11 byte-class predicate over `uint8_t b`."""
    if not hit_set:
        return "0"
    if len(hit_set) == 256:
        return "1"
    vals = sorted(hit_set)
    ranges: list[tuple[int, int]] = []
    lo = hi = vals[0]
    for v in vals[1:]:
        if v == hi + 1:
            hi = v
        else:
            ranges.append((lo, hi))
            lo = hi = v
    ranges.append((lo, hi))
    parts: list[str] = []
    for r_lo, r_hi in ranges:
        if r_lo == r_hi:
            parts.append(f"(b == 0x{r_lo:02X}U)")
        elif r_lo == 0:
            parts.append(f"(b <= 0x{r_hi:02X}U)")
        elif r_hi == 255:
            parts.append(f"(b >= 0x{r_lo:02X}U)")
        else:
            parts.append(f"(b >= 0x{r_lo:02X}U && b <= 0x{r_hi:02X}U)")
    return "(" + " || ".join(parts) + ")"


def build_caller_checklist(
    *,
    fn_name: str,
    width_bytes: int,
    kind: str,
    evidence: str,
    cbmc_harness_rel: str | None = None,
) -> dict:
    """Build a structured checklist of caller-side obligations beyond the W-byte kernel proof."""
    if kind in ("any_true", "all_false"):
        step_obligation = (
            f"Loop advancement ({kind}): advance by {width_bytes}B on clean blocks; on hit, "
            "either fall back to a position-returning `--reduction first` kernel or handle the block carefully "
            "(1B-at-a-time fallback can regress short 1-16B strings)."
        )
    elif kind == "first_pos":
        step_obligation = (
            f"Loop advancement (first_pos): advance by returned index r when r < {width_bytes}U, "
            f"otherwise advance by {width_bytes}U, and handle the remaining < {width_bytes}B tail."
        )
    elif kind == "count_match":
        step_obligation = (
            f"Loop accumulation (count_match): add per-block count over full {width_bytes}B chunks "
            f"(verify count additivity / no saturation) and handle the remaining < {width_bytes}B tail."
        )
    else:
        step_obligation = (
            f"Loop bitmask handling ({kind}): consume all {width_bytes} mask bits for each full block "
            f"and handle the remaining < {width_bytes}B tail."
        )

    bench_caller_cmd = 'pulse-opt bench-caller --cmd-old "<old_binary ...>" --cmd-new "<new_binary ...>" --runs 15 --require-win --min-speedup-pct 2.0'
    cbmc_cmd = (
        f"cbmc {cbmc_harness_rel} --bounds-check --pointer-check --unwinding-assertions"
        if cbmc_harness_rel
        else "pulse-opt suggest ... --emit-cbmc-harness --out <dir>  # generates caller_cbmc_harness.c"
    )
    return {
        "proved_scope": (
            f"Fixed-width {width_bytes}-byte kernel equivalence only ({fn_name}, evidence={evidence}); "
            "caller loop bounds, tail handling, and end-to-end speed are outside the kernel proof."
        ),
        "caller_obligations": [
            (
                f"Buffer bounds: ensure caller checks remaining length >= {width_bytes} bytes "
                "and input memory is initialized before every kernel call (verify with CBMC/ASan or PAL contract)."
            ),
            step_obligation,
            (
                "End-to-end performance: single-kernel WIN does not guarantee caller WIN "
                "(especially on short 1-16B inputs); confirm on real workloads with bench-caller."
            ),
        ],
        "bench_caller_cmd": bench_caller_cmd,
        "cbmc_harness": cbmc_harness_rel,
        "cbmc_cmd": cbmc_cmd,
    }


def render_caller_cbmc_harness(
    *,
    fn_name: str,
    width_bytes: int,
    kind: str,
    hit_set: set[int],
) -> str:
    """Render a standalone C11 CBMC harness verifying caller bounds + tail equivalence.

    Uses exact `malloc(len)` allocation with symbolic `len <= max_len` so any 1-byte
    over-read triggers CBMC's `--bounds-check --pointer-check`.
    """
    validate_c_identifier(fn_name, "fn_name")
    pred_expr = _hit_set_to_c_expr(hit_set)
    # 2*W + 1 covers 0, <W, W, W+1, 2W, 2W+1 while keeping CBMC SAT formulas tiny (<1s).
    max_blocks = 2
    max_len = width_bytes * max_blocks + 1

    if kind == "count_match":
        kernel_body = (
            "static size_t popt_kernel_block(const uint8_t *p) {\n"
            "  size_t c = 0U;\n"
            f"  for (unsigned i = 0U; i < {width_bytes}U; i++) {{\n"
            "    if (popt_spec_byte_hit(p[i])) c++;\n"
            "  }\n"
            "  return c;\n"
            "}\n"
        )
        ref_body = (
            "static size_t caller_scalar_ref(const uint8_t *buf, size_t len) {\n"
            "  size_t total = 0U;\n"
            f"  for (size_t i = 0U; i < {max_len}U; i++) {{\n"
            "    if (i >= len) break;\n"
            "    if (popt_spec_byte_hit(buf[i])) total++;\n"
            "  }\n"
            "  return total;\n"
            "}\n"
        )
        fast_body = (
            "static size_t caller_fast_path(const uint8_t *buf, size_t len) {\n"
            "  size_t pos = 0U;\n"
            "  size_t total = 0U;\n"
            f"  for (unsigned blk = 0U; blk < {max_blocks}U && len - pos >= {width_bytes}U; blk++) {{\n"
            "    total += popt_kernel_block(buf + pos);\n"
            f"    pos += {width_bytes}U;\n"
            "  }\n"
            f"  for (unsigned t = 0U; t < {width_bytes}U && pos < len; t++) {{\n"
            "    if (popt_spec_byte_hit(buf[pos])) total++;\n"
            "    pos++;\n"
            "  }\n"
            "  return total;\n"
            "}\n"
        )
    elif kind == "first_pos":
        kernel_body = (
            "static uint32_t popt_kernel_block(const uint8_t *p) {\n"
            f"  for (uint32_t i = 0U; i < {width_bytes}U; i++) {{\n"
            "    if (popt_spec_byte_hit(p[i])) return i;\n"
            "  }\n"
            f"  return {width_bytes}U;\n"
            "}\n"
        )
        ref_body = (
            "static size_t caller_scalar_ref(const uint8_t *buf, size_t len) {\n"
            f"  for (size_t i = 0U; i < {max_len}U; i++) {{\n"
            "    if (i >= len) break;\n"
            "    if (popt_spec_byte_hit(buf[i])) return i;\n"
            "  }\n"
            "  return len;\n"
            "}\n"
        )
        fast_body = (
            "static size_t caller_fast_path(const uint8_t *buf, size_t len) {\n"
            "  size_t pos = 0U;\n"
            f"  for (unsigned blk = 0U; blk < {max_blocks}U && len - pos >= {width_bytes}U; blk++) {{\n"
            "    uint32_t r = popt_kernel_block(buf + pos);\n"
            f"    if (r < {width_bytes}U) return pos + (size_t)r;\n"
            f"    pos += {width_bytes}U;\n"
            "  }\n"
            f"  for (unsigned t = 0U; t < {width_bytes}U && pos < len; t++) {{\n"
            "    if (popt_spec_byte_hit(buf[pos])) return pos;\n"
            "    pos++;\n"
            "  }\n"
            "  return len;\n"
            "}\n"
        )
    elif kind == "match_mask":
        mask_ty = "uint64_t" if width_bytes > 32 else "uint32_t"
        kernel_body = (
            f"static {mask_ty} popt_kernel_block(const uint8_t *p) {{\n"
            f"  {mask_ty} m = 0U;\n"
            f"  for (unsigned i = 0U; i < {width_bytes}U; i++) {{\n"
            f"    if (popt_spec_byte_hit(p[i])) m |= (({mask_ty})1U << i);\n"
            "  }\n"
            "  return m;\n"
            "}\n"
        )
        ref_body = (
            "static size_t caller_scalar_ref(const uint8_t *buf, size_t len) {\n"
            f"  for (size_t i = 0U; i < {max_len}U; i++) {{\n"
            "    if (i >= len) break;\n"
            "    if (popt_spec_byte_hit(buf[i])) return i;\n"
            "  }\n"
            "  return len;\n"
            "}\n"
        )
        fast_body = (
            "static size_t caller_fast_path(const uint8_t *buf, size_t len) {\n"
            "  size_t pos = 0U;\n"
            f"  for (unsigned blk = 0U; blk < {max_blocks}U && len - pos >= {width_bytes}U; blk++) {{\n"
            f"    {mask_ty} m = popt_kernel_block(buf + pos);\n"
            "    if (m != 0U) {\n"
            f"      for (unsigned i = 0U; i < {width_bytes}U; i++) {{\n"
            f"        if ((m & (({mask_ty})1U << i)) != 0U) return pos + i;\n"
            "      }\n"
            "    }\n"
            f"    pos += {width_bytes}U;\n"
            "  }\n"
            f"  for (unsigned t = 0U; t < {width_bytes}U && pos < len; t++) {{\n"
            "    if (popt_spec_byte_hit(buf[pos])) return pos;\n"
            "    pos++;\n"
            "  }\n"
            "  return len;\n"
            "}\n"
        )
    else:
        if kind == "all_false":
            hit, miss, stop_op = 0, 1, "=="
        else:
            hit, miss, stop_op = 1, 0, "!="
        kernel_body = (
            "static uint32_t popt_kernel_block(const uint8_t *p) {\n"
            f"  for (unsigned i = 0U; i < {width_bytes}U; i++) {{\n"
            f"    if (popt_spec_byte_hit(p[i])) return {hit}U;\n"
            "  }\n"
            f"  return {miss}U;\n"
            "}\n"
        )
        ref_body = (
            "static size_t caller_scalar_ref(const uint8_t *buf, size_t len) {\n"
            f"  for (size_t i = 0U; i < {max_len}U; i++) {{\n"
            "    if (i >= len) break;\n"
            "    if (popt_spec_byte_hit(buf[i])) return i;\n"
            "  }\n"
            "  return len;\n"
            "}\n"
        )
        fast_body = (
            "static size_t caller_fast_path(const uint8_t *buf, size_t len) {\n"
            "  size_t pos = 0U;\n"
            f"  for (unsigned blk = 0U; blk < {max_blocks}U && len - pos >= {width_bytes}U; blk++) {{\n"
            f"    if (popt_kernel_block(buf + pos) {stop_op} 0U) break;\n"
            f"    pos += {width_bytes}U;\n"
            "  }\n"
            f"  for (unsigned t = 0U; t < {width_bytes}U && pos < len; t++) {{\n"
            "    if (popt_spec_byte_hit(buf[pos])) return pos;\n"
            "    pos++;\n"
            "  }\n"
            "  return len;\n"
            "}\n"
        )

    return (
        f"/* Auto-generated CBMC caller verification harness for `{fn_name}` ({width_bytes}B, kind={kind}).\n"
        " *\n"
        " * What PulseEquiv proved: fixed-width W-byte kernel equivalence.\n"
        " * What this CBMC harness checks:\n"
        " *   1. No buffer over-read (exact `malloc(len)` object bounds under `--bounds-check --pointer-check`).\n"
        " *   2. Caller loop + `< W` scalar tail matches the scalar reference for all `0 <= len <= MAX_LEN`.\n"
        " *\n"
        " * Run:\n"
        " *   cbmc caller_cbmc_harness.c --bounds-check --pointer-check --unwinding-assertions\n"
        " *\n"
        " * Adapt `caller_fast_path` to your actual caller loop (e.g. copy/advance logic) and re-run CBMC.\n"
        " */\n"
        "#include <assert.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n"
        "extern size_t nondet_size_t(void);\n"
        "extern uint8_t nondet_uint8_t(void);\n\n"
        "static int popt_spec_byte_hit(uint8_t b) {\n"
        f"  return {pred_expr};\n"
        "}\n\n"
        f"/* Abstracted {width_bytes}B kernel contract (proved equivalent to SIMD candidate by PulseEquiv F* LRAT). */\n"
        + kernel_body
        + "\n"
        + ref_body
        + "\n"
        + fast_body
        + "\n"
        "int main(void) {\n"
        "  size_t len = nondet_size_t();\n"
        f"  __CPROVER_assume(len <= {max_len}U);\n"
        "  uint8_t *buf = (len > 0U) ? (uint8_t *)malloc(len) : NULL;\n"
        "  __CPROVER_assume(len == 0U || buf != NULL);\n"
        f"  for (size_t i = 0U; i < {max_len}U; i++) {{\n"
        "    if (i >= len) break;\n"
        "    buf[i] = nondet_uint8_t();\n"
        "  }\n"
        "  size_t ref = caller_scalar_ref(buf, len);\n"
        "  size_t got = caller_fast_path(buf, len);\n"
        "  assert(got == ref);\n"
        "  free(buf);\n"
        "  return 0;\n"
        "}\n"
    )
