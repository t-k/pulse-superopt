"""Two-window operations with single-memory slice certificates."""
from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path

from .codec_opt import _prove as _prove_output
from .hybrid_opt import _validate
from .span_opt import _prove_generated_pair
from .toolchain import Toolchain, arch_for_cpu

_COMPARISONS = ("bytes_eq", "first_diff", "ascii_ieq")
_OPS = (*_COMPARISONS, "hamming_dist", "sad_u8", "xor_buf")
_ARGS = "const uint8_t *a, const uint8_t *b"


def _signature(op, name):
    if op == "xor_buf":
        return f"void {name}({_ARGS}, uint8_t *out)"
    return f"uint32_t {name}({_ARGS})"


def _numeric(op, width, step, lines):
    terms = []
    for i in range(0, width, step):
        lines += [f"  V a{i}, b{i};", f"  __builtin_memcpy(&a{i}, a + {i}, {step});",
                  f"  __builtin_memcpy(&b{i}, b + {i}, {step});"]
        if op in ("xor_buf", "hamming_dist"):
            lines.append(f"  V x{i} = a{i} ^ b{i};")
            if op == "xor_buf":
                lines.append(f"  __builtin_memcpy(out + {i}, &x{i}, {step});")
            else:
                terms.extend(f"__builtin_popcount(x{i}[{j}])" for j in range(step))
            continue
        # Keep unsigned absolute differences visible to the checker.
        lines.append(f"  V mask{i} = (V)(a{i} > b{i});")
        lines.append(f"  V x{i} = ((a{i} - b{i}) & mask{i}) | ((b{i} - a{i}) & ~mask{i});")
        terms.extend(f"x{i}[{j}]" for j in range(step))
    if op == "hamming_dist":
        # Four lanes contribute at most 32. Bound reassociation in long sums.
        terms = ["(uint8_t)(" + " + ".join(terms[i:i+4]) + ")" for i in range(0, width, 4)]
    if terms:
        lines.append("  return " + " + ".join(terms) + ";")
    return "\n".join(lines + ["}", ""])


def synthesize_two_buf_c(op: str, width_bytes: int = 16, fn_name: str = "pulse_opt_two_buf",
                         cpu: str = "apple-m5") -> str:
    _validate(set(), "any", width_bytes, cpu, fn_name)
    if op not in _OPS:
        raise ValueError(f"expected one of {_OPS}")
    neon = arch_for_cpu(cpu) == "aarch64"
    wide = not neon and width_bytes == 32 and cpu not in ("x86-64", "x86-64-v2", "native")
    step = 32 if wide else 16
    header = "arm_neon.h" if neon else "immintrin.h"
    lines = [f"#include <{header}>", "#include <stdint.h>",
             _signature(op, fn_name) + " {",
             f"  typedef uint8_t V __attribute__((vector_size({step})));"]
    if op not in _COMPARISONS:
        return _numeric(op, width_bytes, step, lines)
    parts = []
    for i in range(0, width_bytes, step):
        for p in ("a", "b"):
            v = f"{p}{i}"
            lines.append(f"  V {v}; __builtin_memcpy(&{v}, {p} + {i}, {step});")
            if op == "ascii_ieq":
                lines.append(f"  {v} |= (V)(({v} >= 65) & ({v} <= 90)) & 32;")
        if neon:
            if op == "first_diff":
                lanes = ", ".join(map(str, range(i, i + step)))
                parts.append(f"vorrq_u8((V){{{lanes}}}, vceqq_u8(a{i}, b{i}))")
            else:
                parts.append(f"veorq_u8(a{i}, b{i})")
        else:
            mm, typ = ("_mm256", "__m256i") if wide else ("_mm", "__m128i")
            cmp = f"{mm}_cmpeq_epi8(({typ})a{i}, ({typ})b{i})"
            parts.append(f"((uint32_t){mm}_movemask_epi8({cmp}) << {i})")
    if neon:
        if op == "first_diff":
            # Equal lanes become 255. Clamp the all-equal sentinel to W.
            lines.append(f"  unsigned pos = vminvq_u8({parts[0]});")
            if len(parts) == 2:
                lines.append(f"  unsigned second = vminvq_u8({parts[1]});")
                lines.append("  pos = pos < second ? pos : second;")
            result = f"pos < {width_bytes} ? pos : {width_bytes}"
        else:
            result = f"vmaxvq_u8({' | '.join(parts)}) == 0"
    else:
        lines.append(f"  uint32_t equal = {' | '.join(parts)};")
        result = (f"__builtin_ctzll((~equal) | (1ULL << {width_bytes}))" if op == "first_diff"
                  else f"equal == {(1 << width_bytes) - 1}U")
    return "\n".join(lines + [f"  return {result};", "}", ""])


def _scalar(op, n):
    if op == "xor_buf":
        return f"for (size_t i = 0; i < {n}; ++i) out[i] = a[i] ^ b[i];"
    if op == "hamming_dist":
        groups = []
        for base in range(0, n, 4):
            group = " + ".join(f"__builtin_popcount(a[{i}] ^ b[{i}])" for i in range(base, base + 4))
            groups.append(f"(uint8_t)({group})")
        return "return " + " + ".join(groups) + ";"
    if op == "sad_u8":
        return f"""uint32_t sum = 0;
  for (size_t i = 0; i < {n}; ++i) {{
    unsigned x = a[i], y = b[i];
    sum += x > y ? x - y : y - x;
  }}
  return sum;"""
    fold = """if (x >= 65 && x <= 90) x += 32;
    if (y >= 65 && y <= 90) y += 32;""" if op == "ascii_ieq" else ""
    return f"""for (size_t i = 0; i < {n}; ++i) {{
    unsigned x = a[i], y = b[i];
    {fold}
    if (x != y) return {"i" if op == "first_diff" else "0U"};
  }}
  return {n if op == "first_diff" else "1U"};"""


def synthesize_two_buf_span_c(op: str, width_bytes: int = 16, fn_name: str = "pulse_opt_two_buf_span",
                              cpu: str = "apple-m5") -> str:
    _validate(set(), "any", width_bytes, cpu, fn_name)
    if op not in _COMPARISONS:
        raise ValueError("span driver supports comparisons only")
    w = width_bytes
    block = fn_name + "_block"
    code = synthesize_two_buf_c(op, w, block, cpu)
    code = code.replace(f"uint32_t {block}(", f"static inline uint32_t {block}(")
    first = op == "first_diff"
    action = f"if (r != {w}) return i + r;" if first else "if (!r) return 0U;"
    return code + f"""#include <stddef.h>
{"size_t" if first else "uint32_t"} {fn_name}({_ARGS}, size_t n) {{
  if (n < {w}) {{
    {_scalar(op, "n")}
  }}
  size_t last = n - {w};
  for (size_t i = 0; i < last; i += {w}) {{
    uint32_t r = {block}(a + i, b + i);
    {action}
  }}
  uint32_t tail = {block}(a + last, b + last);
  return {"last + tail" if first else "tail"};
}}
"""


def prove_two_buf_contract(op: str, width_bytes: int, tc: Toolchain, out_dir: Path,
                           cpu: str = "apple-m5", overlap_deltas: tuple[int, ...] = (1, 7), *,
                           timeout: float | None = None) -> dict:
    """Certify fixed windows only. The span driver is supplied separately."""
    deadline = None if timeout is None else time.monotonic() + timeout
    w = width_bytes
    code = synthesize_two_buf_c(op, w, cpu=cpu)
    span = synthesize_two_buf_span_c(op, w, cpu=cpu) if op in _COMPARISONS else None
    tc = replace(tc, cpu=cpu, arch=arch_for_cpu(cpu))
    layouts = {"disjoint": w, "identical": 0}
    for d in overlap_deltas:
        if type(d) is not int or not 0 < d < w:
            raise ValueError("overlap delta must be in [1, width_bytes)")
        layouts[f"overlap_{d}"] = d
    ref = f"""#include <stdint.h>
#include <stddef.h>
static inline __attribute__((always_inline)) {_signature(op, "pulse_opt_two_buf")} {{
  {_scalar(op, w)}
}}
"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="two-buf-", dir=out_dir))
    contracts = {}
    for label, d in layouts.items():
        bundle = root / label
        if op == "xor_buf":
            wrapper = f"""
void compare_slices(const uint8_t *buf, uint8_t *out) {{
  pulse_opt_two_buf(buf, buf + {d}, out);
}}
"""
            ok, verdict = _prove_output(tc, "compare_slices", w + d, w, ref + wrapper, code + wrapper, bundle, deadline=deadline)
        else:
            wrapper = f"""
uint32_t compare_slices(const uint8_t *buf) {{
  return pulse_opt_two_buf(buf, buf + {d});
}}
"""
            ok, verdict = _prove_generated_pair(tc, ref + wrapper, code + wrapper,
                                                 "compare_slices", w + d, bundle, deadline=deadline)
        contracts[label] = dict(bytes=w + d, verified=ok, verdict=verdict,
                                bundle_dir=str(bundle) if ok else None)
    assumptions = ["Fixed-width W-byte window proved for disjoint/identical/listed-overlap contracts only; arbitrary-length span_c_code is NOT formally proved."]
    if op == "xor_buf":
        assumptions.append("Output must be disjoint from both inputs.")
    return dict(schema="popt-two-buf-v1", op=op, width_bytes=w, contracts=contracts,
                proof_scope="fixed_width_window_only", span_verified=False,
                assumptions=assumptions,
                all_contracts_verified=all(c["verified"] for c in contracts.values()),
                c_code=code, span_c_code=span)
