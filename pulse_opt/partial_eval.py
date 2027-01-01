"""Fixed-window caller specializations for little-endian Clang targets."""
import tempfile
from pathlib import Path

from .fuse_scans import _decompose_intervals
from .guarded_opt import _measure_fn_cost
from .hybrid_opt import _validate
from .span_opt import _prove_generated_pair
from .toolchain import Toolchain

_HEADER = """#include <stdint.h>
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Little-endian target required"
#endif
"""
_VEC = "typedef uint8_t V __attribute__((vector_size(16)));"
_LOAD = _VEC + "\n  V x; __builtin_memcpy(&x, in, 16);"
_ARGS = "(const uint8_t *restrict in, uint8_t *restrict out)"


def _prove(ref, code, name, n, tc, out_dir, output=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="partial-", dir=out_dir))
    bundle = root / "bundle"
    ref_cost = _measure_fn_cost(ref, name, tc, root, "reference")
    cost = _measure_fn_cost(code, name, tc, root, "candidate")
    ok, verdict = _prove_generated_pair(tc, ref, code, name, n, bundle, output=output)
    return dict(verified=ok, verdict=verdict, bundle_dir=str(bundle) if ok else None,
                proof_scope="fixed_width_lrat_and_replay",
                assumptions=["disjoint input and output windows", "out 16-byte aligned"] if output else [],
                reference_cost=ref_cost, candidate_cost=cost, c_code=code, width_bytes=n)


def _check(width, name, cpu, hits=None):
    _validate(set() if hits is None else hits, "any", width, cpu, name)
    if width != 16:
        raise ValueError("expected width 16")


def _values(data):
    return ", ".join(map(str, data))


def synthesize_const_memcmp_c(pattern: bytes, fn_name: str = "pulse_opt_eq_const",
                              mode: str = "eq", cpu: str = "apple-m5") -> str:
    _check(16, fn_name, cpu)
    if not isinstance(pattern, bytes) or not 1 <= len(pattern) <= 32 or mode not in ("eq", "ascii_ieq"):
        raise ValueError("expected 1..32 bytes and eq or ascii_ieq")
    n = len(pattern)
    size = min(16, 1 << (n.bit_length() - 1))
    lines = [_HEADER, f"uint32_t {fn_name}(const uint8_t *p) {{"]
    if size == 16:
        lines.append("  " + _VEC)
    tests = []
    for offset in sorted({0, n - size}):
        part = pattern[offset:offset + size]
        # Only a letter in the pattern can admit two input bytes.
        mask = bytes(32 if mode == "ascii_ieq" and 97 <= (b | 32) <= 122 else 0 for b in part)
        target = bytes(b | m for b, m in zip(part, mask))
        x = f"x{offset}"
        typ = "V" if size == 16 else f"uint{8*size}_t"
        lines.append(f"  {typ} {x}; __builtin_memcpy(&{x}, p + {offset}, {size});")
        if size == 16:
            tests.append(f"(__builtin_reduce_or(({x} | (V){{{_values(mask)}}}) ^ (V){{{_values(target)}}}) == 0)")
        else:
            tests.append(f"(({x} | {int.from_bytes(mask, 'little')}ULL) == {int.from_bytes(target, 'little')}ULL)")
    return "\n".join(lines + ["  return " + " & ".join(tests) + ";", "}", ""])


def prove_const_memcmp(pattern: bytes, tc: Toolchain, out_dir: Path, mode: str = "eq",
                       fn_name: str = "pulse_opt_eq_const", cpu: str = "apple-m5") -> dict:
    code = synthesize_const_memcmp_c(pattern, fn_name, mode, cpu)
    fold = """a += 32 * (a >= 65 && a <= 90);
    b += 32 * (b >= 65 && b <= 90);""" if mode == "ascii_ieq" else ""
    ref = _HEADER + f"""uint32_t {fn_name}(const uint8_t *p) {{
  static const uint8_t pattern[] = {{{_values(pattern)}}};
  unsigned ok = 1;
  for (unsigned i = 0; i < {len(pattern)}; ++i) {{
    unsigned a = p[i], b = pattern[i];
    {fold}
    ok &= a == b;
  }}
  return ok;
}}
"""
    return _prove(ref, code, fn_name, len(pattern), tc, out_dir)


def _scalar_member(hits, variable):
    return " | ".join(f"({variable} == {b})" for b in sorted(hits)) or "0"


def _predicate(hits, variable="x"):
    parts = []
    for lo, hi in _decompose_intervals(hits):
        if lo == hi:
            parts.append(f"({variable} == {lo})")
        else:
            parts.append(f"(({variable} >= {lo}) & ({variable} <= {hi}))")
    return " | ".join(parts) or f"({variable} != {variable})"


def synthesize_first_and_class_c(class_sets: dict[int, set[int]], width_bytes: int = 16,
                                 fn_name: str = "pulse_opt_first_class", cpu: str = "apple-m5") -> str:
    if not isinstance(class_sets, dict):
        raise ValueError("expected class sets")
    _check(width_bytes, fn_name, cpu)
    hits = set()
    classes = []
    for cls, group in class_sets.items():
        if type(cls) is not int or not 0 <= cls <= 0xffffff or not isinstance(group, set):
            raise ValueError("expected 24-bit class and byte set")
        _check(width_bytes, fn_name, cpu, group)
        if hits & group:
            raise ValueError("overlapping classes")
        hits.update(group)
        classes.append(f"({cls}U * ({_predicate(group, 'b')}))")
    return _HEADER + f"""uint32_t {fn_name}(const uint8_t *in) {{
  {_LOAD}
  V hits = (V)({_predicate(hits)});
  if (!__builtin_reduce_or(hits)) return 16;
  V lanes = {{{_values(range(16))}}};
  unsigned pos = __builtin_reduce_min(lanes | ~hits);
  unsigned b = in[pos];
  unsigned cls = {' | '.join(classes) or '0'};
  return (cls << 8) | pos;
}}
"""


def prove_first_and_class(class_sets: dict[int, set[int]], width_bytes: int, tc: Toolchain,
                          out_dir: Path, cpu: str = "apple-m5") -> dict:
    name = "pulse_opt_first_class"
    code = synthesize_first_and_class_c(class_sets, width_bytes, name, cpu)
    cases = "\n".join(f"    if ({_scalar_member(group, 'p[i]')}) return ({cls}U << 8) | i;"
                      for cls, group in class_sets.items())
    ref = _HEADER + f"""uint32_t {name}(const uint8_t *p) {{
  for (unsigned i = 0; i < 16; ++i) {{
{cases}
  }}
  return 16;
}}
"""
    return _prove(ref, code, name, width_bytes, tc, out_dir)


def synthesize_vertical_fusion_c(transform_kind: str, scan_or_check: dict, width_bytes: int = 16,
                                 fn_name: str = "pulse_opt_vfuse", cpu: str = "apple-m5") -> str:
    _check(width_bytes, fn_name, cpu)
    if not isinstance(scan_or_check, dict) or transform_kind not in ("ascii_tolower", "ascii_toupper", "xor_mask"):
        raise ValueError("invalid fusion parameters")
    mode = scan_or_check.get("mode")
    keys = {"mode"}
    if mode == "scan_and_transform":
        keys.add("hit_set")
        hits = scan_or_check.get("hit_set")
        if not isinstance(hits, set):
            raise ValueError("expected hit_set")
        _check(width_bytes, fn_name, cpu, hits)
        result = f"__builtin_reduce_or((V)({_predicate(hits)})) != 0"
    elif mode == "transform_and_xor_checksum":
        result = "__builtin_reduce_xor(y)"
    else:
        raise ValueError("unknown fusion mode")
    if transform_kind == "xor_mask":
        keys.add("xor_k")
        mask = scan_or_check.get("xor_k", 255)
        if type(mask) is not int or not 0 <= mask <= 255:
            raise ValueError("expected byte xor_k")
    else:
        lo = 65 if transform_kind == "ascii_tolower" else 97
        mask = f"((V)((x >= {lo}) & (x <= {lo+25})) & 32)"
    if scan_or_check.keys() - keys:
        raise ValueError("unexpected fusion option")
    return _HEADER + f"""uint32_t {fn_name}{_ARGS} {{
  {_LOAD}
  V y = x ^ {mask};
  __builtin_memcpy(out, &y, 16);
  return {result};
}}
"""


def prove_vertical_fusion(transform_kind: str, scan_or_check: dict, width_bytes: int,
                          tc: Toolchain, out_dir: Path, cpu: str = "apple-m5") -> dict:
    name = "pulse_opt_vfuse"
    code = synthesize_vertical_fusion_c(transform_kind, scan_or_check, width_bytes, name, cpu)
    transform = {"ascii_tolower": "b >= 65 && b <= 90 ? b + 32 : b",
                 "ascii_toupper": "b >= 97 && b <= 122 ? b - 32 : b",
                 "xor_mask": f"b ^ {scan_or_check.get('xor_k', 255)}"}[transform_kind]
    action = "result ^= out[i]"
    if "hit_set" in scan_or_check:
        action = "result |= " + _scalar_member(scan_or_check["hit_set"], "in[i]")
    ref = _HEADER + f"""uint32_t {name}{_ARGS} {{
  for (unsigned i = 0; i < 16; ++i) {{
    unsigned b = in[i];
    out[i] = {transform};
  }}
  unsigned result = 0;
  for (unsigned i = 0; i < 16; ++i) {action};
  return result;
}}
"""
    return _prove(ref, code, name, width_bytes, tc, out_dir, output=True)


def synthesize_multiclass_classifier_c(table256: list[int], width_bytes: int = 16,
                                       fn_name: str = "pulse_opt_classify", cpu: str = "apple-m5") -> str:
    _check(width_bytes, fn_name, cpu)
    if not isinstance(table256, list) or len(table256) != 256 or any(
            type(c) is not int or not 0 <= c <= 7 for c in table256):
        raise ValueError("expected 256 class IDs in 0..7")
    lines = [_HEADER, f"void {fn_name}{_ARGS} {{", "  " + _LOAD, "  V y = {0};"]
    for cls in sorted(set(table256) - {0}):
        hits = {i for i, c in enumerate(table256) if c == cls}
        lines.append(f"  y |= (V)({_predicate(hits)}) & {cls};")
    return "\n".join(lines + ["  __builtin_memcpy(out, &y, 16);", "}", ""])


def prove_multiclass_classifier(table256: list[int], width_bytes: int, tc: Toolchain,
                                out_dir: Path, cpu: str = "apple-m5") -> dict:
    name = "pulse_opt_classify"
    code = synthesize_multiclass_classifier_c(table256, width_bytes, name, cpu)
    ref = _HEADER + f"""void {name}{_ARGS} {{
  static const uint8_t TABLE[256] = {{{_values(table256)}}};
  for (unsigned i = 0; i < 16; ++i) out[i] = TABLE[in[i]];
}}
"""
    return _prove(ref, code, name, width_bytes, tc, out_dir, output=True)
