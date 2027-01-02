"""Fixed-window SIMD synthesis and checked scalar equivalence."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from .reprove import validate_safe_out_dir

from .hybrid_opt import _validate
from .span_opt import _prove_generated_pair
from .toolchain import Toolchain

TYPES = ("u16", "i16", "u32", "i32", "u64")
OPS = ("sum", "min", "max", "argmin", "argmax", "clamp", "count_if", "prefix_sum", "rgba_swap_rb")
BYTE_OPS = ("first_subseq", "delta_encode_u8", "delta_decode_u8")


def _shuffle(a, b, indices):
    return f"__builtin_shufflevector({a}, {b}, {', '.join(map(str, indices))})"


def _shift(n, step):
    # Rotate and mask to avoid partially poison constant vectors in LLVM IR.
    rotated = _shuffle("v", "v", ((i-step) % n for i in range(n)))
    mask = ", ".join(["0"] * step + ["-1"] * (n-step))
    return f"{rotated} & (V){{{mask}}}"


def _prefix(n):
    lines = []
    step = 1
    while step < n:
        lines.append(f"v += {_shift(n, step)};")
        step *= 2
    return lines


def _function(name, t, n, ret, lines, vector):
    args = f"const {t} *p"
    if ret == "void":
        args += f", {t} *out"
    body = [f"#include <stdint.h>", f"{ret} {name}({args}) {{"]
    if vector:
        body += [f"  typedef {t} V __attribute__((ext_vector_type({n})));",
                 "  V v;", "  __builtin_memcpy(&v, p, sizeof v);"]
    body.extend("  " + line for line in lines)
    if vector and ret == "void":
        body.append("  __builtin_memcpy(out, &v, sizeof v);")
    return "\n".join(body + ["}", ""])


def _typed(op, elem_type, count, fn_name, cpu, lo=0, hi=255, cmp_op=">", thresh=0):
    if op not in OPS or elem_type not in TYPES or type(count) is not int:
        raise ValueError("invalid operation, element type or count")
    bits = int(elem_type[1:])
    signed = elem_type.startswith("i")
    w = count * (bits // 8)
    _validate(set(), "any", w, cpu, fn_name)
    if op == "prefix_sum" and elem_type != "u32":
        raise ValueError("expected u32 lanes")
    t = ("" if signed else "u") + f"int{bits}_t"
    n = count
    ret = "void"
    loop = f"for (unsigned i = 0; i < {n}; ++i)"

    def constant(x):
        limit = 1 << (bits - 1 if signed else bits)
        lower = -limit if signed else 0
        if type(x) is not int or not lower <= x < limit:
            raise ValueError("constant outside element range")
        return f"(({t}){x}{'' if signed else 'ULL'})"

    if op == "rgba_swap_rb":
        t, n = "uint8_t", w
        vec = [f"v = {_shuffle('v', 'v', (i ^ 2 if i % 2 == 0 else i for i in range(w)))};"]
        ref = [f"for (unsigned i = 0; i < {w}; i += 4) {{",
               "  out[i] = p[i+2]; out[i+1] = p[i+1]; out[i+2] = p[i]; out[i+3] = p[i+3];", "}"]
    elif op == "prefix_sum":
        vec = _prefix(n)
        ref = ["uint32_t s = 0;", f"{loop} out[i] = (s += p[i]);"]
    elif op == "clamp":
        a, b = constant(lo), constant(hi)
        if lo > hi:
            raise ValueError("lo exceeds hi")
        vec = [f"v = v < {a} ? (V){a} : v;", f"v = v > {b} ? (V){b} : v;"]
        ref = [f"{loop} out[i] = p[i] < {a} ? {a} : p[i] > {b} ? {b} : p[i];"]
    elif op in ("sum", "count_if"):
        ret = "uint64_t" if bits == 64 and op == "sum" else "uint32_t"
        value = f"({ret})p[i]"
        vec = []
        if op == "count_if":
            if cmp_op not in ("<", "<=", ">", ">=", "==", "!="):
                raise ValueError("invalid comparison")
            cond = f"{cmp_op} {constant(thresh)}"
            value = f"(p[i] {cond})"
            vec.append(f"v = v {cond} ? (V)1 : (V)0;")
        vec += [f"typedef {ret} U __attribute__((ext_vector_type({n})));",
                "U s = __builtin_convertvector(v, U);"]
        vec.append("return __builtin_reduce_add(s);")
        ref = [f"{ret} s = 0;", f"{loop} s += {value};", "return s;"]
    else:
        arg = op.startswith("arg")
        ret = "uint32_t" if arg else t
        cmp = "<" if op.endswith("min") else ">"
        ref = ["unsigned index = 0;", f"{loop} if (p[i] {cmp} p[index]) index = i;",
               "return index;" if arg else "return p[index];"]
        vec = ["V r = v, other;"]
        for k in range(n.bit_length()-1):
            vec += [f"other = {_shuffle('r', 'r', (i ^ (1 << k) for i in range(n)))};",
                    f"r = r {cmp} other ? r : other;"]
        if arg:
            vec += [f"{t} best = r[0];", f"unsigned index = {n};"]
            vec.extend(f"index = v[{i}] == best ? {i} : index;" for i in reversed(range(n)))
            vec.append("return index;")
        else:
            vec.append("return r[0];")
    return (_function(fn_name, t, n, ret, vec, True),
            _function(fn_name, t, n, ret, ref, False), w, ret == "void")


def synthesize_multibyte_c(op: str, elem_type: str = "u32", count: int = 4, *,
                           fn_name: str = "pulse_opt_mb", cpu: str = "apple-m5",
                           lo: int = 0, hi: int = 255, cmp_op: str = ">", thresh: int = 0) -> str:
    return _typed(op, elem_type, count, fn_name, cpu, lo, hi, cmp_op, thresh)[0]


def _bytes(op, w, needle, name, cpu):
    _validate(set(), "any", w, cpu, name)
    if op not in BYTE_OPS or not isinstance(needle, bytes) or not 2 <= len(needle) <= 4:
        raise ValueError("expected a byte operation and 2-4 byte needle")
    ret = "void"
    if op == "first_subseq":
        ret = "uint32_t"
        valid = w - len(needle) + 1
        cond = " && ".join(f"p[i+{j}] == {x}" for j, x in enumerate(needle))
        ref = [f"for (unsigned i = 0; i < {valid}; ++i) if ({cond}) return i;", f"return {w};"]
        vec = [f"V hit = (V)(v == {needle[0]});"]
        # Treat missing bytes as matches here. Only the final mask admits starts.
        for j, x in enumerate(needle[1:], 1):
            shifted = _shuffle("v", "v", ((i+j) % w for i in range(w)))
            pad = ", ".join(["0"] * (w-j) + ["255"] * j)
            vec.append(f"hit &= (V)({shifted} == {x}) | (V){{{pad}}};")
        vec.append("uint64_t bits = 0;")
        vec.extend(f"bits |= (uint64_t)(hit[{i}] & 1) << {i};" for i in range(w))
        vec.append(f"return __builtin_ctzll((bits & {(1 << valid)-1}ULL) | (1ULL << {w}));")
    elif op == "delta_encode_u8":
        vec = [f"v -= {_shift(w, 1)};"]
        ref = ["out[0] = p[0];", f"for (unsigned i = 1; i < {w}; ++i) out[i] = p[i] - p[i-1];"]
    else:
        vec = _prefix(w)
        # Each descending pass doubles the length of the suffix summed at i.
        # Keep scalar partial sums shared to bound LRAT proof size.
        ref = [f"uint8_t a[{w}];", f"__builtin_memcpy(a, p, {w});"]
        for distance in (1, 2, 4, 8, 16):
            ref.extend(f"a[{i}] += a[{i-distance}];" for i in reversed(range(distance, w)))
        ref.append(f"__builtin_memcpy(out, a, {w});")
    return (_function(name, "uint8_t", w, ret, vec, True),
            _function(name, "uint8_t", w, ret, ref, False), ret == "void")


def synthesize_subseq_or_delta_c(op: str, width_bytes: int = 16, *, needle: bytes = b"\r\n",
                                fn_name: str = "pulse_opt_subseq", cpu: str = "apple-m5") -> str:
    return _bytes(op, width_bytes, needle, fn_name, cpu)[0]


def _check(tc, out_dir, name, w, output, code, ref, deadline=None):
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    bundle = Path(tempfile.mkdtemp(prefix="window-", dir=root)) / "bundle"
    ok, verdict = _prove_generated_pair(tc, ref, code, name, w, bundle, output=output, deadline=deadline)
    assumptions = ["Little-endian target, one readable, naturally aligned fixed input window."]
    if output:
        assumptions.append("Disjoint writable, naturally aligned output window of the same size.")
    return dict(width_bytes=w, verified=ok, verdict=verdict, c_code=code,
                proof_scope="fixed_width_lrat_and_replay", full_length_verified=False,
                assumptions=assumptions, bundle_dir=str(bundle) if ok else None)


def prove_multibyte(op: str, elem_type: str = "u32", count: int = 4, *, tc: Toolchain,
                    out_dir: Path, cpu: str = "apple-m5", timeout: float | None = None, **kwargs) -> dict:
    deadline = None if timeout is None else time.monotonic() + timeout
    out_dir = validate_safe_out_dir(Path(out_dir), [])
    name = kwargs.pop("fn_name", "pulse_opt_mb")
    code = synthesize_multibyte_c(op, elem_type, count, fn_name=name, cpu=cpu, **kwargs)
    _, ref, w, output = _typed(op, elem_type, count, name, cpu, **kwargs)
    return dict(schema="popt-multibyte-v1", op=op, elem_type=elem_type, count=count,
                **_check(tc, out_dir, name, w, output, code, ref, deadline))


def prove_subseq_or_delta(op: str, width_bytes: int = 16, *, needle: bytes = b"\r\n",
                          tc: Toolchain, out_dir: Path, cpu: str = "apple-m5") -> dict:
    out_dir = validate_safe_out_dir(Path(out_dir), [])
    name = "pulse_opt_subseq"
    code = synthesize_subseq_or_delta_c(op, width_bytes, needle=needle, cpu=cpu)
    _, ref, output = _bytes(op, width_bytes, needle, name, cpu)
    result = _check(tc, out_dir, name, width_bytes, output, code, ref)
    if op == "delta_decode_u8":
        result["assumptions"].append("Reference computes inclusive prefix sums modulo 256 by descending scalar passes at doubling distances, with zero initial carry.")
    return dict(schema="popt-subseq-v1", op=op, needle_hex=needle.hex() if not output else None,
                **result)
