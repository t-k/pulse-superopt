"""Fixed-ratio byte codecs and stable block compaction with checked replay."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .reprove import validate_safe_out_dir

from .build_driver import _check_proof_bundle
from .cegis_plug import _run_bounded
from .toolchain import prove_subprocess_env

WIDTHS = {
    "hex_encode_lower": {8: 16, 16: 32}, "hex_encode_upper": {8: 16, 16: 32},
    "hex_decode": {16: 8}, "base64_encode": {12: 16}, "base64_decode": {16: 12},
    "utf8_ascii_to_utf16": {8: 16, 16: 32},
    "utf16_to_utf8_ascii": {16: 8, 32: 16},
    "compact_remove": {8: 8, 16: 16},
}


def _parameters(op, width, remove):
    if type(op) is not str or op not in WIDTHS:
        raise ValueError("unknown codec")
    if width is None:
        width = next(iter(WIDTHS[op]))
    if type(width) is not int or width not in WIDTHS[op]:
        raise ValueError(f"unsupported input width for {op}")
    if op != "compact_remove" and remove is not None:
        raise ValueError("remove bytes apply only to compact_remove")
    if remove is None:
        remove = {9, 10, 13, 32}
    if type(remove) is not set or any(type(x) is not int or not 0 <= x <= 255 for x in remove):
        raise ValueError("expected a set of bytes")
    return width, WIDTHS[op][width], sorted(remove)


def _shuffle(a, b, lanes):
    return f"__builtin_shufflevector({a}, {b}, {', '.join(map(str, lanes))})"


def _compact(n, remove, simd):
    lines = ["uint32_t k = 0;"]
    if simd:
        lines += ["V packed = {0};", "V x;", "__builtin_memcpy(&x, in, sizeof x);"]
        mask = " | ".join(f"(x == {v})" for v in remove) or "(x != x)"
        lines.append(f"V drop = (V)({mask});")
    else:
        lines += [f"uint8_t y{j} = 0;" for j in range(n)]
    # Prepend retained bytes in reverse order. Each shuffle moves all lanes in parallel.
    for i in reversed(range(n)):
        lines.append("{")
        if simd:
            lanes = [n + i, *range(n - 1)]
            shifted = _shuffle("packed", "x", lanes)
            if i == n - 1:
                shifted = f"(V)x[{i}] & (V){{255}}"
            lines += [f"uint32_t keep = drop[{i}] == 0;",
                      f"V shifted = {shifted};",
                      "V mask = (V)(uint8_t)(0u - keep);",
                      "packed = (shifted & mask) | (packed & ~mask);"]
        else:
            keep = " & ".join(f"(in[{i}] != {v})" for v in remove) or "1"
            lines.append(f"uint32_t keep = {keep};")
            for j in reversed(range(n)):
                src = f"y{j-1}" if j else f"in[{i}]"
                lines.append(f"y{j} = keep ? {src} : y{j};")
        lines += ["k += keep;", "}"]
    if simd:
        lines.append("__builtin_memcpy(out, &packed, sizeof packed);")
    else:
        lines.extend(f"out[{j}] = y{j};" for j in range(n))
    return lines + ["return k;"]


def _encode(op, n, simd):
    hex_op = op.startswith("hex")
    offset = 87 if op.endswith("lower") else 55
    if simd and hex_op:
        idx = [j for i in range(8) for j in (i, i+8)]
        body = []
        for i in range(0, n, 8):
            body += ["{", "H x;", f"__builtin_memcpy(&x, in + {i}, sizeof x);",
                     f"W d = {_shuffle('x >> 4', 'x & 15', idx)};",
                     f"W y = d < 10 ? d + 48 : d + {offset};",
                     f"__builtin_memcpy(out + {2*i}, &y, sizeof y);", "}"]
        return body
    if simd:
        # Two overlapping loads cover exactly 12 bytes. Gather the low and high parts of each digit.
        def gather(pattern):
            lanes = [i + j for i in range(0, 12, 3) for j in pattern]
            return _shuffle("lo", "hi", [j if j < 8 else j + 4 for j in lanes])

        return ["H lo, hi;", "__builtin_memcpy(&lo, in, 8);", "__builtin_memcpy(&hi, in + 4, 8);",
                f"W a = {gather([0, 1, 2, 2])};", f"W b = {gather([0, 0, 1, 2])};",
                "W d = ((a >> (W){2,4,6,0,2,4,6,0,2,4,6,0,2,4,6,0}) | "
                "(b << (W){6,4,2,6,6,4,2,6,6,4,2,6,6,4,2,6})) & 63;",
                "W y = d < 26 ? d + 65 : d < 52 ? d + 71 : d < 62 ? d - 4 : d == 62 ? (W)43 : (W)47;",
                "__builtin_memcpy(out, &y, sizeof y);"]
    lines = []
    for i in range(0, n, 1 if hex_op else 3):
        a, b, c = (f"in[{i+j}]" for j in range(3))
        lines += [f"{a} >> 4", f"{a} & 15"] if hex_op else [
            f"{a} >> 2", f"(({a} & 3) << 4) | ({b} >> 4)",
            f"(({b} & 15) << 2) | ({c} >> 6)", f"{c} & 63"]
    value = f"d < 10 ? '0' + d : d + {offset}" if hex_op else (
        "d < 26 ? 'A' + d : d < 52 ? 'a' + d - 26 : d < 62 ? '0' + d - 52 : d == 62 ? '+' : '/'")
    return [f"{{ unsigned d = {digit}; out[{j}] = {value}; }}" for j, digit in enumerate(lines)]


def _decode(op, simd):
    is_hex = op == "hex_decode"
    lines = ["uint32_t valid = 1;"]
    if simd:
        lines += ["V x;", "__builtin_memcpy(&x, in, sizeof x);"]
        expr = ("((x >= 48) & (x <= 57)) ? x - 48 : ((x >= 65) & (x <= 70)) ? x - 55 : "
                "((x >= 97) & (x <= 102)) ? x - 87 : (V)255" if is_hex else
                "((x >= 65) & (x <= 90)) ? x - 65 : ((x >= 97) & (x <= 122)) ? x - 71 : "
                "((x >= 48) & (x <= 57)) ? x + 4 : x == 43 ? (V)62 : x == 47 ? (V)63 : (V)255")
        lines.append(f"V d = {expr};")
    else:
        lines.append("uint8_t d[16];")
        expr = ("((x >= '0') & (x <= '9')) ? x - '0' : (((x | 32) >= 'a') & ((x | 32) <= 'f')) ? (x | 32) - 'a' + 10 : 255"
                if is_hex else "((x >= 'A') & (x <= 'Z')) ? x - 'A' : ((x >= 'a') & (x <= 'z')) ? x - 'a' + 26 : "
                "((x >= '0') & (x <= '9')) ? x - '0' + 52 : x == '+' ? 62 : x == '/' ? 63 : 255")
        lines.extend(f"{{ unsigned x = in[{i}]; d[{i}] = {expr}; }}" for i in range(16))
    lines.extend(f"valid &= d[{i}] != 255;" for i in range(16))
    # Invalid symbols are defined as 255 before packing, even on failure.
    for i in range(0, 16, 2 if is_hex else 4):
        if is_hex:
            lines.append(f"out[{i//2}] = (d[{i}] << 4) | d[{i+1}];")
        else:
            for j in range(3):
                lines.append(f"out[{3*i//4+j}] = (d[{i+j}] << {2*j+2}) | (d[{i+j+1}] >> {4-2*j});")
    return lines + ["return valid;"]


def _ascii(n, m, simd):
    # Write the same projection even on failure. No output lane is left undefined.
    expand = n < m
    lines = ["uint32_t valid = 1U;"]
    if simd:
        lines += ["typedef uint8_t H __attribute__((ext_vector_type(8)));",
                  "typedef uint8_t W __attribute__((ext_vector_type(16)));"]
        for i in range(0, min(n, m), 8):
            if expand:
                lanes = [x for j in range(8) for x in (j, j + 8)]
                lines += [f"H x{i}; __builtin_memcpy(&x{i}, in + {i}, 8);",
                          f"W y{i} = " + _shuffle(f"x{i}", "(H){0}", lanes) + ";",
                          f"__builtin_memcpy(out + {2*i}, &y{i}, 16);"]
            else:
                lines += [f"W x{i}; __builtin_memcpy(&x{i}, in + {2*i}, 16);",
                          f"H y{i} = " + _shuffle(f"x{i}", f"x{i}", range(0, 16, 2)) + ";",
                          f"__builtin_memcpy(out + {i}, &y{i}, 8);"]
    for i in range(min(n, m)):
        if expand:
            lines.append(f"valid &= in[{i}] < 128U;" if simd else f"valid &= (in[{i}] & 0x80U) == 0;")
            if not simd:
                lines.append(f"out[{2*i}] = in[{i}]; out[{2*i+1}] = 0;")
        else:
            lines.append(f"valid &= (in[{2*i}] < 128U) & (in[{2*i+1}] == 0);" if simd else
                         f"valid &= (in[{2*i}] | (in[{2*i+1}] << 8)) <= 127;")
            if not simd:
                lines.append(f"out[{i}] = in[{2*i}];")
    return lines + ["return valid;"]


def _generate(op, n, m, remove, simd):
    ret = "void" if "encode" in op else "uint32_t"
    body = []
    if simd and not op.startswith("utf"):
        body += [f"typedef uint8_t {t} __attribute__((ext_vector_type({w})));"
                 for t, w in ((("H", 8), ("W", 16)) if ret == "void" else (("V", n),))]
    if op.startswith("utf"):
        body += _ascii(n, m, simd)
    elif op == "compact_remove":
        body += _compact(n, remove, simd)
    elif ret == "void":
        body += _encode(op, n, simd)
    else:
        body += _decode(op, simd)
    return (f"#include <stdint.h>\n{ret} {op}(const uint8_t *in, uint8_t *out) {{\n  "
            + "\n  ".join(body) + "\n}\n")


def synthesize_codec_c(op, width_bytes=None, remove_set=None):
    return _generate(op, *_parameters(op, width_bytes, remove_set), True)


def _stage_timeout(deadline: float | None, cap: int) -> int:
    if deadline is None:
        return cap
    seconds = int(deadline - time.monotonic())
    if seconds < 1:
        raise subprocess.TimeoutExpired("window proof", 0)
    return min(cap, seconds)


def _prove(tc, op, n, m, ref, code, bundle, *, deadline=None):
    tool = [sys.executable, str(tc.pulse_equiv_root / "tools/pequiv-bundle.py"),
            "--root", str(tc.pulse_equiv_root)]
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a.ll", Path(tmp) / "b.ll"
        for path, src in ((a, ref), (b, code)):
            subprocess.run(tc.clang_base_flags() + ["-fno-vectorize", "-fno-slp-vectorize",
                           "-S", "-emit-llvm", "-x", "c", "-", "-o", str(path)],
                           input=src, text=True, check=True, timeout=_stage_timeout(deadline, 30))
        proof = _run_bounded(tool + ["prove-pair", "--a", str(a), op, "--b", str(b), op,
                                    "--bytes", str(n), "--fuel", "4096", "--footprint", "none",
                                    "--out-param", "1", "--out-bytes", str(m), "--out-init", "poison",
                                    "--emit-bundle", str(bundle)], env=prove_subprocess_env(),
                             timeout=_stage_timeout(deadline, 90))
        if proof.timed_out or proof.returncode or "verdict: Equal (checked)" not in proof.stdout:
            return False, (proof.stdout + proof.stderr)[-1000:] or "proof failed"
        replay = _run_bounded(tool + ["replay-pair", "--bundle", str(bundle)],
                              env=dict(os.environ, PATH="/usr/bin:/bin"), timeout=_stage_timeout(deadline, 45))
        if replay.timed_out or replay.returncode or "verdict: Equal (replayed)" not in replay.stdout:
            return False, "replay failed"
        _check_proof_bundle(bundle, a, b, op, op, n, "none", out_param=1, out_bytes=m, out_init="poison")
        return True, "Equal (checked+replayed)"


def prove_codec(op, width_bytes=None, remove_set=None, *, tc, out_dir):
    out_dir = validate_safe_out_dir(Path(out_dir), [])
    n, m, remove = _parameters(op, width_bytes, remove_set)
    code = synthesize_codec_c(op, n, remove_set)
    ref = _generate(op, n, m, remove, False)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    bundle = Path(tempfile.mkdtemp(prefix="codec-", dir=out_dir)) / "bundle"
    ok, verdict = _prove(tc, op, n, m, ref, code, bundle)
    return dict(op=op, in_bytes=n, out_bytes=m, verified=ok, verdict=verdict, c_code=code,
                proof_scope="fixed_width_lrat_and_replay", full_length_verified=False,
                assumptions=[f"Readable {n}-byte input and writable {m}-byte output.",
                             "Disjoint buffers, both 16-byte aligned. One complete block, no padding."],
                bundle_dir=str(bundle) if ok else None)
