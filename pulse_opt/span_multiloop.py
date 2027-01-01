"""Untrusted multi-cut synthesis for the unmodified PulseEquiv Span checker."""
from __future__ import annotations

import re
import runpy
import subprocess
from dataclasses import replace
from pathlib import Path

from .span_opt import _build_scalar_byte_cond
from .toolchain import Toolchain, prove_subprocess_env


def _source(hits, op, width, simd):
    # Each side must reach its next cut after the same number of bytes.
    # Expand independent scalar comparisons in the wide arm of one loop.
    cond = _build_scalar_byte_cond(hits)
    ret = "bool" if op == "any" else "size_t"
    done = {"any": "acc != 0", "first": "acc", "count": "acc"}[op]
    tail = (f"if (({cond}) & (acc == len)) acc = pos;" if op == "first"
            else f"acc += ({cond});")
    block = []
    if simd:
        block.append("typedef uint8_t vec __attribute__((ext_vector_type(16)));")
        # PulseEquiv accepts lane extraction on vectors up to 128 bits.
        vector_cond = _build_scalar_byte_cond(hits, vector=True)
        for part in range(width // 16):
            block.extend([f"vec hits{part};", "{ vec b;",
                          f"__builtin_memcpy(&b, p + pos + {16 * part}, sizeof b);",
                          f"hits{part} = (vec)({vector_cond}); }}"])
    for i in range(width):
        expr = f"hits{i // 16}[{i % 16}] != 0" if simd else _build_scalar_byte_cond(hits, operand=f"p[pos + {i}]")
        block.append(f"unsigned h{i} = ({expr});")
    if op == "first":
        block.append("size_t next = len;")
        for i in reversed(range(width)):
            block.append(f"next = h{i} ? pos + {i} : next;")
        block.append("acc = acc == len ? next : acc;")
    else:
        block.append("acc += " + " + ".join(f"h{i}" for i in range(width)) + ";")
    wide = "\n      ".join(block)
    step = f"pos += {width};"
    byte = f"uint8_t b = p[pos]; {tail} ++pos;"
    if simd:
        loops = f"""while (len - pos >= {width}) {{
      {wide}
      {step}
  }}
  while (pos < len) {{ {byte} }}"""
    else:
        loops = f"""while (pos < len) {{
    if (len - pos >= {width}) {{
      {wide}
      {step}
    }} else {{ {byte} }}
  }}"""
    return f"""#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
{ret} scan(const uint8_t *p, size_t len) {{
  size_t pos = 0;
  size_t acc = {'len' if op == 'first' else '0'};
  {loops}
  return {done};
}}
"""


def _compile(source, path, tc):
    cmd = tc.clang_base_flags() + ["-O1", "-fno-vectorize", "-fno-slp-vectorize", "-fno-unroll-loops",
                                   "-S", "-emit-llvm", "-x", "c", "-", "-o", str(path)]
    subprocess.run(cmd, input=source, text=True, capture_output=True, check=True, timeout=30)


def _loops(synth, binary, file, fn):
    dump = subprocess.run([binary, "fstar", "--fn", file, fn], text=True,
                          capture_output=True, timeout=30)
    if dump.returncode:
        raise RuntimeError(dump.stderr)
    blocks = synth["parse_fstar_blocks"](dump.stdout)
    loops = synth["analyze_side"](blocks)
    for loop, (_, body) in zip(loops, synth["find_natural_loops"](blocks)):
        # Exit-only definitions can precede the header in LLVM block order.
        # A live-in definition must dominate the header.
        def dominates(candidate):
            seen = {candidate}
            stack = [0]
            while stack:
                idx = stack.pop()
                if idx in seen:
                    continue
                if idx == loop["blk"]:
                    return False
                seen.add(idx)
                stack.extend(blocks[idx]["succs"])
            return True

        defs = {int(m[1]): blk["index"] for blk in blocks for ins in blk["instrs"]
                if (m := re.match(r"I\w+ (\d+) ", ins))}
        loop["live"] = [p for p in loop["live"]
                        if p["role"].endswith("_phi") or dominates(defs[p["reg"]])]
        phis = [it for it in loop["live"] if it["role"].endswith("_phi")]
        if len(phis) <= 1:
            continue
        indices = {int(m[1]) for i in body for ins in blocks[i]["instrs"]
                   if (m := re.match(r"IGepV .*\(OReg (\d+)\)$", ins))}
        progress = [p for p in phis if p["role"] == "ptr_phi" or p["reg"] in indices]
        if len(progress) != 1:
            raise RuntimeError("ambiguous induction phi")
        for p in phis:
            if p != progress[0]:
                p["role"] = "acc"
    return loops


def _cut(synth, name, a, b, width, tail_limit):
    cut = synth["synth_cut"](name, a, b, width)

    def accumulators(loop, base):
        return [(i, p["ty"]) for i, p in enumerate(loop["live"], base) if p["role"] == "acc"]

    left = accumulators(a, 1)
    right = accumulators(b, 1 + len(a["live"]))
    if len(left) != len(right):
        raise RuntimeError("unmatched accumulators")
    # Append conjuncts after the synthesizer's last SSA destination.
    match = re.search(r"inv_reg = (\d+); rank_reg = (\d+)", cut)
    if not match:
        raise RuntimeError("unknown cut format")
    inv, rank = map(int, match.groups())
    conditions = []
    for (x, ty), (y, other) in zip(left, right):
        if ty != other or not ty.startswith("TInt "):
            raise RuntimeError("unsupported accumulator types")
        conditions.append(f"Eq fl0 ({ty}) (OReg {x}) (OReg {y})")
    if tail_limit:
        conditions.append(f"Ult fl0 (TInt 64) (OReg {rank}) (OInt {tail_limit})")
    extra = ""
    for condition in conditions:
        extra += f";\n    ICmp {inv+1} {condition};\n    IBin {inv+2} And fl0 (TInt 1) (OReg {inv}) (OReg {inv+1})"
        inv += 2
    marker = f"];\n  inv_reg = {match[1]};"
    if cut.count(marker) != 1:
        raise RuntimeError("unknown invariant format")
    return cut.replace(marker, f"{extra}];\n  inv_reg = {inv};")


def synthesize_multiloop_cert(file_a: Path, fn_a: str, file_b: Path, fn_b: str, pequiv_bin: Path,
                              *, width_override: int | None = None, budget: int = 128) -> str:
    if type(budget) is not int or budget < 1 or (width_override is not None and
                                                (type(width_override) is not int or width_override < 1)):
        raise RuntimeError("expected a positive integer budget and width")
    try:
        synth = runpy.run_path(str(pequiv_bin.parent.parent / "tools/span-synth.py"))
        a = _loops(synth, pequiv_bin, file_a, fn_a)
        b = _loops(synth, pequiv_bin, file_b, fn_b)
        if not a or not b or len(a) not in (1, len(b)):
            raise RuntimeError(f"unsupported loops A={len(a)}, B={len(b)}")
        asymmetric = len(a) != len(b)
        limit = width_override or max(loop["width"] for loop in b)
        parts = ["let fl0 : flags = { nuw = false; nsw = false; exact = false; disjoint = false; nneg = false; samesign = false }"]
        names = []
        for i, rhs in enumerate(b):
            names.append(f"cut_{i}")
            tail = asymmetric and rhs["width"] == 1 and limit > 1
            width = (1 if tail else width_override or rhs["width"]) if asymmetric else width_override
            parts.append(_cut(synth, names[-1], a[0 if asymmetric else i], rhs, width, limit if tail else None))
        parts.append(f"let cert : PEquiv.Span.Thm.cert = {{ cuts = [{'; '.join(names)}]; entry_width = 0; budget = {budget} }}\n")
        return "\n".join(parts)
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError) as exc:
        raise RuntimeError(str(exc)) from exc


def _failure(reason):
    return dict(full_length_verified=False, verdict="UNPROVED", diagnostic=str(reason))


def prove_multiloop_span(file_a: Path, fn_a: str, file_b: Path, fn_b: str, tc: Toolchain,
                         out_dir: Path, *, width_override: int | None = None, timeout: int = 120) -> dict:
    root = tc.pulse_equiv_root
    binary = root / "build/pequiv"
    if not binary.exists():
        binary = root / "bin/pequiv"
    try:
        cert = synthesize_multiloop_cert(file_a, fn_a, file_b, fn_b, binary, width_override=width_override)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "span.cert.fst"
        with path.open("x") as stream:
            stream.write(cert)
        result = subprocess.run([root / "tools/check-span.sh", file_a, fn_a, file_b, fn_b, path],
                                capture_output=True, text=True, timeout=timeout + 5,
                                env={**prove_subprocess_env(), "PEQUIV_TIME_LIMIT": str(timeout)})
        verdicts = [line for line in result.stdout.splitlines() if line.startswith("verdict:")]
        if result.returncode == 0 and verdicts == ["verdict: Equal (checked, every length)"]:
            return dict(full_length_verified=True, verdict="VERIFIED",
                        proof_scope="every_length_lt_2_63_fstar_span", diagnostic=result.stdout)
        return _failure(result.stdout + result.stderr)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        return _failure(exc)


def prove_multiloop_span_from_hit_set(hit_set: set[int], reduction: str, width_bytes: int, tc: Toolchain,
                                      out_dir: Path, *, cpu: str = "apple-m5") -> dict:
    if (reduction not in ("any", "first", "count") or width_bytes not in (16, 32)
            or any(type(x) is not int or not 0 <= x <= 255 for x in hit_set)):
        return _failure("invalid reduction, width or byte")
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        a, b = out_dir / "scalar.ll", out_dir / "simd.ll"
        for path in (a, b):
            src = _source(hit_set, reduction, width_bytes, path == b)
            with path.with_suffix(".c").open("x") as stream:
                stream.write(src)
            path.touch(exist_ok=False)
            _compile(src, path, replace(tc, cpu=cpu))
        return prove_multiloop_span(a, "scan", b, "scan", tc, out_dir, width_override=width_bytes)
    except subprocess.CalledProcessError as exc:
        return _failure(exc.stderr)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return _failure(exc)
