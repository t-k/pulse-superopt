"""R1 Directional Refinement SAT/SMT Miter implementing `PEquiv.Refine.fst`.

Semantics (matching `/Users/tk/work/pulse-equiv/proof/fstar/PEquiv.Refine.fst`):
- Input domain: concrete (`noundef`) integer parameters (recorded in `cert.json`).
- Separates immediate UB (`ub`) from returning a poison value (`poison`):
  - LHS = UB                  ==> RHS may be any non-Stuck/non-Timeout outcome
  - LHS = Ret (poison)        ==> RHS may be Ret (concrete or poison), NEVER UB (R01 / R06)
  - LHS = Ret (concrete v)    ==> RHS MUST be Ret (concrete v) (R02)
  - Return `noundef` attribute turns a returned `poison` into immediate UB.
- Fail-closed: `undef`, unsupported LLVM IR instructions, illegal op flags, unknown header/
  parameter attributes, duplicate SSA definitions, instructions after `ret`, multi-block CFG,
  and pointer/memory ops all raise `UnsupportedIR` -> `verdict: Refused`.
- Emits an independently auditable `popt-r1-cert-v1` directory whose `miter.smt2` ends at
  `(check-sat)` and cleanly exits 0 with `unsat` under `z3 -smt2 miter.smt2`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .cegis_plug import _run_bounded, publish_bundle_dir
from .ir_pipeline import _extract_define_symbol, strip_llvm_comments, validate_c_identifier
from .toolchain import Toolchain

R1_CERT_SCHEMA = "popt-r1-cert-v1"

_ALLOWED_PARAM_ATTRS = frozenset({
    "noundef", "signext", "zeroext", "nonnull", "noalias", "nocapture", "readonly", "readnone",
})
_ALLOWED_HEADER_PREFIX_TOKENS = frozenset({
    "define", "dso_local", "dso_preemptable", "internal", "private", "external", "linkonce_odr",
    "weak_odr", "hidden", "protected", "default", "noundef", "signext", "zeroext",
})
_ALLOWED_BINOP_FLAGS: dict[str, frozenset[str]] = {
    "add": frozenset({"nuw", "nsw"}),
    "sub": frozenset({"nuw", "nsw"}),
    "mul": frozenset({"nuw", "nsw"}),
    "shl": frozenset({"nuw", "nsw"}),
    "lshr": frozenset({"exact"}),
    "ashr": frozenset({"exact"}),
    "udiv": frozenset({"exact"}),
    "sdiv": frozenset({"exact"}),
    "urem": frozenset(),
    "srem": frozenset(),
    "and": frozenset(),
    "or": frozenset({"disjoint"}),
    "xor": frozenset(),
}
_ALLOWED_CAST_FLAGS: dict[str, frozenset[str]] = {
    "zext": frozenset({"nneg"}),
    "sext": frozenset(),
    "trunc": frozenset({"nuw", "nsw"}),
}


class UnsupportedIR(ValueError):
    """Raised fail-closed when LLVM IR falls outside the supported straight-line R1 scalar subset."""


@dataclass(frozen=True)
class ParsedFn:
    name: str
    ret_width: int
    ret_ext: str | None
    param_exts: tuple[str | None, ...]
    ret_noundef: bool
    ret_range: tuple[int, int] | None  # optional LLVM `range(iW lo, hi)` wrapped interval [lo, hi)
    ret_noreturn: bool
    params: list[tuple[str, int]]  # [(ssa_name, bitwidth), ...]
    body_lines: list[str]


@dataclass(frozen=True)
class R1Result:
    verdict: str  # "Refined (unsat)" | "Refuted (sat)" | "Refused (...)"
    refined: bool
    counterexample: dict | None
    smt2_sha256: str | None
    cert_dir: str | None


def _parse_int_width(ty: str) -> int:
    m = re.fullmatch(r"i(\d+)", ty.strip())
    if not m:
        raise UnsupportedIR(f"unsupported non-integer type: {ty!r}")
    w = int(m.group(1))
    if w < 1 or w > 64:
        raise UnsupportedIR(f"unsupported integer bitwidth: i{w}")
    return w


def _parse_attr_groups(lines: list[str]) -> dict[str, str]:
    """Parse module-level `attributes #N = { ... }` definitions."""
    groups: dict[str, str] = {}
    attr_re = re.compile(r'^attributes\s+(#\d+)\s*=\s*\{((?:[^{}"]|"[^"]*")*)\}\s*$')
    for line in lines:
        m = attr_re.match(line.strip())
        if m:
            groups[m.group(1)] = m.group(2)
    return groups


def _check_fn_trailing_attrs(trailing: str, attr_groups: dict[str, str], fn_name: str) -> bool:
    """Inspect function-level trailing attributes and referenced `#N` groups.

    Returns True if `noreturn` is present (which makes any `ret` immediate UB in LLVM IR).
    Rejects unresolved `#N` references fail-closed.
    """
    def tokens(text: str) -> list[str]:
        # Keep only top-level tokens. Quoted values and nested arguments
        # (including COMDAT names) cannot supply attributes or group refs.
        text = re.sub(r'"[^"]*"(?:\s*=\s*"[^"]*")?', " ", text)
        text = re.sub(r"![-a-zA-Z0-9_.$]+", " ", text)
        while "(" in text:
            text, count = re.subn(r"\([^()]*\)", " ", text)
            if not count:
                raise UnsupportedIR(f"malformed attributes on @{fn_name}")
        return re.sub(r"#\d+", r" \g<0> ", text).split()

    allowed = set("""
        noreturn nounwind nofree nosync willreturn memory mustprogress
        local_unnamed_addr unnamed_addr alwaysinline noinline inlinehint
        optnone optsize minsize cold hot uwtable ssp sspstrong sspreq
        noundef norecurse readnone readonly writeonly speculatable
        nocallback nobuiltin builtin noimplicitfloat nonlazybind
        noredzone noinlinehint convergent noduplicate sanitize_address
        sanitize_thread sanitize_memory comdat section align gc
    """.split())
    attrs = tokens(trailing)
    expanded = []
    for token in attrs:
        if re.fullmatch(r"#\d+", token):
            if token not in attr_groups:
                raise UnsupportedIR(f"unresolved attribute group {token} on @{fn_name}")
            expanded.extend(tokens(attr_groups[token]))
        else:
            expanded.append(token)
    for i, token in enumerate(expanded):
        if token not in allowed and not (i and expanded[i-1] == "align" and token.isdecimal()):
            raise UnsupportedIR(f"unsupported attribute {token} on @{fn_name}")
    return "noreturn" in expanded


def _abi_extension(tokens: list[str]) -> str | None:
    attrs = [tok for tok in tokens if tok in ("zeroext", "signext")]
    if len(attrs) > 1:
        raise UnsupportedIR("multiple ABI extension attributes")
    return attrs[0] if attrs else None


def parse_llvm_scalar_fn(ll_text: str, fn_name: str) -> ParsedFn:
    """Extract a single straight-line scalar function from LLVM IR text (fail-closed)."""
    validate_c_identifier(fn_name, "fn_name")
    try:
        lines = re.split(r"\r\n|\n|\r", strip_llvm_comments(ll_text))
    except ValueError as exc:
        raise UnsupportedIR(str(exc)) from exc
    if sum(_extract_define_symbol(line.lstrip()) == fn_name for line in lines) > 1:
        raise UnsupportedIR(f"Duplicate definition of @{fn_name}")
    attr_groups = _parse_attr_groups(lines)
    header_re = re.compile(
        r'^(?P<prefix>define\s+(?:[^"@]|"[^"]*")*)'
        rf"@(?:\"{re.escape(fn_name)}\"|{re.escape(fn_name)})\s*\(([^\"()]*)\)([^{{]*)\{{\s*$"
    )
    start_idx = -1
    ret_width = 0
    ret_noundef = False
    ret_range: tuple[int, int] | None = None
    ret_noreturn = False
    params_raw = ""
    for i, line in enumerate(lines):
        m = header_re.match(line.lstrip())
        if m:
            start_idx = i
            params_raw = m.group(2).strip()
            trailing_attrs = m.group(3).strip()
            ret_noreturn = _check_fn_trailing_attrs(trailing_attrs, attr_groups, fn_name)
            before_at = m.group("prefix")
            # Parse optional `range(iW lo, hi)` return attribute before splitting whitespace tokens
            m_rng = re.search(r"\brange\(\s*(i\d+)\s+(-?\d+)\s*,\s*(-?\d+)\s*\)", before_at)
            if m_rng:
                rng_w = _parse_int_width(m_rng.group(1))
                ret_range = (int(m_rng.group(2)), int(m_rng.group(3)))
                if (ret_range[1] - ret_range[0]) % (1 << rng_w) == 0:
                    raise UnsupportedIR("empty return range")
                before_at = before_at[: m_rng.start()] + " " + before_at[m_rng.end() :]
            else:
                rng_w = None
            toks = before_at.split()
            if not toks:
                raise UnsupportedIR(f"empty function header: {line}")
            ret_ext = _abi_extension(toks[:-1])
            ret_ty = toks[-1]
            ret_width = _parse_int_width(ret_ty)
            if rng_w is not None and rng_w != ret_width:
                raise UnsupportedIR(f"range() width i{rng_w} != return width i{ret_width}")
            for tok in toks[:-1]:
                if tok == "noundef":
                    ret_noundef = True
                elif tok in _ALLOWED_HEADER_PREFIX_TOKENS:
                    continue
                else:
                    raise UnsupportedIR(f"unsupported return/header attribute {tok!r} in @{fn_name}")
            break
    if start_idx < 0:
        raise UnsupportedIR(f"function @{fn_name} not found in LLVM IR")

    params: list[tuple[str, int]] = []
    param_exts: list[str | None] = []
    if params_raw:
        next_unnamed = 0
        for part in params_raw.split(","):
            toks = part.strip().split()
            if not toks:
                continue
            w = _parse_int_width(toks[0])
            name = None
            for tok in toks[1:]:
                if tok.startswith("%"):
                    name = tok
                elif tok in _ALLOWED_PARAM_ATTRS:
                    continue
                else:
                    raise UnsupportedIR(f"unsupported parameter attribute {tok!r} in @{fn_name}")
            if name is None:
                name = f"%{next_unnamed}"
                next_unnamed += 1
            elif name[1:].isdigit():
                next_unnamed = int(name[1:]) + 1
            params.append((name, w))
            param_exts.append(_abi_extension(toks[1:]))

    body: list[str] = []
    closed = False
    for line in lines[start_idx + 1 :]:
        s = line.strip()
        if s == "}":
            closed = True
            break
        if not s or s.startswith(";"):
            continue
        if s.endswith(":"):
            if not re.fullmatch(r'(?:[-A-Za-z0-9_.$]+|"[^"]+"):', s):
                raise UnsupportedIR(f"invalid label: {s}")
            if body:
                raise UnsupportedIR(f"multi-block CFG not supported in R1 miter: {s}")
            continue
        if '%"' in s:
            raise UnsupportedIR("quoted SSA names are unsupported")
        body.append(s)
    if not closed or not body:
        raise UnsupportedIR(f"malformed or empty function body for @{fn_name}")
    return ParsedFn(
        name=fn_name,
        ret_width=ret_width,
        ret_ext=ret_ext,
        param_exts=tuple(param_exts),
        ret_noundef=ret_noundef,
        ret_range=ret_range,
        ret_noreturn=ret_noreturn,
        params=params,
        body_lines=body,
    )


def _bv_const(val: int, width: int) -> str:
    mask = (1 << width) - 1
    return f"(_ bv{val & mask} {width})"


def _encode_fn_smt2(fn: ParsedFn, prefix: str, shared_args: list[tuple[str, int]]) -> tuple[list[str], str, str, str]:
    """Encode a ParsedFn into SMT-LIB2 declarations returning (lines, ret_val, ret_poison, fn_ub)."""
    if len(fn.params) != len(shared_args):
        raise UnsupportedIR(f"parameter count mismatch: {len(fn.params)} vs {len(shared_args)}")

    lines: list[str] = []
    env: dict[str, tuple[int, str, str]] = {}
    for (p_name, p_w), (arg_sym, arg_w) in zip(fn.params, shared_args):
        if p_w != arg_w:
            raise UnsupportedIR(f"parameter width mismatch for {p_name}: i{p_w} vs i{arg_w}")
        if p_name in env:
            raise UnsupportedIR(f"duplicate parameter name {p_name!r} in @{fn.name}")
        env[p_name] = (p_w, arg_sym, "false")

    ub_terms: list[str] = []
    step = 0

    def fresh(tag: str) -> str:
        nonlocal step
        step += 1
        return f"{prefix}_{tag}_{step}"

    def resolve(op: str, width: int) -> tuple[str, str]:
        op = op.strip()
        if op == "undef":
            raise UnsupportedIR("undef value is not supported in R1 miter (distinct from poison)")
        if op == "poison":
            return _bv_const(0, width), "true"
        if op == "true":
            return _bv_const(1, 1), "false"
        if op == "false":
            return _bv_const(0, 1), "false"
        if op.startswith("%"):
            if op not in env:
                raise UnsupportedIR(f"undefined SSA value {op!r} in @{fn.name}")
            ew, ev, ep = env[op]
            if ew != width:
                raise UnsupportedIR(f"type width mismatch for {op!r}: expected i{width}, got i{ew}")
            return ev, ep
        try:
            n = int(op, 0)
        except ValueError as exc:
            raise UnsupportedIR(f"unsupported operand {op!r} in @{fn.name}") from exc
        return _bv_const(n, width), "false"

    def define_val(ssa: str, width: int, val_expr: str, pois_expr: str) -> None:
        if ssa in env:
            raise UnsupportedIR(f"duplicate SSA definition {ssa!r} in @{fn.name}")
        vsym = fresh("v")
        psym = fresh("p")
        lines.append(f"(define-fun {vsym} () (_ BitVec {width}) {val_expr})")
        lines.append(f"(define-fun {psym} () Bool {pois_expr})")
        env[ssa] = (width, vsym, psym)

    ret_val = None
    ret_pois = None
    seen_ret = False

    for raw_line in fn.body_lines:
        line = raw_line.strip()
        line = re.sub(r",\s*![A-Za-z0-9_.]+\s+!\d+", "", line).strip()
        if not line:
            continue
        if seen_ret:
            raise UnsupportedIR(f"instruction after ret (implicit extra block) not supported: {line}")

        if line.startswith("ret "):
            m_ret = re.fullmatch(r"ret\s+(i\d+)\s+(.+)", line)
            if not m_ret:
                raise UnsupportedIR(f"unsupported ret form: {line}")
            rw = _parse_int_width(m_ret.group(1))
            if rw != fn.ret_width:
                raise UnsupportedIR(f"ret width i{rw} != declared i{fn.ret_width}")
            ret_val, ret_pois = resolve(m_ret.group(2), rw)
            if fn.ret_noreturn:
                # Returning from a `noreturn` function is immediate UB per LLVM LangRef
                ub_terms.append("true")
            seen_ret = True
            continue

        m_ass = re.match(r"^(%[^\s=]+)\s*=\s*(.+)$", line)
        if not m_ass:
            raise UnsupportedIR(f"unsupported instruction: {line}")
        dst = m_ass.group(1)
        rhs = m_ass.group(2).strip()

        m_bin = re.match(
            r"^(add|sub|mul|shl|lshr|ashr|and|or|xor|udiv|sdiv|urem|srem)\s+"
            r"((?:(?:nuw|nsw|exact|disjoint)\s+)*)(i\d+)\s+([^,]+),\s*(.+)$",
            rhs,
        )
        if m_bin:
            op = m_bin.group(1)
            flags = set(m_bin.group(2).split())
            bad_flags = flags - _ALLOWED_BINOP_FLAGS[op]
            if bad_flags:
                raise UnsupportedIR(f"illegal flag(s) {sorted(bad_flags)} on {op} in @{fn.name}")
            w = _parse_int_width(m_bin.group(3))
            av, ap = resolve(m_bin.group(4), w)
            bv, bp = resolve(m_bin.group(5), w)
            p_terms = [ap, bp]

            if op == "add":
                val = f"(bvadd {av} {bv})"
                if "nuw" in flags:
                    p_terms.append(f"(= ((_ extract {w} {w}) (bvadd ((_ zero_extend 1) {av}) ((_ zero_extend 1) {bv}))) #b1)")
                if "nsw" in flags:
                    se = f"(bvadd ((_ sign_extend 1) {av}) ((_ sign_extend 1) {bv}))"
                    p_terms.append(f"(distinct ((_ extract {w} {w}) {se}) ((_ extract {w - 1} {w - 1}) {se}))")
            elif op == "sub":
                val = f"(bvsub {av} {bv})"
                if "nuw" in flags:
                    p_terms.append(f"(bvult {av} {bv})")
                if "nsw" in flags:
                    se = f"(bvsub ((_ sign_extend 1) {av}) ((_ sign_extend 1) {bv}))"
                    p_terms.append(f"(distinct ((_ extract {w} {w}) {se}) ((_ extract {w - 1} {w - 1}) {se}))")
            elif op == "mul":
                val = f"(bvmul {av} {bv})"
                if "nuw" in flags:
                    ue = f"(bvmul ((_ zero_extend {w}) {av}) ((_ zero_extend {w}) {bv}))"
                    p_terms.append(f"(distinct ((_ extract {2 * w - 1} {w}) {ue}) {_bv_const(0, w)})")
                if "nsw" in flags:
                    se = f"(bvmul ((_ sign_extend {w}) {av}) ((_ sign_extend {w}) {bv}))"
                    trunc_se = f"((_ sign_extend {w}) ((_ extract {w - 1} 0) {se}))"
                    p_terms.append(f"(distinct {se} {trunc_se})")
            elif op == "shl":
                val = f"(bvshl {av} {bv})"
                p_terms.append(f"(bvuge {bv} {_bv_const(w, w)})")
                if "nuw" in flags:
                    p_terms.append(f"(distinct (bvlshr (bvshl {av} {bv}) {bv}) {av})")
                if "nsw" in flags:
                    p_terms.append(f"(distinct (bvashr (bvshl {av} {bv}) {bv}) {av})")
            elif op == "lshr":
                val = f"(bvlshr {av} {bv})"
                p_terms.append(f"(bvuge {bv} {_bv_const(w, w)})")
                if "exact" in flags:
                    p_terms.append(f"(distinct (bvshl (bvlshr {av} {bv}) {bv}) {av})")
            elif op == "ashr":
                val = f"(bvashr {av} {bv})"
                p_terms.append(f"(bvuge {bv} {_bv_const(w, w)})")
                if "exact" in flags:
                    p_terms.append(f"(distinct (bvshl (bvashr {av} {bv}) {bv}) {av})")
            elif op == "and":
                val = f"(bvand {av} {bv})"
            elif op == "or":
                val = f"(bvor {av} {bv})"
                if "disjoint" in flags:
                    p_terms.append(f"(distinct (bvand {av} {bv}) {_bv_const(0, w)})")
            elif op == "xor":
                val = f"(bvxor {av} {bv})"
            elif op in ("udiv", "urem"):
                ub_terms.append(f"(or {bp} (= {bv} {_bv_const(0, w)}))")
                val = f"(bvudiv {av} {bv})" if op == "udiv" else f"(bvurem {av} {bv})"
                if op == "udiv" and "exact" in flags:
                    p_terms.append(f"(distinct (bvmul (bvudiv {av} {bv}) {bv}) {av})")
            elif op in ("sdiv", "srem"):
                int_min = _bv_const(1 << (w - 1), w)
                neg_one = _bv_const((1 << w) - 1, w)
                ub_terms.append(
                    f"(or {bp} (= {bv} {_bv_const(0, w)}) (and (or {ap} (= {av} {int_min})) (= {bv} {neg_one})))"
                )
                val = f"(bvsdiv {av} {bv})" if op == "sdiv" else f"(bvsrem {av} {bv})"
                if op == "sdiv" and "exact" in flags:
                    p_terms.append(f"(distinct (bvmul (bvsdiv {av} {bv}) {bv}) {av})")
            else:
                raise UnsupportedIR(f"unsupported binary op: {op}")

            pois = p_terms[0] if len(p_terms) == 1 else f"(or {' '.join(p_terms)})"
            define_val(dst, w, val, pois)
            continue

        m_icmp = re.match(r"^icmp\s+(eq|ne|ult|ule|ugt|uge|slt|sle|sgt|sge)\s+(i\d+)\s+([^,]+),\s*(.+)$", rhs)
        if m_icmp:
            pred = m_icmp.group(1)
            w = _parse_int_width(m_icmp.group(2))
            av, ap = resolve(m_icmp.group(3), w)
            bv, bp = resolve(m_icmp.group(4), w)
            pmap = {
                "eq": "=",
                "ne": "distinct",
                "ult": "bvult",
                "ule": "bvule",
                "ugt": "bvugt",
                "uge": "bvuge",
                "slt": "bvslt",
                "sle": "bvsle",
                "sgt": "bvsgt",
                "sge": "bvsge",
            }
            cond_b = f"({pmap[pred]} {av} {bv})"
            val = f"(ite {cond_b} (_ bv1 1) (_ bv0 1))"
            define_val(dst, 1, val, f"(or {ap} {bp})")
            continue

        m_sel = re.match(r"^select\s+i1\s+([^,]+),\s*(i\d+)\s+([^,]+),\s*(i\d+)\s+(.+)$", rhs)
        if m_sel:
            cv, cp = resolve(m_sel.group(1), 1)
            wt = _parse_int_width(m_sel.group(2))
            wf = _parse_int_width(m_sel.group(4))
            if wt != wf:
                raise UnsupportedIR(f"select arm width mismatch: i{wt} vs i{wf}")
            tv, tp = resolve(m_sel.group(3), wt)
            fv, fp = resolve(m_sel.group(5), wf)
            c_true = f"(= {cv} (_ bv1 1))"
            val = f"(ite {c_true} {tv} {fv})"
            pois = f"(or {cp} (ite {c_true} {tp} {fp}))"
            define_val(dst, wt, val, pois)
            continue

        m_cast = re.match(r"^(zext|sext|trunc)\s+((?:(?:nuw|nsw|nneg)\s+)*)(i\d+)\s+(.+?)\s+to\s+(i\d+)$", rhs)
        if m_cast:
            cop = m_cast.group(1)
            cflags = set(m_cast.group(2).split())
            bad_cf = cflags - _ALLOWED_CAST_FLAGS[cop]
            if bad_cf:
                raise UnsupportedIR(f"illegal flag(s) {sorted(bad_cf)} on {cop} in @{fn.name}")
            ws = _parse_int_width(m_cast.group(3))
            wd = _parse_int_width(m_cast.group(5))
            sv, sp = resolve(m_cast.group(4), ws)
            p_terms = [sp]
            if cop == "zext":
                if wd <= ws:
                    raise UnsupportedIR(f"invalid zext i{ws} to i{wd}")
                val = f"((_ zero_extend {wd - ws}) {sv})"
                if "nneg" in cflags:
                    p_terms.append(f"(= ((_ extract {ws - 1} {ws - 1}) {sv}) #b1)")
            elif cop == "sext":
                if wd <= ws:
                    raise UnsupportedIR(f"invalid sext i{ws} to i{wd}")
                val = f"((_ sign_extend {wd - ws}) {sv})"
            else:
                if wd >= ws:
                    raise UnsupportedIR(f"invalid trunc i{ws} to i{wd}")
                val = f"((_ extract {wd - 1} 0) {sv})"
                if "nuw" in cflags:
                    p_terms.append(f"(distinct ((_ extract {ws - 1} {wd}) {sv}) {_bv_const(0, ws - wd)})")
                if "nsw" in cflags:
                    p_terms.append(f"(distinct ((_ sign_extend {ws - wd}) {val}) {sv})")
            pois = p_terms[0] if len(p_terms) == 1 else f"(or {' '.join(p_terms)})"
            define_val(dst, wd, val, pois)
            continue

        raise UnsupportedIR(f"unsupported LLVM instruction in R1 miter: {line}")

    if ret_val is None or ret_pois is None:
        raise UnsupportedIR(f"function @{fn.name} missing ret instruction")

    # Return `range(iW lo, hi)` produces poison if ret_val is outside wrapped [lo, hi)
    if fn.ret_range is not None:
        lo_v, hi_v = fn.ret_range
        mask = (1 << fn.ret_width) - 1
        span = (hi_v - lo_v) & mask
        lo_bv = _bv_const(lo_v, fn.ret_width)
        span_bv = _bv_const(span, fn.ret_width)
        out_of_range = f"(bvuge (bvsub {ret_val} {lo_bv}) {span_bv})"
        ret_pois = f"(or {ret_pois} {out_of_range})"

    # Return `noundef` turns returning poison into immediate UB (LLVM LangRef)
    if fn.ret_noundef:
        ub_terms.append(ret_pois)

    ub_expr = "false" if not ub_terms else (ub_terms[0] if len(ub_terms) == 1 else f"(or {' '.join(ub_terms)})")
    ub_sym = f"{prefix}_ub"
    rv_sym = f"{prefix}_ret_val"
    rp_sym = f"{prefix}_ret_poison"
    lines.append(f"(define-fun {ub_sym} () Bool {ub_expr})")
    lines.append(f"(define-fun {rv_sym} () (_ BitVec {fn.ret_width}) {ret_val})")
    lines.append(f"(define-fun {rp_sym} () Bool {ret_pois})")
    return lines, rv_sym, rp_sym, ub_sym


def prove_r1_refinement(
    lhs_ll_path: Path,
    lhs_fn_name: str,
    rhs_ll_path: Path,
    rhs_fn_name: str,
    *,
    out_dir: Path | None = None,
    force: bool = False,
    timeout: int = 15,
) -> R1Result:
    """Prove `lhs <=_R1 rhs` via Z3 QF_BV miter matching `PEquiv.Refine.fst`."""
    if out_dir is not None:
        output = out_dir.resolve()
        for protected in (lhs_ll_path, rhs_ll_path, Path.cwd()):
            for path in (protected.absolute(), protected.resolve()):
                if output == path or output in path.parents:
                    raise ValueError(f"Output directory would overwrite {protected}")
    z3_bin = shutil.which("z3")
    if not z3_bin:
        return R1Result("Refused (z3 not found in PATH)", False, None, None, None)

    lhs_text = lhs_ll_path.read_text(encoding="utf-8")
    rhs_text = rhs_ll_path.read_text(encoding="utf-8")
    try:
        lhs_fn = parse_llvm_scalar_fn(lhs_text, lhs_fn_name)
        rhs_fn = parse_llvm_scalar_fn(rhs_text, rhs_fn_name)
        if lhs_fn.ret_width != rhs_fn.ret_width:
            raise UnsupportedIR(f"return width mismatch: i{lhs_fn.ret_width} vs i{rhs_fn.ret_width}")
        if lhs_fn.ret_ext != rhs_fn.ret_ext:
            raise UnsupportedIR("return ABI extension mismatch")
        if lhs_fn.param_exts != rhs_fn.param_exts:
            raise UnsupportedIR("parameter ABI extension mismatch")
        shared_args = [(f"arg_{i}", w) for i, (_, w) in enumerate(lhs_fn.params)]

        smt: list[str] = ["(set-logic QF_BV)"]
        for asym, aw in shared_args:
            smt.append(f"(declare-const {asym} (_ BitVec {aw}))")
        lhs_lines, l_val, l_pois, l_ub = _encode_fn_smt2(lhs_fn, "lhs", shared_args)
        rhs_lines, r_val, r_pois, r_ub = _encode_fn_smt2(rhs_fn, "rhs", shared_args)
        smt.extend(lhs_lines)
        smt.extend(rhs_lines)

        smt.append(
            f"(assert (and (not {l_ub}) "
            f"(or {r_ub} (and (not {l_pois}) (or {r_pois} (distinct {l_val} {r_val}))))))"
        )
        smt.append("(check-sat)")
        # Certificate SMT ends cleanly at (check-sat) so `z3 -smt2 miter.smt2` exits 0 with `unsat`
        cert_smt_text = "\n".join(smt) + "\n"
    except UnsupportedIR as exc:
        return R1Result(f"Refused (unsupported: {exc})", False, None, None, None)

    smt_sha = hashlib.sha256(cert_smt_text.encode("utf-8")).hexdigest()
    res = _run_bounded([z3_bin, "-in", "-smt2"], input_text=cert_smt_text, timeout=timeout)
    if res.timed_out:
        return R1Result(f"Refused (z3 timeout after {timeout}s)", False, None, smt_sha, None)

    first_line = res.stdout.strip().splitlines()[0] if res.stdout.strip() else ""
    if first_line == "unsat":
        published: Path | None = None
        if out_dir is not None:
            with tempfile.TemporaryDirectory(prefix="popt-r1-cert-") as tmp_str:
                st = Path(tmp_str) / "cert"
                st.mkdir()
                (st / "a.ll").write_text(lhs_text, encoding="utf-8")
                (st / "b.ll").write_text(rhs_text, encoding="utf-8")
                (st / "miter.smt2").write_text(cert_smt_text, encoding="utf-8")
                cert = {
                    "schema": R1_CERT_SCHEMA,
                    "spec": "PEquiv.Refine.outcome_refines (R1 directional refinement)",
                    "input_domain": "concrete_noundef_args",
                    "lhs_fn": lhs_fn_name,
                    "rhs_fn": rhs_fn_name,
                    "lhs_sha256": hashlib.sha256(lhs_text.encode("utf-8")).hexdigest(),
                    "rhs_sha256": hashlib.sha256(rhs_text.encode("utf-8")).hexdigest(),
                    "smt2_sha256": smt_sha,
                    "verdict": "Refined (unsat)",
                }
                (st / "cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
                published = publish_bundle_dir(st, out_dir, force=force)
        return R1Result("Refined (unsat)", True, None, smt_sha, str(published) if published else None)

    if first_line == "sat":
        gv = [a for a, _ in shared_args] + [l_ub, l_pois, l_val, r_ub, r_pois, r_val]
        model_smt = cert_smt_text + f"(get-value ({' '.join(gv)}))\n"
        m_res = _run_bounded([z3_bin, "-in", "-smt2"], input_text=model_smt, timeout=timeout)
        vals: dict[str, object] = {}
        for m in re.finditer(r"\(([A-Za-z0-9_]+)\s+(true|false|#x[0-9a-fA-F]+|#b[01]+)\)", m_res.stdout):
            k, v = m.group(1), m.group(2)
            if v == "true":
                vals[k] = True
            elif v == "false":
                vals[k] = False
            elif v.startswith("#x"):
                vals[k] = int(v[2:], 16)
            elif v.startswith("#b"):
                vals[k] = int(v[2:], 2)

        lu = bool(vals.get(l_ub, False))
        lp = bool(vals.get(l_pois, False))
        ru = bool(vals.get(r_ub, False))
        rp = bool(vals.get(r_pois, False))
        if lp and ru:
            vkind = "R06_poison_to_ub"
        elif (not lp) and ru:
            vkind = "concrete_to_ub"
        elif (not lp) and rp:
            vkind = "R02_concrete_to_poison"
        else:
            vkind = "value_mismatch"

        cex = {
            "violation": vkind,
            "args": [vals.get(a) for a, _ in shared_args],
            "lhs": {"ub": lu, "poison": lp, "val": vals.get(l_val)},
            "rhs": {"ub": ru, "poison": rp, "val": vals.get(r_val)},
        }
        return R1Result("Refuted (sat)", False, cex, smt_sha, None)

    return R1Result(f"Refused (z3 returned: {first_line or res.stderr.strip()[:120]})", False, None, smt_sha, None)


def compile_c_to_ll_for_r1(c_path: Path, out_ll: Path, tc: Toolchain) -> None:
    """Compile a C file to LLVM IR honoring `tc` target/CPU flags for R1 refinement checking."""
    cmd = tc.clang_base_flags() + ["-S", "-emit-llvm", str(c_path), "-o", str(out_ll)]
    res = _run_bounded(cmd, timeout=15)
    if res.timed_out or res.returncode != 0:
        raise RuntimeError(f"failed to compile {c_path}: {res.stderr.strip()[:200]}")
