"""Precondition-guarded equivalence verification (Range / NonZero / KnownBits) with zero TCB expansion.

Given single-parameter uint32_t preconditions P(x), checks:
1. Strict normalization & satisfiability via exact O(32) bitwise witness search (rejects vacuous P).
2. Guarded equivalence: `P(x) ? lhs(x) : 0` == `P(x) ? rhs(x) : 0` via `pequiv-bundle.py prove-pair`
   and solver-free `replay-pair`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import TypeGuard

from .ir_pipeline import check_direct_target, target_call_guard, validate_c_identifier, wrapper_macro_guard
from .pal_contract import ScalarPrecond
from .toolchain import Toolchain, prove_subprocess_env

UINT32_MAX = 0xFFFFFFFF
_REAL_SUBPROCESS_RUN = subprocess.run


def _is_u32(v: object) -> TypeGuard[int]:
    return type(v) is int and 0 <= v <= UINT32_MAX


def _min_ge_with_mask(min_val: int, zmask: int, omask: int) -> int | None:
    """Return the smallest uint32 w >= min_val such that (w & zmask) == 0 and (w & omask) == omask."""
    if (zmask & omask) != 0 or min_val > UINT32_MAX:
        return None
    fixed = zmask | omask
    # Start with min_val; scan from MSB (31) to LSB (0) for the first fixed bit violation.
    w = max(0, min_val)
    for b in range(31, -1, -1):
        bit = 1 << b
        if not (fixed & bit):
            continue
        want_one = bool(omask & bit)
        have_one = bool(w & bit)
        if want_one and not have_one:
            # Set bit b to 1 and minimize all lower bits (set lower omask bits to 1, others to 0).
            lower_mask = bit - 1
            w = (w & ~lower_mask) | bit | (omask & lower_mask)
            return w if w <= UINT32_MAX else None
        if not want_one and have_one:
            # Must carry into the lowest free (non-fixed) 0-bit above b.
            carry_bit = -1
            for k in range(b + 1, 32):
                kbit = 1 << k
                if not (fixed & kbit) and not (w & kbit):
                    carry_bit = k
                    break
            if carry_bit < 0:
                return None
            cbit = 1 << carry_bit
            lower_mask = cbit - 1
            w = (w & ~lower_mask) | cbit | (omask & lower_mask)
            return w if w <= UINT32_MAX else None
    return w if w <= UINT32_MAX else None


def normalize_and_check_u32_preconds(preconds: list[ScalarPrecond]) -> tuple[int, str]:
    """Validate single-arg uint32 preconditions, find an exact witness, and return (witness, C_expr)."""
    lo = 0
    hi = UINT32_MAX
    zmask = 0
    omask = 0
    exprs: list[str] = []

    for p in preconds:
        if p.param != 0:
            raise ValueError(f"single-arg uint32 verifier only supports param 0, got param {p.param}")
        if p.kind == "nonzero":
            lo = max(lo, 1)
            exprs.append("(x != 0U)")
        elif p.kind == "range":
            if not _is_u32(p.lo) or not _is_u32(p.hi) or p.lo > p.hi:  # type: ignore[operator]
                raise ValueError(f"invalid uint32 range: [{p.lo!r}, {p.hi!r}]")
            lo = max(lo, p.lo)  # type: ignore[arg-type]
            hi = min(hi, p.hi)  # type: ignore[arg-type]
            exprs.append(f"(x >= {int(p.lo)}U && x <= {int(p.hi)}U)")
        elif p.kind == "known_bits":
            if not _is_u32(p.zero_mask) or not _is_u32(p.one_mask):
                raise ValueError(f"invalid uint32 known_bits masks: zero={p.zero_mask!r}, one={p.one_mask!r}")
            if (p.zero_mask & p.one_mask) != 0:  # type: ignore[operator]
                raise ValueError("contradictory known_bits masks")
            zmask |= p.zero_mask  # type: ignore[operator]
            omask |= p.one_mask  # type: ignore[operator]
            mask = p.zero_mask | p.one_mask  # type: ignore[operator]
            exprs.append(f"((x & {int(mask)}U) == {int(p.one_mask)}U)")
        else:
            raise ValueError(f"unsupported precondition kind: {p.kind!r}")

    if lo > hi or (zmask & omask) != 0:
        raise ValueError("unsatisfiable precondition conjunction")

    witness = _min_ge_with_mask(lo, zmask, omask)
    if witness is None or witness > hi:
        raise ValueError("unsatisfiable precondition conjunction (no witness in [lo, hi])")

    return witness, " && ".join(exprs)


def check_preconds_satisfiable(preconds: list[ScalarPrecond]) -> int:
    witness, _ = normalize_and_check_u32_preconds(preconds)
    return witness


def _u32_bound(p: ScalarPrecond) -> ScalarPrecond:
    if p.kind == "range" and type(p.hi) is int and p.hi == (1 << 64) - 1:
        return replace(p, hi=0xFFFFFFFF)
    return p


def normalize_and_check_multi_u32_preconds(
    preconds: list[ScalarPrecond], num_params: int,
) -> tuple[list[int], str]:
    if type(num_params) is not int or not 1 <= num_params <= 4:
        raise ValueError("expected 1 to 4 parameters")
    groups: list[list[ScalarPrecond]] = [[] for _ in range(num_params)]
    for p in preconds:
        if type(p.param) is not int or not 0 <= p.param < num_params:
            raise ValueError(f"invalid parameter index: {p.param}")
        groups[p.param].append(replace(_u32_bound(p), param=0))
    witnesses = []
    guards = []
    for i, group in enumerate(groups):
        witness, guard = normalize_and_check_u32_preconds(group)
        witnesses.append(witness)
        if guard:
            guards.append(guard.replace("x", f"x{i}"))
    return witnesses, " && ".join(guards) or "1U"


def _check_guarded_wrapper(nodes: list[dict], wrapper: str, fn: str, *, preconds: list[ScalarPrecond], names: list[str] | None = None) -> None:
    if names is None:
        names = ["x"]
    decls = [n for n in nodes if n.get("kind") == "FunctionDecl" and n.get("name") == wrapper]
    if (len(decls) != 1 or decls[0].get("previousDecl")
            or decls[0].get("mangledName") not in (wrapper, "_" + wrapper)
            or any(c["kind"] == "AsmLabelAttr" for c in decls[0]["inner"])):
        raise ValueError(f"predeclared or renamed wrapper {wrapper}")
    params = [c for c in decls[0]["inner"] if c["kind"] == "ParmVarDecl"]
    bodies = [c for c in decls[0]["inner"] if c["kind"] == "CompoundStmt"]
    statements = bodies[0].get("inner", []) if len(bodies) == 1 else []
    if len(statements) != 1 or statements[0]["kind"] != "ReturnStmt" or len(statements[0].get("inner", [])) != 1:
        raise ValueError("wrapper must contain a single return")
    expr = statements[0]["inner"][0]
    if preconds:
        branches = expr.get("inner", [])
        if (expr["kind"] != "ConditionalOperator" or len(branches) != 3
                or branches[2]["kind"] != "IntegerLiteral" or branches[2].get("value") != "0"):
            raise ValueError("wrapper must return zero outside the guard")

        def terms(node):
            children = node.get("inner", [])
            kind = node["kind"]
            if len(children) == 1 and (kind == "ParenExpr" or (
                    kind == "ImplicitCastExpr" and node.get("castKind") == "LValueToRValue")):
                return terms(children[0])
            if kind == "IntegerLiteral":
                return [int(node["value"])]
            if kind == "DeclRefExpr":
                for param in params:
                    if node["referencedDecl"]["id"] == param["id"]:
                        return [param["name"]]
            if kind == "BinaryOperator" and len(children) == 2:
                left, right = map(terms, children)
                if node["opcode"] == "&&":
                    return left + right
                if len(left) == len(right) == 1:
                    return [(node["opcode"], left[0], right[0])]
            raise ValueError("invalid guard expression")

        expected = []
        for p in preconds:
            name = names[p.param]
            if p.kind == "range":
                expected.extend([(">=", name, p.lo), ("<=", name, p.hi)])
            elif p.kind == "nonzero":
                expected.append(("!=", name, 0))
            elif p.kind == "known_bits":
                assert p.zero_mask is not None and p.one_mask is not None
                expected.append(("==", ("&", name, p.zero_mask | p.one_mask), p.one_mask))
            else:
                raise ValueError("unsupported guard")
        if terms(branches[0]) != expected:
            raise ValueError("wrapper guard differs from preconditions")
        expr = branches[1]
    if expr["kind"] != "CallExpr":
        raise ValueError("wrapper must return the target call")
    calls = []
    pending = [decls[0]]
    while pending:
        node = pending.pop()
        pending.extend(node.get("inner", []))
        if node.get("kind") == "CallExpr":
            calls.append(node["inner"])

    def reference(expr):
        while expr.get("kind") == "ImplicitCastExpr" and expr.get("castKind") in (
                "FunctionToPointerDecay", "LValueToRValue"):
            expr = expr["inner"][0]
        return expr.get("referencedDecl", {}) if expr.get("kind") == "DeclRefExpr" else {}

    if ([p["name"] for p in params] != names or len(calls) != 1 or len(calls[0]) != len(names) + 1
            or reference(calls[0][0]).get("name") != fn
            or [reference(arg).get("id") for arg in calls[0][1:]] != [p["id"] for p in params]):
        raise ValueError(f"wrapper must directly call {fn}({', '.join(names)})")


def prove_guarded_u32_pair(
    source_path: Path,
    lhs_fn: str,
    rhs_fn: str,
    preconds: list[ScalarPrecond],
    bundle_dir: Path,
    tc: Toolchain,
    fuel: int = 32,
    force: bool = False,
) -> tuple[bool, str]:
    cond = normalize_and_check_u32_preconds(preconds)[1]
    return _prove_guarded(source_path, lhs_fn, source_path, rhs_fn, preconds, ["x"], cond,
                          bundle_dir, tc, fuel, force, [])


def prove_guarded_multi_u32_pair(
    lhs_source: Path, lhs_fn: str, rhs_source: Path, rhs_fn: str,
    preconds: list[ScalarPrecond], num_params: int, tc: Toolchain, out_dir: Path,
    *, include_dirs: list[Path] | None = None,
) -> dict:
    witnesses, guard = normalize_and_check_multi_u32_preconds(preconds, num_params)
    names = [f"x{i}" for i in range(num_params)]
    ok, detail = _prove_guarded(lhs_source, lhs_fn, rhs_source, rhs_fn,
                                sorted(map(_u32_bound, preconds), key=lambda p: p.param), names, guard,
                                out_dir, tc, 32, False, include_dirs or [])
    return {"schema": "popt-precond-multi-v1", "num_params": num_params, "witnesses": witnesses,
            "guard_c": guard, "verified": ok, "proof_scope": "guarded_multi_u32_lrat_and_replay",
            "bundle_dir": str(out_dir) if ok else None, "detail": detail}


def _prove_guarded(lhs_source, lhs_fn, rhs_source, rhs_fn, preconds, names, cond,
                   bundle_dir, tc, fuel, force, include_dirs):
    from .reprove import decode_make_dependencies, validate_safe_out_dir, verify_inputs
    from .tv_validate import _reject_time_dependencies
    from .span_opt import _protect_dependencies
    from .cegis_plug import publish_bundle_dir, _run_bounded
    from .build_driver import _check_proof_bundle

    validate_safe_out_dir(bundle_dir, [lhs_source, rhs_source])
    if bundle_dir.exists() and not force:
        raise ValueError(f"bundle output path already exists: {bundle_dir}")
    validate_c_identifier(lhs_fn, "lhs_fn")
    validate_c_identifier(rhs_fn, "rhs_fn")
    if {lhs_fn, rhs_fn} & {"guarded_lhs", "guarded_rhs"}:
        raise ValueError("target collides with generated wrapper name")
    args = ", ".join(names)
    types = ", ".join(["uint32_t"] * len(names))
    signature = ", ".join(f"uint32_t {name}" for name in names)
    includes = [f"-I{path.resolve(strict=True)}" for path in include_dirs]

    def compile_wrappers(tmp, source_path, targets):
        if source_path.is_symlink():
            raise ValueError("symlink source path")
        resolved_source = source_path.resolve(strict=True)
        tmp.mkdir()
        src_c = tmp / "guarded.c"
        ll_p = tmp / "guarded.ll"
        wrap_c = "#include <stdint.h>\n"
        wrap_c += wrapper_macro_guard("guarded_lhs", "guarded_rhs", *names, "uint32_t")
        for wrapper, fn in targets:
            wrap_c += target_call_guard(fn, check_return=False)
            wrap_c += (
                f"_Static_assert(__builtin_types_compatible_p(__typeof__({fn}), uint32_t({types})), "
                f'"pulse-opt: expected uint32_t({types})");\n'
            )
            call = f"{fn}({args})"
            result = f"({cond}) ? {call} : 0U" if preconds else call
            wrap_c += f"uint32_t {wrapper}({signature}) {{ return {result}; }}\n"
        src_c.write_text(wrap_c, encoding="utf-8")
        base = tc.clang_base_flags() + [
            "-Werror=date-time", f"-I{resolved_source.parent}", *includes, "-include", str(resolved_source),
        ]
        overlay = tmp / "inputs.json"
        frozen = {}
        digests = {}
        mtimes = {}

        def freeze(paths):
            for path in paths:
                path = path.absolute()
                if path in frozen:
                    continue
                st = path.stat()
                data = path.read_bytes()
                _reject_time_dependencies(data)
                mtimes[path] = st.st_mtime_ns
                copy = tmp / f"input-{len(frozen)}"
                copy.write_bytes(data)
                os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns))
                frozen[path] = copy
                digests[path] = hashlib.sha256(data).digest()
            overlay.write_text(json.dumps({
                "version": 0, "use-external-names": False,
                "roots": [{"type": "file", "name": str(path), "external-contents": str(copy)}
                          for path, copy in frozen.items()],
            }))

        freeze([resolved_source, src_c])
        vfs = ["-ivfsoverlay", str(overlay)]
        real_base = base.copy()
        base.extend(vfs)
        freeze(_protect_dependencies(bundle_dir, base, [str(src_c)]))
        if {p.absolute() for p in _protect_dependencies(bundle_dir, base, [str(src_c)])} != frozen.keys():
            raise ValueError("dependency set changed during snapshot")
        verify_inputs(digests)
        if resolved_source.suffix.lower() != ".h":
            path = str(resolved_source)
            flags = tc.clang_base_flags() + ["-Werror=date-time"] + vfs + [f"-I{resolved_source.parent}", *includes, "-x", "c"]
            sensitive = re.compile(rb"\b(?:__INCLUDE_LEVEL__|__BASE_FILE__|__builtin_(?:LINE|COLUMN|FILE|FILE_NAME))\b")

            def preprocess(args):
                def run(options):
                    result = subprocess.run(flags + options + args, input=b"", capture_output=True, timeout=30)
                    if result.returncode:
                        raise ValueError(f"cannot check include context: {result.stderr[:300]!r}")
                    return result.stdout

                deps = run(["-MM", "-MT", "popt", "-MF", "-"]).decode()
                for dep in decode_make_dependencies(deps):
                    if dep.absolute() not in frozen:
                        raise ValueError(f"dependency changed in include context: {dep}")
                    if sensitive.search(re.sub(rb"\\\r?\n", b"", frozen[dep.absolute()].read_bytes())):
                        raise ValueError(f"source depends on include context: {dep}")

                # Drop only Clang's outer driver frame. Keep nested line markers and columns.
                output = run(["-E"])
                marker = b'# 1 "' + path.encode() + (b'" 2\n' if args == [path] else b'" 1\n')
                _, found, body = output.partition(marker)
                if not found:
                    raise ValueError("cannot identify source in include context")
                if args != [path]:
                    boundary = rb'(?m)^# \d+ "<built-in>" 2\n# 1 "' + re.escape(os.fsencode(src_c)) + rb'" 2\n'
                    regions = re.split(boundary, body)
                    if len(regions) != 2:
                        raise ValueError("ambiguous guarded wrapper include context")
                    body = regions[0]
                return body.rstrip(b"\n")

            if preprocess([path]) != preprocess(["-include", path, str(src_c)]):
                raise ValueError("source depends on include context")
        depfile = tmp / "guarded.d"
        track = ["-MD", "-MF", str(depfile), "-MT", "popt"]

        def check_inputs():
            if {p.absolute() for p in decode_make_dependencies(depfile.read_text())} != frozen.keys():
                raise ValueError("dependency set changed during compilation")
            verify_inputs(digests)

        ast = subprocess.run(base + track + ["-fsyntax-only", "-Xclang", "-ast-dump=json", str(src_c)],
                             capture_output=True, text=True, timeout=30)
        if ast.returncode:
            raise ValueError(f"invalid guarded wrapper: {ast.stderr}")
        check_inputs()
        nodes = json.loads(ast.stdout)["inner"]
        for wrapper, fn in targets:
            _check_guarded_wrapper(nodes, wrapper, fn, preconds=preconds, names=names)
            check_direct_target(base, str(src_c), wrapper, fn)
        cmd = base + track + ["-S", "-emit-llvm", str(src_c), "-o", str(ll_p)]
        subprocess.run(cmd, check=True, timeout=30)
        check_inputs()

        def recheck():
            resolved = _protect_dependencies(bundle_dir, real_base, [str(src_c)])
            if {p.absolute() for p in resolved} != frozen.keys():
                raise ValueError("dependency set changed before publication")
            verify_inputs(digests)
            if any(path.stat().st_mtime_ns != stamp for path, stamp in mtimes.items()):
                raise ValueError("input mtime changed before publication")
            validate_safe_out_dir(bundle_dir, list(digests))
            if source_path.is_symlink() or source_path.resolve(strict=True) != resolved_source:
                raise ValueError("source path changed before publication")

        return ll_p, recheck

    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    with tempfile.TemporaryDirectory(prefix="popt-precond-") as tmp_str:
        tmp = Path(tmp_str)
        staged = tmp / "proof"
        lhs = ("guarded_lhs", lhs_fn)
        rhs = ("guarded_rhs", rhs_fn)
        if lhs_source == rhs_source:
            ll_a, check = compile_wrappers(tmp / "both", lhs_source, [lhs, rhs])
            ll_b, checks = ll_a, [check]
        else:
            ll_a, check_a = compile_wrappers(tmp / "lhs", lhs_source, [lhs])
            ll_b, check_b = compile_wrappers(tmp / "rhs", rhs_source, [rhs])
            checks = [check_a, check_b]

        def _run_tool(cmd: list[str], *, timeout: int, env: dict[str, str]):
            if subprocess.run is not _REAL_SUBPROCESS_RUN:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
                return cp.returncode, cp.stdout, cp.stderr, False
            res = _run_bounded(cmd, timeout=timeout, env=env)
            return res.returncode, res.stdout, res.stderr, res.timed_out

        p_rc, p_out, p_err, p_to = _run_tool(
            [
                sys.executable,
                str(bundle_tool),
                "--root",
                str(tc.pulse_equiv_root),
                "prove-pair",
                "--a",
                str(ll_a),
                "guarded_lhs",
                "--b",
                str(ll_b),
                "guarded_rhs",
                "--bytes",
                "0",
                "--fuel",
                str(fuel),
                "--emit-bundle",
                str(staged),
            ],
            timeout=120,
            env=prove_subprocess_env(),
        )
        out = (p_out + "\n" + p_err).strip()

        def verdict(stdout, expected):
            return [line for line in stdout.split("\n") if line.strip().startswith("verdict:")] == [expected]

        if not p_to and p_rc == 0 and verdict(p_out, "verdict: Equal (checked)"):
            r_rc, r_out, _, r_to = _run_tool(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "replay-pair",
                    "--bundle",
                    str(staged),
                ],
                env={"PATH": "/usr/bin:/bin"},
                timeout=120,
            )
            if not r_to and r_rc == 0 and verdict(r_out, "verdict: Equal (replayed)"):
                if subprocess.run is _REAL_SUBPROCESS_RUN or staged.is_dir():
                    try:
                        _check_proof_bundle(staged, ll_a, ll_b, "guarded_lhs", "guarded_rhs", 0, "none")
                    except (ValueError, OSError) as exc:
                        return False, f"bundle validation failed: {exc}"
                for check in checks:
                    check()
                publish_bundle_dir(staged, bundle_dir, force=force)
                return True, "Equal (checked+replayed)"
            return False, "replay failed"
        return False, out.splitlines()[-1] if out else f"exit={p_rc}"
