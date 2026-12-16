#!/usr/bin/env python3
"""Built-in zero-dependency local CEGIS candidate generator adapter (`--adapter builtin`).

Reads a CEGIS request JSON from stdin (`round`, `width`, `params`, `lhs_expr`, `counterexamples`),
evaluates candidates exactly in Z/2^W Z against all accumulated counterexamples plus boundary
probes, and emits the lowest-cost consistent bitwise expression as `{"rhs_expr": "..."}`.
"""

from __future__ import annotations

import json
import sys

from .egraph import EGraph, Expr, parse_expr


def _eval_expr(expr: Expr, env: dict[str, int], width: int) -> int:
    mask = (1 << width) - 1
    sh_mask = width - 1
    op = expr.op
    if op == "var":
        return env[str(expr.args[0])] & mask
    if op == "const":
        return int(expr.args[0]) & mask
    if op == "not":
        a = expr.args[0]
        assert isinstance(a, Expr)
        return (~_eval_expr(a, env, width)) & mask
    a, b = expr.args[0], expr.args[1]
    assert isinstance(a, Expr) and isinstance(b, Expr)
    va = _eval_expr(a, env, width)
    vb = _eval_expr(b, env, width)
    if op == "add":
        return (va + vb) & mask
    if op == "sub":
        return (va - vb) & mask
    if op == "mul":
        return (va * vb) & mask
    if op == "and":
        return (va & vb) & mask
    if op == "or":
        return (va | vb) & mask
    if op == "xor":
        return (va ^ vb) & mask
    if op == "shl":
        return (va << (vb & sh_mask)) & mask
    if op == "lshr":
        return (va >> (vb & sh_mask)) & mask
    if op == "rol":
        s = vb & sh_mask
        return va if s == 0 else (((va << s) | (va >> (width - s))) & mask)
    if op == "ror":
        s = vb & sh_mask
        return va if s == 0 else (((va >> s) | (va << (width - s))) & mask)
    raise ValueError(f"unsupported op: {op}")


def _candidate_pool(params: list[str], width: int, lhs_ast: Expr) -> list[str]:
    """Generate a compact, cost-ordered pool of bitvector expressions."""
    pool: list[str] = []

    # 1. E-Graph simplified form first
    eg = EGraph(width=width)
    root = eg.add_expr(lhs_ast)
    eg.saturate(max_iters=6)
    _, best = eg.extract_best(root)
    # Render pure DSL expression (no C casts)
    def to_dsl(e: Expr) -> str:
        if e.op == "var":
            return str(e.args[0])
        if e.op == "const":
            return str(int(e.args[0]))
        if e.op == "not":
            assert isinstance(e.args[0], Expr)
            return f"(~({to_dsl(e.args[0])}))"
        assert isinstance(e.args[0], Expr) and isinstance(e.args[1], Expr)
        a, b = to_dsl(e.args[0]), to_dsl(e.args[1])
        if e.op in ("rol", "ror"):
            return f"{e.op}({a}, {b})"
        sym = {"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^", "shl": "<<", "lshr": ">>"}[e.op]
        return f"({a} {sym} {b})"

    pool.append(to_dsl(best))
    # 2. Constants & single vars
    pool.extend(["0", "1", str((1 << width) - 1)])
    pool.extend(params)
    pool.extend(f"(~{p})" for p in params)
    # 3. 2-var binary ops
    for i, a in enumerate(params):
        for b in params[i + 1 :]:
            for op in ("^", "&", "|", "+", "-"):
                pool.append(f"({a} {op} {b})")
            pool.append(f"({b} - {a})")
    # 4. 3-var bit-select & blend idioms: b ^ ((a ^ b) & m) for all permutations
    if len(params) == 3:
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                k = 3 - i - j
                a, b, m = params[i], params[j], params[k]
                pool.append(f"({b} ^ (({a} ^ {b}) & {m}))")
                pool.append(f"(({a} & {m}) ^ ({b} & (~{m})))")
    def ast_cost(e: Expr) -> int:
        if e.op in ("var", "const"):
            return 0
        return 1 + sum(ast_cost(a) for a in e.args if isinstance(a, Expr))

    # Deduplicate and sort strictly by operator cost ascending
    seen: set[str] = set()
    scored: list[tuple[int, int, str]] = []
    for idx, s in enumerate(pool):
        if s in seen:
            continue
        seen.add(s)
        try:
            scored.append((ast_cost(parse_expr(s)), idx, s))
        except ValueError:
            continue
    scored.sort()
    return [s for _, _, s in scored]


def synthesize_one(req: dict) -> str:
    width = int(req.get("width", 32))
    params = list(req["params"])
    lhs_ast = parse_expr(req["lhs_expr"])
    rejected = {c.get("rejected_rhs") for c in req.get("counterexamples", []) if isinstance(c, dict)}

    # Collect test points: all CEGIS counterexamples + deterministic boundary samples
    samples: list[dict[str, int]] = []
    for c in req.get("counterexamples", []):
        if isinstance(c, dict) and isinstance(c.get("args"), list) and len(c["args"]) == len(params):
            samples.append({p: int(v) for p, v in zip(params, c["args"])})
    seeds = [0, 1, 2, 7, 15, (1 << (width - 1)) - 1, 1 << (width - 1), (1 << width) - 1]
    if len(params) == 1:
        samples.extend({params[0]: s} for s in seeds)
    elif len(params) == 2:
        for a in seeds[:5]:
            for b in seeds[:5]:
                samples.append({params[0]: a, params[1]: b})
    elif len(params) == 3:
        for a in (0, 1, 0x55, (1 << width) - 1):
            for b in (0, 2, 0xAA, (1 << width) - 1):
                for m in (0, 1, 0x0F, (1 << width) - 1):
                    samples.append({params[0]: a, params[1]: b, params[2]: m})

    lhs_vals = [_eval_expr(lhs_ast, env, width) for env in samples]
    for cand_str in _candidate_pool(params, width, lhs_ast):
        if cand_str in rejected:
            continue
        try:
            cand_ast = parse_expr(cand_str)
        except ValueError:
            continue
        if all(_eval_expr(cand_ast, env, width) == lv for env, lv in zip(samples, lhs_vals)):
            return cand_str
    return req["lhs_expr"]


def main() -> int:
    req = json.loads(sys.stdin.read())
    rhs = synthesize_one(req)
    print(json.dumps({"rhs_expr": rhs}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
