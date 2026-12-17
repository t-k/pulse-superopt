"""TCB-external E-Graph (Equality Saturation) engine for symmetric bitvector identities.

Only sound symmetric bitvector identities (valid for all bit patterns in Z/2^W Z under
total masked-shift semantics) are installed in the e-graph (no directional UB/poison
assumptions). Every extracted candidate is lowered to UB-free C and proved by F*-extracted
PulseEquiv LRAT + solver-free replay before adoption.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

from .ir_pipeline import validate_c_identifier

_C_KEYWORDS = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
    "unsigned", "void", "volatile", "while", "_Bool", "_Complex", "_Imaginary",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t",
    "size_t", "ptrdiff_t", "bool", "true", "false", "NULL",
})
_MAX_AST_DEPTH = 64
_MAX_AST_NODES = 256
_MAX_C_LEN = 16384

# C helper definitions emitted alongside generated expressions to prevent exponential
# subexpression duplication on nested rotates and to keep shifts 100% UB-free.
C_BV_HELPERS = """\
static __attribute__((always_inline)) inline uint32_t _popt_rol32(uint32_t x, uint32_t k) {
  uint32_t s = k & 31U;
  return s ? ((x << s) | (x >> (32U - s))) : x;
}
static __attribute__((always_inline)) inline uint32_t _popt_ror32(uint32_t x, uint32_t k) {
  uint32_t s = k & 31U;
  return s ? ((x >> s) | (x << (32U - s))) : x;
}
static __attribute__((always_inline)) inline uint64_t _popt_rol64(uint64_t x, uint64_t k) {
  uint64_t s = k & 63ULL;
  return s ? ((x << s) | (x >> (64ULL - s))) : x;
}
static __attribute__((always_inline)) inline uint64_t _popt_ror64(uint64_t x, uint64_t k) {
  uint64_t s = k & 63ULL;
  return s ? ((x >> s) | (x << (64ULL - s))) : x;
}
"""

# ENode representation: tuple (op, arg_eclass_ids_or_literals...)
#   ("var", name)
#   ("const", int_val)
#   ("not", e1)
#   ("add"|"sub"|"mul"|"and"|"or"|"xor"|"shl"|"lshr"|"rol"|"ror", e1, e2)
ENode = tuple


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple[Expr | str | int, ...]

    def const_val(self) -> int:
        v = self.args[0]
        if not isinstance(v, int):
            raise TypeError(f"expected int constant in Expr({self.op!r}), got {type(v).__name__}")
        return v

    def child(self, idx: int) -> Expr:
        c = self.args[idx]
        if not isinstance(c, Expr):
            raise TypeError(f"expected Expr child at index {idx} in Expr({self.op!r}), got {type(c).__name__}")
        return c

    def to_c(self, width: int = 32, var_map: dict[str, str] | None = None) -> str:
        """Lower Expr to UB-free C under total masked-shift bitvector semantics."""
        if width not in (32, 64):
            raise ValueError(f"unsupported width: {width}")
        utype = "uint32_t" if width == 32 else "uint64_t"
        suf = "U" if width == 32 else "ULL"
        mask = (1 << width) - 1
        sh_mask = width - 1
        rol_fn = "_popt_rol32" if width == 32 else "_popt_rol64"
        ror_fn = "_popt_ror32" if width == 32 else "_popt_ror64"

        def emit(e: Expr) -> str:
            if e.op == "var":
                name = str(e.args[0])
                return var_map[name] if (var_map and name in var_map) else name
            if e.op == "const":
                return f"({utype})({e.const_val() & mask}{suf})"
            if e.op == "not":
                a = e.args[0]
                assert isinstance(a, Expr)
                out = f"(~({emit(a)}))"
            else:
                a, b = e.args[0], e.args[1]
                assert isinstance(a, Expr) and isinstance(b, Expr)
                ac = emit(a)
                if e.op == "rol":
                    bc = emit(b)
                    out = f"{rol_fn}({ac}, {bc})"
                elif e.op == "ror":
                    bc = emit(b)
                    out = f"{ror_fn}({ac}, {bc})"
                elif e.op in ("shl", "lshr"):
                    op_sym = "<<" if e.op == "shl" else ">>"
                    if b.op == "const":
                        k = b.const_val() & sh_mask
                        out = f"(({ac}) {op_sym} {k}{suf})"
                    else:
                        bc = emit(b)
                        out = f"(({ac}) {op_sym} (({bc}) & {sh_mask}{suf}))"
                else:
                    bc = emit(b)
                    op_map = {
                        "add": "+",
                        "sub": "-",
                        "mul": "*",
                        "and": "&",
                        "or": "|",
                        "xor": "^",
                    }
                    out = f"(({ac}) {op_map[e.op]} ({bc}))"
            if len(out) > _MAX_C_LEN:
                raise ValueError(f"lowered C expression exceeds {_MAX_C_LEN} bytes")
            return out

        return emit(self)


def parse_expr(text: str) -> Expr:
    """Safely parse a C-like / Python-like bitwise expression into Expr AST."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expression must be a non-empty string")
    if len(text) > 4096:
        raise ValueError("expression exceeds maximum length (4096)")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression syntax: {exc}") from exc

    node_count = 0

    def conv(node: ast.AST, depth: int) -> Expr:
        nonlocal node_count
        node_count += 1
        if depth > _MAX_AST_DEPTH or node_count > _MAX_AST_NODES:
            raise ValueError("expression exceeds maximum AST depth/node budget")
        if isinstance(node, ast.Name):
            validate_c_identifier(node.id, "variable")
            if node.id in _C_KEYWORDS:
                raise ValueError(f"variable name cannot be reserved C identifier: {node.id!r}")
            return Expr("var", (node.id,))
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return Expr("const", (node.value,))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return Expr("not", (conv(node.operand, depth + 1),))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return Expr("sub", (Expr("const", (0,)), conv(node.operand, depth + 1)))
        if isinstance(node, ast.BinOp):
            op_map = {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.BitAnd: "and",
                ast.BitOr: "or",
                ast.BitXor: "xor",
                ast.LShift: "shl",
                ast.RShift: "lshr",
            }
            for cls, name in op_map.items():
                if isinstance(node.op, cls):
                    return Expr(name, (conv(node.left, depth + 1), conv(node.right, depth + 1)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("rol", "ror"):
            if len(node.args) == 2 and not node.keywords:
                return Expr(node.func.id, (conv(node.args[0], depth + 1), conv(node.args[1], depth + 1)))
        raise ValueError(f"unsupported expression construct: {ast.dump(node)}")

    return conv(tree.body, 0)


def expr_vars(expr: Expr) -> set[str]:
    """Return the set of variable names referenced in an Expr."""
    if expr.op == "var":
        return {str(expr.args[0])}
    if expr.op == "const":
        return set()
    out: set[str] = set()
    for a in expr.args:
        if isinstance(a, Expr):
            out |= expr_vars(a)
    return out


class EGraph:
    def __init__(self, width: int = 32) -> None:
        if width not in (32, 64):
            raise ValueError(f"width must be 32 or 64, got {width}")
        self.width = width
        self.mask = (1 << width) - 1
        self.parent: list[int] = []
        self.classes: dict[int, set[ENode]] = {}
        self.hashcons: dict[ENode, int] = {}

    def find(self, eid: int) -> int:
        while self.parent[eid] != eid:
            self.parent[eid] = self.parent[self.parent[eid]]
            eid = self.parent[eid]
        return eid

    def _canon(self, node: ENode) -> ENode:
        op = node[0]
        if op == "var":
            return node
        if op == "const":
            return ("const", int(node[1]) & self.mask)
        if op == "not":
            return ("not", self.find(node[1]))
        a, b = self.find(node[1]), self.find(node[2])
        if op in ("add", "mul", "and", "or", "xor") and a > b:
            a, b = b, a
        return (op, a, b)

    def add(self, node: ENode) -> int:
        c = self._canon(node)
        if c in self.hashcons:
            return self.find(self.hashcons[c])
        eid = len(self.parent)
        self.parent.append(eid)
        self.classes[eid] = {c}
        self.hashcons[c] = eid
        return eid

    def add_expr(self, expr: Expr) -> int:
        if expr.op in ("var", "const"):
            return self.add((expr.op, expr.args[0]))
        if expr.op == "not":
            assert isinstance(expr.args[0], Expr)
            return self.add(("not", self.add_expr(expr.args[0])))
        assert isinstance(expr.args[0], Expr) and isinstance(expr.args[1], Expr)
        return self.add((expr.op, self.add_expr(expr.args[0]), self.add_expr(expr.args[1])))

    def union(self, id1: int, id2: int) -> int:
        r1, r2 = self.find(id1), self.find(id2)
        if r1 == r2:
            return r1
        if len(self.classes[r1]) < len(self.classes[r2]):
            r1, r2 = r2, r1
        self.parent[r2] = r1
        self.classes[r1].update(self.classes.pop(r2))
        return r1

    def rebuild(self) -> None:
        """Restore congruence closure without losing any merged e-class nodes."""
        while True:
            canon_classes: dict[int, set[ENode]] = {}
            new_hc: dict[ENode, int] = {}
            merges: list[tuple[int, int]] = []
            for root, nodes in list(self.classes.items()):
                r = self.find(root)
                bucket = canon_classes.setdefault(r, set())
                for n in nodes:
                    cn = self._canon(n)
                    bucket.add(cn)
                    if cn in new_hc:
                        other = self.find(new_hc[cn])
                        if other != r:
                            merges.append((r, other))
                    else:
                        new_hc[cn] = r
            self.classes = canon_classes
            if not merges:
                self.hashcons = {cn: self.find(r) for cn, r in new_hc.items()}
                return
            for u, v in merges:
                self.union(u, v)

    def _consts_of(self, eid: int) -> list[int]:
        return [n[1] for n in self.classes[self.find(eid)] if n[0] == "const"]

    def saturate(self, max_iters: int = 8, max_nodes: int = 4000, max_merges_per_iter: int = 2000) -> int:
        """Apply symmetric bitvector rewrite rules until fixpoint or budget."""
        W = self.width
        M = self.mask
        for it in range(max_iters):
            if len(self.hashcons) >= max_nodes:
                return it
            merges: list[tuple[int, int]] = []
            budget_hit = False

            def record(u: int, v: int) -> None:
                nonlocal budget_hit
                merges.append((u, v))
                if len(self.hashcons) >= max_nodes or len(merges) >= max_merges_per_iter:
                    budget_hit = True

            snapshot = [(r, list(nodes)) for r, nodes in self.classes.items()]
            for root, nodes in snapshot:
                if budget_hit:
                    break
                for n in nodes:
                    if budget_hit:
                        break
                    op = n[0]
                    if op == "not":
                        a = self.find(n[1])
                        for an in list(self.classes[a]):
                            if an[0] == "not":
                                record(root, an[1])
                            elif an[0] == "const":
                                record(root, self.add(("const", (~an[1]) & M)))
                    elif op == "xor":
                        a, b = self.find(n[1]), self.find(n[2])
                        if a == b:
                            record(root, self.add(("const", 0)))
                        for lhs_id, rhs_id in ((a, b), (b, a)):
                            for c in self._consts_of(rhs_id):
                                if c == 0:
                                    record(root, lhs_id)
                                elif c == M:
                                    record(root, self.add(("not", lhs_id)))
                            for an in list(self.classes[lhs_id]):
                                if an[0] == "xor":
                                    if self.find(an[1]) == rhs_id:
                                        record(root, an[2])
                                    elif self.find(an[2]) == rhs_id:
                                        record(root, an[1])
                        for ca in self._consts_of(a):
                            for cb in self._consts_of(b):
                                record(root, self.add(("const", (ca ^ cb) & M)))
                        for an in list(self.classes[a]):
                            if an[0] == "and":
                                for bn in list(self.classes[b]):
                                    if bn[0] == "and":
                                        for x1, c1 in ((an[1], an[2]), (an[2], an[1])):
                                            for y1, c2 in ((bn[1], bn[2]), (bn[2], bn[1])):
                                                if self.find(c1) == self.find(c2):
                                                    xy = self.add(("xor", x1, y1))
                                                    record(root, self.add(("and", xy, c1)))
                    elif op == "and":
                        a, b = self.find(n[1]), self.find(n[2])
                        if a == b:
                            record(root, a)
                        for lhs_id, rhs_id in ((a, b), (b, a)):
                            for c in self._consts_of(rhs_id):
                                if c == 0:
                                    record(root, self.add(("const", 0)))
                                elif c == M:
                                    record(root, lhs_id)
                            for an in list(self.classes[lhs_id]):
                                if an[0] == "not" and self.find(an[1]) == rhs_id:
                                    record(root, self.add(("const", 0)))
                        for ca in self._consts_of(a):
                            for cb in self._consts_of(b):
                                record(root, self.add(("const", (ca & cb) & M)))
                        for an in list(self.classes[a]):
                            if an[0] == "not":
                                for bn in list(self.classes[b]):
                                    if bn[0] == "not":
                                        record(root, self.add(("not", self.add(("or", an[1], bn[1])))))
                    elif op == "or":
                        a, b = self.find(n[1]), self.find(n[2])
                        if a == b:
                            record(root, a)
                        for lhs_id, rhs_id in ((a, b), (b, a)):
                            for c in self._consts_of(rhs_id):
                                if c == 0:
                                    record(root, lhs_id)
                                elif c == M:
                                    record(root, self.add(("const", M)))
                            for an in list(self.classes[lhs_id]):
                                if an[0] == "not" and self.find(an[1]) == rhs_id:
                                    record(root, self.add(("const", M)))
                        for ca in self._consts_of(a):
                            for cb in self._consts_of(b):
                                record(root, self.add(("const", (ca | cb) & M)))
                        for an in list(self.classes[a]):
                            if an[0] == "not":
                                for bn in list(self.classes[b]):
                                    if bn[0] == "not":
                                        record(root, self.add(("not", self.add(("and", an[1], bn[1])))))
                        for an in list(self.classes[a]):
                            if an[0] == "and":
                                for bn in list(self.classes[b]):
                                    if bn[0] == "and":
                                        for x1, c1 in ((an[1], an[2]), (an[2], an[1])):
                                            for y1, c2 in ((bn[1], bn[2]), (bn[2], bn[1])):
                                                if self.find(c1) == self.find(c2):
                                                    record(root, self.add(("and", self.add(("or", x1, y1)), c1)))
                        for lhs_n, rhs_n in ((a, b), (b, a)):
                            for an in list(self.classes[lhs_n]):
                                if an[0] == "shl":
                                    for bn in list(self.classes[rhs_n]):
                                        if bn[0] == "lshr" and self.find(an[1]) == self.find(bn[1]):
                                            for k1 in self._consts_of(an[2]):
                                                for k2 in self._consts_of(bn[2]):
                                                    k1m = k1 & (W - 1)
                                                    k2m = k2 & (W - 1)
                                                    if 0 < k1m < W and k1m + k2m == W:
                                                        record(root, self.add(("rol", an[1], self.add(("const", k1m)))))
                    elif op == "add":
                        a, b = self.find(n[1]), self.find(n[2])
                        for lhs_id, rhs_id in ((a, b), (b, a)):
                            for c in self._consts_of(rhs_id):
                                if c == 0:
                                    record(root, lhs_id)
                        for ca in self._consts_of(a):
                            for cb in self._consts_of(b):
                                record(root, self.add(("const", (ca + cb) & M)))
                        for an in list(self.classes[a]):
                            if an[0] == "mul":
                                for bn in list(self.classes[b]):
                                    if bn[0] == "mul":
                                        for x1, c1 in ((an[1], an[2]), (an[2], an[1])):
                                            for y1, c2 in ((bn[1], bn[2]), (bn[2], bn[1])):
                                                if self.find(c1) == self.find(c2):
                                                    record(root, self.add(("mul", self.add(("add", x1, y1)), c1)))
                    elif op == "sub":
                        a, b = self.find(n[1]), self.find(n[2])
                        if a == b:
                            record(root, self.add(("const", 0)))
                        for c in self._consts_of(b):
                            if c == 0:
                                record(root, a)
                        for ca in self._consts_of(a):
                            for cb in self._consts_of(b):
                                record(root, self.add(("const", (ca - cb) & M)))
                        for an in list(self.classes[a]):
                            if an[0] == "or":
                                for bn in list(self.classes[b]):
                                    if bn[0] == "and" and self.find(an[1]) == self.find(bn[1]) and self.find(an[2]) == self.find(bn[2]):
                                        record(root, self.add(("xor", an[1], an[2])))
                        for an in list(self.classes[a]):
                            if an[0] == "add":
                                for bn in list(self.classes[b]):
                                    if bn[0] == "and" and self.find(an[1]) == self.find(bn[1]) and self.find(an[2]) == self.find(bn[2]):
                                        record(root, self.add(("or", an[1], an[2])))
                    elif op == "mul":
                        a, b = self.find(n[1]), self.find(n[2])
                        for lhs_id, rhs_id in ((a, b), (b, a)):
                            for c in self._consts_of(rhs_id):
                                if c == 0:
                                    record(root, self.add(("const", 0)))
                                elif c == 1:
                                    record(root, lhs_id)
                                elif c > 0 and (c & (c - 1)) == 0:
                                    sh = c.bit_length() - 1
                                    if sh < W:
                                        record(root, self.add(("shl", lhs_id, self.add(("const", sh)))))
                        for ca in self._consts_of(a):
                            for cb in self._consts_of(b):
                                record(root, self.add(("const", (ca * cb) & M)))

            if not merges:
                return it + 1
            before_classes = len(self.classes)
            before_nodes = len(self.hashcons)
            for u, v in merges:
                self.union(u, v)
            self.rebuild()
            if budget_hit or (len(self.classes) == before_classes and len(self.hashcons) == before_nodes):
                return it + 1
        return max_iters

    def extract_best(self, root_id: int) -> tuple[int, Expr]:
        """Extract minimum-cost equivalent Expr via Bellman-Ford style fixed-point cost propagation."""
        op_cost = {
            "var": 0,
            "const": 0,
            "not": 1,
            "and": 1,
            "or": 1,
            "xor": 1,
            "add": 1,
            "sub": 1,
            "shl": 1,
            "lshr": 1,
            "rol": 1,
            "ror": 1,
            "mul": 3,
        }
        INF = 10**9
        best_cost: dict[int, int] = {r: INF for r in self.classes}
        best_node: dict[int, ENode] = {}

        for _ in range(len(self.classes) + 2):
            changed = False
            for r, nodes in self.classes.items():
                for n in nodes:
                    op = n[0]
                    if op in ("var", "const"):
                        c = op_cost[op]
                    elif op == "not":
                        c1 = best_cost.get(self.find(n[1]), INF)
                        c = op_cost[op] + c1
                    else:
                        c1 = best_cost.get(self.find(n[1]), INF)
                        c2 = best_cost.get(self.find(n[2]), INF)
                        c = op_cost[op] + c1 + c2
                    if c < best_cost[r]:
                        best_cost[r] = c
                        best_node[r] = n
                        changed = True
            if not changed:
                break

        def build(eid: int, visiting: set[int]) -> Expr:
            r = self.find(eid)
            if r in visiting:
                raise RuntimeError("cycle in extracted e-graph")
            visiting.add(r)
            n = best_node[r]
            op = n[0]
            if op in ("var", "const"):
                res = Expr(op, (n[1],))
            elif op == "not":
                res = Expr("not", (build(n[1], visiting),))
            else:
                res = Expr(op, (build(n[1], visiting), build(n[2], visiting)))
            visiting.remove(r)
            return res

        rr = self.find(root_id)
        return best_cost[rr], build(rr, set())

    def apply_proved_rules(
        self,
        rules: list[tuple[Expr, Expr]] | list[tuple[Expr, Expr, bool]],
        max_rounds: int = 2,
    ) -> int:
        """Apply externally proved rewrite rules `(lhs_pattern, rhs_pattern[, identity_var_binding_only])`.

        When `identity_var_binding_only=True` (used for precondition-guarded rules), each pattern
        variable `v` may ONLY match the e-class containing `("var", v)`, preventing unsound merges
        such as binding `x <= 255` onto compound subexpressions like `x + 1`.
        """
        applied = 0

        def match_pat(pat: Expr, eid: int, env: dict[str, int], id_only: bool) -> list[dict[str, int]]:
            r = self.find(eid)
            if pat.op == "var":
                vname = str(pat.args[0])
                if id_only and ("var", vname) not in self.classes.get(r, set()):
                    return []
                if vname in env:
                    return [env] if self.find(env[vname]) == r else []
                nxt = dict(env)
                nxt[vname] = r
                return [nxt]
            if pat.op == "const":
                cval = pat.const_val() & self.mask
                for n in self.classes.get(r, set()):
                    if n[0] == "const" and n[1] == cval:
                        return [env]
                return []
            out_envs: list[dict[str, int]] = []
            for n in list(self.classes.get(r, set())):
                if n[0] != pat.op:
                    continue
                if pat.op == "not":
                    out_envs.extend(match_pat(pat.child(0), n[1], env, id_only))
                else:
                    for env1 in match_pat(pat.child(0), n[1], env, id_only):
                        out_envs.extend(match_pat(pat.child(1), n[2], env1, id_only))
            return out_envs

        def instantiate(pat: Expr, env: dict[str, int]) -> int:
            if pat.op == "var":
                return self.find(env[str(pat.args[0])])
            if pat.op == "const":
                return self.add(("const", pat.const_val() & self.mask))
            if pat.op == "not":
                return self.add(("not", instantiate(pat.child(0), env)))
            return self.add((pat.op, instantiate(pat.child(0), env), instantiate(pat.child(1), env)))

        for _ in range(max_rounds):
            merges: list[tuple[int, int]] = []
            for item in rules:
                if len(item) == 3:
                    lhs_p, rhs_p, id_only = item
                else:
                    lhs_p, rhs_p = item
                    id_only = False
                for cid in list(self.classes.keys()):
                    for env in match_pat(lhs_p, cid, {}, id_only):
                        rhs_id = instantiate(rhs_p, env)
                        if self.find(cid) != self.find(rhs_id):
                            merges.append((cid, rhs_id))
            if not merges:
                break
            for a, b in merges:
                self.union(a, b)
                applied += 1
            self.rebuild()
        return applied
