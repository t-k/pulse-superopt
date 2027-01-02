"""Verified SuperCoder: untrusted stochastic MCMC + pluggable LLM search gated by F* LRAT.

Trust boundary:
- Both the built-in Metropolis-Hastings (STOKE-style) MCMC engine and any external
  `--llm-cmd` adapter are **100% untrusted** candidate generators.
- Candidates are accepted ONLY as pure bitvector expressions parsed by `parse_expr`
  (no arbitrary C code execution, no side effects, total masked-shift semantics).
- Concrete test filtering runs purely in Python (Z/2^W Z) — zero untrusted native execution.
- Every candidate that passes concrete tests is gated by F*-extracted PulseEquiv LRAT
  proof + solver-free replay in an isolated staging directory before adoption.
- Counterexamples from `NotEqual` verdicts (extracted via Z3 QF_BV) are fed back into
  both MCMC and LLM rounds (CEGIS), while `unsupported`/`timeout`/`error` verdicts are
  strictly distinguished from `NotEqual` and never poison the counterexample set.
"""

from __future__ import annotations

import json
import math
import os
import random
import selectors
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .assurance import make_assurance
from .cegis_plug import command_input_paths, proof_input_paths, prove_expr_pair, publish_bundle_dir
from .reprove import validate_safe_out_dir
from .egraph import C_BV_HELPERS, Expr, _C_KEYWORDS, expr_vars, parse_expr
from .ir_pipeline import validate_c_identifier
from .toolchain import Toolchain

_UNARY_OPS = ("not",)
_BINARY_OPS = ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "rol", "ror")
_ALL_OPS = _UNARY_OPS + _BINARY_OPS

# Approximate static latency/complexity weights for MCMC guidance (not TCB).
_OP_COST: dict[str, float] = {
    "not": 1.0,
    "add": 1.0,
    "sub": 1.0,
    "and": 1.0,
    "or": 1.0,
    "xor": 1.0,
    "shl": 1.0,
    "lshr": 1.0,
    "rol": 1.2,
    "ror": 1.2,
    "mul": 2.5,
}


def eval_expr_bv(expr: Expr, env: dict[str, int], width: int) -> int:
    """Pure Python exact evaluator in Z/2^W Z under total masked-shift semantics."""
    mask = (1 << width) - 1
    sh_mask = width - 1
    op = expr.op
    if op == "var":
        return env[str(expr.args[0])] & mask
    if op == "const":
        return expr.const_val() & mask
    if op == "not":
        return (~eval_expr_bv(expr.child(0), env, width)) & mask
    va = eval_expr_bv(expr.child(0), env, width)
    vb = eval_expr_bv(expr.child(1), env, width)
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
    raise ValueError(f"unsupported op in eval_expr_bv: {op}")


def expr_to_str(expr: Expr) -> str:
    """Pretty-print an Expr back into parse_expr()-compatible syntax."""
    op = expr.op
    if op == "var":
        return str(expr.args[0])
    if op == "const":
        return str(expr.const_val())
    if op == "not":
        return f"(~{expr_to_str(expr.child(0))})"
    a = expr_to_str(expr.child(0))
    b = expr_to_str(expr.child(1))
    if op in ("rol", "ror"):
        return f"{op}({a}, {b})"
    sym = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "and": "&",
        "or": "|",
        "xor": "^",
        "shl": "<<",
        "lshr": ">>",
    }[op]
    return f"({a} {sym} {b})"


def expr_cost(expr: Expr) -> float:
    """Count operator cost of an Expr tree."""
    if expr.op in ("var", "const"):
        return 0.0
    if expr.op == "not":
        return _OP_COST["not"] + expr_cost(expr.child(0))
    return _OP_COST.get(expr.op, 1.0) + expr_cost(expr.child(0)) + expr_cost(expr.child(1))


def collect_constants(expr: Expr, width: int) -> list[int]:
    """Harvest constants present in the LHS expression plus useful bitvector landmarks."""
    mask = (1 << width) - 1
    found: set[int] = {0, 1, 2, width - 1, mask}
    if width == 32:
        found.update({3, 4, 7, 8, 15, 16, 24, 31, 0xFF, 0xFFFF, 0x80000000})
    else:
        found.update({3, 4, 7, 8, 16, 32, 63, 0xFF, 0xFFFF, 0xFFFFFFFF, 0x8000000000000000})

    def walk(e: Expr) -> None:
        if e.op == "const":
            v = e.const_val() & mask
            found.add(v)
            found.add((~v) & mask)
            found.add((v + 1) & mask)
            found.add((v - 1) & mask)
        elif e.op == "not":
            walk(e.child(0))
        elif e.op != "var":
            walk(e.child(0))
            walk(e.child(1))

    walk(expr)
    return sorted(found)


def _seed_test_cases(params: list[str], width: int, rng: random.Random, n_random: int = 24) -> list[dict[str, int]]:
    """Build deterministic boundary + pseudo-random test vectors for concrete filtering."""
    mask = (1 << width) - 1
    hi = 1 << (width - 1)
    landmarks = [0, 1, 2, 3, 7, 15, 16, width - 1, hi - 1, hi, mask - 1, mask, 0x55555555 & mask, 0xAAAAAAAA & mask]
    cases: list[dict[str, int]] = []
    if not params:
        return [{}]
    for v in landmarks:
        cases.append({p: v for p in params})
    if len(params) >= 2:
        for i, v1 in enumerate(landmarks[:6]):
            v2 = landmarks[(i * 3 + 1) % len(landmarks)]
            env = {p: (v1 if idx % 2 == 0 else v2) for idx, p in enumerate(params)}
            cases.append(env)
    for _ in range(n_random):
        cases.append({p: rng.getrandbits(width) for p in params})
    return cases


def _expr_to_smt(expr: Expr, width: int) -> str:
    """Convert Expr to SMT-LIB2 QF_BV term matching total masked-shift semantics."""
    mask = (1 << width) - 1
    sh_mask = width - 1
    op = expr.op
    if op == "var":
        return f"p_{expr.args[0]}"
    if op == "const":
        return f"(_ bv{expr.const_val() & mask} {width})"
    if op == "not":
        return f"(bvnot {_expr_to_smt(expr.child(0), width)})"
    a = _expr_to_smt(expr.child(0), width)
    b = _expr_to_smt(expr.child(1), width)
    sm = f"(bvand {b} (_ bv{sh_mask} {width}))"
    if op == "add":
        return f"(bvadd {a} {b})"
    if op == "sub":
        return f"(bvsub {a} {b})"
    if op == "mul":
        return f"(bvmul {a} {b})"
    if op == "and":
        return f"(bvand {a} {b})"
    if op == "or":
        return f"(bvor {a} {b})"
    if op == "xor":
        return f"(bvxor {a} {b})"
    if op == "shl":
        return f"(bvshl {a} {sm})"
    if op == "lshr":
        return f"(bvlshr {a} {sm})"
    if op == "rol":
        w_bv = f"(_ bv{width} {width})"
        inv = f"(bvsub {w_bv} {sm})"
        return f"(ite (= {sm} (_ bv0 {width})) {a} (bvor (bvshl {a} {sm}) (bvlshr {a} {inv})))"
    if op == "ror":
        w_bv = f"(_ bv{width} {width})"
        inv = f"(bvsub {w_bv} {sm})"
        return f"(ite (= {sm} (_ bv0 {width})) {a} (bvor (bvlshr {a} {sm}) (bvshl {a} {inv})))"
    raise ValueError(f"unsupported op in _expr_to_smt: {op}")


def extract_z3_counterexample(
    lhs: Expr,
    rhs: Expr,
    params: list[str],
    width: int,
    z3_bin: Path | None,
    timeout: int = 5,
) -> tuple[str, dict[str, int] | None]:
    """Return ('unsat', None), ('sat', env), or ('unknown'/'error', None) via Z3 QF_BV."""
    if z3_bin is None or not z3_bin.exists():
        return "unavailable", None
    lines = ["(set-logic QF_BV)"]
    for p in params:
        lines.append(f"(declare-const p_{p} (_ BitVec {width}))")
    lines.append(f"(assert (distinct {_expr_to_smt(lhs, width)} {_expr_to_smt(rhs, width)}))")
    lines.append("(check-sat)")
    if params:
        vars_s = " ".join(f"p_{p}" for p in params)
        lines.append(f"(get-value ({vars_s}))")
    smt = "\n".join(lines) + "\n"
    try:
        proc = subprocess.run(
            [str(z3_bin), "-in", "-smt2"],
            input=smt,
            text=True,
            capture_output=True,
            timeout=timeout,
            start_new_session=True,
        )
    except subprocess.TimeoutExpired:
        return "timeout", None
    except Exception:
        return "error", None
    out = proc.stdout.strip()
    if out.startswith("unsat"):
        return "unsat", None
    if out.startswith("sat"):
        env: dict[str, int] = {}
        for p in params:
            # Parse (p_x #x00000001) or (p_x #b0101...)
            import re

            m = re.search(rf"\(p_{re.escape(p)}\s+#(x[0-9a-fA-F]+|b[01]+)\)", out)
            if m:
                tok = m.group(1)
                env[p] = int(tok[1:], 16 if tok[0] == "x" else 2)
        if len(env) == len(params):
            return "sat", env
        return "sat", None
    return "unknown", None


# --- Stochastic SSA DAG representation for Metropolis-Hastings (STOKE-style) MCMC ---

@dataclass
class _SsaInsn:
    op: str
    a: int  # >=0: slot index (0..n_params-1 are params, n_params.. are prior insns); <0: const_pool[-1-a]
    b: int  # unused for unary ops


def _ssa_to_expr(
    insns: list[_SsaInsn],
    out_slot: int,
    params: list[str],
    const_pool: list[int],
) -> tuple[Expr, int]:
    """Convert SSA program rooted at `out_slot` to Expr and count live SSA instructions."""
    n_params = len(params)
    live: set[int] = set()

    def build(slot: int) -> Expr:
        if slot < 0:
            return Expr("const", (const_pool[(-1 - slot) % len(const_pool)],))
        if slot < n_params:
            return Expr("var", (params[slot],))
        idx = slot - n_params
        live.add(idx)
        ins = insns[idx]
        if ins.op in _UNARY_OPS:
            return Expr(ins.op, (build(ins.a),))
        return Expr(ins.op, (build(ins.a), build(ins.b)))

    return build(out_slot), len(live)


def _eval_ssa(
    insns: list[_SsaInsn],
    out_slot: int,
    params: list[str],
    const_pool: list[int],
    cases: list[dict[str, int]],
    expected: list[int],
    width: int,
) -> tuple[int, int]:
    """Evaluate SSA program over all concrete cases. Return (mismatch_count, hamming_bits)."""
    mask = (1 << width) - 1
    sh_mask = width - 1
    n_params = len(params)
    mismatches = 0
    hamming = 0
    for env, exp in zip(cases, expected):
        vals = [env[p] & mask for p in params]
        for ins in insns:
            va = const_pool[(-1 - ins.a) % len(const_pool)] if ins.a < 0 else vals[ins.a]
            op = ins.op
            if op == "not":
                vals.append((~va) & mask)
                continue
            vb = const_pool[(-1 - ins.b) % len(const_pool)] if ins.b < 0 else vals[ins.b]
            if op == "add":
                r = (va + vb) & mask
            elif op == "sub":
                r = (va - vb) & mask
            elif op == "mul":
                r = (va * vb) & mask
            elif op == "and":
                r = (va & vb) & mask
            elif op == "or":
                r = (va | vb) & mask
            elif op == "xor":
                r = (va ^ vb) & mask
            elif op == "shl":
                r = (va << (vb & sh_mask)) & mask
            elif op == "lshr":
                r = (va >> (vb & sh_mask)) & mask
            elif op == "rol":
                s = vb & sh_mask
                r = va if s == 0 else (((va << s) | (va >> (width - s))) & mask)
            elif op == "ror":
                s = vb & sh_mask
                r = va if s == 0 else (((va >> s) | (va << (width - s))) & mask)
            else:
                r = 0
            vals.append(r)
        got = const_pool[(-1 - out_slot) % len(const_pool)] if out_slot < 0 else vals[out_slot]
        if got != exp:
            mismatches += 1
            hamming += bin(got ^ exp).count("1")
    return mismatches, hamming


def _rand_operand(max_slot: int, n_consts: int, rng: random.Random) -> int:
    if max_slot <= 0 or rng.random() < 0.25:
        return -1 - rng.randrange(n_consts)
    return rng.randrange(max_slot)


def _rand_program(n_params: int, max_insns: int, n_consts: int, rng: random.Random) -> tuple[list[_SsaInsn], int]:
    length = rng.randint(1, max_insns)
    insns: list[_SsaInsn] = []
    for i in range(length):
        max_slot = n_params + i
        op = rng.choice(_ALL_OPS)
        a = _rand_operand(max_slot, n_consts, rng)
        b = _rand_operand(max_slot, n_consts, rng)
        insns.append(_SsaInsn(op, a, b))
    out_slot = n_params + length - 1
    return insns, out_slot


def _mutate_program(
    insns: list[_SsaInsn],
    out_slot: int,
    n_params: int,
    max_insns: int,
    n_consts: int,
    rng: random.Random,
) -> tuple[list[_SsaInsn], int]:
    new_insns = [_SsaInsn(x.op, x.a, x.b) for x in insns]
    move = rng.random()
    if move < 0.35 and new_insns:
        # Mutate opcode
        idx = rng.randrange(len(new_insns))
        new_insns[idx].op = rng.choice(_ALL_OPS)
    elif move < 0.75 and new_insns:
        # Mutate operand
        idx = rng.randrange(len(new_insns))
        max_slot = n_params + idx
        if rng.random() < 0.5:
            new_insns[idx].a = _rand_operand(max_slot, n_consts, rng)
        else:
            new_insns[idx].b = _rand_operand(max_slot, n_consts, rng)
    elif move < 0.88 and len(new_insns) < max_insns:
        # Append instruction and route output to it
        max_slot = n_params + len(new_insns)
        new_insns.append(
            _SsaInsn(
                rng.choice(_ALL_OPS),
                _rand_operand(max_slot, n_consts, rng),
                _rand_operand(max_slot, n_consts, rng),
            )
        )
        out_slot = n_params + len(new_insns) - 1
    elif move < 0.96 and len(new_insns) > 1:
        # Pop tail instruction
        new_insns.pop()
        out_slot = min(out_slot, n_params + len(new_insns) - 1)
    else:
        # Change output slot (allows 0-instruction identity/constant)
        out_slot = _rand_operand(n_params + len(new_insns), n_consts, rng)
    return new_insns, out_slot


def _measure_expr_machine_code(
    expr_c: str,
    params: list[str],
    width: int,
    tc: Toolchain,
    cpu: str | None = None,
) -> tuple[int | None, int | None]:
    """Compile expression with -O3 and count machine instructions and code bytes."""
    utype = "uint32_t" if width == 32 else "uint64_t"
    p_decl = ", ".join(f"{utype} {p}" for p in params) if params else "void"
    src = f"#include <stdint.h>\n{C_BV_HELPERS}\n{utype} sc_target({p_decl}) {{ return ({utype})({expr_c}); }}\n"
    with tempfile.TemporaryDirectory(prefix="popt-sc-mc-") as tmp_str:
        tmp = Path(tmp_str)
        c_p = tmp / "t.c"
        o_p = tmp / "t.o"
        c_p.write_text(src, encoding="utf-8")
        cmd = tc.clang_host_flags() + ["-O3", "-c", str(c_p), "-o", str(o_p)]
        if cpu and tc.arch == "arm64":
            cmd.append(f"-mcpu={cpu}")
        elif cpu:
            cmd.append(f"-march={cpu}")
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, start_new_session=True)
        if res.returncode != 0:
            return None, None
        sym = "_sc_target" if os.uname().sysname == "Darwin" else "sc_target"
        od = subprocess.run(
            [str(tc.objdump), "-d", f"--disassemble-symbols={sym}", "--no-show-raw-insn", str(o_p)],
            capture_output=True,
            text=True,
            timeout=10,
            start_new_session=True,
        )
        if od.returncode != 0:
            return None, None
        insns = 0
        for line in od.stdout.splitlines():
            s = line.strip()
            if s and ":" in s and not s.endswith(":") and not s.startswith("Disassembly") and not s.startswith("/"):
                addr_tok = s.split(":", 1)[0].strip()
                if all(ch in "0123456789abcdefABCDEF" for ch in addr_tok):
                    insns += 1
        return (insns if insns > 0 else None), (insns * 4 if (insns > 0 and tc.arch == "arm64") else None)


_MAX_LLM_OUTPUT_BYTES = 65536
_MAX_LLM_CANDIDATES_PER_ROUND = 32


def _query_llm_adapter(
    llm_cmd: str,
    payload: dict,
    timeout: int = 30,
) -> tuple[list[str], str | None]:
    """Invoke a trusted local LLM CLI adapter; return untrusted candidate expression strings."""
    argv = shlex.split(llm_cmd)
    if not argv:
        return [], "empty_llm_cmd"
    try:
        pending = memoryview(json.dumps(payload).encode("utf-8"))
        deadline = time.monotonic() + timeout
        with subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as proc:
            assert proc.stdin and proc.stdout and proc.stderr
            buffers = {"stdout": bytearray(), "stderr": bytearray()}
            completed = False
            try:
                with selectors.DefaultSelector() as sel:
                    for stream, name in ((proc.stdin, "stdin"), (proc.stdout, "stdout"), (proc.stderr, "stderr")):
                        os.set_blocking(stream.fileno(), False)
                        sel.register(stream, selectors.EVENT_WRITE if name == "stdin" else selectors.EVENT_READ, name)
                    while sel.get_map():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return [], "llm_timeout"
                        for key, _ in sel.select(remaining):
                            try:
                                if key.data == "stdin":
                                    try:
                                        pending = pending[os.write(key.fd, pending):]
                                    except BrokenPipeError:
                                        pending = pending[:0]
                                    if pending:
                                        continue
                                else:
                                    buf = buffers[key.data]
                                    chunk = os.read(key.fd, _MAX_LLM_OUTPUT_BYTES + 1 - len(buf))
                                    if chunk:
                                        buf.extend(chunk)
                                        if len(buf) > _MAX_LLM_OUTPUT_BYTES:
                                            return [], f"llm_{key.data}_limit_exceeded"
                                        continue
                            except BlockingIOError:
                                continue
                            sel.unregister(key.fd)
                            getattr(proc, key.data).close()
                proc.wait(timeout=max(0, deadline - time.monotonic()))
                completed = True
            finally:
                if not completed:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
        out = buffers["stdout"].decode("utf-8", errors="replace")
        err = buffers["stderr"].decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return [], "llm_timeout"
    except Exception as exc:
        return [], f"llm_exec_error:{exc}"
    if proc.returncode != 0:
        return [], f"llm_exit_{proc.returncode}:{err.strip()[:160]}"
    try:
        data = json.loads(out)
    except json.JSONDecodeError as exc:
        return [], f"llm_invalid_json:{exc}"
    cands: list[str] = []
    if isinstance(data, dict):
        if isinstance(data.get("rhs_expr"), str):
            cands.append(data["rhs_expr"])
        if isinstance(data.get("candidates"), list):
            for item in data["candidates"]:
                if isinstance(item, str):
                    cands.append(item)
                if len(cands) >= _MAX_LLM_CANDIDATES_PER_ROUND:
                    break
    return cands[:_MAX_LLM_CANDIDATES_PER_ROUND], None


@dataclass(frozen=True)
class SupercodeResult:
    engine: str
    lhs_expr: str
    width: int
    params: list[str]
    verified: bool
    winning_expr: str | None
    lhs_cost: float
    winning_cost: float | None
    lhs_insns: int | None
    winning_insns: int | None
    bundle_dir: str | None
    mcmc_steps: int
    llm_rounds: int
    candidates_tested: int
    candidates_proved: int
    counterexamples_added: int
    verifier_errors: list[dict]
    elapsed_ms: float
    verdict: str
    assurance: dict


def run_supercode(
    lhs_expr_str: str,
    params: list[str],
    tc: Toolchain,
    *,
    width: int = 32,
    engine: str = "mcmc",
    steps: int = 3000,
    max_insns: int = 4,
    beta: float = 1.5,
    seed: int = 42,
    llm_cmd: str | None = None,
    llm_rounds: int = 4,
    cpu: str | None = None,
    out_dir: Path | None = None,
    force: bool = False,
) -> SupercodeResult:
    """Run Verified SuperCoder (MCMC / LLM / Hybrid) gated by F* LRAT + solver-free replay."""
    t0 = time.monotonic()
    if out_dir is not None:
        inputs = [*proof_input_paths(tc), tc.objdump]
        if llm_cmd:
            inputs.extend(command_input_paths(shlex.split(llm_cmd)))
        out_dir = validate_safe_out_dir(out_dir, inputs)
    if engine not in ("mcmc", "llm", "hybrid"):
        raise ValueError(f"unsupported supercode engine: {engine!r}")
    if engine in ("llm", "hybrid") and not llm_cmd:
        raise ValueError(f"--llm-cmd is required for --engine {engine}")
    if width not in (32, 64):
        raise ValueError(f"unsupported width: {width}")
    for p in params:
        validate_c_identifier(p, "param")
        if p in _C_KEYWORDS:
            raise ValueError(f"parameter cannot be reserved C keyword: {p!r}")

    lhs_ast = parse_expr(lhs_expr_str)
    used_vars = expr_vars(lhs_ast)
    undeclared = used_vars - set(params)
    if undeclared:
        raise ValueError(f"LHS expression references undeclared params: {sorted(undeclared)}")

    internal_params = [f"p{i}" for i in range(len(params))]
    var_map = dict(zip(params, internal_params))
    lhs_c = lhs_ast.to_c(width=width, var_map=var_map)
    lhs_cost_val = expr_cost(lhs_ast)
    lhs_insns, _ = _measure_expr_machine_code(lhs_c, internal_params, width, tc, cpu=cpu)

    rng = random.Random(seed)
    const_pool = collect_constants(lhs_ast, width)
    cases = _seed_test_cases(params, width, rng)
    expected = [eval_expr_bv(lhs_ast, env, width) for env in cases]

    z3_found = shutil.which("z3") or ("/opt/homebrew/bin/z3" if Path("/opt/homebrew/bin/z3").is_file() else None)
    z3_path = Path(z3_found) if z3_found else None
    best_expr: Expr | None = None
    best_cost: float = lhs_cost_val
    best_insns: int | None = lhs_insns
    best_bundle: Path | None = None

    seen_exprs: set[str] = {expr_to_str(lhs_ast)}
    verifier_errors: list[dict] = []
    rejected_notes: list[dict] = []
    candidates_tested = 0
    candidates_proved = 0
    cex_added = 0
    actual_mcmc_steps = 0
    actual_llm_rounds = 0

    def try_verify_candidate(cand_ast: Expr, source_tag: str) -> bool:
        nonlocal best_expr, best_cost, best_insns, best_bundle, candidates_tested, candidates_proved, cex_added
        cand_s = expr_to_str(cand_ast)
        if cand_s in seen_exprs:
            return False
        seen_exprs.add(cand_s)
        candidates_tested += 1

        # 1. Pure-Python concrete filter (zero untrusted native code execution)
        for env, exp in zip(cases, expected):
            got = eval_expr_bv(cand_ast, env, width)
            if got != exp:
                rejected_notes.append({"expr": cand_s, "reason": "concrete_mismatch", "source": source_tag})
                return False

        # 2. Optional fast Z3 QF_BV counterexample check before full LRAT proof
        z3_status, z3_cex = extract_z3_counterexample(lhs_ast, cand_ast, params, width, z3_path)
        if z3_status == "sat":
            if z3_cex is not None:
                cases.append(z3_cex)
                expected.append(eval_expr_bv(lhs_ast, z3_cex, width))
                cex_added += 1
            rejected_notes.append({"expr": cand_s, "reason": "NotEqual(z3_cex)", "source": source_tag})
            return False

        # 3. Authoritative F* LRAT proof + solver-free replay
        rhs_c = cand_ast.to_c(width=width, var_map=var_map)
        cand_out = (Path(stage) / f"cand_{candidates_proved:02d}") if out_dir is not None else None
        ok, verdict_str, bdir = prove_expr_pair(
            lhs_c,
            rhs_c,
            internal_params,
            tc,
            width=width,
            out_dir=cand_out,
            force=False,
        )
        if not ok:
            # Strictly distinguish NotEqual from unsupported/timeout/error
            if "NotEqual" in verdict_str:
                rejected_notes.append({"expr": cand_s, "reason": "NotEqual(lrat)", "source": source_tag})
            else:
                verifier_errors.append({"expr": cand_s, "source": source_tag, "verdict": verdict_str})
            return False

        candidates_proved += 1
        c_cost = expr_cost(cand_ast)
        c_insns, _ = _measure_expr_machine_code(rhs_c, internal_params, width, tc, cpu=cpu)
        better = False
        if best_expr is None:
            better = (c_cost < lhs_cost_val) or (
                c_insns is not None and lhs_insns is not None and c_insns < lhs_insns
            )
        else:
            if c_insns is not None and best_insns is not None and c_insns != best_insns:
                better = c_insns < best_insns
            else:
                better = c_cost < best_cost
        if better:
            best_expr = cand_ast
            best_cost = c_cost
            best_insns = c_insns
            best_bundle = bdir
            return True
        return False

    with tempfile.TemporaryDirectory(prefix="popt-supercode-") as stage:
        # Phase A: LLM rounds (if engine in llm/hybrid)
        if engine in ("llm", "hybrid") and llm_cmd:
            for r in range(llm_rounds):
                actual_llm_rounds += 1
                payload = {
                    "round": r,
                    "width": width,
                    "params": params,
                    "lhs_expr": lhs_expr_str,
                    "target_cpu": cpu or tc.arch,
                    "counterexamples": cases[-12:],
                    "best_verified": expr_to_str(best_expr) if best_expr else None,
                    "rejected_recent": rejected_notes[-8:],
                }
                raw_cands, err = _query_llm_adapter(llm_cmd, payload)
                if err:
                    verifier_errors.append({"source": "llm", "round": r, "error": err})
                    break
                for raw in raw_cands:
                    try:
                        ast_c = parse_expr(raw)
                    except ValueError as exc:
                        rejected_notes.append({"expr": raw[:120], "reason": f"ast_rejected:{exc}", "source": "llm"})
                        continue
                    if expr_vars(ast_c) - set(params):
                        rejected_notes.append({"expr": raw[:120], "reason": "undeclared_var", "source": "llm"})
                        continue
                    try_verify_candidate(ast_c, "llm")

        # Phase B: Stochastic MCMC (Metropolis-Hastings) search
        if engine in ("mcmc", "hybrid") and steps > 0:
            n_params = len(params)
            n_consts = len(const_pool)
            cur_insns, cur_out = _rand_program(n_params, max_insns, n_consts, rng)
            cur_mis, cur_ham = _eval_ssa(cur_insns, cur_out, params, const_pool, cases, expected, width)
            cur_energy = 10.0 * cur_mis + 0.5 * cur_ham + 0.4 * len(cur_insns)

            restart_interval = max(250, steps // 8)
            for step in range(steps):
                actual_mcmc_steps += 1
                if step > 0 and step % restart_interval == 0:
                    cur_insns, cur_out = _rand_program(n_params, max_insns, n_consts, rng)
                    cur_mis, cur_ham = _eval_ssa(cur_insns, cur_out, params, const_pool, cases, expected, width)
                    cur_energy = 10.0 * cur_mis + 0.5 * cur_ham + 0.4 * len(cur_insns)
                    continue

                prop_insns, prop_out = _mutate_program(cur_insns, cur_out, n_params, max_insns, n_consts, rng)
                prop_mis, prop_ham = _eval_ssa(prop_insns, prop_out, params, const_pool, cases, expected, width)
                prop_energy = 10.0 * prop_mis + 0.5 * prop_ham + 0.4 * len(prop_insns)

                delta = prop_energy - cur_energy
                if delta <= 0.0 or rng.random() < math.exp(-beta * delta):
                    cur_insns, cur_out = prop_insns, prop_out
                    cur_mis, cur_ham = prop_mis, prop_ham
                    cur_energy = prop_energy

                    if cur_mis == 0:
                        cand_ast, _live = _ssa_to_expr(cur_insns, cur_out, params, const_pool)
                        c_cost = expr_cost(cand_ast)
                        if c_cost < best_cost:
                            try_verify_candidate(cand_ast, "mcmc")
                            # Re-score current state if CEGIS added a counterexample
                            cur_mis, cur_ham = _eval_ssa(cur_insns, cur_out, params, const_pool, cases, expected, width)
                            cur_energy = 10.0 * cur_mis + 0.5 * cur_ham + 0.4 * len(cur_insns)

        if best_bundle is not None and out_dir is not None:
            best_bundle = publish_bundle_dir(best_bundle, out_dir / best_bundle.name, force=force)

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    verified = best_expr is not None
    verdict = "VERIFIED_SUPERCODE" if verified else ("VERIFIER_ERROR" if verifier_errors and not candidates_proved else "NO_IMPROVEMENT")
    assurance = make_assurance(
        level="certificate_checked" if verified else "sampled",
        scope=f"supercode_{engine}_bv{width}",
        verifier="PulseEquiv F* LRAT + solver-free replay" if verified else "concrete_sampling_only",
        assumptions=["total_masked_shift_bitvector_semantics"],
    )
    return SupercodeResult(
        engine=engine,
        lhs_expr=lhs_expr_str,
        width=width,
        params=params,
        verified=verified,
        winning_expr=expr_to_str(best_expr) if best_expr is not None else None,
        lhs_cost=lhs_cost_val,
        winning_cost=best_cost if verified else None,
        lhs_insns=lhs_insns,
        winning_insns=best_insns if verified else None,
        bundle_dir=str(best_bundle) if best_bundle is not None else None,
        mcmc_steps=actual_mcmc_steps,
        llm_rounds=actual_llm_rounds,
        candidates_tested=candidates_tested,
        candidates_proved=candidates_proved,
        counterexamples_added=cex_added,
        verifier_errors=verifier_errors,
        elapsed_ms=elapsed_ms,
        verdict=verdict,
        assurance=assurance,
    )


def optimize_template_subexpr(expr_str: str, params: list[str], *, width: int = 32,
                              steps: int = 500, seed: int = 42, tc: Toolchain, out_dir: Path) -> dict:
    """Prove only the supplied expression under masked-shift bitvector semantics."""
    from dataclasses import asdict

    return asdict(run_supercode(expr_str, params, tc, width=width, engine="mcmc",
                                steps=steps, seed=seed, out_dir=out_dir))
