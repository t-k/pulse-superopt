"""CEGIS-driven pluggable candidate generator interface.

Trust boundary:
- The `--generator` executable is a **trusted local adapter** running with the caller's OS
  privileges (for example, a local wrapper around an LLM API or stochastic search script).
- Its emitted candidate expression (`rhs_expr`) is **untrusted**: it is parsed into a pure
  bitvector AST (no side effects, no undeclared variables, total masked-shift semantics),
  filtered on concrete inputs, and gated by F*-extracted PulseEquiv LRAT proof + solver-free
  replay in an isolated staging directory before any bundle is published.
- Every external subprocess runs in its own OS process group (`start_new_session=True`) with
  an explicit timeout and `SIGKILL` of the entire process group on timeout/failure so no
  orphan solver/compiler process can survive.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .egraph import C_BV_HELPERS, Expr, _C_KEYWORDS, expr_vars, parse_expr
from .ir_pipeline import validate_c_identifier
from .toolchain import Toolchain, prove_subprocess_env


@dataclass(frozen=True)
class CegisResult:
    verified: bool
    rounds: int
    counterexamples: list[dict]
    winning_expr: str | None
    bundle_dir: str | None
    verdict: str


@dataclass(frozen=True)
class _ProcResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


def _run_bounded(
    cmd: list[str],
    *,
    input_text: str | None = None,
    timeout: int = 15,
    env: dict[str, str] | None = None,
) -> _ProcResult:
    """Run subprocess in an isolated process group and kill the entire group on timeout/error."""
    if env is None and ("prove-pair" in cmd or "prove-span" in cmd):
        env = prove_subprocess_env()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=input_text, timeout=timeout)
        return _ProcResult(proc.returncode, out, err, timed_out=False)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        return _ProcResult(-9, out or "", err or "", timed_out=True)
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        raise


def validate_params(params: list[str]) -> dict[str, str]:
    """Validate 0..3 unique non-keyword C variable names and map them to internal _p0.._pN."""
    if len(params) > 3:
        raise ValueError(f"expression prover supports at most 3 parameters, got {len(params)}")
    seen: set[str] = set()
    var_map: dict[str, str] = {}
    for idx, p in enumerate(params):
        validate_c_identifier(p, "param")
        if p in _C_KEYWORDS:
            raise ValueError(f"parameter name cannot be reserved C identifier: {p!r}")
        if p in seen:
            raise ValueError(f"duplicate parameter name: {p!r}")
        seen.add(p)
        var_map[p] = f"_p{idx}"
    return var_map


def proof_input_paths(tc: Toolchain) -> list[Path]:
    inputs = [tc.clang, tc.clang.parent / "opt", tc.pulse_equiv_root, tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"]
    if tc.sdk_path:
        inputs.append(Path(tc.sdk_path))
    return inputs


def command_input_paths(argv: list[str]) -> list[Path]:
    inputs = []
    for arg in argv:
        values = [arg]
        if arg.startswith("--") and "=" in arg:
            values.append(arg.split("=", 1)[1])
        for value in values:
            if value and ((path := Path(value)).is_file() or path.is_dir()):
                inputs.append(path)
    if argv and (executable := shutil.which(argv[0])):
        inputs.append(Path(executable))
    return inputs


def _check_no_symlinks_in_path(raw_out: Path) -> None:
    """Reject symlink target or symlink components along raw_out."""
    cur = raw_out if raw_out.is_absolute() else (Path.cwd() / raw_out)
    # Check raw_out itself and every ancestor up to filesystem root, ignoring standard macOS /var -> /private/var
    parts = cur.parts
    acc = Path(parts[0])
    for part in parts[1:]:
        acc = acc / part
        if acc.is_symlink():
            # Allow macOS system /var, /tmp, /etc symlinks only when they are strict ancestors, never the leaf
            if (sys.platform == "darwin" and acc != cur and str(acc) in ("/var", "/tmp", "/etc")
                    and acc.resolve() == Path("/private") / acc.name):
                continue
            raise ValueError(f"refusing to write bundle through symlink: {acc}")


def publish_bundle_dir(staged_bundle: Path, raw_out: Path, force: bool) -> Path:
    """Atomically publish a verified staged bundle directory to raw_out."""
    from .reprove import validate_safe_out_dir

    validate_safe_out_dir(raw_out, [])
    parent = raw_out.parent
    parent.mkdir(parents=True, exist_ok=True)
    _check_no_symlinks_in_path(raw_out)

    if raw_out.exists():
        if not force:
            raise ValueError(f"bundle output path already exists (pass --force to overwrite): {raw_out}")
        if raw_out.is_symlink():
            raise ValueError(f"refusing to overwrite symlink: {raw_out}")

    # Copy into sibling temp dir first so rename/swap stays on the same filesystem
    sib_tmp = Path(tempfile.mkdtemp(prefix=f".{raw_out.name}.tmp-", dir=str(parent)))
    try:
        shutil.copytree(staged_bundle, sib_tmp, dirs_exist_ok=True)
        if raw_out.exists():
            if not force:
                raise ValueError(f"bundle output path created concurrently (pass --force): {raw_out}")
            backup = Path(tempfile.mkdtemp(prefix=f".{raw_out.name}.old-", dir=str(parent)))
            backup.rmdir()
            os.rename(raw_out, backup)
            try:
                os.rename(sib_tmp, raw_out)
            except BaseException:
                os.rename(backup, raw_out)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.rename(sib_tmp, raw_out)
    except BaseException:
        shutil.rmtree(sib_tmp, ignore_errors=True)
        raise
    return raw_out.resolve()


def _expr_to_smt2(expr: Expr, width: int) -> str:
    """Lower Expr to SMT-LIB2 bitvector term (TCB-external, used only for CEX extraction)."""
    mask = (1 << width) - 1
    if expr.op == "var":
        return str(expr.args[0])
    if expr.op == "const":
        return f"(_ bv{expr.const_val() & mask} {width})"
    if expr.op == "not":
        a = expr.args[0]
        assert isinstance(a, Expr)
        return f"(bvnot {_expr_to_smt2(a, width)})"
    a, b = expr.args[0], expr.args[1]
    assert isinstance(a, Expr) and isinstance(b, Expr)
    sa, sb = _expr_to_smt2(a, width), _expr_to_smt2(b, width)
    sh_mask = f"(_ bv{width - 1} {width})"
    if expr.op == "shl":
        return f"(bvshl {sa} (bvand {sb} {sh_mask}))"
    if expr.op == "lshr":
        return f"(bvlshr {sa} (bvand {sb} {sh_mask}))"
    if expr.op == "rol":
        w_bv = f"(_ bv{width} {width})"
        s = f"(bvand {sb} {sh_mask})"
        return f"(ite (= {s} (_ bv0 {width})) {sa} (bvor (bvshl {sa} {s}) (bvlshr {sa} (bvsub {w_bv} {s}))))"
    if expr.op == "ror":
        w_bv = f"(_ bv{width} {width})"
        s = f"(bvand {sb} {sh_mask})"
        return f"(ite (= {s} (_ bv0 {width})) {sa} (bvor (bvlshr {sa} {s}) (bvshl {sa} (bvsub {w_bv} {s}))))"
    smt_map = {
        "add": "bvadd",
        "sub": "bvsub",
        "mul": "bvmul",
        "and": "bvand",
        "or": "bvor",
        "xor": "bvxor",
    }
    return f"({smt_map[expr.op]} {sa} {sb})"


def _extract_scalar_cex_z3(
    lhs_ast: Expr,
    rhs_ast: Expr,
    params: list[str],
    width: int,
    timeout: int = 5,
) -> dict | None:
    """TCB-external scalar counterexample extractor via z3 when PulseEquiv proves NotEqual."""
    z3_bin = shutil.which("z3")
    if not z3_bin:
        return None
    lines = ["(set-logic QF_BV)"]
    for p in params:
        lines.append(f"(declare-const {p} (_ BitVec {width}))")
    lhs_s = _expr_to_smt2(lhs_ast, width)
    rhs_s = _expr_to_smt2(rhs_ast, width)
    lines.append(f"(define-fun _lhs () (_ BitVec {width}) {lhs_s})")
    lines.append(f"(define-fun _rhs () (_ BitVec {width}) {rhs_s})")
    lines.append("(assert (distinct _lhs _rhs))")
    lines.append("(check-sat)")
    if params:
        lines.append(f"(get-value ({' '.join(params)} _lhs _rhs))")
    else:
        lines.append("(get-value (_lhs _rhs))")
    res = _run_bounded([z3_bin, "-in", "-smt2"], input_text="\n".join(lines) + "\n", timeout=timeout)
    if res.timed_out or res.returncode != 0 or not res.stdout.startswith("sat"):
        return None
    vals: dict[str, int] = {}
    for m in re.finditer(r"\((\w+)\s+#x([0-9a-fA-F]+)\)", res.stdout):
        vals[m.group(1)] = int(m.group(2), 16)
    for m in re.finditer(r"\((\w+)\s+#b([01]+)\)", res.stdout):
        vals[m.group(1)] = int(m.group(2), 2)
    if "_lhs" not in vals or "_rhs" not in vals or any(p not in vals for p in params):
        return None
    return {
        "source": "formal_verifier",
        "args": [vals[p] for p in params],
        "lhs": vals["_lhs"],
        "rhs": vals["_rhs"],
    }


def _concrete_find_cex(
    lhs_c: str,
    rhs_c: str,
    internal_params: list[str],
    tc: Toolchain,
    width: int = 32,
) -> dict | None:
    """Fast concrete differential filter on boundary & pseudorandom uint32/uint64 inputs."""
    utype = "uint32_t" if width == 32 else "uint64_t"
    fmt = "%u" if width == 32 else "%llu"
    cast = "(unsigned)" if width == 32 else "(unsigned long long)"
    p_decl = ", ".join(f"{utype} {p}" for p in internal_params) if internal_params else "void"
    nargs = len(internal_params)
    seeds_str = (
        "{0U, 1U, 2U, 7U, 15U, 16U, 31U, 32U, 0x7FFFFFFFU, 0x80000000U, 0xFFFFFFFFU, 0xDEADBEEFU, 0x12345678U}"
        if width == 32
        else "{0ULL, 1ULL, 2ULL, 7ULL, 15ULL, 31ULL, 63ULL, 64ULL, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL, 0xDEADBEEFCAFEBABEULL, 0x123456789ABCDEF0ULL}"
    )
    probe_c = (
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        f"{C_BV_HELPERS}\n"
        f"static {utype} lhs_f({p_decl}) {{ return ({utype})({lhs_c}); }}\n"
        f"static {utype} rhs_f({p_decl}) {{ return ({utype})({rhs_c}); }}\n"
        "int main(void) {\n"
        f"  static const {utype} seeds[] = {seeds_str};\n"
        "  const unsigned n = (unsigned)(sizeof(seeds)/sizeof(seeds[0]));\n"
    )
    if nargs == 0:
        probe_c += (
            f"  {utype} l = lhs_f(), r = rhs_f();\n"
            f"  if (l != r) {{ printf(\"CEX {fmt} {fmt}\\n\", {cast}l, {cast}r); return 1; }}\n"
        )
    elif nargs == 1:
        probe_c += (
            "  for (unsigned i = 0; i < n; i++) {\n"
            f"    {utype} a = seeds[i];\n"
            f"    {utype} l = lhs_f(a), r = rhs_f(a);\n"
            f"    if (l != r) {{ printf(\"CEX {fmt} {fmt} {fmt}\\n\", {cast}a, {cast}l, {cast}r); return 1; }}\n"
            "  }\n"
        )
    elif nargs == 2:
        probe_c += (
            "  for (unsigned i = 0; i < n; i++) for (unsigned j = 0; j < n; j++) {\n"
            f"    {utype} a = seeds[i], b = seeds[j];\n"
            f"    {utype} l = lhs_f(a, b), r = rhs_f(a, b);\n"
            f"    if (l != r) {{ printf(\"CEX {fmt} {fmt} {fmt} {fmt}\\n\", {cast}a, {cast}b, {cast}l, {cast}r); return 1; }}\n"
            "  }\n"
        )
    elif nargs == 3:
        probe_c += (
            "  for (unsigned i = 0; i < 6; i++) for (unsigned j = 0; j < 6; j++) for (unsigned k = 0; k < 6; k++) {\n"
            f"    {utype} a = seeds[i], b = seeds[j], c = seeds[k];\n"
            f"    {utype} l = lhs_f(a, b, c), r = rhs_f(a, b, c);\n"
            f"    if (l != r) {{ printf(\"CEX {fmt} {fmt} {fmt} {fmt} {fmt}\\n\", {cast}a, {cast}b, {cast}c, {cast}l, {cast}r); return 1; }}\n"
            "  }\n"
        )
    else:
        raise ValueError(f"CEGIS probe supports 0..3 params, got {nargs}")
    probe_c += "  return 0;\n}\n"

    with tempfile.TemporaryDirectory(prefix="popt-cegis-flt-") as tmp_str:
        tmp = Path(tmp_str)
        src = tmp / "flt.c"
        exe = tmp / "flt"
        src.write_text(probe_c, encoding="utf-8")
        res_c = _run_bounded(tc.clang_host_flags() + [str(src), "-o", str(exe)], timeout=15)
        if res_c.timed_out:
            return {"error": "compile_timeout"}
        if res_c.returncode != 0:
            return {"error": "compile_failed", "stderr": res_c.stderr.strip()[:200]}
        res_r = _run_bounded([str(exe)], timeout=5)
        if res_r.timed_out:
            return {"error": "runtime_timeout"}
        if res_r.returncode != 0 and res_r.stdout.startswith("CEX "):
            nums = [int(x) for x in res_r.stdout.strip().split()[1:]]
            return {"source": "concrete_filter", "args": nums[:nargs], "lhs": nums[nargs], "rhs": nums[nargs + 1]}
        if res_r.returncode != 0:
            return {"error": "runtime_failed"}
    return None


def prove_expr_pair(
    lhs_c: str,
    rhs_c: str,
    internal_params: list[str],
    tc: Toolchain,
    *,
    width: int = 32,
    fuel: int = 32,
    out_dir: Path | None = None,
    force: bool = False,
    timeout: int = 20,
) -> tuple[bool, str, Path | None]:
    """Prove lhs_c == rhs_c in an isolated staging dir, replay solver-free, then publish if out_dir set."""
    if width not in (32, 64):
        return False, f"unsupported width: {width}", None
    for p in internal_params:
        validate_c_identifier(p, "param")
    utype = "uint32_t" if width == 32 else "uint64_t"
    p_decl = ", ".join(f"{utype} {p}" for p in internal_params) if internal_params else "void"
    c_src = (
        "#include <stdint.h>\n"
        f"{C_BV_HELPERS}\n"
        f"{utype} expr_lhs({p_decl}) {{ return ({utype})({lhs_c}); }}\n"
        f"{utype} expr_rhs({p_decl}) {{ return ({utype})({rhs_c}); }}\n"
    )
    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    opt_bin = tc.clang.parent / "opt"
    with tempfile.TemporaryDirectory(prefix="popt-expr-prove-") as tmp_str:
        tmp = Path(tmp_str)
        src_c = tmp / "pair.c"
        raw_ll = tmp / "pair.raw.ll"
        ll_p = tmp / "pair.ll"
        staged_bundle = tmp / "bundle"
        src_c.write_text(c_src, encoding="utf-8")

        clang_flags = [str(tc.clang)]
        if tc.sdk_path:
            clang_flags.extend(["-isysroot", tc.sdk_path])
        clang_flags.extend(
            ["-O0", "-Xclang", "-disable-O0-optnone", "-fno-strict-aliasing", "-S", "-emit-llvm", str(src_c), "-o", str(raw_ll)]
        )
        res_c = _run_bounded(clang_flags, timeout=15)
        if res_c.timed_out:
            return False, "compile timeout", None
        if res_c.returncode != 0:
            return False, f"compile failed: {res_c.stderr.strip()[:160]}", None
        if opt_bin.is_file():
            res_o = _run_bounded(
                [str(opt_bin), "-S", "-passes=always-inline,mem2reg", str(raw_ll), "-o", str(ll_p)],
                timeout=15,
            )
            if res_o.timed_out:
                return False, "opt timeout", None
            if res_o.returncode != 0:
                return False, f"opt failed: {res_o.stderr.strip()[:160]}", None
        else:
            ll_p = raw_ll

        prove_cmd = [
            sys.executable,
            str(bundle_tool),
            "--root",
            str(tc.pulse_equiv_root),
            "prove-pair",
            "--a",
            str(ll_p),
            "expr_lhs",
            "--b",
            str(ll_p),
            "expr_rhs",
            "--bytes",
            "0",
            "--fuel",
            str(fuel),
            "--emit-bundle",
            str(staged_bundle),
        ]
        p_res = _run_bounded(prove_cmd, timeout=timeout)
        if p_res.timed_out:
            return False, f"proof timeout after {timeout}s", None
        out = (p_res.stdout + "\n" + p_res.stderr).strip()
        if p_res.returncode == 0 and "verdict: Equal (checked)" in out:
            r_res = _run_bounded(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "replay-pair",
                    "--bundle",
                    str(staged_bundle),
                ],
                timeout=15,
            )
            if r_res.timed_out:
                return False, "replay timeout", None
            if r_res.returncode == 0 and "verdict: Equal (replayed)" in r_res.stdout:
                published: Path | None = None
                if out_dir is not None:
                    try:
                        published = publish_bundle_dir(staged_bundle, out_dir, force=force)
                    except (ValueError, OSError) as exc:
                        return False, f"publish failed: {exc}", None
                return True, "Equal (checked+replayed)", published
            return False, "replay failed", None
        return False, out.splitlines()[-1] if out else f"exit={p_res.returncode}", None


def run_cegis_loop(
    lhs_expr: str,
    params: list[str],
    generator_cmd: list[str],
    tc: Toolchain,
    *,
    out_dir: Path | None = None,
    force: bool = False,
    max_rounds: int = 4,
    width: int = 32,
    gen_timeout: int = 15,
    prove_timeout: int = 20,
) -> CegisResult:
    """Run CEGIS loop: external generator -> AST sanitize -> concrete filter -> F* LRAT proof -> CEX feedback."""
    if out_dir is not None:
        from .reprove import validate_safe_out_dir

        # The CLI has already split --generator with shlex.split.
        inputs = command_input_paths(generator_cmd)
        if tc is not None:
            inputs.extend(proof_input_paths(tc))
        validate_safe_out_dir(out_dir, inputs)
    var_map = validate_params(params)
    internal_params = [var_map[p] for p in params]
    param_set = set(params)
    lhs_ast = parse_expr(lhs_expr)
    extra_lhs = sorted(expr_vars(lhs_ast) - param_set)
    if extra_lhs:
        raise ValueError(f"lhs_expr references undeclared params: {extra_lhs}")
    lhs_c = lhs_ast.to_c(width=width, var_map=var_map)

    cex_list: list[dict] = []
    for rnd in range(1, max_rounds + 1):
        req = {
            "round": rnd,
            "width": width,
            "params": params,
            "lhs_expr": lhs_expr,
            "counterexamples": cex_list,
        }
        g_res = _run_bounded(generator_cmd, input_text=json.dumps(req), timeout=gen_timeout)
        if g_res.timed_out:
            return CegisResult(False, rnd, cex_list, None, None, f"generator timeout after {gen_timeout}s")
        if g_res.returncode != 0:
            return CegisResult(False, rnd, cex_list, None, None, f"generator failed (exit={g_res.returncode})")
        try:
            resp = json.loads(g_res.stdout)
            if not isinstance(resp, dict) or "rhs_expr" not in resp:
                raise ValueError("missing rhs_expr key")
            cand_raw = resp["rhs_expr"]
            if not isinstance(cand_raw, str) or not cand_raw.strip():
                raise ValueError("empty rhs_expr")
            cand_ast = parse_expr(cand_raw)
            extra = sorted(expr_vars(cand_ast) - param_set)
            if extra:
                raise ValueError(f"undeclared variables in rhs_expr: {extra}")
            cand_c = cand_ast.to_c(width=width, var_map=var_map)
        except Exception as exc:
            cex_list.append({"round": rnd, "error": f"invalid candidate: {exc}"})
            continue

        # Stage 1: Fast concrete filter on sanitized C expression
        cex = _concrete_find_cex(lhs_c, cand_c, internal_params, tc, width=width)
        if cex is not None:
            cex["round"] = rnd
            cex["rejected_rhs"] = cand_raw
            cex_list.append(cex)
            continue

        # Stage 2: Trusted F* LRAT proof + solver-free replay in isolated staging dir
        ok, verdict, published = prove_expr_pair(
            lhs_c,
            cand_c,
            internal_params,
            tc,
            width=width,
            out_dir=out_dir,
            force=force,
            timeout=prove_timeout,
        )
        if ok:
            return CegisResult(
                True,
                rnd,
                cex_list,
                cand_raw,
                str(published) if published else None,
                verdict,
            )
        # If formal verifier proved NotEqual (missed by concrete seeds), extract concrete scalar CEX
        formal_cex = None
        if "NotEqual" in verdict:
            formal_cex = _extract_scalar_cex_z3(lhs_ast, cand_ast, params, width=width)
        if formal_cex is not None:
            formal_cex["round"] = rnd
            formal_cex["rejected_rhs"] = cand_raw
            formal_cex["verdict"] = verdict
            cex_list.append(formal_cex)
        else:
            cex_list.append({"round": rnd, "rejected_rhs": cand_raw, "verdict": verdict})

    return CegisResult(False, max_rounds, cex_list, None, None, "exhausted max_rounds")
