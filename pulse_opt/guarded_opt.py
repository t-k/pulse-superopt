"""Runtime-guarded conditional optimization (`pulse-opt guarded-opt`).

Synthesizes and formally proves runtime-guarded fast paths of the form:

    uint32_t fn_guarded(uint32_t x) {
        if (GUARD(x)) {
            return FAST(x);
        }
        return ORIG(x);
    }

Soundness guarantee:
- Instead of assuming `GUARD(x)` statically, proves **unconditional** full-domain equivalence:
      forall x: fn_guarded(x) == ORIG(x)
  via PulseEquiv F* LRAT (`prove-pair` + solver-free `replay-pair`).
  This simultaneously machine-checks:
    1. `GUARD(x) => FAST(x) == ORIG(x)`
    2. `!GUARD(x) => ORIG(x) == ORIG(x)`
    3. `GUARD(x)` itself evaluates without UB/poison on the entire bitvector domain.
- Also measures static machine-code costs (`C_orig`, `C_fast`, `C_guarded`) via `clang -O3`
  and computes expected cost across hit rates (0%, 50%, 90%, 99%, 100%) plus break-even hit rate.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from .assurance import make_assurance
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, validate_params
from .egraph import C_BV_HELPERS, expr_vars, parse_expr
from .ir_pipeline import _extract_machine_fingerprint, validate_c_identifier
from .reprove import validate_safe_out_dir
from .ternlog_opt import synth_narrow_udiv_mul_shift
from .toolchain import Toolchain

GUARDED_SCHEMA = "popt-guarded-opt-v1"

# Guard comparison regex: matches <=, >=, ==, !=, or standalone < / > (never << or >>)
_GUARD_CMP_RE = re.compile(r"(<=|>=|==|!=|(?<![<>])<(?![<=])|(?<![<>])>(?![>=]))")


def _compile_expr_c(expr_str: str, width: int, params: list[str], var_map: dict[str, str]) -> str:
    """Parse a bitvector expression into total, UB-free C, rejecting any undeclared variables."""
    ast = parse_expr(expr_str)
    undeclared = sorted(expr_vars(ast) - set(params))
    if undeclared:
        raise ValueError(f"undeclared variable(s) in expression {expr_str!r}: {undeclared} (allowed: {params})")
    return ast.to_c(width=width, var_map=var_map)


def _parse_guard_to_c(guard_str: str, width: int, params: list[str], var_map: dict[str, str]) -> str:
    """Parse a side-effect-free guard predicate (e.g. `(x >> 1) <= 255 && y != 0`) into C."""
    raw_clauses = guard_str.split("&&")
    if not raw_clauses or any(not c.strip() for c in raw_clauses):
        raise ValueError(f"invalid or empty guard clause in {guard_str!r}")
    c_parts: list[str] = []
    for clause in (c.strip() for c in raw_clauses):
        parts = _GUARD_CMP_RE.split(clause)
        if len(parts) != 3:
            raise ValueError(
                f"invalid guard clause {clause!r}: expected single comparison using <=, >=, ==, !=, <, or >"
            )
        lhs_s, op, rhs_s = parts[0].strip(), parts[1], parts[2].strip()
        if not lhs_s or not rhs_s:
            raise ValueError(f"missing operand in guard clause {clause!r}")
        lhs_c = _compile_expr_c(lhs_s, width, params, var_map)
        rhs_c = _compile_expr_c(rhs_s, width, params, var_map)
        c_parts.append(f"({lhs_c} {op} {rhs_c})")
    return " && ".join(c_parts)


def _measure_fn_cost(c_src: str, fn_name: str, tc: Toolchain, tmp: Path, tag: str) -> dict:
    c_path = tmp / f"{tag}.c"
    o_path = tmp / f"{tag}.o"
    c_path.write_text(c_src, encoding="utf-8")
    res = _run_bounded(tc.clang_base_flags() + ["-c", str(c_path), "-o", str(o_path)], timeout=20)
    if res.timed_out or res.returncode != 0:
        return {"insn_count": 0, "code_bytes": 0, "branch_count": 0, "fingerprint": ""}
    _, feat, fp = _extract_machine_fingerprint(tc.objdump, o_path, fn_name)
    return {
        "insn_count": feat.insn_count,
        "code_bytes": feat.code_bytes,
        "branch_count": feat.branch_count,
        "fingerprint": fp,
    }


def _publish_generation(stage: Path, out: Path, force: bool) -> None:
    """Swap complete directories without a gap in which the old output is missing."""
    _check_no_symlinks_in_path(out)
    lock = out.parent / f".{out.name}.lock"
    with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        _publish_locked(stage, out, force)


def _publish_locked(stage: Path, out: Path, force: bool) -> None:
    _check_no_symlinks_in_path(out)
    if not out.exists():
        try:
            os.rename(stage, out)
            return
        except OSError:
            if not out.exists():
                raise
    if not force:
        raise FileExistsError(f"output directory exists (use --force): {out}")
    if not out.is_dir() or out.is_symlink():
        raise ValueError(f"invalid output directory: {out}")
    files = {}
    bundle = None
    if any(out.iterdir()):
        report = out / "guarded_report.json"
        if report.is_symlink() or not report.is_file():
            raise ValueError(f"unmanaged output directory: {out}")
        data = json.loads(report.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != GUARDED_SCHEMA:
            raise ValueError(f"invalid guarded report: {report}")
        name = data.get("fn_name")
        header, bundle = out / f"{name}.h", out / f"bundle_{name}"
        if (set(out.iterdir()) != {report, header, bundle} or header.is_symlink()
                or bundle.is_symlink() or not header.is_file() or not bundle.is_dir()):
            raise ValueError(f"unmanaged files in output directory: {out}")
        managed = {"manifest.json", "a.ll", "b.ll", "proof.lrat", "lhs_ir_mode.json"}
        files = {report: report.lstat(), header: header.lstat()}
        for child in bundle.iterdir():
            if child.name not in managed or child.is_symlink() or not child.is_file():
                raise ValueError(f"unmanaged bundle entry: {child}")
            files[child] = child.lstat()

    # Exchange outside the temporary tree so even interrupted cleanup preserves unknown files.
    backup = Path(tempfile.mkdtemp(prefix=f".{out.name}.previous-", dir=out.parent))
    os.rename(stage, backup)
    try:
        _exchange(backup, out)
    except OSError:
        os.rename(backup, stage)
        raise

    try:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        root_fd = os.open(backup, flags)
        try:
            if bundle is not None:
                bundle_fd = os.open(bundle.name, flags, dir_fd=root_fd)
                try:
                    for path, original in files.items():
                        fd = root_fd if path.parent == out else bundle_fd
                        current = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
                        if os.path.samestat(original, current):
                            os.unlink(path.name, dir_fd=fd)
                finally:
                    os.close(bundle_fd)
                os.rmdir(bundle.name, dir_fd=root_fd)
        finally:
            os.close(root_fd)
        backup.rmdir()
    except OSError:
        return


def _exchange(stage: Path, out: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(stage), os.fsencode(out)
    if sys.platform == "darwin":
        rc = libc.renamex_np(src, dst, 2)  # RENAME_SWAP
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rc = libc.renameat2(-100, src, -100, dst, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise OSError("atomic directory exchange unavailable")
    if rc:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), out)


def synthesize_guarded_opt(
    *,
    orig_expr: str | None = None,
    fast_expr: str | None = None,
    guard_expr: str | None = None,
    params: list[str] | None = None,
    width: int = 32,
    divisor: int | None = None,
    max_val: int | None = None,
    fn_name: str = "popt_guarded",
    tc: Toolchain,
    out_dir: Path | None = None,
    force: bool = False,
) -> dict:
    """Synthesize a runtime-guarded fast path and prove unconditional full-domain equivalence via F* LRAT.

    Supports two invocation modes:
    1. Explicit expressions: `orig_expr`, `fast_expr`, `guard_expr`, `params` (e.g. `(x & 255)` -> `x` under `x <= 255`).
    2. Narrow-division shortcut: `divisor` + `max_val` (automatically synthesizes `((x * m) >> s)` for `x <= max_val`
       with fallback `x / divisor` for `x > max_val`, proved unconditionally for all `uint32_t x`).
    """
    validate_c_identifier(fn_name, "fn_name")
    if width not in (32, 64):
        raise ValueError(f"width must be 32 or 64, got {width}")
    if out_dir is not None:
        _check_no_symlinks_in_path(out_dir)
        out_dir = validate_safe_out_dir(out_dir, [tc.clang, tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"])

    mode = "expr"
    magic_meta: dict | None = None
    if divisor is not None:
        if max_val is None:
            raise ValueError("--divisor requires --max-val")
        if width != 32:
            raise ValueError("narrow-div guarded mode currently supports width=32")
        cand_div = synth_narrow_udiv_mul_shift(divisor, max_val)
        if cand_div is None:
            raise ValueError(f"no 32-bit mul-shift found for divisor={divisor}, max_val={max_val}")
        m_val, shift = cand_div.multiplier, cand_div.shift
        mode = "narrow-div"
        params = ["x"]
        orig_expr = f"(x / {divisor})"
        fast_expr = f"((x * {m_val}) >> {shift})"
        guard_expr = f"x <= {max_val}"
        magic_meta = {"divisor": divisor, "max_val": max_val, "magic": m_val, "shift": shift}

    if not orig_expr or not fast_expr or not guard_expr:
        raise ValueError("orig_expr, fast_expr, and guard_expr are required (or provide --divisor and --max-val)")
    if not params:
        params = ["x"]
    validate_params(params)

    ctype = "uint64_t" if width == 64 else "uint32_t"
    internal_params = [f"_p{i}" for i in range(len(params))]
    var_map = dict(zip(params, internal_params))
    sig_internal = ", ".join(f"{ctype} {ip}" for ip in internal_params)
    sig_public = ", ".join(f"{ctype} {p}" for p in params)

    # Support `/` for narrow-div orig_expr cleanly while keeping all other exprs in total bitvector AST
    if mode == "narrow-div" and divisor is not None and magic_meta is not None:
        m_val = int(magic_meta["magic"])
        shift = int(magic_meta["shift"])
        orig_c_int = f"(_p0 / {divisor}U)"
        fast_c_int = f"((_p0 * {m_val}U) >> {shift}U)"
        guard_c_int = f"(_p0 <= {max_val}U)"
        orig_c_pub = f"(x / {divisor}U)"
        fast_c_pub = f"((x * {m_val}U) >> {shift}U)"
        guard_c_pub = f"(x <= {max_val}U)"
    else:
        orig_c_int = _compile_expr_c(orig_expr, width, params, var_map)
        fast_c_int = _compile_expr_c(fast_expr, width, params, var_map)
        guard_c_int = _parse_guard_to_c(guard_expr, width, params, var_map)
        id_map = {p: p for p in params}
        orig_c_pub = _compile_expr_c(orig_expr, width, params, id_map)
        fast_c_pub = _compile_expr_c(fast_expr, width, params, id_map)
        guard_c_pub = _parse_guard_to_c(guard_expr, width, params, id_map)

    helpers = "" if mode == "narrow-div" else C_BV_HELPERS
    orig_fn_c = (
        f"#include <stdint.h>\n{helpers}"
        f"{ctype} popt_orig({sig_internal}) {{ return {orig_c_int}; }}\n"
    )
    fast_fn_c = (
        f"#include <stdint.h>\n{helpers}"
        f"{ctype} popt_fast({sig_internal}) {{ return {fast_c_int}; }}\n"
    )
    guarded_fn_c = (
        f"#include <stdint.h>\n{helpers}"
        f"{ctype} popt_guarded({sig_internal}) {{\n"
        f"  if ({guard_c_int}) {{ return {fast_c_int}; }}\n"
        f"  return {orig_c_int};\n"
        f"}}\n"
    )
    public_header_c = (
        f"/* Auto-generated by pulse-opt guarded-opt (unconditionally proved via F* LRAT) */\n"
        f"#pragma once\n"
        f"#include <stdint.h>\n"
        f"{helpers}"
        f"static inline {ctype} {fn_name}({sig_public}) {{\n"
        f"  if ({guard_c_pub}) {{\n"
        f"    return {fast_c_pub};\n"
        f"  }}\n"
        f"  return {orig_c_pub};\n"
        f"}}\n"
    )

    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    env_nosolver = dict(os.environ)
    env_nosolver["PATH"] = "/usr/bin:/bin"

    verified = False
    verdict = "unverified"
    pub_bundle: str | None = None
    header_path: str | None = None

    if out_dir is not None:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="popt-guarded-", dir=out_dir.parent if out_dir else None) as tmp_str:
        tmp = Path(tmp_str)
        orig_c_path = tmp / "orig.c"
        guarded_c_path = tmp / "guarded.c"
        orig_ll = tmp / "orig.ll"
        guarded_ll = tmp / "guarded.ll"
        orig_c_path.write_text(orig_fn_c, encoding="utf-8")
        guarded_c_path.write_text(guarded_fn_c, encoding="utf-8")

        c1 = _run_bounded(tc.clang_base_flags() + ["-S", "-emit-llvm", str(orig_c_path), "-o", str(orig_ll)], timeout=20)
        c2 = _run_bounded(tc.clang_base_flags() + ["-S", "-emit-llvm", str(guarded_c_path), "-o", str(guarded_ll)], timeout=20)
        if c1.returncode != 0 or c2.returncode != 0:
            raise RuntimeError(f"failed to emit IR for guarded-opt: {c1.stderr} {c2.stderr}")

        cost_orig = _measure_fn_cost(orig_fn_c, "popt_orig", tc, tmp, "cost_orig")
        cost_fast = _measure_fn_cost(fast_fn_c, "popt_fast", tc, tmp, "cost_fast")
        cost_guarded = _measure_fn_cost(guarded_fn_c, "popt_guarded", tc, tmp, "cost_guarded")

        generation = tmp / "generation"
        generation.mkdir()
        staged = generation / f"bundle_{fn_name}"
        p_res = _run_bounded(
            [
                sys.executable,
                str(bundle_tool),
                "--root",
                str(tc.pulse_equiv_root),
                "prove-pair",
                "--a",
                str(orig_ll),
                "popt_orig",
                "--b",
                str(guarded_ll),
                "popt_guarded",
                "--bytes",
                "0",
                "--fuel",
                "64",
                "--emit-bundle",
                str(staged),
            ],
            timeout=30,
        )
        p_out = (p_res.stdout + "\n" + p_res.stderr).strip()
        if (not p_res.timed_out) and p_res.returncode == 0 and ("verdict: Equal (checked)" in p_out):
            r_res = _run_bounded(
                [
                    sys.executable,
                    str(bundle_tool),
                    "--root",
                    str(tc.pulse_equiv_root),
                    "replay-pair",
                    "--bundle",
                    str(staged),
                ],
                timeout=20,
                env=env_nosolver,
            )
            if (not r_res.timed_out) and r_res.returncode == 0 and ("verdict: Equal (replayed)" in r_res.stdout):
                verified = True
                verdict = "Equal (checked+replayed, unconditional)"
                if out_dir is not None:
                    header_path = str(out_dir / f"{fn_name}.h")
                    pub_bundle = str(out_dir / staged.name)
            else:
                verdict = "replay_failed"
        else:
            verdict = p_out.splitlines()[-1] if p_out else f"exit={p_res.returncode}"

        # Expected cost model: C(p) = C_guard + p * C_fast + (1 - p) * C_orig + C_branch
        c_orig = max(1, int(cost_orig["insn_count"]))
        c_fast = max(1, int(cost_fast["insn_count"]))
        c_guard = 2  # compare + branch
        c_branch_pen = 1
        expected_by_rate: dict[str, float] = {}
        for pct in (0, 50, 90, 99, 100):
            p = pct / 100.0
            exp_c = c_guard + p * c_fast + (1.0 - p) * c_orig + (0.0 if pct in (0, 100) else c_branch_pen)
            expected_by_rate[f"{pct}%"] = round(exp_c, 2)

        saving = c_orig - c_fast
        break_even: float | None = None
        if saving > 0:
            be = (c_guard + c_branch_pen) / saving
            break_even = round(min(1.0, max(0.0, be)), 3)

        result = {
            "schema": GUARDED_SCHEMA,
            "mode": mode,
            "cpu": tc.cpu,
            "arch": tc.arch,
            "width": width,
            "params": params,
            "fn_name": fn_name,
            "guard_expr": guard_expr,
            "orig_expr": orig_expr,
            "fast_expr": fast_expr,
            "magic_meta": magic_meta,
            "verified": verified,
            "proof_scope": "unconditional_full_domain",
            "assurance": (
                make_assurance(
                    "certificate_checked",
                    f"unconditional_full_domain_i{width}",
                    ["pure_total_bitvector_semantics"],
                )
                if verified
                else None
            ),
            "proof_verdict": verdict,
            "cost_model": {
                "orig_insns": cost_orig["insn_count"],
                "fast_insns": cost_fast["insn_count"],
                "guarded_insns": cost_guarded["insn_count"],
                "orig_bytes": cost_orig["code_bytes"],
                "fast_bytes": cost_fast["code_bytes"],
                "guarded_bytes": cost_guarded["code_bytes"],
                "backend_undo": cost_orig["fingerprint"] == cost_guarded["fingerprint"] and bool(cost_orig["fingerprint"]),
                "expected_insns_by_hit_rate": expected_by_rate,
                "break_even_hit_rate": break_even,
            },
            "header_c": public_header_c,
            "header_path": header_path,
            "bundle_dir": pub_bundle,
        }
        if out_dir is not None and verified:
            (generation / f"{fn_name}.h").write_text(public_header_c, encoding="utf-8")
            with (generation / "guarded_report.json").open("w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=2)
            _publish_generation(generation, out_dir, force)
        return result


def _clean_condition(name, width, rare_set):
    # LLVM 22 adds an unsupported vector range attribute to umax(ashr(...)).
    reduction = "mask" if rare_set == set(range(128, 256)) else "any"
    return " && ".join(f"!{name}_{reduction}({name}_load(in + {i}))" for i in range(0, width, 16))


def synthesize_buffer_fastpath(rare_set: set[int], mode: str = "copy_if_clean", width_bytes: int = 16,
                               fn_name: str = "pulse_opt_guarded_buf", cpu: str = "apple-m5",
                               tc: Toolchain | None = None, out_dir: Path | None = None) -> dict:
    """Replace rare bytes with '?' or return the first rare offset (width if clean)."""
    from .hybrid_opt import _blocks, _validate
    from .span_opt import _build_scalar_byte_cond, _prove_generated_pair

    w = width_bytes
    _validate(rare_set, "any", w, cpu, fn_name)
    if mode not in ("copy_if_clean", "skip_if_clean"):
        raise ValueError("invalid buffer mode")
    copy = mode == "copy_if_clean"
    sig = (f"void {fn_name}(const uint8_t *in, uint8_t *out)" if copy else
           f"uint32_t {fn_name}(const uint8_t *in)")
    cond = _build_scalar_byte_cond(rare_set)
    fast = f"return {w};"
    if copy:
        # Explicit unaligned vector transfers avoid unsupported llvm.memcpy.
        stores = " ".join(f"*(vec *)(out + {i}) = *(const vec *)(in + {i});" for i in range(0, w, 16))
        fast = "typedef uint8_t vec __attribute__((vector_size(16), aligned(1), may_alias)); " + stores + " return;"
    action = f"out[i] = ({cond}) ? 63U : b;" if copy else f"if ({cond}) return i;"
    slow = f"""
#pragma clang loop unroll(full)
  for (unsigned i = 0; i < {w}; ++i) {{
    uint8_t b = in[i];
    {action}
  }}
  {'' if copy else fast}
}}
"""
    ref = "#include <stdint.h>\n" + sig + " {" + slow
    code = _blocks(rare_set, fn_name) + f"""
/* {w} initialized input bytes. Copy mode requires a disjoint output window. */
{sig} {{
  if ({_clean_condition(fn_name, w, rare_set)}) {{ {fast} }}
""" + slow
    verified, verdict, bundle = False, "not requested", None
    if tc is not None and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=out_dir, prefix="guarded-"))
        (root / "guarded.c").write_text(code)
        bundle = root / "bundle"
        verified, verdict = _prove_generated_pair(tc, ref, code, fn_name, w, bundle, output=copy)
    assumptions = ["disjoint output window", "out 16-byte aligned"] if copy else []
    return dict(schema="popt-guarded-buf-v1", assumptions=assumptions, mode=mode, width_bytes=w, verified=verified,
                c_code=code, bundle_dir=str(bundle) if verified else None, verdict=verdict,
                assurance=make_assurance("certificate_checked", f"unconditional_{w}B",
                                         assumptions) if verified else None)
