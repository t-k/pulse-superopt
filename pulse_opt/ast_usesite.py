"""Clang AST-based use-site comparison discovery & safe patching (zero third-party dependencies).

Uses `clang -Xclang -ast-dump=json -fsyntax-only` to locate exact `BinaryOperator` nodes
whose LHS is a direct `CallExpr` to the target `FunctionDecl` (distinguishing real function
calls from shadowed local function pointers, struct member calls, chained comparisons like
`x < fn(p) != 16`, and macro expansions), and records the enclosing caller `FunctionDecl`
so `pulse-opt build --validate-tu` can perform caller-level Translation Validation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .cegis_plug import _run_bounded
from .ir_pipeline import validate_c_identifier
from .toolchain import Toolchain

_USE_SITE_AST_SPEC: dict[str, tuple[str, int]] = {
    "ne16": ("!=", 16),
    "eq16": ("==", 16),
    "lt16": ("<", 16),
    "ne0": ("!=", 0),
    "eq0": ("==", 0),
}


@dataclass(frozen=True)
class AstUseSiteMatch:
    enclosing_fn: str
    begin_offset: int
    end_offset: int
    arg_text: str


def _unwrap_expr(node: dict) -> dict:
    """Peel ImplicitCastExpr and ParenExpr wrappers without crossing semantic casts."""
    cur = node
    while isinstance(cur, dict) and cur.get("kind") in ("ImplicitCastExpr", "ParenExpr"):
        inner = cur.get("inner")
        if isinstance(inner, list) and len(inner) == 1 and isinstance(inner[0], dict):
            cur = inner[0]
        else:
            break
    return cur


def _extract_int_literal(node: dict) -> int | None:
    cur = _unwrap_expr(node)
    if not isinstance(cur, dict) or cur.get("kind") != "IntegerLiteral":
        return None
    val = cur.get("value")
    if isinstance(val, str):
        try:
            return int(val, 0)
        except ValueError:
            return None
    return None


def _is_direct_fn_call(node: dict, fn_name: str) -> dict | None:
    """Return the `CallExpr` node iff `node` is a direct call to `FunctionDecl` `fn_name`."""
    cur = _unwrap_expr(node)
    if not isinstance(cur, dict) or cur.get("kind") != "CallExpr":
        return None
    inner = cur.get("inner")
    if not isinstance(inner, list) or len(inner) != 2:
        return None
    callee = _unwrap_expr(inner[0])
    if not isinstance(callee, dict) or callee.get("kind") != "DeclRefExpr":
        return None
    ref = callee.get("referencedDecl")
    if not isinstance(ref, dict):
        return None
    # Strictly require FunctionDecl (rejects VarDecl / ParmVarDecl local function pointers!)
    if ref.get("kind") != "FunctionDecl" or ref.get("name") != fn_name:
        return None
    return cur


def _is_macro_loc(loc: dict | None) -> bool:
    if not isinstance(loc, dict):
        return False
    return "expansionLoc" in loc or "spellingLoc" in loc


def _loc_offset(loc: dict | None) -> int | None:
    if not isinstance(loc, dict) or _is_macro_loc(loc):
        return None
    off = loc.get("offset")
    return off if isinstance(off, int) and not isinstance(off, bool) else None


def find_ast_use_site_matches(
    src_path: Path,
    fn_name: str,
    use_site: str,
    include_dirs: list[Path],
    pp_flags: list[str],
    tc: Toolchain,
    *,
    timeout: int = 15,
) -> list[AstUseSiteMatch] | None:
    """Run Clang JSON AST dump and return exact byte-offset matches, or None if AST dump fails."""
    validate_c_identifier(fn_name, "fn_name")
    if use_site not in _USE_SITE_AST_SPEC:
        raise ValueError(f"unsupported use_site: {use_site!r}")
    want_op, want_val = _USE_SITE_AST_SPEC[use_site]
    src_resolved = src_path.resolve()
    src_bytes = src_resolved.read_bytes()

    cmd = [str(tc.clang)]
    if tc.sdk_path:
        cmd.extend(["-isysroot", tc.sdk_path])
    cmd.extend([f"-I{src_resolved.parent}"] + [f"-I{d}" for d in include_dirs] + list(pp_flags))
    cmd.extend(["-Xclang", "-ast-dump=json", "-fsyntax-only", str(src_resolved)])
    res = _run_bounded(cmd, timeout=timeout)
    if res.timed_out or res.returncode != 0 or not res.stdout.strip():
        return None

    try:
        ast = json.loads(res.stdout)
    except Exception:
        return None

    matches: list[AstUseSiteMatch] = []
    # Track current file across AST nodes (Clang omits repeated `file` fields when unchanged)
    cur_file: str | None = None

    def _update_file(loc: dict | None) -> str | None:
        nonlocal cur_file
        if isinstance(loc, dict):
            f = loc.get("file")
            if isinstance(f, str):
                cur_file = str(Path(f).resolve()) if Path(f).exists() else f
        return cur_file

    def _walk(node: dict, enclosing_fn: str | None) -> None:
        if not isinstance(node, dict):
            return
        kind = node.get("kind")
        loc = node.get("loc")
        if isinstance(loc, dict):
            _update_file(loc)
        rng = node.get("range")
        if isinstance(rng, dict):
            _update_file(rng.get("begin"))

        next_fn = enclosing_fn
        if kind == "FunctionDecl" and isinstance(node.get("name"), str):
            # Only descend into definitions (which have a CompoundStmt child)
            inner = node.get("inner") or []
            if any(isinstance(c, dict) and c.get("kind") == "CompoundStmt" for c in inner):
                next_fn = node["name"]

        if kind == "BinaryOperator" and node.get("opcode") == want_op and enclosing_fn:
            inner = node.get("inner") or []
            if len(inner) == 2 and isinstance(rng, dict):
                call_node = _is_direct_fn_call(inner[0], fn_name)
                rhs_val = _extract_int_literal(inner[1])
                if call_node is not None and rhs_val == want_val:
                    # For `lt16` (`fn(p) < 16U`), require unsigned comparison type so signed `int < 16`
                    # (which differs on negative values) is never mis-rewritten.
                    if use_site == "lt16":
                        lhs_qt = str((inner[0].get("type") or {}).get("qualType", ""))
                        rhs_qt = str((inner[1].get("type") or {}).get("qualType", ""))
                        if "unsigned" not in lhs_qt and "unsigned" not in rhs_qt:
                            return
                    # Reject if inside macro expansion or a different file (e.g., included header)
                    b_loc = rng.get("begin")
                    e_loc = rng.get("end")
                    b_off = _loc_offset(b_loc)
                    e_tok_off = _loc_offset(e_loc)
                    e_tok_len = e_loc.get("tokLen") if isinstance(e_loc, dict) else None
                    # Also verify CallExpr argument range is not in a macro
                    arg_rng = call_node["inner"][1].get("range") if isinstance(call_node["inner"][1], dict) else None
                    a_b = _loc_offset(arg_rng.get("begin")) if isinstance(arg_rng, dict) else None
                    a_e_loc = arg_rng.get("end") if isinstance(arg_rng, dict) else None
                    a_e = _loc_offset(a_e_loc)
                    a_e_len = a_e_loc.get("tokLen") if isinstance(a_e_loc, dict) else None
                    in_target_file = cur_file == str(src_resolved)
                    if (
                        in_target_file
                        and b_off is not None
                        and e_tok_off is not None
                        and isinstance(e_tok_len, int)
                        and a_b is not None
                        and a_e is not None
                        and isinstance(a_e_len, int)
                    ):
                        end_off = e_tok_off + e_tok_len
                        arg_txt = src_bytes[a_b : a_e + a_e_len].decode("utf-8", errors="strict").strip()
                        if 0 <= b_off < end_off <= len(src_bytes) and arg_txt:
                            matches.append(AstUseSiteMatch(enclosing_fn, b_off, end_off, arg_txt))
                            return

        for child in node.get("inner") or []:
            if isinstance(child, dict):
                _walk(child, next_fn)

    _walk(ast, None)
    # Sort and ensure non-overlapping spans
    matches.sort(key=lambda m: m.begin_offset)
    return matches


def patch_use_site_calls_ast(
    src_path: Path,
    src_text: str,
    fn_name: str,
    use_site: str,
    cand_c_code: str,
    include_dirs: list[Path],
    pp_flags: list[str],
    tc: Toolchain,
) -> tuple[str, list[str]] | None:
    """Patch use-site calls using Clang AST byte offsets; returns `(patched_text, enclosing_callers)` or None."""
    matches = find_ast_use_site_matches(src_path, fn_name, use_site, include_dirs, pp_flags, tc)
    if matches is None:
        return None
    if not matches:
        raise ValueError(f"Clang AST found no direct call-site `{fn_name}(...)` matching {use_site}")

    fused_name = f"_popt_fused_{fn_name}_{use_site}"
    raw_bytes = src_text.encode("utf-8")
    out_bytes = bytearray(raw_bytes)
    callers: list[str] = []
    for m in reversed(matches):
        repl = f"({fused_name}({m.arg_text}) != 0U)".encode("utf-8")
        out_bytes[m.begin_offset : m.end_offset] = repl
        if m.enclosing_fn not in callers:
            callers.append(m.enclosing_fn)

    out_text = out_bytes.decode("utf-8")
    helper = re.sub(r"\bpulse_opt_cand\b", fused_name, cand_c_code)
    if fused_name not in src_text:
        from .build_driver import _find_safe_include_insert_offset

        ins_off = _find_safe_include_insert_offset(out_text)
        out_text = out_text[:ins_off] + helper + "\n" + out_text[ins_off:]
    return out_text, sorted(callers)
