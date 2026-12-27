"""Equivalent-mutant F* LRAT prover & counterexample extractor for TMT-C / targeted-fuzzing (`pulse-opt prove-mutant`)."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

from .reprove import validate_safe_out_dir
from .cegis_plug import _check_no_symlinks_in_path, _run_bounded, publish_bundle_dir
from .ir_pipeline import validate_c_identifier
from .toolchain import Toolchain

MUTANT_SCHEMA = "popt-mutant-v1"


def _parse_counterexample(output: str) -> dict | None:
    """Extract counterexample witness bytes or scalar assignments from PulseEquiv NotEqual output."""
    cex: dict = {}
    for line in output.splitlines():
        s = line.strip()
        m_wit = re.match(r"^witness:\s*bytes\s*\[([0-9a-fA-FxX,\s]+)\]$", s)
        if m_wit:
            cex["bytes"] = [tok.strip() for tok in m_wit.group(1).split(",") if tok.strip()]
            continue
        m_win = re.match(r"^(?:window|buf|mem|bytes)\s*[:=]\s*([0-9a-fA-F ]+)$", s)
        if m_win:
            cex["bytes_hex"] = m_win.group(1).strip()
            continue
        m_arg = re.match(r"^(?:arg|param|p)(\d+)\s*[:=]\s*(0x[0-9a-fA-F]+|-?[0-9]+)$", s)
        if m_arg:
            cex.setdefault("params", {})[f"arg{m_arg.group(1)}"] = m_arg.group(2)
            continue
        m_io = re.match(r"^(lhs|rhs|ret_a|ret_b)\s*[:=]\s*(0x[0-9a-fA-F]+|-?[0-9]+)$", s)
        if m_io:
            cex[m_io.group(1)] = m_io.group(2)
    return cex or None


def prove_mutant_pair(
    orig_source: Path,
    orig_fn: str,
    mutant_source: Path,
    mutant_fn: str,
    tc: Toolchain,
    *,
    width_bytes: int = 0,
    footprint: str = "lhs-implied",
    include_dirs: list[Path] | None = None,
    out_dir: Path | None = None,
    force: bool = False,
    timeout: int = 60,
) -> dict:
    """Classify a mutant pair `(orig_fn, mutant_fn)` as `equivalent`, `non_equivalent` (with CEX), or `unknown`."""
    validate_c_identifier(orig_fn, "orig_fn")
    validate_c_identifier(mutant_fn, "mutant_fn")
    if width_bytes < 0 or width_bytes > 64:
        raise ValueError(f"width_bytes must be in [0, 64], got {width_bytes}")

    orig_p = orig_source.resolve()
    mut_p = mutant_source.resolve()
    if not orig_p.is_file() or not mut_p.is_file():
        raise FileNotFoundError("orig or mutant source file not found")
    if out_dir is not None:
        _check_no_symlinks_in_path(out_dir)
        out_dir = validate_safe_out_dir(out_dir, [orig_source, mutant_source, *(include_dirs or [])])
        if out_dir.exists() and not force:
            raise FileExistsError(f"output directory already exists (use --force): {out_dir}")

    bundle_tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not bundle_tool.is_file():
        raise FileNotFoundError(f"pequiv-bundle.py not found: {bundle_tool}")

    inc_flags = [f"-I{d.resolve()}" for d in (include_dirs or [])]
    fuel = max(64, width_bytes * 4) if width_bytes > 0 else 64

    with tempfile.TemporaryDirectory(prefix="popt-mutant-") as tmp_str:
        tmp = Path(tmp_str)
        a_ll = tmp / "orig.ll"
        b_ll = tmp / "mutant.ll"
        signatures = []
        for src_p, ll_p, name in ((orig_p, a_ll, orig_fn), (mut_p, b_ll, mutant_fn)):
            if src_p.suffix == ".ll":
                ll_p.write_bytes(src_p.read_bytes())
            else:
                base = tc.clang_base_flags() + inc_flags
                r_cc = _run_bounded(base + ["-S", "-emit-llvm", str(src_p), "-o", str(ll_p)], timeout=20)
                if r_cc.timed_out or r_cc.returncode != 0:
                    return {
                        "schema": MUTANT_SCHEMA,
                        "classification": "unknown",
                        "reason": f"compile_error: {r_cc.stderr.strip()[:200]}",
                        "counterexample": None,
                        "bundle_dir": None,
                    }

                ast = _run_bounded(base + ["-fsyntax-only", "-Xclang", "-ast-dump=json", str(src_p)], timeout=20)
                if ast.timed_out or ast.returncode:
                    raise ValueError(f"cannot check C symbol {name}: {ast.stderr[:200]}")
                definitions = []
                pending = [json.loads(ast.stdout)]
                while pending:
                    node = pending.pop()
                    children = node.get("inner", [])
                    pending.extend(children)
                    if (node.get("kind") == "FunctionDecl"
                            and name in (node.get("name"), node.get("mangledName"))
                            and any(child.get("kind") == "AsmLabelAttr" for child in children)):
                        raise ValueError(f"AsmLabelAttr conflicts with C function {name}")
                    if (node.get("kind") == "FunctionDecl" and node.get("name") == name
                            and any(c.get("kind") == "CompoundStmt" for c in children)):
                        # The complete function type includes the return type, even for function pointers.
                        def qualified(decl):
                            return " ".join(decl["type"]["qualType"].split())

                        definitions.append((qualified(node), tuple(qualified(c) for c in children
                                                                   if c.get("kind") == "ParmVarDecl"),
                                            bool(node.get("variadic"))))
                if len(definitions) != 1 or (signatures and definitions[0] != signatures[0]):
                    return {"schema": MUTANT_SCHEMA, "classification": "unknown",
                            "reason": "missing, ambiguous or mismatched C function type",
                            "counterexample": None, "bundle_dir": None}
                signatures.extend(definitions)
                if out_dir is not None:
                    from .span_opt import _protect_dependencies
                    _protect_dependencies(out_dir, base, [str(src_p)])

        stage = tmp / "bundle"
        cmd = [
            sys.executable,
            str(bundle_tool),
            "--root",
            str(tc.pulse_equiv_root),
            "prove-pair",
            "--a",
            str(a_ll),
            orig_fn,
            "--b",
            str(b_ll),
            mutant_fn,
            "--bytes",
            str(width_bytes),
            "--fuel",
            str(fuel),
        ]
        if width_bytes > 0:
            cmd.extend(["--footprint", footprint])
        cmd.extend(["--emit-bundle", str(stage)])

        p_res = _run_bounded(cmd, timeout=timeout)
        out_txt = (p_res.stdout + "\n" + p_res.stderr).strip()

        if p_res.timed_out:
            return {
                "schema": MUTANT_SCHEMA,
                "classification": "unknown",
                "reason": "timeout",
                "counterexample": None,
                "bundle_dir": None,
            }

        if p_res.returncode == 0 and "verdict: Equal (checked)" in out_txt:
            env_ns = dict(os.environ)
            env_ns["PATH"] = "/usr/bin:/bin"
            r_v = _run_bounded(
                [sys.executable, str(bundle_tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", str(stage)],
                env=env_ns,
                timeout=30,
            )
            if r_v.timed_out or r_v.returncode != 0 or "verdict: Equal (replayed)" not in r_v.stdout:
                return {
                    "schema": MUTANT_SCHEMA,
                    "classification": "unknown",
                    "reason": "replay_failed",
                    "counterexample": None,
                    "bundle_dir": None,
                }
            manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
            published = None
            if out_dir is not None:
                publish_bundle_dir(stage, out_dir, force=force)
                published = str(out_dir)
            return {
                "schema": MUTANT_SCHEMA,
                "classification": "equivalent",
                "proof_verdict": "Equal (checked+replayed)",
                "bundle_digest": manifest.get("bundle_digest"),
                "counterexample": None,
                "bundle_dir": published,
            }

        if p_res.returncode == 1 and re.search(r"(?m)^verdict:\s*NotEqual\b", p_res.stdout):
            return {
                "schema": MUTANT_SCHEMA,
                "classification": "non_equivalent",
                "proof_verdict": "NotEqual (killable mutant)",
                "counterexample": _parse_counterexample(p_res.stdout),
                "raw_excerpt": p_res.stdout.strip()[:400],
                "bundle_dir": None,
            }

        return {
            "schema": MUTANT_SCHEMA,
            "classification": "unknown",
            "reason": out_txt.splitlines()[-1] if out_txt else f"exit={p_res.returncode}",
            "counterexample": None,
            "bundle_dir": None,
        }
