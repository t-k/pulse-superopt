"""CLI entrypoint for pulse-opt."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .ir_pipeline import USE_SITE_EXPRESSIONS, compare_artifacts, compile_kernel
from .toolchain import load_toolchain


def cmd_inspect(args: argparse.Namespace) -> int:
    tc = load_toolchain(cpu_override=args.cpu)
    inc_dirs = [Path(p) for p in args.include]

    with tempfile.TemporaryDirectory(prefix="pulse-opt-inspect-") as tmp_str:
        tmp = Path(tmp_str)
        lhs = compile_kernel(
            source_path=Path(args.source),
            fn_name=args.fn,
            use_site=args.use_site,
            out_dir=tmp / "lhs",
            toolchain=tc,
            include_dirs=inc_dirs,
            sig=args.sig,
            wrapper_sym="pulse_opt_target",
        )
        payload: dict = {
            "cpu": tc.cpu,
            "lhs": lhs.to_dict(include_paths=False),
        }

        if args.compare:
            rhs_fn = args.rhs_fn or args.fn
            rhs_use_site = args.rhs_use_site if args.rhs_use_site is not None else args.use_site
            rhs = compile_kernel(
                source_path=Path(args.compare),
                fn_name=rhs_fn,
                use_site=rhs_use_site,
                out_dir=tmp / "rhs",
                toolchain=tc,
                include_dirs=inc_dirs,
                sig=args.sig,
                wrapper_sym="pulse_opt_target",
            )
            payload["rhs"] = rhs.to_dict(include_paths=False)
            payload["comparison"] = compare_artifacts(lhs, rhs)

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    f = lhs.features
    print(f"LHS: {lhs.fn_name} (use_site={lhs.use_site}, cpu={tc.cpu})")
    print(
        f"  insns={f.insn_count} vec_gpr_xfers={f.vec_gpr_xfers} "
        f"branches={f.branch_count} code_bytes={f.code_bytes} mc_sha256={lhs.machine_code_sha256[:12]}"
    )
    if "rhs" in payload:
        rf = rhs.features
        cmp = payload["comparison"]
        print(f"RHS: {rhs.fn_name} (use_site={rhs.use_site}, cpu={tc.cpu})")
        print(
            f"  insns={rf.insn_count} vec_gpr_xfers={rf.vec_gpr_xfers} "
            f"branches={rf.branch_count} code_bytes={rf.code_bytes} mc_sha256={rhs.machine_code_sha256[:12]}"
        )
        print(
            f"Comparison: backend_undo={cmp['backend_undo']} "
            f"insn_delta={cmp['insn_delta']:+d} vec_gpr_delta={cmp['vec_gpr_xfer_delta']:+d} "
            f"code_bytes_delta={cmp['code_bytes_delta']:+d}"
        )
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    tc = load_toolchain()
    tool = tc.pulse_equiv_root / "tools" / "pequiv-bundle.py"
    if not tool.is_file():
        print(f"error: pequiv-bundle.py not found at {tool}", file=sys.stderr)
        return 4
    res = subprocess.run(
        [sys.executable, str(tool), "--root", str(tc.pulse_equiv_root), "replay-pair", "--bundle", args.bundle],
        check=False,
    )
    return res.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pulse-opt", description="Formally verified targeted superoptimizer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect kernel IR, asm features, and optional Backend-Undo comparison")
    p_ins.add_argument("source", help="Path to C source or header containing the kernel")
    p_ins.add_argument("--fn", required=True, help="Target function name")
    p_ins.add_argument("--use-site", default="none", choices=sorted(USE_SITE_EXPRESSIONS))
    p_ins.add_argument("--sig", default="ptr16", choices=["ptr16", "u32_u32"])
    p_ins.add_argument("--cpu", default=None)
    p_ins.add_argument("-I", "--include", action="append", default=[])
    p_ins.add_argument("--compare", default=None, help="Optional RHS C source/header to compare against")
    p_ins.add_argument("--rhs-fn", default=None, help="RHS function name (defaults to --fn)")
    p_ins.add_argument("--rhs-use-site", default=None, choices=sorted(USE_SITE_EXPRESSIONS))
    p_ins.add_argument("--json", action="store_true")

    p_rep = sub.add_parser("replay", help="Replay a pequiv-bundle-v1 proof bundle without any SAT solver")
    p_rep.add_argument("--bundle", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        return cmd_inspect(args)
    return cmd_replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
