#!/usr/bin/env python3
"""Pre-Phase 0 statistical benchmark harness: A/A test, canary core filtering, and Class U/S confirmation."""

from __future__ import annotations

import argparse
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path


def parse_blocks(tsv: str) -> list[dict]:
    rows = []
    for line in tsv.strip().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        rows.append(
            {
                "block": int(parts[0]),
                "order": parts[1],
                "c_pre": int(parts[2]),
                "c_post": int(parts[3]),
                "lhs_ns": int(parts[4]),
                "rhs_ns": int(parts[5]),
                "bytes": int(parts[6]),
            }
        )
    return rows


def filter_canary(rows: list[dict]) -> tuple[list[dict], float]:
    """Keep blocks whose pre/post canary times stay within +-15% of the dominant cluster median."""
    if not rows:
        return [], 1.0
    all_c = [r["c_pre"] for r in rows] + [r["c_post"] for r in rows]
    med = statistics.median(all_c)
    lo = med * 0.85
    hi = med * 1.15
    kept = [r for r in rows if lo <= r["c_pre"] <= hi and lo <= r["c_post"] <= hi]
    drop_rate = 1.0 - (len(kept) / len(rows))
    return kept, drop_rate


def bootstrap_speedup(kept: list[dict], seed: int, n_boot: int = 2000) -> tuple[float, float, float]:
    """Return (point_pct, ci95_lo_pct, ci95_hi_pct) from paired log(lhs/rhs) ratio."""
    logs = [math.log(r["lhs_ns"] / r["rhs_ns"]) for r in kept if r["lhs_ns"] > 0 and r["rhs_ns"] > 0]
    n = len(logs)
    mean_log = sum(logs) / n
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = sum(logs[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo_log = means[int(0.025 * n_boot)]
    hi_log = means[int(0.975 * n_boot)]
    # Speedup % = (lhs/rhs - 1) * 100
    return (
        (math.exp(mean_log) - 1.0) * 100.0,
        (math.exp(lo_log) - 1.0) * 100.0,
        (math.exp(hi_log) - 1.0) * 100.0,
    )


def run_bench_once(
    bin_path: Path,
    case: str,
    length: int,
    pattern: str,
    blocks: int,
    seed: int,
    aa: bool = False,
) -> tuple[float, float, float, float, int]:
    cmd = [
        str(bin_path),
        "--case",
        case,
        "--len",
        str(length),
        "--pattern",
        pattern,
        "--blocks",
        str(blocks),
        "--seed",
        str(seed),
    ]
    if aa:
        cmd.append("--aa")
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rows = parse_blocks(res.stdout)
    kept, drop_rate = filter_canary(rows)
    if len(kept) < 15:
        return 0.0, -100.0, 100.0, drop_rate, len(kept)
    pt, lo, hi = bootstrap_speedup(kept, seed=seed ^ 0xA5A5)
    return pt, lo, hi, drop_rate, len(kept)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clang", default="/opt/homebrew/opt/llvm@22/bin/clang")
    parser.add_argument("--cpu", default="apple-m5")
    parser.add_argument("--aa-runs", type=int, default=20)
    parser.add_argument("--blocks", type=int, default=35)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    build_dir = repo / "build" / "spike"
    build_dir.mkdir(parents=True, exist_ok=True)
    bin_path = build_dir / "bench_driver"

    sdk_path = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    src = repo / "benchmarks" / "spike" / "bench_driver.c"
    inc = repo / "benchmarks" / "spike"
    subprocess.run(
        [
            args.clang,
            "-isysroot",
            sdk_path,
            "-O3",
            "-fno-strict-aliasing",
            f"-mcpu={args.cpu}",
            f"-I{inc}",
            str(src),
            "-o",
            str(bin_path),
        ],
        check=True,
    )

    print("=== 1. A/A False-Positive & Noise-Floor Check ===")
    aa_wins = 0
    half_widths = []
    max_drop = 0.0
    for i in range(args.aa_runs):
        pt, lo, hi, drop, kept = run_bench_once(
            bin_path, case="u1", length=4096, pattern="clean", blocks=args.blocks, seed=1000 + i, aa=True
        )
        max_drop = max(max_drop, drop)
        half_widths.append((hi - lo) / 2.0)
        if drop <= 0.30 and pt >= 3.0 and lo >= 1.0:
            aa_wins += 1
    med_mdd = statistics.median(half_widths)
    max_mdd = max(half_widths)
    print(
        f"A/A runs={args.aa_runs}, false_winners={aa_wins}, "
        f"median_half_CI={med_mdd:.2f}%, max_half_CI={max_mdd:.2f}%, max_canary_drop={max_drop*100:.1f}%"
    )

    print("\n=== 2. Sensitivity Check (known slight regression) ===")
    pt, lo, hi, drop, kept = run_bench_once(
        bin_path, case="sens", length=4096, pattern="clean", blocks=args.blocks, seed=7777
    )
    print(f"sens (4KB clean): speedup={pt:+.2f}% [95% CI {lo:+.2f}%, {hi:+.2f}%], drop={drop*100:.1f}%, kept={kept}")

    print("\n=== 3. Confirmation Benchmarks (Class U & Class S) ===")
    print(f"{'Case':<8} {'Len':>8} {'Pattern':<7} {'Speedup':>9} {'95% CI':>20} {'Drop':>6} {'Status':<12}")
    print("-" * 78)

    configs = [
        ("u1", 64, "clean"),
        ("u1", 4096, "clean"),
        ("u1", 4096, "mixed"),
        ("u1", 1048576, "clean"),
        ("u2", 4096, "clean"),
        ("u2", 4096, "mixed"),
        ("u3a", 4096, "clean"),
        ("u3a", 4096, "mixed"),
        ("u3b", 4096, "clean"),
        ("u3b", 4096, "mixed"),
        ("s1", 4096, "clean"),
        ("s1", 4096, "mixed"),
    ]

    u_go_pass = False
    for idx, (case, length, pat) in enumerate(configs):
        pt, lo, hi, drop, kept = run_bench_once(
            bin_path, case=case, length=length, pattern=pat, blocks=args.blocks, seed=50000 + idx * 37
        )
        if drop > 0.30:
            status = "INCONCLUSIVE"
        elif pt >= 5.0 and lo >= 1.0:
            status = "WIN (>=5%)"
            if case.startswith("u"):
                u_go_pass = True
        elif pt >= 3.0 and lo >= 1.0:
            status = "WIN (>=3%)"
        else:
            status = "NO_WIN"
        print(
            f"{case:<8} {length:>8} {pat:<7} {pt:>+8.2f}% [{lo:>+7.2f}%, {hi:>+7.2f}%] {drop*100:>5.1f}% {status:<12}"
        )

    print("\n=== Pre-Phase 0 Go/No-Go Gate ===")
    aa_ok = aa_wins == 0 and max_drop <= 0.30
    print(f"A/A gate (0 false winners, drop<=30%): {'PASS' if aa_ok else 'FAIL'}")
    print(f"Class U value gate (>=+5% & CI_lo>=+1%): {'PASS' if u_go_pass else 'FAIL'}")
    return 0 if (aa_ok and u_go_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
