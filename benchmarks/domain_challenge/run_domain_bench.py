#!/usr/bin/env python3
"""ABBA/BAAB hardware confirmation benchmarks for v1.0 domain kernels (C + Rust).

Compares `-O3` scalar C and `rustc -C opt-level=3` Rust baselines against F* LRAT-proved
`pulse-superopt` NEON/SWAR candidates for:
  - memchr2 (`\\r`/`\\n`) — C and Rust
  - memchr3 (`"`/`\\`/`\\n`) — C
  - ASCII digit run (`first_non_digit16`) & SWAR 8-digit integer parser — C
  - Base64 alphabet validation (`any_non_base64_16`, simdutf workload) — C
  - UTF-8 ASCII fast-path (`utf8_needs_multibyte16`, simdutf workload) — C and Rust
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from pulse_opt.bench import _analyze_tsv, render_driver_c  # noqa: E402
from pulse_opt.domain_kernels import DOMAIN_BENCH_HEADER, render_swar_parse_8digits_c  # noqa: E402
from pulse_opt.g1_synth import synthesize_candidates  # noqa: E402
from pulse_opt.rust_frontend import _synthesize_rust_candidates  # noqa: E402
from pulse_opt.toolchain import load_toolchain  # noqa: E402

RUST_BENCH_TEMPLATE = """\
use std::time::Instant;

#[inline(never)]
fn lhs_scan(buf: &[u8]) -> usize {{
    let mut pos = 0usize;
    while pos + 16 <= buf.len() {{
        let r = lhs_block(&buf[pos..pos + 16]);
        if {lhs_stop} {{ return pos + r as usize; }}
        pos += 16;
    }}
    pos
}}

#[inline(never)]
fn rhs_scan(buf: &[u8]) -> usize {{
    let mut pos = 0usize;
    while pos + 16 <= buf.len() {{
        let r = unsafe {{ pulse_opt_cand(buf.as_ptr().add(pos)) }};
        if {rhs_stop} {{ return pos + r as usize; }}
        pos += 16;
    }}
    pos
}}

{lhs_fn}
{rhs_fn}

#[inline(never)]
fn canary_ns() -> u64 {{
    let mut x: u64 = 0x9e3779b97f4a7c15;
    let t0 = Instant::now();
    for _ in 0..40000u32 {{
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        std::hint::black_box(x);
    }}
    t0.elapsed().as_nanos() as u64
}}

fn time_batch(f: fn(&[u8]) -> usize, buf: &[u8], iters: u32) -> u64 {{
    let mut acc = 0usize;
    let t0 = Instant::now();
    for _ in 0..iters {{
        acc = acc.wrapping_add(f(std::hint::black_box(buf)));
    }}
    std::hint::black_box(acc);
    t0.elapsed().as_nanos() as u64
}}

fn main() {{
    let buf = vec![{safe_byte}u8; 4096];
    assert_eq!(lhs_scan(&buf), rhs_scan(&buf));
    let iters = 512u32;
    for _ in 0..8 {{
        let _ = time_batch(lhs_scan, &buf, iters);
        let _ = time_batch(rhs_scan, &buf, iters);
    }}
    println!("block\\tcanary_pre\\tcanary_post\\tlhs_ns\\trhs_ns");
    let mut rng: u64 = 424242;
    for b in 0..35u32 {{
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        let abba = (rng & 1) == 1;
        let c_pre = canary_ns();
        let (l, r) = if abba {{
            let l1 = time_batch(lhs_scan, &buf, iters);
            let r1 = time_batch(rhs_scan, &buf, iters);
            let r2 = time_batch(rhs_scan, &buf, iters);
            let l2 = time_batch(lhs_scan, &buf, iters);
            (l1 + l2, r1 + r2)
        }} else {{
            let r1 = time_batch(rhs_scan, &buf, iters);
            let l1 = time_batch(lhs_scan, &buf, iters);
            let l2 = time_batch(lhs_scan, &buf, iters);
            let r2 = time_batch(rhs_scan, &buf, iters);
            (l1 + l2, r1 + r2)
        }};
        let c_post = canary_ns();
        println!("{{}}\\t{{}}\\t{{}}\\t{{}}\\t{{}}", b, c_pre, c_post, l, r);
    }}
}}
"""


def main() -> int:
    tc = load_toolchain()
    perf_inc = REPO / "benchmarks"
    results: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="popt-dom-bench-") as td:
        tmp = Path(td)
        dom_h = tmp / "domain_kernels.h"
        dom_h.write_text(DOMAIN_BENCH_HEADER, encoding="utf-8")

        c_cases = [
            ("c_memchr2_16", "scalar_memchr2_16", "first_pos", {10, 13}, ord("A"), 10),
            ("c_memchr3_16", "scalar_memchr3_16", "first_pos", {ord('"'), ord("\\"), 10}, ord("A"), ord('"')),
            ("c_first_non_digit16", "scalar_first_non_digit16", "first_pos", set(range(256)) - set(range(ord("0"), ord("9") + 1)), ord("5"), ord("x")),
            ("c_any_non_base64_16", "scalar_any_non_base64_16", "any_true", set(range(256)) - (set(range(ord("A"), ord("Z") + 1)) | set(range(ord("a"), ord("z") + 1)) | set(range(ord("0"), ord("9") + 1)) | {ord("+"), ord("/")}), ord("A"), ord("!")),
            ("c_utf8_ascii16", "scalar_utf8_needs_multibyte16", "any_true", set(range(0x80, 256)), ord("A"), 0xC3),
        ]
        for label, fn_name, kind, hs, safe_b, hit_b in c_cases:
            cands = synthesize_candidates(kind, hs, fn_name="pulse_opt_cand", arch=tc.arch, cpu=tc.cpu, width_bytes=16)
            cand = cands[0]
            cand_h = tmp / f"{label}_cand.h"
            cand_h.write_text(cand.c_code, encoding="utf-8")
            drv_c = tmp / f"{label}_drv.c"
            drv_bin = tmp / f"{label}_drv"
            drv_c.write_text(
                render_driver_c(
                    lhs_expr=f"{fn_name}(p)",
                    safe_byte=safe_b,
                    hit_byte=hit_b,
                    step_bytes=16,
                    kind=kind,
                    fill_hit_block=0,
                ),
                encoding="utf-8",
            )
            subprocess.run(
                tc.clang_base_flags()
                + ["-D_GNU_SOURCE", f"-I{perf_inc}", "-include", str(dom_h), "-include", str(cand_h), str(drv_c), "-o", str(drv_bin)],
                check=True,
            )
            out = subprocess.check_output([str(drv_bin), "--len", "4096", "--blocks", "35", "--seed", "777"], text=True)
            st = _analyze_tsv(out, seed=777)
            results.append({"name": label, "lang": "c", "candidate": cand.name, **st})
            if st["status"] == "INCONCLUSIVE":
                print(f"{label:22s} ({cand.name:28s}): INCONCLUSIVE (canary_drop={st['drop_rate']*100:.1f}%)")
            else:
                print(f"{label:22s} ({cand.name:28s}): {st['speedup_pct']:+7.2f}% [{st['ci95_lo_pct']:+.2f}%, {st['ci95_hi_pct']:+.2f}%] drop={st['drop_rate']*100:.1f}% [{st['status']}]")

        # Rust head-to-head benchmarks (if rustc available)
        rustc = shutil.which("rustc")
        if rustc:
            rs_cases = [
                (
                    "rust_memchr2_16",
                    "first_pos",
                    {10, 13},
                    ord("A"),
                    "r < 16",
                    "r < 16",
                    "fn lhs_block(s: &[u8]) -> u32 { match s.iter().position(|&b| b == b'\\r' || b == b'\\n') { Some(i) => i as u32, None => 16 } }",
                ),
                (
                    "rust_utf8_ascii16",
                    "any_true",
                    set(range(0x80, 256)),
                    ord("A"),
                    "r != 0",
                    "r != 0",
                    "fn lhs_block(s: &[u8]) -> u32 { if s.iter().any(|&b| b >= 0x80) { 1 } else { 0 } }",
                ),
            ]
            for label, kind, hs, safe_b, l_stop, r_stop, lhs_fn in rs_cases:
                rcands = _synthesize_rust_candidates(kind, hs, 16, tc.arch)
                if not rcands:
                    continue
                rc = rcands[0]
                rs_p = tmp / f"{label}.rs"
                rs_bin = tmp / f"{label}_bin"
                rs_p.write_text(
                    RUST_BENCH_TEMPLATE.format(
                        lhs_stop=l_stop,
                        rhs_stop=r_stop,
                        lhs_fn=lhs_fn,
                        rhs_fn=rc.rust_code,
                        safe_byte=safe_b,
                    ),
                    encoding="utf-8",
                )
                subprocess.run(
                    [rustc, "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(rs_p), "-o", str(rs_bin)],
                    check=True,
                )
                out = subprocess.check_output([str(rs_bin)], text=True)
                st = _analyze_tsv(out, seed=888)
                results.append({"name": label, "lang": "rust", "candidate": rc.name, **st})
                if st["status"] == "INCONCLUSIVE":
                    print(f"{label:22s} ({rc.name:28s}): INCONCLUSIVE (canary_drop={st['drop_rate']*100:.1f}%)")
                else:
                    print(f"{label:22s} ({rc.name:28s}): {st['speedup_pct']:+7.2f}% [{st['ci95_lo_pct']:+.2f}%, {st['ci95_hi_pct']:+.2f}%] drop={st['drop_rate']*100:.1f}% [{st['status']}]")

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
