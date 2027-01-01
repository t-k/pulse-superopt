"""Independent hardware confirmation benchmarking (`pulse-opt bench --confirm`).

Produces `perf_record.json` (`popt-perf-v1`) completely separated from proof bundles.
Uses 25ms warmup, M5 Max Super/Performance core canary filtering, randomized ABBA/BAAB
blocks, and paired log-ratio bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import subprocess
import tempfile
from pathlib import Path

from .ir_pipeline import USE_SITE_EXPRESSIONS, validate_c_identifier
from .toolchain import Toolchain

PERF_SCHEMA = "popt-perf-v1"

DRIVER_TEMPLATE = """\
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "perf_linux.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__APPLE__)
#include <pthread.h>
#endif

static volatile uint64_t g_sink = 0;

static inline uint64_t now_ns(void) {{
  return popt_now_ns();
}}

__attribute__((noinline))
static uint64_t run_canary_ns(void) {{
  uint64_t x = 0x9e3779b97f4a7c15ULL ^ g_sink;
  uint64_t t0 = now_ns();
  for (uint32_t i = 0; i < 40000U; i++) {{
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    __asm__ volatile("" : "+r"(x));
  }}
  uint64_t t1 = now_ns();
  g_sink ^= x;
  return t1 - t0;
}}

static inline uint32_t popt_lhs_pred(const uint8_t *p) {{
  return {lhs_expr};
}}

static inline uint32_t popt_rhs_pred(const uint8_t *p) {{
  return pulse_opt_cand(p);
}}

__attribute__((noinline))
static size_t scan_lhs(const uint8_t *buf, size_t len) {{
{scan_lhs_body}
}}

__attribute__((noinline))
static size_t scan_rhs(const uint8_t *buf, size_t len) {{
{scan_rhs_body}
}}

typedef size_t (*scan_fn_t)(const uint8_t *, size_t);

static uint64_t xorshift64(uint64_t *state) {{
  uint64_t x = *state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *state = x;
  return x;
}}

static uint64_t time_batch(scan_fn_t fn, const uint8_t *buf, size_t len, uint32_t iters) {{
  uint64_t acc = 0;
  uint64_t t0 = now_ns();
  for (uint32_t i = 0; i < iters; i++) {{
    __asm__ volatile("" : "+r"(buf) :: "memory");
    acc += fn(buf, len);
  }}
  uint64_t t1 = now_ns();
  g_sink ^= acc;
  return t1 - t0;
}}

int main(int argc, char **argv) {{
  size_t buf_len = {length}U;
  uint32_t blocks = 35U;
  uint64_t seed = 424242ULL;
  uint8_t safe_byte = (uint8_t){safe_byte}U;
  uint8_t hit_byte = (uint8_t){hit_byte}U;
  int mixed = 0;
  int short_runs = 0;
  long long hit_pos_override = -1;

  for (int i = 1; i < argc; i++) {{
    if (strcmp(argv[i], "--len") == 0 && i + 1 < argc) buf_len = (size_t)strtoull(argv[++i], NULL, 10);
    else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) blocks = (uint32_t)strtoul(argv[++i], NULL, 10);
    else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
    else if (strcmp(argv[i], "--mixed") == 0) mixed = 1;
    else if (strcmp(argv[i], "--short-runs") == 0) short_runs = 1;
    else if (strcmp(argv[i], "--hit-pos") == 0 && i + 1 < argc) hit_pos_override = strtoll(argv[++i], NULL, 10);
  }}

#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  popt_perf_ctx_t perf_ctx;
  popt_perf_init(&perf_ctx);

  if (hit_pos_override >= 0) {{
    size_t min_len = (size_t)hit_pos_override + {step_bytes}U;
    if (buf_len < min_len) buf_len = min_len;
  }}

  if (buf_len < {step_bytes}U) return 2;

  uint8_t *raw = (uint8_t *)malloc(buf_len + 128U);
  if (!raw) return 3;
  uint8_t *buf = raw + 1U; /* unaligned +1 offset to match real callers */
  memset(buf, (int)safe_byte, buf_len + {step_bytes}U);
  uint64_t rng = seed ? seed : 1ULL;
  if (hit_pos_override >= 0) {{
    if ({fill_hit_block}) {{
      size_t blk = ((size_t)hit_pos_override / {step_bytes}U) * {step_bytes}U;
      memset(buf + blk, (int)hit_byte, {step_bytes}U);
    }} else {{
      buf[(size_t)hit_pos_override] = hit_byte;
    }}
  }} else if (short_runs && buf_len >= 16U) {{
    size_t p = 0;
    while (p < buf_len) {{
      size_t rlen = 1U + (size_t)(xorshift64(&rng) % 16U);
      p += rlen;
      if (p < buf_len) {{
        if ({fill_hit_block} && p + {step_bytes}U <= buf_len) {{
          memset(buf + p, (int)hit_byte, {step_bytes}U);
          p += {step_bytes}U;
        }} else {{
          buf[p++] = hit_byte;
        }}
      }}
    }}
  }} else if (mixed && buf_len >= 32U) {{
    size_t hit_pos = (buf_len * 70U) / 100U + (size_t)(xorshift64(&rng) % ((buf_len * 15U) / 100U + 1U));
    if (hit_pos >= buf_len) hit_pos = buf_len - 1U;
    if ({fill_hit_block}) {{
      size_t blk = (hit_pos / {step_bytes}U) * {step_bytes}U;
      memset(buf + blk, (int)hit_byte, {step_bytes}U);
    }} else {{
      buf[hit_pos] = hit_byte;
    }}
  }}

  size_t got_lhs = scan_lhs(buf, buf_len);
  size_t got_rhs = scan_rhs(buf, buf_len);
  if (got_lhs != got_rhs) {{
    fprintf(stderr, "MISMATCH between lhs and rhs\\n");
    popt_perf_close(&perf_ctx);
    free(raw);
    return 4;
  }}
  for (size_t chk = 0; chk + {step_bytes}U <= buf_len; chk += {step_bytes}U) {{
    if (popt_lhs_pred(buf + chk) != popt_rhs_pred(buf + chk)) {{
      fprintf(stderr, "BLOCK_MISMATCH at offset %zu\\n", chk);
      popt_perf_close(&perf_ctx);
      free(raw);
      return 4;
    }}
  }}
  if (hit_pos_override >= 0) {{
    size_t expected_val = {sweep_expected_expr};
    if (got_lhs != expected_val) {{
      fprintf(stderr, "SWEEP_HIT_MISS expected=%zu got=%zu\\n", expected_val, got_lhs);
      popt_perf_close(&perf_ctx);
      free(raw);
      return 5;
    }}
  }}

  size_t eff_scan = (hit_pos_override >= 0) ? ((size_t)hit_pos_override + {step_bytes}U) : buf_len;
  uint32_t iters = (uint32_t)(2097152ULL / (eff_scan > 0 ? eff_scan : 1U));
  if (iters < 4U) iters = 4U;
  if (iters > 200000U) iters = 200000U;

  uint64_t w_start = now_ns();
  while (now_ns() - w_start < 25000000ULL) {{
    time_batch(scan_lhs, buf, buf_len, iters);
    time_batch(scan_rhs, buf, buf_len, iters);
  }}

  printf("block\\tcanary_pre\\tcanary_post\\tlhs_ns\\trhs_ns\\n");
  for (uint32_t b = 0; b < blocks; b++) {{
    int abba = (int)(xorshift64(&rng) & 1ULL);
    uint64_t c_pre = run_canary_ns();
    uint64_t lhs_ns = 0, rhs_ns = 0;
    if (abba) {{
      lhs_ns += time_batch(scan_lhs, buf, buf_len, iters);
      rhs_ns += time_batch(scan_rhs, buf, buf_len, iters);
      rhs_ns += time_batch(scan_rhs, buf, buf_len, iters);
      lhs_ns += time_batch(scan_lhs, buf, buf_len, iters);
    }} else {{
      rhs_ns += time_batch(scan_rhs, buf, buf_len, iters);
      lhs_ns += time_batch(scan_lhs, buf, buf_len, iters);
      lhs_ns += time_batch(scan_lhs, buf, buf_len, iters);
      rhs_ns += time_batch(scan_rhs, buf, buf_len, iters);
    }}
    uint64_t c_post = run_canary_ns();
    printf("%u\\t%llu\\t%llu\\t%llu\\t%llu\\n", b,
           (unsigned long long)c_pre, (unsigned long long)c_post,
           (unsigned long long)lhs_ns, (unsigned long long)rhs_ns);
  }}

  /* Optional Linux perf_event_open hardware counter summary pass */
  popt_hw_sample_t hw_lhs, hw_rhs;
  popt_perf_start(&perf_ctx);
  time_batch(scan_lhs, buf, buf_len, iters);
  popt_perf_stop(&perf_ctx, &hw_lhs);
  popt_perf_start(&perf_ctx);
  time_batch(scan_rhs, buf, buf_len, iters);
  popt_perf_stop(&perf_ctx, &hw_rhs);
  if (hw_lhs.available && hw_rhs.available) {{
    printf("#HW\\tlhs_cyc=%llu\\tlhs_ins=%llu\\tlhs_brm=%llu\\tlhs_cm=%llu\\trhs_cyc=%llu\\trhs_ins=%llu\\trhs_brm=%llu\\trhs_cm=%llu\\tpin=%d\\n",
           (unsigned long long)hw_lhs.cycles, (unsigned long long)hw_lhs.instructions,
           (unsigned long long)hw_lhs.branch_misses, (unsigned long long)hw_lhs.cache_misses,
           (unsigned long long)hw_rhs.cycles, (unsigned long long)hw_rhs.instructions,
           (unsigned long long)hw_rhs.branch_misses, (unsigned long long)hw_rhs.cache_misses,
           perf_ctx.pinned_cpu);
  }}
  popt_perf_close(&perf_ctx);

  free(raw);
  return 0;
}}
"""


def _analyze_tsv(tsv: str, seed: int) -> dict:
    rows = []
    hw_counters: dict[str, int | float | str] | None = None
    for line in tsv.strip().splitlines()[1:]:
        if line.startswith("#HW\t"):
            kv = {}
            for tok in line.split("\t")[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = int(v)
            if "lhs_cyc" in kv and "rhs_cyc" in kv:
                lhs_ipc = round(kv["lhs_ins"] / kv["lhs_cyc"], 3) if kv["lhs_cyc"] > 0 else 0.0
                rhs_ipc = round(kv["rhs_ins"] / kv["rhs_cyc"], 3) if kv["rhs_cyc"] > 0 else 0.0
                hw_counters = {
                    "counter_source": "linux_perf_event_open",
                    "lhs_cycles": kv["lhs_cyc"],
                    "lhs_instructions": kv["lhs_ins"],
                    "lhs_branch_misses": kv["lhs_brm"],
                    "lhs_cache_misses": kv["lhs_cm"],
                    "lhs_ipc": lhs_ipc,
                    "rhs_cycles": kv["rhs_cyc"],
                    "rhs_instructions": kv["rhs_ins"],
                    "rhs_branch_misses": kv["rhs_brm"],
                    "rhs_cache_misses": kv["rhs_cm"],
                    "rhs_ipc": rhs_ipc,
                    "pinned_cpu": kv.get("pin", -1),
                }
            continue
        p = line.split("\t")
        if len(p) >= 5:
            rows.append(
                {
                    "c_pre": int(p[1]),
                    "c_post": int(p[2]),
                    "lhs_ns": int(p[3]),
                    "rhs_ns": int(p[4]),
                }
            )
    if not rows:
        return {"status": "INCONCLUSIVE", "drop_rate": 1.0, "kept_blocks": 0}
    valid_rows = [r for r in rows if r["lhs_ns"] > 0 and r["rhs_ns"] > 0 and r["c_pre"] > 0 and r["c_post"] > 0]
    if len(valid_rows) < 15:
        return {"status": "INCONCLUSIVE", "drop_rate": 1.0, "kept_blocks": len(valid_rows)}
    all_c = [r["c_pre"] for r in valid_rows] + [r["c_post"] for r in valid_rows]
    med = statistics.median(all_c)
    lo_c, hi_c = med * 0.85, med * 1.15
    kept = [r for r in valid_rows if lo_c <= r["c_pre"] <= hi_c and lo_c <= r["c_post"] <= hi_c]
    drop_rate = 1.0 - (len(kept) / len(rows))
    if drop_rate > 0.30 or len(kept) < 15:
        return {"status": "INCONCLUSIVE", "drop_rate": round(drop_rate, 4), "kept_blocks": len(kept)}

    logs = [math.log(r["lhs_ns"] / r["rhs_ns"]) for r in kept]
    n = len(logs)
    mean_log = sum(logs) / n
    rng = random.Random(seed)
    boots = sorted(sum(logs[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    pt = (math.exp(mean_log) - 1.0) * 100.0
    ci_lo = (math.exp(boots[50]) - 1.0) * 100.0
    ci_hi = (math.exp(boots[1950]) - 1.0) * 100.0
    status = "WIN" if (pt >= 3.0 and ci_lo >= 1.0) else "NO_WIN"
    res_dict = {
        "status": status,
        "speedup_pct": round(pt, 2),
        "ci95_lo_pct": round(ci_lo, 2),
        "ci95_hi_pct": round(ci_hi, 2),
        "drop_rate": round(drop_rate, 4),
        "kept_blocks": len(kept),
        "counter_source": hw_counters["counter_source"] if hw_counters else "monotonic_timer",
    }
    if hw_counters:
        res_dict["hw_counters"] = hw_counters
    return res_dict


def _render_scan_body(kind: str, fn_call: str, step_bytes: int) -> str:
    if kind == "first_pos":
        return (
            "  size_t pos = 0;\n"
            f"  while (pos + {step_bytes}U <= len) {{\n"
            f"    uint32_t r = {fn_call}(buf + pos);\n"
            f"    if (r < {step_bytes}U) {{\n"
            "      return pos + (size_t)r;\n"
            "    }\n"
            f"    pos += {step_bytes}U;\n"
            "  }\n"
            "  return pos;"
        )
    if kind in ("count_match", "match_mask"):
        return (
            "  size_t pos = 0;\n"
            "  size_t acc = 0;\n"
            f"  while (pos + {step_bytes}U <= len) {{\n"
            f"    acc += (size_t){fn_call}(buf + pos);\n"
            f"    pos += {step_bytes}U;\n"
            "  }\n"
            "  return acc;"
        )
    return (
        "  size_t pos = 0;\n"
        f"  while (pos + {step_bytes}U <= len) {{\n"
        f"    if ({fn_call}(buf + pos)) {{\n"
        "      return pos;\n"
        "    }\n"
        f"    pos += {step_bytes}U;\n"
        "  }\n"
        "  return pos;"
    )


def _sweep_expected_expr(kind: str, step_bytes: int) -> str:
    if kind == "first_pos":
        return "(size_t)hit_pos_override"
    if kind == "count_match":
        return "1U"
    if kind == "match_mask":
        return f"(size_t)(1ULL << ((size_t)hit_pos_override % {step_bytes}U))"
    return f"((size_t)hit_pos_override / {step_bytes}U) * {step_bytes}U"


def _check_kernel_length(length: int, step_bytes: int) -> None:
    if length < step_bytes:
        raise ValueError(f"benchmark length {length} is smaller than kernel width {step_bytes} (would execute 0 kernel iterations)")


def render_driver_c(
    *,
    lhs_expr: str,
    safe_byte: int,
    hit_byte: int,
    step_bytes: int,
    kind: str = "any_true",
    fill_hit_block: int = 0,
    length: int = 4096,
) -> str:
    _check_kernel_length(length, step_bytes)
    return DRIVER_TEMPLATE.format(
        length=int(length),
        lhs_expr=lhs_expr,
        safe_byte=safe_byte,
        hit_byte=hit_byte,
        step_bytes=step_bytes,
        fill_hit_block=fill_hit_block,
        scan_lhs_body=_render_scan_body(kind, "popt_lhs_pred", step_bytes),
        scan_rhs_body=_render_scan_body(kind, "popt_rhs_pred", step_bytes),
        sweep_expected_expr=_sweep_expected_expr(kind, step_bytes),
    )


def _kind_to_reduction(kind: str | None) -> str:
    return {
        "any_true": "any",
        "all_false": "any",
        "first_pos": "first",
        "count_match": "count",
        "match_mask": "mask",
    }.get(kind or "", "auto")


def _pick_probe_bytes(
    source: Path, fn_name: str, use_site: str, tc: Toolchain, width_bytes: int = 16, reduction: str = "auto"
) -> tuple[str, int, int, bool, bool]:
    from .g1_synth import extract_byte_truth_table

    kind, hit_set = extract_byte_truth_table(
        source, fn_name, use_site, tc, width_bytes=width_bytes, reduction=reduction
    )
    is_constant = (not hit_set) or (len(hit_set) == 256)
    safe = next((b for b in range(ord("a"), ord("z") + 1) if b not in hit_set), None)
    if safe is None:
        safe = next((b for b in range(256) if b not in hit_set), 0)
    hit = next(iter(sorted(hit_set)), safe)
    if kind == "all_false":
        # In all_false, `pred(p) == 1` when NO byte hits; swap so clean scans full buffer
        return kind, hit, safe, True, is_constant
    return kind, safe, hit, False, is_constant


def _compute_break_even_run(sweep_results: list[dict]) -> int | None:
    """Return the smallest tested run_len (bytes) where this and ALL longer tested runs are WIN."""
    ordered = sorted(sweep_results, key=lambda r: int(r["run_len"]))
    for i, row in enumerate(ordered):
        if row.get("status") == "WIN" and all(r.get("status") == "WIN" for r in ordered[i:]):
            return int(row["run_len"])
    return None


def confirm_bench_dir(
    out_dir: Path,
    tc: Toolchain,
    blocks: int = 35,
    lengths: list[int] | None = None,
    seed_base: int = 90001,
    confirm: bool = False,
    sweep_runs: list[int] | None = None,
) -> dict:
    if confirm and blocks < 31:
        raise ValueError("--confirm requires at least 31 blocks")
    if blocks < 15 or blocks > 500:
        raise ValueError(f"blocks must be in [15, 500], got {blocks}")
    lens = lengths or [4096]
    for length in lens:
        if length < 16 or length > (64 * 1024 * 1024):
            raise ValueError(f"benchmark length out of safe bounds [16, 64MiB]: {length}")
    norm_sweep: list[int] | None = None
    if sweep_runs is not None:
        norm_sweep = sorted(set(int(r) for r in sweep_runs))
        for rlen in norm_sweep:
            if rlen < 0 or rlen > (64 * 1024 * 1024):
                raise ValueError(f"sweep run length out of safe bounds [0, 64MiB]: {rlen}")

    out_resolved = out_dir.resolve()
    res_file = out_resolved / "result.json"
    if not res_file.is_file() or res_file.is_symlink():
        raise FileNotFoundError(f"regular result.json not found in {out_resolved}")
    result = json.loads(res_file.read_text(encoding="utf-8"))
    if result.get("schema") != "popt-result-v1":
        raise ValueError(f"unsupported result schema: {result.get('schema')!r}")
    raw_source = Path(result["source"])
    source = (raw_source if raw_source.is_absolute() else (out_resolved / raw_source)).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"source file not found: {source}")
    fn_name = validate_c_identifier(result["fn"], "fn")
    use_site = result["use_site"]
    lhs_expr = USE_SITE_EXPRESSIONS[use_site].format(fn=fn_name)
    step_bytes = int(result.get("n_bytes", 16))
    if step_bytes not in (16, 32, 64):
        step_bytes = 16
    for length in lens:
        _check_kernel_length(length, step_bytes)
    saved_reduction = _kind_to_reduction(result.get("semantics_kind"))
    kind, safe_byte, hit_byte, is_all_false, is_constant = _pick_probe_bytes(
        source, fn_name, use_site, tc, width_bytes=step_bytes, reduction=saved_reduction
    )
    if norm_sweep and is_constant:
        raise ValueError("--sweep-runs requires a non-constant predicate (cannot construct a single-hit transition)")
    records = []
    for idx, cand in enumerate(result.get("verified_candidates", [])):
        patch_raw = cand.get("patch_file")
        if not isinstance(patch_raw, str):
            continue
        patch_p = Path(patch_raw) if Path(patch_raw).is_absolute() else (out_resolved / patch_raw)
        if patch_p.is_symlink():
            raise ValueError(f"refusing symlink patch_file: {patch_p}")
        patch_resolved = patch_p.resolve()
        # Ensure patch_file stays strictly inside out_dir (prevent path traversal from tampered result.json).
        try:
            patch_resolved.relative_to(out_resolved)
        except ValueError as exc:
            raise ValueError(f"patch_file escapes out_dir: {patch_resolved}") from exc
        if not patch_resolved.is_file():
            continue
        with tempfile.TemporaryDirectory(prefix="popt-bench-") as tmp_str:
            tmp = Path(tmp_str)
            drv_c = tmp / "driver.c"
            drv_bin = tmp / "driver"
            drv_c.write_text(
                render_driver_c(
                    lhs_expr=lhs_expr,
                    safe_byte=safe_byte,
                    hit_byte=hit_byte,
                    step_bytes=step_bytes,
                    kind=kind,
                    fill_hit_block=1 if is_all_false else 0,
                ),
                encoding="utf-8",
            )
            perf_inc = tc.repo_root / "benchmarks"
            if not (perf_inc / "perf_linux.h").is_file():
                perf_inc = Path(__file__).resolve().parent / "data"
            cmd = (
                tc.clang_base_flags()
                + [
                    "-D_GNU_SOURCE",
                    f"-I{source.parent}",
                    f"-I{perf_inc}",
                    "-include",
                    str(source),
                    "-include",
                    str(patch_p),
                    str(drv_c),
                    "-o",
                    str(drv_bin),
                ]
            )
            subprocess.run(cmd, check=True, timeout=30)

            scenarios = []
            for s_idx, length in enumerate(lens):
                for pat_idx, (pat_name, pat_flag) in enumerate(
                    (("clean", None), ("mixed", "--mixed"), ("short_runs_1_16B", "--short-runs"))
                ):
                    seed = seed_base + idx * 100 + s_idx * 10 + pat_idx
                    run_cmd = [str(drv_bin), "--len", str(length), "--blocks", str(blocks), "--seed", str(seed)]
                    if pat_flag:
                        run_cmd.append(pat_flag)
                    out = subprocess.check_output(run_cmd, text=True, timeout=60)
                    stats = _analyze_tsv(out, seed=seed ^ 0x5A5A)
                    stats["len"] = length
                    stats["pattern"] = pat_name
                    scenarios.append(stats)

            sweep_results: list[dict] = []
            if norm_sweep:
                for sw_idx, run_len in enumerate(norm_sweep):
                    seed = seed_base + idx * 100 + 50 + sw_idx
                    sw_buf_len = max(run_len + step_bytes, step_bytes)
                    sw_cmd = [
                        str(drv_bin),
                        "--len",
                        str(sw_buf_len),
                        "--hit-pos",
                        str(run_len),
                        "--blocks",
                        str(blocks),
                        "--seed",
                        str(seed),
                    ]
                    out_sw = subprocess.check_output(sw_cmd, text=True, timeout=60)
                    st_sw = _analyze_tsv(out_sw, seed=seed ^ 0xA5A5)
                    st_sw["run_len"] = run_len
                    st_sw["pattern"] = f"hit_at_{run_len}B"
                    sweep_results.append(st_sw)

            raw_bdir = cand.get("bundle_dir")
            rel_bdir = (
                os.path.relpath(Path(raw_bdir).resolve(), out_resolved)
                if isinstance(raw_bdir, str) and Path(raw_bdir).is_absolute()
                else raw_bdir
            )
            rec = {
                "name": cand["name"],
                "bundle_dir": rel_bdir,
                "scenarios": scenarios,
            }
            if sweep_results:
                rec["sweep_results"] = sweep_results
                rec["break_even_run_bytes"] = _compute_break_even_run(sweep_results)
            records.append(rec)

    perf = {
        "schema": PERF_SCHEMA,
        "cpu": tc.cpu,
        "compiler": tc.clang.name,
        "source": os.path.relpath(source, out_resolved),
        "fn": fn_name,
        "use_site": use_site,
        "blocks": blocks,
        "candidates": records,
    }

    perf_path = out_resolved / "perf_record.json"
    if perf_path.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {perf_path}")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-perf-", dir=str(out_resolved))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(perf, indent=2) + "\n")
        os.replace(tmp_name, perf_path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return perf
