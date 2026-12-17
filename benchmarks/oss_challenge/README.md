# External OSS Benchmark Challenge (`cJSON`, `picohttpparser`, `simdjson`)

This directory contains minimal, self-contained, visually audited extractions of hot byte-scanning kernels from three widely used C/C++ OSS projects, verified with `pulse-superopt` (`v0.6.1`) F* LRAT equivalence proofs and benchmarked on Apple M5 Max (`clang -O3 -mcpu=apple-m5`, ABBA/BAAB 35 blocks, canary-gated, 2000-resample bootstrap 95% CI).

## Pinned Upstream Sources

| Project | License | Pinned Commit | Extracted Hot Kernel |
| --- | --- | --- | --- |
| `DaveGamble/cJSON` | MIT | `6d9f2443ab071f86e5d9b43025a40929ec41c46c` | `cJSON.c` (`print_string_ptr` L982-1004: `c < 32 \|\| c == '"' \|\| c == '\\'`) |
| `h2o/picohttpparser` | MIT | `dd573d8fa9264c646a400e96ce9f07dea6f156e4` | `picohttpparser.c` (`get_token_to_eol` L142-187, `ADVANCE_TOKEN` L79-102) |
| `simdjson/simdjson` | Apache-2.0 | `f46c7b0dfd6dc76c6acbd40d6523c93d72808757` | `arm64/stringparsing_defs.h` L31-47 + `arm64/simd.h` L494-512 (32B NEON `backslash_and_quote`), `internal/jsoncharutils_tables.h` L14-20 (structural+WS mask) |
| `ibireme/yyjson` | MIT | `2dce74719cd868d399e7df301448a611e81cdae2` | `src/yyjson.c` (`hex_conv_table[256]` L1039-1072: `[0-9A-Fa-f] -> 0..15`, else `0xF0`) |

## Results (Apple M5 Max, `apple-m5`, `clang -O3`)

### 1. Direct `pulse-opt suggest` + `pulse-opt bench --confirm --sweep-runs`

| Target Kernel | Best F* LRAT Winner | Code Size | Clean 4096B Speedup (95% CI) | Mixed 4096B Speedup | Break-Even Run |
| --- | --- | --- | --- | --- | --- |
| `cjson_needs_escape16` (`cJSON`) | `multi_cmp_or__any_shrn` | `532 B -> 52 B` (**-90.2%**) | **+893.18%** (`[+844.08%, +962.78%]`, 9.93x) | **+754.52%** (8.55x) | `>= 8 B` (`+150.4%` at 8B) |
| `phr_eol_ctl16` (`picohttpparser`) | `two_nibble_lut__any_umaxv` | `716 B -> 60 B` (**-91.6%**) | **+476.19%** (`[+474.95%, +478.41%]`, 5.76x) | **+319.91%** (4.20x) | `>= 8 B` (`+125.1%` at 8B) |
| `phr_advance_token_stop16` (`picohttpparser`) | `multi_cmp_or__any_umaxv` | `332 B -> 40 B` (**-88.0%**) | **+735.14%** (`[+680.78%, +813.30%]`, 8.35x) | **+628.35%** (7.28x) | `>= 8 B` (`+106.5%` at 8B) |
| `simdjson_scalar_bs_or_quote32` (32B spec) | `neon32_multi__any_umaxv` | `652 B -> 56 B` (**-91.4%**) | **+915.59%** (`[+814.51%, +1073.65%]`, 10.16x) | **+741.54%** (8.42x) | `>= 8 B` (`+100.2%` at 8B) |

### 2. Head-to-Head vs Upstream Hand-Tuned Paths (`run_head_to_head.py`)

| Upstream Hand-Tuned Path (Exact Comparison Scope) | `pulse-superopt` F* LRAT Path | Clean 4096B Speedup (95% CI) | Short-String Hit Speedup |
| --- | --- | --- | --- |
| `simdjson` 32B clean-block check (`vpaddq_u8` bitmask, 20 insns / 80 B; excludes upstream copy + separate masks) | `neon32_multi__any_umaxv` (14 insns / 56 B, **-30%**) | **+44.14%** (`[+43.94%, +44.33%]`, 1.44x) | `+22.74%` at 32B, `+23.24%` at 64B, `+42.87%` at 256B |
| `picohttpparser` actual 8x-unrolled ARM64 scalar loop (`get_token_to_eol`) | `multi_cmp_or__any_umaxv` + scalar tail | **+393.16%** (`[+392.58%, +393.88%]`, 4.93x) | **`+71.39%` at 16B**, `+195.02%` at 32B, `+282.94%` at 64B |

> **Fairness note on `simdjson`**: `simdjson`'s `to_bitmask()` computes a 64-bit bitmask that directly yields the exact match index via `ctz` on hit, whereas `pulse-superopt`'s `vmaxvq_u8` fast path detects clean 32-byte blocks without bitmask packing and defers index extraction to the cold hit path. For clean runs (`>= 32 B`), avoiding the 4-instruction `vpaddq_u8` chain yields +23% to +44% higher throughput with 30% smaller code, and with `PulseEquiv v0.7.0` (`@llvm.aarch64.neon.addp.*` support) `pulse-superopt` directly proves `simdjson_arm64_bs_or_quote32` (`vpaddq_u8`) equivalent to `neon32_multi__any_umaxv` (`vmaxvq_u8`) via F\* LRAT (`Equal (checked+replayed)`).

### 3. Round 2 — `v0.7.0` Reductions (`count` / `first` / `mask`) & Piecewise-Affine Transforms (`oss_kernels_v07.h`)

All benchmarks below ran on Apple M5 Max (`clang -O3 -mcpu=apple-m5`, ABBA/BAAB 35 blocks, **0.0% drop rate**, 2000-resample bootstrap 95% CI), F\* LRAT `Equal (checked+replayed)`:

| Target Kernel | Reduction / Mode | Best F\* LRAT Winner | Code Size | 4096B Clean Speedup (95% CI) | Mixed / Short-Hit |
| --- | --- | --- | --- | --- | --- |
| `cjson_count_escapes32` (`cJSON`) | `--reduction count --bytes 32` | `neon32_multi__count_addv` | `1194 B -> 80 B` (**-93.3%**) | **+957.87%** (`[+956.26%, +959.29%]`, 10.58x) | **+845.03%** mixed (9.45x) |
| `cjson_first_escape16` (`cJSON`) | `--reduction first --bytes 16` | `multi_cmp_or__first_pos` | `1020 B -> 56 B` (**-94.5%**) | **+1446.59%** (`[+1417.87%, +1476.21%]`, 15.47x) | Break-even **`>= 0 B`** (`+35.3%` at 0B, `+152.0%` at 4B) |
| `simdjson_structural_ws_mask16` (`simdjson`) | `--reduction mask --bytes 16` | `two_nibble_lut__match_mask_shrn` | `1128 B -> 88 B` (**-92.2%**) | **+569.83%** (`[+540.44%, +603.52%]`, 6.70x) | **+666.79%** mixed (7.67x) |
| `yyjson_hex_conv16` (`yyjson`) | `suggest-transform --bytes 16` | `neon16_piecewise_affine_default` | `205 B -> 96 B` (**-53.2%** + eliminates 256B LUT) | **+300.80%** (`[+300.04%, +301.43%]`, 4.01x) | Table-free branchless NEON `vbslq_u8` |

### 4. AMD Ryzen 9 9950X (`znver5`, AVX-512) Native Confirmation (`run_zen5_bench.py`)

Cross-synthesized and F\* LRAT proved with `--cpu znver5`, then natively benchmarked on **AMD Ryzen 9 9950X** (`Ubuntu clang 21.1.8 -O3 -march=znver5`, ABBA/BAAB 35 blocks, **0.0% drop rate**, 2000-resample bootstrap 95% CI):

| Target Kernel | Mode / Reduction | Best F\* LRAT Winner | Instructions / Code Size | 4096B Clean Speedup (95% CI) | Status |
| --- | --- | --- | --- | --- | --- |
| `cjson_count_escapes32` (`cJSON`) | `--reduction count --bytes 32` | `avx512_ymm32__avx512_count_popcnt` (`avx512=6`) | `301 -> 13` / `801 B -> 62 B` (**-92.3%**) | **+1006.68%** (`[+998.41%, +1013.52%]`, 11.07x) | `WIN` |
| `cjson_first_escape16` (`cJSON`) | `--reduction first --bytes 16` | `x86_avx512_multi_mask__avx512_first_pos` (`avx512=6`) | `244 -> 13` / `893 B -> 62 B` (**-93.1%**) | **+686.51%** (`[+675.56%, +703.53%]`, 7.87x) | `WIN` |
| `yyjson_hex_conv16` (`yyjson`) | `suggest-transform --bytes 16` | `avx512_xmm16_piecewise_affine_default` (`avx512=6`) | `53 -> 17` / `187 B -> 107 B` (**-42.8%**) | **+373.60%** (`[+365.74%, +380.38%]`, 4.74x) | `WIN` |
| `stateful_xor16` (`v0.8.0`) | `suggest-stateful --bytes 16` | AVX-512 / XMM `stateful_xor16` (`vpxord` + 16B reduce) | Scalar loop -> vectorized XOR | **+327.78%** (`[+323.65%, +332.76%]`, 4.28x) | `WIN` |

## Reproduce

```bash
# 1. Synthesize & F* LRAT prove
pulse-opt suggest benchmarks/oss_challenge/oss_kernels.h --fn cjson_needs_escape16 --use-site ne0 --evidence user-asserted --out /tmp/cjson_16 --force
pulse-opt suggest benchmarks/oss_challenge/oss_kernels.h --fn phr_eol_ctl16 --use-site ne0 --evidence user-asserted --out /tmp/phr_eol16 --force
pulse-opt suggest benchmarks/oss_challenge/oss_kernels.h --fn simdjson_scalar_bs_or_quote32 --use-site ne0 --bytes 32 --evidence user-asserted --out /tmp/simdjson_32 --force

# 2. Run ABBA/BAAB confirmation + break-even sweep
pulse-opt bench /tmp/cjson_16 --confirm --blocks 35 --len 4096 --sweep-runs 0,8,16,32,64,256,4096

# 3. Run head-to-head comparison vs simdjson hand-written NEON & picohttpparser 8x scalar
python3 benchmarks/oss_challenge/run_head_to_head.py
```
