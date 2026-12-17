# Head-to-Head vs Strong Hand-Written Baselines (Apple M5 Max)

Scalar `-O3` benchmarks measure how far `pulse-superopt` can lift portable scalar code with F\* LRAT proofs, **not** whether it beats hand-tuned production libraries. This directory benchmarks `pulse-superopt`'s F\* LRAT-verified kernels directly against **strong hand-written baselines** — including **wins, ties, and losses** — so the real performance envelope and remaining engineering gaps are completely transparent.

## Measured Results (Apple M5 Max, 25 ABBA/BAAB blocks, 95% bootstrap CI)

Values `> 1.00x` mean `pulse-superopt` is faster; values `< 1.00x` mean the hand-written baseline is faster.

| Workload | Strong Baseline | `pulse-superopt` (F\* LRAT) | Ratio vs Strong Baseline (95% CI) | Verdict | Why |
|---|---|---|---:|---|---|
| **Rust `memchr2` (32B)** | `memchr = 2.7.4` (hand-written NEON) | 16B NEON `multi_cmp_or__first_pos` | **1.17x** (`+16.7%`, `[1.17x, 1.17x]`) | **WIN** | Avoids 64B dispatch overhead on short tokens |
| **Rust `memchr3` (32B)** | `memchr = 2.7.4` (hand-written NEON) | 16B NEON `multi_cmp_or__first_pos` | **1.19x** (`+19.2%`, `[1.17x, 1.19x]`) | **WIN** | Same short-input advantage |
| **Rust `memchr2` (64B)** | `memchr = 2.7.4` (hand-written NEON) | 16B NEON | **0.99x** (`-1.3%`, `[0.99x, 0.99x]`) | **LOSS** | Near-parity at 64B |
| **Rust `memchr3` (64B)** | `memchr = 2.7.4` (hand-written NEON) | 16B NEON | **1.11x** (`+10.5%`, `[1.00x, 1.11x]`) | **TIE** | Parity to slight edge |
| **Rust `memchr2` (4096B)** | `memchr = 2.7.4` (4x16B unrolled NEON) | 16B NEON loop | **0.76x** (`-23.7%`, `[0.75x, 0.76x]`) | **LOSS** | 64B (4x16B) unrolling wins on long buffers |
| **Rust `memchr3` (4096B)** | `memchr = 2.7.4` (4x16B unrolled NEON) | 16B NEON loop | **0.88x** (`-11.9%`, `[0.86x, 0.88x]`) | **LOSS** | Reaches 88% of hand-tuned 64B unrolled NEON |
| **`llama.cpp` Q4_0 unpack** | Upstream ARM64 NEON (`vsubq_s8`) | NEON `dequant_q4_0_i8x32` | **1.06x** (`+6.5%`, `[0.99x, 1.16x]`) | **TIE** | **Full parity with hand-written NEON** + F\* proof |
| **`llama.cpp` Q8_0 dot** | Upstream ARMv8.2 `vdotq_s32` (32B/iter) | 4-elem NEON widening (`dot_q8_0_i8x4`) | **0.15x** (`-85.4%`, `[0.14x, 0.15x]`) | **LOSS** | `PulseEquiv v0.8.0` lacks `llvm.aarch64.neon.sdot` |
| **CRC32C (4096B)** | Hand-written 64-bit HW `__crc32cd` | 32-bit HW `__crc32cw` | **0.55x** (`-45.4%`, `[0.47x, 0.57x]`) | **LOSS** | 32-bit vs 64-bit HW throughput (parity vs 32-bit `__crc32cw`) |
| **UTF-8 ASCII (32B)** | `simdutf`-style 64B NEON (falls back <64B) | 16B SWAR | **6.60x** (`+560.4%`, `[6.43x, 6.96x]`) | **WIN** | Short-string fast path |
| **UTF-8 ASCII (4096B)** | `simdutf`-style 64B 4x16B NEON | 16B SWAR | **0.60x** (`-39.9%`, `[0.60x, 0.60x]`) | **LOSS** | 4x16B unrolling + deferred `vmaxvq_u8` |
| **Base64 (64B / 4096B)** | `simdutf`-style 64B 4x16B `vqtbl1q_u8` | 16B NEON 2-nibble `vqtbl1q_u8` | **0.90x / 0.84x** | **LOSS** | Per-16B `vmaxvq_u8` vs 64B deferred reduction |

## Key Takeaways & Next Engineering Targets

1. **Where `pulse-superopt` already matches or beats strong hand-written baselines**: short-to-medium inputs (`32B` `memchr2`/`3` +16.7%–+19.2% over `memchr 2.7.4`, `32B` UTF-8 ASCII), `llama.cpp` Q4_0 nibble unpack (full parity with hand-written NEON), and `simdjson` 32B clean-block check (+44.14%).
2. **Concrete gaps exposed by strong baselines**:
   - **64B (4x16B) loop unrolling + deferred reduction** for long-buffer `memchr`, UTF-8, and Base64 scans.
   - **ARMv8.2 `sdot` (`llvm.aarch64.neon.sdot`)** support in `PulseEquiv` to close the Q8_0 dot-product gap against `llama.cpp`.
   - **64-bit `__crc32cd` + 3-way pipelined CRC32C** proofs to match production CRC32C libraries.

## Reproduction

```sh
# 1. Rust memchr 2.7.4 head-to-head
cargo run --release --manifest-path benchmarks/strong_baselines/rust_memchr_bench/Cargo.toml

# 2. C strong baselines (llama.cpp NEON & SDOT, simdutf-style 64B NEON, HW 64-bit CRC32C)
python3 benchmarks/strong_baselines/run_c_strong_baselines.py
```
