# Compute Kernel Challenge (Track 2 — Scalar `-O3` Lifting)

> **Scope note**: This table compares **portable scalar C (`-O3`)** against F\*-extracted LRAT-verified (`PulseEquiv v0.8.0`, solver-free replay) SIMD / SWAR / hardware-intrinsic replacements — measuring automatic lifting from scalar code, **not** speedups over hand-tuned production libraries. For direct head-to-head comparisons against **strong hand-written baselines** (`llama.cpp` NEON & ARMv8.2 `sdot`, 64-bit HW `__crc32cd`, Rust `memchr 2.7.4`, and `simdutf`-style 64B NEON), see [`benchmarks/strong_baselines/README.md`](../strong_baselines/README.md).

## Measured Results vs Scalar `-O3` (Apple M5 Max, LLVM 22.1.8 `-O3`)

| Kernel | Domain | F\* LRAT + Replay | Instructions (LHS -> RHS) | vs Scalar `-O3` (95% CI) | Verdict |
|---|---|---|---:|---:|---|
| **`crc32c_u32`** (Castagnoli `0x82F63B78`, vs 1-bit scalar loop; vs 64-bit HW `__crc32cd` is 0.55x) | CRC | `Equal (checked+replayed)` | **106 -> 2** (-98.1%) | **21.15x** (`+2015.1%`, `[21.06x, 21.31x]`) | **WIN** |
| **`dot_q8_0_i8x4`** (`llama.cpp` Q8_0 SDOT lane) | Quant | `Equal (checked+replayed)` | **7 -> 5** (-28.6%) | **3.27x** (`+226.8%`, `[3.26x, 3.28x]`) | **WIN** |
| **`bitunpack_4bit_16`** (8B -> 16B 4-bit unpack) | Bitpack | `Equal (checked+replayed)` | **41 -> 8** (-80.5%) | **2.69x** (`+168.7%`, `[2.68x, 2.69x]`) | **WIN** |
| **`varint_len_u32`** (LEB128 encoded length) | Varint | `Equal (checked+replayed)` | **11 -> 10** (-9.1%) | **2.51x** (`+150.5%`, `[2.50x, 2.51x]`) | **WIN** |
| **`unpack_q4_k_scales`** (`llama.cpp` Q4_K 6-bit scales) | Quant | `Equal (checked+replayed)` | **42 -> 16** (-61.9%) | **1.53x** (`+53.2%`, `[1.53x, 1.54x]`) | **WIN** |
| **`dequant_q4_0_i8x32`** (`llama.cpp` Q4_0 nibble unpack) | Quant | `Equal (checked+replayed)` | 8 -> 8 | **1.34x** (`+34.0%`, `[1.33x, 1.34x]`) | **WIN** |
| `delta_decode_u32x4` (4-lane prefix sum) | Delta | `Equal (checked+replayed)` | 8 -> 8 | 1.00x (`+0.2%`, `[1.00x, 1.01x]`) | TIE |
| `xxh32_avalanche` (xxHash32 finalizer) | Hash | `Equal (checked+replayed)` | 10 -> 10 | 1.00x (`+0.1%`, `[1.00x, 1.01x]`) | TIE |
| `chacha20_qr` (ChaCha20 Quarter Round) | Crypto | `Equal (checked+replayed)` | 17 -> 17 | 1.00x (`-0.5%`, `[1.00x, 1.00x]`) | TIE |
| `siphash_round` (SipHash SipRound) | Crypto | `Equal (checked+replayed)` | 15 -> 15 | 1.00x (`-0.2%`, `[1.00x, 1.00x]`) | TIE |

> **Honest TIE reporting**: On `delta_decode_u32x4`, `xxh32_avalanche`, `chacha20_qr`, and `siphash_round`, LLVM 22 `-O3` already lowers both the scalar reference and the rewritten C form to identical or equivalent instruction schedules on Apple M5 Max. `pulse-superopt` still proves F\* LRAT equivalence across all inputs and reports `TIE` instead of claiming spurious wins.

## Reproduction

```sh
python3 benchmarks/compute_challenge/run_compute_bench.py
```

Raw JSON output is saved to `benchmarks/compute_challenge/results_m5max.json`.
