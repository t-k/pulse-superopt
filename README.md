# pulse-opt

**pulse-opt** is a formally verified, targeted superoptimizer built on top of [PulseEquiv](https://github.com/t-k/pulse-equiv) and [Proof-Guided Sanitizer](https://github.com/t-k/proof-guided-sanitizer).

It synthesizes faster or smaller implementations for hot 16-byte kernels and use-site fused predicates, verifies soundness with F*-extracted machine-checked LRAT proofs and `PEquiv.Footprint` alignment/memory-access gates, confirms real hardware speedups with statistical ABBA/BAAB benchmarking, and distributes reproducible source patches paired with solver-free replayable proof bundles (`pequiv-bundle-v1`).

## CLI Workflow

```sh
# 1. Verify pinned toolchain (LLVM 22, PulseEquiv, CaDiCaL, Z3)
make doctor

# 2. Inspect a kernel or check for Backend-Undo against a candidate
./bin/pulse-opt inspect benchmarks/spike/spike_kernels.h \
  --fn baseline_first_non_ascii16 --use-site ne16

# 3. Automatically synthesize, filter, and prove optimizations
./bin/pulse-opt suggest benchmarks/spike/spike_kernels.h \
  --fn baseline_first_non_ascii16 --use-site ne16 --out build/out_u1

# 4. Run independent hardware confirmation benchmarks (writes perf_record.json)
./bin/pulse-opt bench build/out_u1 --confirm

# 5. Replay a proof bundle in CI without any SAT solver
PATH=/usr/bin:/bin ./bin/pulse-opt replay \
  --bundle build/out_u1/bundle_00_swar_msb__any_swar
```

### PAL / Proof-Guided Optimization (`--evidence pal-derived`)

When a Proof-Guided Sanitizer v3 certificate (`pgs.cert.json`) certifies a constant read window or scalar preconditions (`Range`, `NonZero`, `KnownBits`), `pulse-opt` unlocks optimizations that standard `-O3` cannot legally emit:

```sh
./bin/pulse-opt suggest my_kernels.h --fn my_scalar_scan \
  --evidence pal-derived --pgs-cert build/kernels.cert.json --out build/out_pal
```

## Verification & Testing

```sh
make test   # doctor + PICT (3 models) + TLA+ TLC + bundle replay + Footprint + inspect + G1 suggest + PAL + precond proofs
make spike  # Pre-Phase 0 proof & M5 Max A/A + confirmation benchmark suite
```
