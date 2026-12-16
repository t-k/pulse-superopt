# pulse-opt

**pulse-opt** is a formally verified, targeted superoptimizer built on top of [PulseEquiv](https://github.com/t-k/pulse-equiv) and [Proof-Guided Sanitizer](https://github.com/t-k/proof-guided-sanitizer).

It searches for faster or smaller implementations of hot kernels and use-site fused expressions, verifies soundness with F*-extracted machine-checked LRAT proofs, and distributes reproducible source patches paired with replayable proof bundles.

## Status

Currently in **Pre-Phase 0 / Phase 0** (toolchain pinning, LLVM 22 + PulseEquiv compatibility verification, statistical A/A benchmarking harness, and initial byte-classification synthesizer).

## Quick Check

```sh
make doctor
make spike
```
