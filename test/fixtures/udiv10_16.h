#ifndef PULSE_OPT_TEST_UDIV10_16_H
#define PULSE_OPT_TEST_UDIV10_16_H

#include <stdint.h>

/* Reference division by 10 on uint32_t (restricted to 16-bit input or full 32-bit). */
static inline uint32_t udiv10_ref(uint32_t x) {
  return x / 10U;
}

/* Strength-reduced magic multiply-shift: LLVM -O3 lowers udiv10_ref to identical machine code. */
static inline uint32_t udiv10_magic(uint32_t x) {
  return (uint32_t)(((uint64_t)x * 0xCCCCCCCDULL) >> 35);
}

#endif
