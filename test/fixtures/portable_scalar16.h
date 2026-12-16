#ifndef PULSE_OPT_PORTABLE_SCALAR16_H
#define PULSE_OPT_PORTABLE_SCALAR16_H

#include <stdint.h>

/* Portable scalar 16-byte ASCII check (no arch-specific headers). */
static inline uint32_t portable_any_non_ascii16(const uint8_t *p) {
  for (uint32_t i = 0; i < 16U; i++) {
    if (p[i] >= 0x80U) return 1U;
  }
  return 0U;
}

/* Portable scalar 16-byte JSON special byte check (< 0x20, '"', '\\'). */
static inline uint32_t portable_any_json_special16(const uint8_t *p) {
  for (uint32_t i = 0; i < 16U; i++) {
    uint8_t b = p[i];
    if (b < 0x20U || b == 0x22U || b == 0x5CU) return 1U;
  }
  return 0U;
}

#endif
