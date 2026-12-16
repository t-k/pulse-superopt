#include "spike_kernels.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile uint64_t g_sink = 0;

static inline uint64_t now_ns(void) {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

/* Fixed dependency-chain canary to distinguish Super vs Performance cores on M5 Max. */
__attribute__((noinline))
static uint64_t run_canary_ns(void) {
  uint64_t x = 0x9e3779b97f4a7c15ULL;
  uint64_t t0 = now_ns();
  for (uint32_t i = 0; i < 40000U; i++) {
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
  }
  uint64_t t1 = now_ns();
  g_sink ^= x;
  return t1 - t0;
}

/* Standard 16-byte driver loop generator: preserves static-inline expansion & constant hoisting. */
#define DEFINE_SCAN_DRIVER(NAME, PRED_FN)                                     \
  __attribute__((noinline))                                                   \
  static size_t NAME(const uint8_t *buf, size_t len) {                        \
    size_t pos = 0;                                                           \
    while (pos + 16U <= len) {                                                \
      if (PRED_FN(buf + pos)) {                                               \
        return pos;                                                           \
      }                                                                       \
      pos += 16U;                                                             \
    }                                                                         \
    return pos;                                                               \
  }

DEFINE_SCAN_DRIVER(scan_lhs_u1, lhs_any_non_ascii16)
DEFINE_SCAN_DRIVER(scan_rhs_u1, rhs_any_non_ascii16_swar)
DEFINE_SCAN_DRIVER(scan_lhs_s1, lhs_scalar_any_non_ascii16)
DEFINE_SCAN_DRIVER(scan_rhs_s1, rhs_any_non_ascii16_swar)
DEFINE_SCAN_DRIVER(scan_lhs_u2, lhs_any_zero_or_slash16)
DEFINE_SCAN_DRIVER(scan_rhs_u2, rhs_any_zero_or_slash16_umaxv)
DEFINE_SCAN_DRIVER(scan_lhs_u3, lhs_any_json_special16)
DEFINE_SCAN_DRIVER(scan_rhs_u3a, rhs_any_json_special16_umaxv)
DEFINE_SCAN_DRIVER(scan_rhs_u3b, rhs_any_json_special16_shrn)

/* Known slight regression (~3-5%) for benchmark sensitivity testing. */
static inline uint32_t lhs_u1_degraded(const uint8_t *p) {
  uint32_t r = lhs_any_non_ascii16(p);
  uint64_t extra = (uint64_t)p[0] * 3ULL + 1ULL;
  __asm__ volatile("" : "+r"(extra));
  return r | (uint32_t)(extra == 0ULL);
}
DEFINE_SCAN_DRIVER(scan_rhs_sens, lhs_u1_degraded)

typedef size_t (*scan_fn_t)(const uint8_t *, size_t);

static uint64_t xorshift64(uint64_t *state) {
  uint64_t x = *state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *state = x;
  return x;
}

static void fill_buffer(uint8_t *buf, size_t len, const char *case_name,
                        const char *pattern, uint64_t *rng) {
  /* Fill with safe printable ASCII that does not trigger any predicate. */
  for (size_t i = 0; i < len; i++) {
    uint8_t b = (uint8_t)('a' + (xorshift64(rng) % 26U));
    buf[i] = b;
  }
  if (strcmp(pattern, "mixed") == 0 && len >= 32U) {
    /* Place a trigger byte around 65%-85% of the buffer to test non-trivial early exit. */
    size_t hit_pos = (len * 65U) / 100U + (size_t)(xorshift64(rng) % ((len * 20U) / 100U + 1U));
    if (hit_pos >= len) hit_pos = len - 1U;
    if (strcmp(case_name, "u2") == 0) {
      buf[hit_pos] = '/';
    } else if (strcmp(case_name, "u3a") == 0 || strcmp(case_name, "u3b") == 0) {
      buf[hit_pos] = '"';
    } else {
      buf[hit_pos] = 0xC3U;
    }
  }
}

static uint64_t time_batch(scan_fn_t fn, const uint8_t *buf, size_t len,
                           uint32_t iters, size_t *bytes_scanned) {
  uint64_t acc = 0;
  uint64_t t0 = now_ns();
  for (uint32_t i = 0; i < iters; i++) {
    acc += fn(buf, len);
  }
  uint64_t t1 = now_ns();
  g_sink ^= acc;
  *bytes_scanned = (size_t)acc;
  return t1 - t0;
}

int main(int argc, char **argv) {
  const char *case_name = "u1";
  const char *pattern = "clean";
  size_t buf_len = 4096U;
  uint32_t blocks = 35U;
  uint64_t seed = 12345ULL;
  int aa_mode = 0;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
      case_name = argv[++i];
    } else if (strcmp(argv[i], "--pattern") == 0 && i + 1 < argc) {
      pattern = argv[++i];
    } else if (strcmp(argv[i], "--len") == 0 && i + 1 < argc) {
      buf_len = (size_t)strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) {
      blocks = (uint32_t)strtoul(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      seed = strtoull(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--aa") == 0) {
      aa_mode = 1;
    }
  }

  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

  scan_fn_t lhs_fn = NULL;
  scan_fn_t rhs_fn = NULL;
  if (strcmp(case_name, "u1") == 0) {
    lhs_fn = scan_lhs_u1;
    rhs_fn = scan_rhs_u1;
  } else if (strcmp(case_name, "s1") == 0) {
    lhs_fn = scan_lhs_s1;
    rhs_fn = scan_rhs_s1;
  } else if (strcmp(case_name, "u2") == 0) {
    lhs_fn = scan_lhs_u2;
    rhs_fn = scan_rhs_u2;
  } else if (strcmp(case_name, "u3a") == 0) {
    lhs_fn = scan_lhs_u3;
    rhs_fn = scan_rhs_u3a;
  } else if (strcmp(case_name, "u3b") == 0) {
    lhs_fn = scan_lhs_u3;
    rhs_fn = scan_rhs_u3b;
  } else if (strcmp(case_name, "sens") == 0) {
    lhs_fn = scan_lhs_u1;
    rhs_fn = scan_rhs_sens;
  } else {
    fprintf(stderr, "unknown case: %s\n", case_name);
    return 2;
  }
  if (aa_mode) {
    rhs_fn = lhs_fn;
  }

  /* Allocate buffer with 16-byte alignment, then test at unaligned offset +1 to reflect real callers. */
  uint8_t *raw = (uint8_t *)malloc(buf_len + 64U);
  if (!raw) return 3;
  uint8_t *buf = raw + 1U;

  uint64_t rng = seed ? seed : 1ULL;
  fill_buffer(buf, buf_len, case_name, pattern, &rng);

  /* Correctness sanity check before timing. */
  size_t l_chk = lhs_fn(buf, buf_len);
  size_t r_chk = rhs_fn(buf, buf_len);
  if (l_chk != r_chk) {
    fprintf(stderr, "MISMATCH: lhs=%zu rhs=%zu\n", l_chk, r_chk);
    free(raw);
    return 4;
  }

  /* Scale iterations so each sub-measurement takes ~250-500us. */
  uint32_t iters = (uint32_t)(2097152ULL / (buf_len > 0 ? buf_len : 1U));
  if (iters < 4U) iters = 4U;

  /* Warmup (~20ms) so macOS finishes core promotion / DVFS ramp before timed blocks. */
  size_t dummy = 0;
  uint64_t w_start = now_ns();
  while (now_ns() - w_start < 25000000ULL) {
    time_batch(lhs_fn, buf, buf_len, iters, &dummy);
    time_batch(rhs_fn, buf, buf_len, iters, &dummy);
  }

  printf("block\torder\tcanary_pre_ns\tcanary_post_ns\tlhs_ns\trhs_ns\tbytes\n");
  for (uint32_t b = 0; b < blocks; b++) {
    int abba = (int)(xorshift64(&rng) & 1ULL);
    uint64_t c_pre = run_canary_ns();
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    uint64_t lhs_ns = 0, rhs_ns = 0;
    if (abba) {
      lhs_ns += time_batch(lhs_fn, buf, buf_len, iters, &b1);
      rhs_ns += time_batch(rhs_fn, buf, buf_len, iters, &b2);
      rhs_ns += time_batch(rhs_fn, buf, buf_len, iters, &b3);
      lhs_ns += time_batch(lhs_fn, buf, buf_len, iters, &b4);
    } else {
      rhs_ns += time_batch(rhs_fn, buf, buf_len, iters, &b1);
      lhs_ns += time_batch(lhs_fn, buf, buf_len, iters, &b2);
      lhs_ns += time_batch(lhs_fn, buf, buf_len, iters, &b3);
      rhs_ns += time_batch(rhs_fn, buf, buf_len, iters, &b4);
    }
    uint64_t c_post = run_canary_ns();
    size_t total_bytes = (b1 + b4) > 0 ? (b1 + b4) : (buf_len * iters * 2U);
    printf("%u\t%s\t%llu\t%llu\t%llu\t%llu\t%zu\n",
           b, abba ? "ABBA" : "BAAB",
           (unsigned long long)c_pre, (unsigned long long)c_post,
           (unsigned long long)lhs_ns, (unsigned long long)rhs_ns,
           total_bytes);
  }

  free(raw);
  return 0;
}
