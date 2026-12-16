/* Portable monotonic timer & Linux perf_event_open hardware counter helper for pulse-opt.
 *
 * Targets:
 * - Linux x86-64 (AMD Ryzen 9950X / Zen 5) & ARM64: SYS_perf_event_open group
 *   (cycles, instructions, branch-misses, cache-misses) + optional sched_setaffinity CPU pinning.
 * - macOS (Apple Silicon): CLOCK_UPTIME_RAW high-resolution monotonic timer (graceful fallback).
 */
#ifndef PULSE_OPT_PERF_LINUX_H
#define PULSE_OPT_PERF_LINUX_H

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <errno.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

static inline uint64_t popt_now_ns(void) {
#if defined(__APPLE__)
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
  struct timespec ts;
#if defined(CLOCK_MONOTONIC_RAW)
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
  clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

typedef struct {
  int available;
  uint64_t cycles;
  uint64_t instructions;
  uint64_t branch_misses;
  uint64_t cache_misses;
  uint64_t time_enabled;
  uint64_t time_running;
} popt_hw_sample_t;

typedef struct {
  int fd_cycles;
  int fd_insns;
  int fd_brmiss;
  int fd_cmiss;
  int available;
  int started_ok;
  int pinned_cpu;
  uint64_t base_enabled;
  uint64_t base_running;
} popt_perf_ctx_t;

static inline void popt_perf_pin_from_env(popt_perf_ctx_t *ctx) {
  ctx->pinned_cpu = -1;
#if defined(__linux__)
  const char *env = getenv("POPT_PIN_CPU");
  if (!env || !env[0]) {
    return;
  }
  char *end = NULL;
  long cpu = strtol(env, &end, 10);
  if (end == env || *end != '\0' || cpu < 0 || cpu >= CPU_SETSIZE) {
    return;
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET((int)cpu, &set);
  if (sched_setaffinity(0, sizeof(set), &set) == 0) {
    ctx->pinned_cpu = (int)cpu;
  }
#else
  (void)ctx;
#endif
}

#if defined(__linux__)
typedef struct {
  uint64_t nr;
  uint64_t time_enabled;
  uint64_t time_running;
  uint64_t values[4];
} _popt_perf_group_read_t;

static inline int _popt_perf_open_one(uint64_t config, int group_fd) {
  struct perf_event_attr pe;
  memset(&pe, 0, sizeof(pe));
  pe.type = PERF_TYPE_HARDWARE;
  pe.size = sizeof(struct perf_event_attr);
  pe.config = config;
  pe.disabled = (group_fd == -1) ? 1 : 0;
  pe.exclude_kernel = 1;
  pe.exclude_hv = 1;
  pe.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
  return (int)syscall(SYS_perf_event_open, &pe, 0, -1, group_fd, 0);
}
#endif

static inline void popt_perf_init(popt_perf_ctx_t *ctx) {
  memset(ctx, 0, sizeof(*ctx));
  ctx->fd_cycles = -1;
  ctx->fd_insns = -1;
  ctx->fd_brmiss = -1;
  ctx->fd_cmiss = -1;
  ctx->available = 0;
  ctx->started_ok = 0;
  popt_perf_pin_from_env(ctx);
#if defined(__linux__)
  ctx->fd_cycles = _popt_perf_open_one(PERF_COUNT_HW_CPU_CYCLES, -1);
  if (ctx->fd_cycles < 0) {
    return;
  }
  ctx->fd_insns = _popt_perf_open_one(PERF_COUNT_HW_INSTRUCTIONS, ctx->fd_cycles);
  ctx->fd_brmiss = _popt_perf_open_one(PERF_COUNT_HW_BRANCH_MISSES, ctx->fd_cycles);
  ctx->fd_cmiss = _popt_perf_open_one(PERF_COUNT_HW_CACHE_MISSES, ctx->fd_cycles);
  if (ctx->fd_insns < 0 || ctx->fd_brmiss < 0 || ctx->fd_cmiss < 0) {
    if (ctx->fd_cmiss >= 0) close(ctx->fd_cmiss);
    if (ctx->fd_brmiss >= 0) close(ctx->fd_brmiss);
    if (ctx->fd_insns >= 0) close(ctx->fd_insns);
    close(ctx->fd_cycles);
    ctx->fd_cycles = ctx->fd_insns = ctx->fd_brmiss = ctx->fd_cmiss = -1;
    return;
  }
  ctx->available = 1;
#endif
}

static inline void popt_perf_start(popt_perf_ctx_t *ctx) {
  ctx->started_ok = 0;
  ctx->base_enabled = 0;
  ctx->base_running = 0;
#if defined(__linux__)
  if (!ctx->available) return;
  if (ioctl(ctx->fd_cycles, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP) != 0) return;
  if (ioctl(ctx->fd_cycles, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP) != 0) return;
  /* Capture baseline cumulative time_enabled/time_running before this interval */
  _popt_perf_group_read_t base;
  if (read(ctx->fd_cycles, &base, sizeof(base)) != (ssize_t)sizeof(base) || base.nr != 4) {
    return;
  }
  ctx->base_enabled = base.time_enabled;
  ctx->base_running = base.time_running;
  if (ioctl(ctx->fd_cycles, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) != 0) return;
  ctx->started_ok = 1;
#else
  (void)ctx;
#endif
}

static inline void popt_perf_stop(popt_perf_ctx_t *ctx, popt_hw_sample_t *out) {
  memset(out, 0, sizeof(*out));
#if defined(__linux__)
  if (!ctx->available || !ctx->started_ok) return;
  ctx->started_ok = 0;
  if (ioctl(ctx->fd_cycles, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP) != 0) return;
  _popt_perf_group_read_t grp;
  ssize_t n = read(ctx->fd_cycles, &grp, sizeof(grp));
  if (n != (ssize_t)sizeof(grp) || grp.nr != 4) {
    return;
  }
  if (grp.time_enabled < ctx->base_enabled || grp.time_running < ctx->base_running) {
    return;
  }
  uint64_t dt_enabled = grp.time_enabled - ctx->base_enabled;
  uint64_t dt_running = grp.time_running - ctx->base_running;
  if (dt_running == 0 || dt_enabled == 0) {
    return;
  }
  out->available = 1;
  out->time_enabled = dt_enabled;
  out->time_running = dt_running;
  if (dt_running == dt_enabled) {
    out->cycles = grp.values[0];
    out->instructions = grp.values[1];
    out->branch_misses = grp.values[2];
    out->cache_misses = grp.values[3];
  } else {
    double scale = (double)dt_enabled / (double)dt_running;
    out->cycles = (uint64_t)((double)grp.values[0] * scale);
    out->instructions = (uint64_t)((double)grp.values[1] * scale);
    out->branch_misses = (uint64_t)((double)grp.values[2] * scale);
    out->cache_misses = (uint64_t)((double)grp.values[3] * scale);
  }
#else
  (void)ctx;
#endif
}

static inline void popt_perf_close(popt_perf_ctx_t *ctx) {
#if defined(__linux__)
  if (ctx->fd_cmiss >= 0) close(ctx->fd_cmiss);
  if (ctx->fd_brmiss >= 0) close(ctx->fd_brmiss);
  if (ctx->fd_insns >= 0) close(ctx->fd_insns);
  if (ctx->fd_cycles >= 0) close(ctx->fd_cycles);
  ctx->fd_cycles = ctx->fd_insns = ctx->fd_brmiss = ctx->fd_cmiss = -1;
  ctx->available = 0;
  ctx->started_ok = 0;
#else
  (void)ctx;
#endif
}

#endif /* PULSE_OPT_PERF_LINUX_H */
