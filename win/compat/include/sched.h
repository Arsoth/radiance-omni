/* sched.h -- Win32 CPU set & sched_yield shim (strictly #ifdef _WIN32). */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#include "rad_win_prelude.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef CPU_SETSIZE
#define CPU_SETSIZE 1024
#endif

typedef struct {
    uint64_t bits[CPU_SETSIZE / 64];
} cpu_set_t;

static inline void CPU_ZERO(cpu_set_t* s) {
    if (s) memset(s, 0, sizeof(*s));
}
static inline void CPU_SET(int cpu, cpu_set_t* s) {
    if (s && cpu >= 0 && cpu < CPU_SETSIZE) s->bits[cpu / 64] |= (1ull << (cpu % 64));
}
static inline void CPU_CLR(int cpu, cpu_set_t* s) {
    if (s && cpu >= 0 && cpu < CPU_SETSIZE) s->bits[cpu / 64] &= ~(1ull << (cpu % 64));
}
static inline int CPU_ISSET(int cpu, const cpu_set_t* s) {
    if (!s || cpu < 0 || cpu >= CPU_SETSIZE) return 0;
    return (s->bits[cpu / 64] & (1ull << (cpu % 64))) != 0;
}

#ifdef __cplusplus
extern "C" {
#endif

int rad_win_sched_yield(void);
int rad_win_sched_getaffinity(pid_t pid, size_t cpusetsize, cpu_set_t* mask);

#ifdef __cplusplus
}
#endif

static inline int sched_yield(void) { return rad_win_sched_yield(); }
static inline int sched_getaffinity(pid_t pid, size_t cpusetsize, cpu_set_t* mask) {
    return rad_win_sched_getaffinity(pid, cpusetsize, mask);
}

#endif /* _WIN32 */
