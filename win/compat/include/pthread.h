/* pthread.h -- Minimal Win32 pthread shim (thread self/naming/affinity, strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32

#include <stddef.h>
#include <stdint.h>
#include <sched.h>

typedef uintptr_t pthread_t;

#ifdef __cplusplus
extern "C" {
#endif

pthread_t rad_win_pthread_self(void);
int       rad_win_pthread_setname_np(pthread_t thread, const char* name);
int       rad_win_pthread_setaffinity_np(pthread_t thread, size_t cpusetsize, const cpu_set_t* cpuset);
int       rad_win_pthread_getaffinity_np(pthread_t thread, size_t cpusetsize, cpu_set_t* cpuset);

#ifdef __cplusplus
}
#endif

static inline pthread_t pthread_self(void) { return rad_win_pthread_self(); }
static inline int pthread_setname_np(pthread_t thread, const char* name) {
    return rad_win_pthread_setname_np(thread, name);
}
static inline int pthread_setaffinity_np(pthread_t thread, size_t cpusetsize,
                                         const cpu_set_t* cpuset) {
    return rad_win_pthread_setaffinity_np(thread, cpusetsize, cpuset);
}
static inline int pthread_getaffinity_np(pthread_t thread, size_t cpusetsize, cpu_set_t* cpuset) {
    return rad_win_pthread_getaffinity_np(thread, cpusetsize, cpuset);
}

#endif /* _WIN32 */
