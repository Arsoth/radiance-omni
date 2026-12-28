/* pthread.h -- Minimal Win32 pthread shim (threads, stacksize attr, naming, affinity; strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32

#include <stddef.h>
#include <stdint.h>
#include <sched.h>

typedef uintptr_t pthread_t;

typedef struct {
    size_t stacksize;
    int    detachstate;
} pthread_attr_t;

#define PTHREAD_CREATE_JOINABLE 0
#define PTHREAD_CREATE_DETACHED 1

#ifdef __cplusplus
extern "C" {
#endif

int       rad_win_pthread_attr_init(pthread_attr_t* attr);
int       rad_win_pthread_attr_destroy(pthread_attr_t* attr);
int       rad_win_pthread_attr_getstacksize(const pthread_attr_t* attr, size_t* stacksize);
int       rad_win_pthread_attr_setstacksize(pthread_attr_t* attr, size_t stacksize);
int       rad_win_pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                                 void* (*start_routine)(void*), void* arg);
int       rad_win_pthread_join(pthread_t thread, void** retval);
int       rad_win_pthread_detach(pthread_t thread);
pthread_t rad_win_pthread_self(void);
int       rad_win_pthread_setname_np(pthread_t thread, const char* name);
int       rad_win_pthread_setaffinity_np(pthread_t thread, size_t cpusetsize, const cpu_set_t* cpuset);
int       rad_win_pthread_getaffinity_np(pthread_t thread, size_t cpusetsize, cpu_set_t* cpuset);

#ifdef __cplusplus
}
#endif

static inline int pthread_attr_init(pthread_attr_t* attr) { return rad_win_pthread_attr_init(attr); }
static inline int pthread_attr_destroy(pthread_attr_t* attr) { return rad_win_pthread_attr_destroy(attr); }
static inline int pthread_attr_getstacksize(const pthread_attr_t* attr, size_t* stacksize) {
    return rad_win_pthread_attr_getstacksize(attr, stacksize);
}
static inline int pthread_attr_setstacksize(pthread_attr_t* attr, size_t stacksize) {
    return rad_win_pthread_attr_setstacksize(attr, stacksize);
}
static inline int pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                                 void* (*start_routine)(void*), void* arg) {
    return rad_win_pthread_create(thread, attr, start_routine, arg);
}
static inline int pthread_join(pthread_t thread, void** retval) {
    return rad_win_pthread_join(thread, retval);
}
static inline int pthread_detach(pthread_t thread) {
    return rad_win_pthread_detach(thread);
}
static inline int pthread_equal(pthread_t t1, pthread_t t2) { return t1 == t2; }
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
