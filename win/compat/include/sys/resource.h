/* sys/resource.h -- Win32 getrusage/getrlimit/setrlimit shim (strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32

#include <stdint.h>
#include <sys/time.h>

typedef uint64_t rlim_t;

#define RLIM_INFINITY (~(rlim_t)0)

#define RLIMIT_CPU     0
#define RLIMIT_FSIZE   1
#define RLIMIT_DATA    2
#define RLIMIT_STACK   3
#define RLIMIT_CORE    4
#define RLIMIT_NOFILE  7
#define RLIMIT_MEMLOCK 8
#define RLIMIT_AS      9

struct rlimit {
    rlim_t rlim_cur;
    rlim_t rlim_max;
};

#define RUSAGE_SELF     0
#define RUSAGE_CHILDREN (-1)

struct rusage {
    struct timeval ru_utime;
    struct timeval ru_stime;
    long           ru_maxrss;
};

#ifdef __cplusplus
extern "C" {
#endif

int getrlimit(int resource, struct rlimit* rlim);
int setrlimit(int resource, const struct rlimit* rlim);
int getrusage(int who, struct rusage* usage);

#ifdef __cplusplus
}
#endif

#endif /* _WIN32 */
