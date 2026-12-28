/* sys/time.h -- Win32 Y2038-safe gettimeofday shim (strictly #ifdef _WIN32).
 *
 * Note: Windows <winsock2.h> defines `struct timeval` with `long tv_sec` (Win32 ABI),
 * so we include <winsock2.h> to keep one consistent definition of `struct timeval` across
 * httplib and compat headers, while providing 64-bit `rad_win_gettimeofday_i64` internally
 * and computing timestamps via 64-bit FILETIME arithmetic (no 32-bit epoch overflow).
 */
#pragma once
#ifdef _WIN32

#include <winsock2.h>
#undef near
#undef far
#include <stdint.h>

struct timezone {
    int tz_minuteswest;
    int tz_dsttime;
};

#ifdef __cplusplus
extern "C" {
#endif

int rad_win_gettimeofday(struct timeval* tv, void* tz);
int rad_win_gettimeofday_i64(int64_t* sec, int64_t* usec);

#ifdef __cplusplus
}
#endif

static inline int gettimeofday(struct timeval* tv, void* tz) {
    return rad_win_gettimeofday(tv, tz);
}

#endif /* _WIN32 */
