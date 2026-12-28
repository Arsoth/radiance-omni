/* poll.h -- Win32 poll.h shim over WSAPoll (strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32

#include <winsock2.h>
#undef near
#undef far

typedef unsigned long nfds_t;

static inline int poll(struct pollfd* fds, nfds_t nfds, int timeout) {
    return WSAPoll(fds, (ULONG)nfds, timeout);
}

#endif /* _WIN32 */
