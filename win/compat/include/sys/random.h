/* sys/random.h -- Win32 getrandom() shim over RtlGenRandom (advapi32, strictly #ifdef _WIN32). */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#include "../rad_win_prelude.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

ssize_t getrandom(void* buf, size_t buflen, unsigned int flags);

#ifdef __cplusplus
}
#endif

#endif /* _WIN32 */
