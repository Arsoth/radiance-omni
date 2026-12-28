/* sys/sysmacros.h -- Minimal Win32 stub for major/minor/makedev (strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32

#include <stdint.h>

static inline unsigned int major(uint64_t dev) { return (unsigned int)((dev >> 8) & 0xffu); }
static inline unsigned int minor(uint64_t dev) { return (unsigned int)(dev & 0xffu); }
static inline uint64_t makedev(unsigned int maj, unsigned int min) {
    return (((uint64_t)maj & 0xffu) << 8) | ((uint64_t)min & 0xffu);
}

#endif /* _WIN32 */
