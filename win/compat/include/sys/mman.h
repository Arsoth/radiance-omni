/* sys/mman.h -- Win32 mmap/munmap/mprotect/mlock/madvise shim (strictly #ifdef _WIN32).
 *
 * Supports arbitrary page-aligned (4 KiB) file offsets (e.g. .omni 0x1000 weights section)
 * via 64 KiB floor alignment + base-address view tracking in compat_mman.cpp.
 */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#include "../rad_win_prelude.h"

#include <stddef.h>
#include <stdint.h>

#define PROT_NONE   0x0
#define PROT_READ   0x1
#define PROT_WRITE  0x2
#define PROT_EXEC   0x4

#define MAP_SHARED    0x01
#define MAP_PRIVATE   0x02
#define MAP_FIXED     0x10
#define MAP_ANONYMOUS 0x20
#define MAP_ANON      MAP_ANONYMOUS
#define MAP_NORESERVE 0x4000
#define MAP_POPULATE  0x8000

#define MAP_FAILED ((void*)-1)

#define MADV_NORMAL     0
#define MADV_RANDOM     1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED   3
#define MADV_DONTNEED   4
#define MADV_HUGEPAGE   14
#define MADV_NOHUGEPAGE 15

#define POSIX_MADV_NORMAL     MADV_NORMAL
#define POSIX_MADV_RANDOM     MADV_RANDOM
#define POSIX_MADV_SEQUENTIAL MADV_SEQUENTIAL
#define POSIX_MADV_WILLNEED   MADV_WILLNEED
#define POSIX_MADV_DONTNEED   MADV_DONTNEED

#define MS_ASYNC      1
#define MS_INVALIDATE 2
#define MS_SYNC       4

#define MLOCK_ONFAULT   0x01

#define MFD_CLOEXEC     0x0001u

#ifdef __cplusplus
extern "C" {
#endif

void* mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset);
int   munmap(void* addr, size_t length);
int   mprotect(void* addr, size_t length, int prot);
int   madvise(void* addr, size_t length, int advice);
int   mlock(const void* addr, size_t len);
int   mlock2(const void* addr, size_t len, unsigned int flags);
int   munlock(const void* addr, size_t len);
int   msync(void* addr, size_t length, int flags);
int   mincore(void* addr, size_t length, unsigned char* vec);
int   memfd_create(const char* name, unsigned int flags);

#ifdef __cplusplus
}
#endif

static inline int posix_madvise(void* addr, size_t length, int advice) {
    return madvise(addr, length, advice) == 0 ? 0 : errno;
}

#endif /* _WIN32 */
