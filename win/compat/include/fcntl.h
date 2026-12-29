/* fcntl.h -- Win32 POSIX compatibility shim (strictly #ifdef _WIN32).
 *
 * O_DIRECT is intentionally NOT defined here so no caller silently falls back to buffered I/O
 * without using core/device/directio.cpp's explicit Win32 FILE_FLAG_NO_BUFFERING implementation.
 */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#include "rad_win_prelude.h"

#include <corecrt.h>
#pragma push_macro("_CRT_INTERNAL_NONSTDC_NAMES")
#undef _CRT_INTERNAL_NONSTDC_NAMES
#define _CRT_INTERNAL_NONSTDC_NAMES 0
#include_next <fcntl.h>
#pragma pop_macro("_CRT_INTERNAL_NONSTDC_NAMES")

#include <stdarg.h>

#ifndef O_RDONLY
#define O_RDONLY _O_RDONLY
#define O_WRONLY _O_WRONLY
#define O_RDWR   _O_RDWR
#define O_APPEND _O_APPEND
#define O_CREAT  _O_CREAT
#define O_TRUNC  _O_TRUNC
#define O_EXCL   _O_EXCL
#define O_BINARY _O_BINARY
#define O_TEXT   _O_TEXT
#endif

/* Extra POSIX open flags allocated in high bits unused by UCRT _O_*. */
#ifndef O_CLOEXEC
#define O_CLOEXEC   0x01000000
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW  0x02000000
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK  0x04000000
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0x08000000
#endif

#ifndef F_GETFD
#define F_GETFD        1
#define F_SETFD        2
#define F_GETFL        3
#define F_SETFL        4
#define F_DUPFD        5
#define F_DUPFD_CLOEXEC 6
#define FD_CLOEXEC     1
#endif

#ifndef AT_FDCWD
#define AT_FDCWD (-100)
#endif

#ifndef POSIX_FADV_NORMAL
#define POSIX_FADV_NORMAL     0
#define POSIX_FADV_RANDOM     1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED   3
#define POSIX_FADV_DONTNEED   4
#define POSIX_FADV_NOREUSE    5
#endif

static inline int posix_fadvise(int fd, off_t offset, off_t len, int advice) {
    (void)fd;
    (void)offset;
    (void)len;
    (void)advice;
    return 0;
}

#ifdef __cplusplus
extern "C" {
#endif

int rad_win_open(const char* path, int flags, ...);
int rad_win_fcntl(int fd, int cmd, ...);

#ifdef __cplusplus
}
#endif

static inline int open(const char* path, int flags, ...) {
    int mode = 0600;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = va_arg(ap, int);
        va_end(ap);
    }
    return rad_win_open(path, flags, mode);
}

static inline int fcntl(int fd, int cmd, ...) {
    int arg = 0;
    if (cmd == F_SETFD || cmd == F_SETFL || cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) {
        va_list ap;
        va_start(ap, cmd);
        arg = va_arg(ap, int);
        va_end(ap);
    }
    return rad_win_fcntl(fd, cmd, arg);
}

#endif /* _WIN32 */
