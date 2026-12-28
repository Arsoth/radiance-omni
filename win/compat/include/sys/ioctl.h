/* sys/ioctl.h -- Win32 ioctl stub (strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32

#include <errno.h>

struct winsize {
    unsigned short ws_row;
    unsigned short ws_col;
    unsigned short ws_xpixel;
    unsigned short ws_ypixel;
};

#ifndef TIOCGWINSZ
#define TIOCGWINSZ 0x5413u
#endif

static inline int ioctl(int fd, unsigned long request, ...) {
    (void)fd;
    (void)request;
    errno = ENOSYS;
    return -1;
}

#endif /* _WIN32 */
