/* sys/stat.h -- Win32 64-bit POSIX struct stat shim (ZERO `#define stat` macro pollution). */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#include "../rad_win_prelude.h"

#include <corecrt.h>
#pragma push_macro("_CRT_INTERNAL_NONSTDC_NAMES")
#undef _CRT_INTERNAL_NONSTDC_NAMES
#define _CRT_INTERNAL_NONSTDC_NAMES 0
#include_next <sys/stat.h>
#pragma pop_macro("_CRT_INTERNAL_NONSTDC_NAMES")

#include <stdint.h>
#include <time.h>

/* File type & permission bits matching UCRT _S_IF* values so S_ISREG/S_ISDIR work identically
 * on both `struct stat` and UCRT `struct _stat` (e.g. vendor/cpp-httplib). */
#ifndef S_IFMT
#define S_IFMT   0170000u
#define S_IFIFO  0010000u
#define S_IFCHR  0020000u
#define S_IFDIR  0040000u
#define S_IFREG  0100000u
#define S_IFLNK  0120000u
#endif

#ifndef S_ISREG
#define S_ISREG(m)  (((m) & S_IFMT) == S_IFREG)
#define S_ISDIR(m)  (((m) & S_IFMT) == S_IFDIR)
#define S_ISLNK(m)  (((m) & S_IFMT) == S_IFLNK)
#define S_ISFIFO(m) (((m) & S_IFMT) == S_IFIFO)
#define S_ISCHR(m)  (((m) & S_IFMT) == S_IFCHR)
#endif

#ifndef S_IRUSR
#define S_IRUSR 0400u
#define S_IWUSR 0200u
#define S_IXUSR 0100u
#define S_IRWXU 0700u
#define S_IRGRP 0040u
#define S_IWGRP 0020u
#define S_IXGRP 0010u
#define S_IRWXG 0070u
#define S_IROTH 0004u
#define S_IWOTH 0002u
#define S_IXOTH 0001u
#define S_IRWXO 0007u
#endif

#ifndef S_ISVTX
#define S_ISVTX 01000u
#endif

struct stat {
    uint64_t        st_dev;
    uint64_t        st_ino;
    uint32_t        st_mode;
    uint32_t        st_nlink;
    uint32_t        st_uid;
    uint32_t        st_gid;
    uint64_t        st_rdev;
    int64_t         st_size;
    int64_t         st_blksize;
    int64_t         st_blocks;
    struct timespec st_atim;
    struct timespec st_mtim;
    struct timespec st_ctim;
    int64_t         st_atime;
    int64_t         st_mtime;
    int64_t         st_ctime;
};

#ifdef __cplusplus
extern "C" {
#endif

int      rad_win_stat(const char* path, struct stat* st);
int      rad_win_lstat(const char* path, struct stat* st);
int      rad_win_fstat(int fd, struct stat* st);
int      rad_win_mkdir(const char* path, mode_t mode);
int      rad_win_chmod(const char* path, mode_t mode);
int      rad_win_fchmod(int fd, mode_t mode);
mode_t   rad_win_umask(mode_t mask);

#ifdef __cplusplus
}
#endif

static inline int stat(const char* path, struct stat* st) { return rad_win_stat(path, st); }
static inline int lstat(const char* path, struct stat* st) { return rad_win_lstat(path, st); }
static inline int fstat(int fd, struct stat* st) { return rad_win_fstat(fd, st); }
static inline int mkdir(const char* path, mode_t mode) { return rad_win_mkdir(path, mode); }
static inline int chmod(const char* path, mode_t mode) { return rad_win_chmod(path, mode); }
static inline int fchmod(int fd, mode_t mode) { return rad_win_fchmod(fd, mode); }
static inline mode_t umask(mode_t mask) { return rad_win_umask(mask); }

#endif /* _WIN32 */
