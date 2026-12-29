/* unistd.h -- Win32 POSIX compatibility shim (strictly #ifdef _WIN32). */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#include "rad_win_prelude.h"

#include <stddef.h>
#include <stdint.h>
#include <io.h>
#include <process.h>
#include <direct.h>

#ifndef STDIN_FILENO
#define STDIN_FILENO  0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#endif

#ifndef F_OK
#define F_OK 0
#define W_OK 2
#define R_OK 4
#define X_OK 4
#endif

#ifndef SEEK_SET
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#endif

#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE          1
#define _SC_PAGE_SIZE         1
#define _SC_NPROCESSORS_ONLN  2
#define _SC_PHYS_PAGES        3
#define _SC_OPEN_MAX          4
#endif

#ifndef AT_FDCWD
#define AT_FDCWD (-100)
#endif

#ifdef __cplusplus
extern "C" {
#endif

ssize_t rad_win_pread(int fd, void* buf, size_t count, off_t offset);
ssize_t rad_win_pwrite(int fd, const void* buf, size_t count, off_t offset);
int     rad_win_ftruncate(int fd, off_t length);
int     rad_win_truncate(const char* path, off_t length);
int     rad_win_fsync(int fd);
int     rad_win_usleep(unsigned int usec);
unsigned int rad_win_sleep(unsigned int seconds);
long    rad_win_sysconf(int name);
ssize_t rad_win_readlink(const char* path, char* buf, size_t bufsiz);
int     rad_win_link(const char* oldpath, const char* newpath);
int     rad_win_symlink(const char* target, const char* linkpath);
int     rad_win_pipe(int fds[2]);
int     rad_win_pipe2(int fds[2], int flags);
int     rad_win_isatty(int fd);
off_t   rad_win_lseek(int fd, off_t offset, int whence);
ssize_t rad_win_read(int fd, void* buf, size_t count);
ssize_t rad_win_write(int fd, const void* buf, size_t count);
int     rad_win_close(int fd);
int     rad_win_dup(int fd);
int     rad_win_dup2(int oldfd, int newfd);
int     rad_win_access(const char* path, int mode);
int     rad_win_unlink(const char* path);
int     rad_win_rmdir(const char* path);
int     rad_win_chdir(const char* path);
char*   rad_win_getcwd(char* buf, size_t size);
int     rad_win_gethostname(char* name, size_t len);
pid_t   rad_win_getpid(void);
pid_t   rad_win_getppid(void);
uid_t   rad_win_getuid(void);
uid_t   rad_win_geteuid(void);
gid_t   rad_win_getgid(void);

#ifdef __cplusplus
}
#endif

static inline ssize_t pread(int fd, void* buf, size_t count, off_t offset) {
    return rad_win_pread(fd, buf, count, offset);
}
static inline ssize_t pwrite(int fd, const void* buf, size_t count, off_t offset) {
    return rad_win_pwrite(fd, buf, count, offset);
}
static inline int ftruncate(int fd, off_t length) { return rad_win_ftruncate(fd, length); }
static inline int truncate(const char* path, off_t length) { return rad_win_truncate(path, length); }
static inline int fsync(int fd) { return rad_win_fsync(fd); }
static inline int fdatasync(int fd) { return rad_win_fsync(fd); }
static inline int usleep(unsigned int usec) { return rad_win_usleep(usec); }
static inline unsigned int sleep(unsigned int seconds) { return rad_win_sleep(seconds); }
static inline long sysconf(int name) { return rad_win_sysconf(name); }
static inline ssize_t readlink(const char* path, char* buf, size_t bufsiz) {
    return rad_win_readlink(path, buf, bufsiz);
}
static inline int link(const char* oldpath, const char* newpath) {
    return rad_win_link(oldpath, newpath);
}
static inline int linkat(int olddirfd, const char* oldpath, int newdirfd, const char* newpath,
                         int flags) {
    if (olddirfd != AT_FDCWD || newdirfd != AT_FDCWD || flags != 0) {
        errno = ENOSYS;
        return -1;
    }
    return rad_win_link(oldpath, newpath);
}
static inline int symlink(const char* target, const char* linkpath) {
    return rad_win_symlink(target, linkpath);
}
static inline int pipe(int fds[2]) { return rad_win_pipe(fds); }
static inline int pipe2(int fds[2], int flags) { return rad_win_pipe2(fds, flags); }
static inline off_t lseek(int fd, off_t offset, int whence) { return rad_win_lseek(fd, offset, whence); }
static inline ssize_t read(int fd, void* buf, size_t count) { return rad_win_read(fd, buf, count); }
static inline ssize_t write(int fd, const void* buf, size_t count) { return rad_win_write(fd, buf, count); }
static inline int close(int fd) { return rad_win_close(fd); }
static inline int dup(int fd) { return rad_win_dup(fd); }
static inline int dup2(int oldfd, int newfd) { return rad_win_dup2(oldfd, newfd); }
static inline int access(const char* path, int mode) { return rad_win_access(path, mode); }
static inline int unlink(const char* path) { return rad_win_unlink(path); }
static inline int rmdir(const char* path) { return rad_win_rmdir(path); }
static inline int chdir(const char* path) { return rad_win_chdir(path); }
static inline char* getcwd(char* buf, size_t size) { return rad_win_getcwd(buf, size); }
static inline int isatty(int fd) { return rad_win_isatty(fd); }
static inline pid_t getpid(void) { return rad_win_getpid(); }
static inline pid_t getppid(void) { return rad_win_getppid(); }
static inline uid_t getuid(void) { return rad_win_getuid(); }
static inline uid_t geteuid(void) { return rad_win_geteuid(); }
static inline gid_t getgid(void) { return rad_win_getgid(); }
static inline int gethostname(char* name, size_t len) { return rad_win_gethostname(name, len); }

#endif /* _WIN32 */
