/* rad_win_prelude.h -- Force-included Win32 portability prelude for Clang GNU driver
 * targeting x86_64-pc-windows-msvc.
 *
 * Design invariants:
 *   - Strictly guarded #ifdef _WIN32; never affects Linux/macOS builds.
 *   - Defines 64-bit `typedef long long off_t;` BEFORE UCRT <sys/types.h> (zero macro pollution!).
 *   - ZERO `#define stat` / `#define off_t` / `#define open` macro pollution.
 *   - Declares POSIX helpers missing from UCRT (`setenv`, `gmtime_r`, `strndup`, `strtok_r`,
 *     `getline`, `mkdtemp`, `mkstemp`, `mkostemp`, `dprintf`, `realpath`, `timegm`, etc.).
 */
#ifndef RAD_WIN_PRELUDE_H
#define RAD_WIN_PRELUDE_H

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _CRT_NONSTDC_NO_DEPRECATE
#define _CRT_NONSTDC_NO_DEPRECATE
#endif
/* Suppress UCRT's legacy 32-bit non-underscored POSIX names (read/write/lseek/open/close/stat)
 * so our 64-bit POSIX shims in unistd.h / fcntl.h / sys/stat.h are selected unambiguously. */
#ifndef _CRT_DECLARE_NONSTDC_NAMES
#define _CRT_DECLARE_NONSTDC_NAMES 0
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
#ifndef __HIP_DEVICE_COMPILE__
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <malloc.h>
#include <math.h>
#endif

/* 64-bit off_t defined before UCRT <sys/types.h> so large >4 GiB .rad/.omni files work cleanly,
 * while keeping UCRT's 32-bit `long _off_t` so UCRT `struct _stat64i32` (used by vendor/cpp-httplib)
 * preserves exact binary layout with ucrtbase.dll. */
#ifndef _OFF_T_DEFINED
#define _OFF_T_DEFINED
typedef long _off_t;
typedef long long off_t;
#endif

#ifndef _SSIZE_T_DEFINED
#define _SSIZE_T_DEFINED
typedef ptrdiff_t ssize_t;
#endif

#ifndef _PID_T_DEFINED
#define _PID_T_DEFINED
typedef int pid_t;
#endif

#ifndef _UID_T_DEFINED
#define _UID_T_DEFINED
typedef unsigned int uid_t;
typedef unsigned int gid_t;
#endif

#ifndef _MODE_T_DEFINED
#define _MODE_T_DEFINED
typedef unsigned int mode_t;
#endif

#ifndef _DEV_T_DEFINED
#define _DEV_T_DEFINED
typedef unsigned int _dev_t;
typedef uint64_t dev_t;
#endif

#ifndef _INO_T_DEFINED
#define _INO_T_DEFINED
typedef unsigned short _ino_t;
typedef uint64_t ino_t;
#endif

#ifndef environ
#define environ _environ
#endif

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* POSIX signal numbers not defined by UCRT <signal.h>. */
#ifndef SIGHUP
#define SIGHUP 1
#endif
#ifndef SIGKILL
#define SIGKILL 9
#endif
#ifndef SIGPIPE
#define SIGPIPE 13
#endif
#ifndef SIGALRM
#define SIGALRM 14
#endif
#ifndef SIGUSR1
#define SIGUSR1 10
#endif
#ifndef SIGUSR2
#define SIGUSR2 12
#endif
#ifndef SIGXCPU
#define SIGXCPU 24
#endif

/* Ensure errno values used across core/ exist on UCRT. */
#ifndef ELOOP
#define ELOOP 114
#endif
#ifndef ENOTSUP
#define ENOTSUP 129
#endif
#ifndef EOPNOTSUPP
#define EOPNOTSUPP 130
#endif
#ifndef EWOULDBLOCK
#define EWOULDBLOCK 140
#endif

#ifndef __HIP_DEVICE_COMPILE__

#ifdef __cplusplus
extern "C" {
#endif

int     rad_win_setenv(const char* name, const char* value, int overwrite);
int     rad_win_unsetenv(const char* name);
struct tm* rad_win_gmtime_r(const time_t* timer, struct tm* result);
struct tm* rad_win_localtime_r(const time_t* timer, struct tm* result);
time_t  rad_win_timegm(struct tm* tm);
char*   rad_win_strndup(const char* s, size_t n);
char*   rad_win_strtok_r(char* str, const char* delim, char** saveptr);
ssize_t rad_win_getline(char** lineptr, size_t* n, FILE* stream);
char*   rad_win_mkdtemp(char* tmpl);
int     rad_win_mkstemp(char* tmpl);
int     rad_win_mkostemp(char* tmpl, int flags);
int     rad_win_dprintf(int fd, const char* fmt, ...);
char*   rad_win_realpath(const char* path, char* resolved_path);
int     rad_win_rename(const char* oldpath, const char* newpath);
int     rad_win_unlink(const char* path);
int     rad_win_kill(pid_t pid, int sig);
int     rad_win_clock_gettime(int clk_id, struct timespec* tp);
int     rad_win_nanosleep(const struct timespec* req, struct timespec* rem);

#ifdef __cplusplus
}
#endif

static inline int setenv(const char* name, const char* value, int overwrite) {
    return rad_win_setenv(name, value, overwrite);
}
static inline int unsetenv(const char* name) {
    return rad_win_unsetenv(name);
}
static inline struct tm* gmtime_r(const time_t* timer, struct tm* result) {
    return rad_win_gmtime_r(timer, result);
}
static inline struct tm* localtime_r(const time_t* timer, struct tm* result) {
    return rad_win_localtime_r(timer, result);
}
static inline time_t timegm(struct tm* tm) {
    return rad_win_timegm(tm);
}
static inline char* strndup(const char* s, size_t n) {
    return rad_win_strndup(s, n);
}
static inline char* strtok_r(char* str, const char* delim, char** saveptr) {
    return rad_win_strtok_r(str, delim, saveptr);
}
static inline ssize_t getline(char** lineptr, size_t* n, FILE* stream) {
    return rad_win_getline(lineptr, n, stream);
}
static inline char* mkdtemp(char* tmpl) {
    return rad_win_mkdtemp(tmpl);
}
static inline int mkstemp(char* tmpl) {
    return rad_win_mkstemp(tmpl);
}
static inline int mkostemp(char* tmpl, int flags) {
    return rad_win_mkostemp(tmpl, flags);
}
static inline char* realpath(const char* path, char* resolved_path) {
    return rad_win_realpath(path, resolved_path);
}
static inline int kill(pid_t pid, int sig) {
    return rad_win_kill(pid, sig);
}

#ifndef CLOCK_REALTIME
#define CLOCK_REALTIME 0
#endif
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
#ifndef CLOCK_PROCESS_CPUTIME_ID
#define CLOCK_PROCESS_CPUTIME_ID 2
#endif
#ifndef CLOCK_THREAD_CPUTIME_ID
#define CLOCK_THREAD_CPUTIME_ID 3
#endif
static inline int clock_gettime(int clk_id, struct timespec* tp) {
    return rad_win_clock_gettime(clk_id, tp);
}
static inline int nanosleep(const struct timespec* req, struct timespec* rem) {
    return rad_win_nanosleep(req, rem);
}

/* 64-bit stdio / string / CRT helpers replacing UCRT's suppressed non-stdc names. */
static inline int     fileno(FILE* f) { return _fileno(f); }
static inline FILE*   fdopen(int fd, const char* mode) { return _fdopen(fd, mode); }
static inline FILE*   popen(const char* cmd, const char* mode) { return _popen(cmd, mode); }
static inline int     pclose(FILE* f) { return _pclose(f); }
static inline off_t   ftello(FILE* f) { return (off_t)_ftelli64(f); }
static inline int     fseeko(FILE* f, off_t off, int whence) { return _fseeki64(f, (long long)off, whence); }
static inline char*   strdup(const char* s) { return _strdup(s); }
static inline int     putenv(const char* s) { return _putenv(s); }
static inline void    tzset(void) { _tzset(); }

/* dprintf variadic forwarding macro-free wrapper */
#define dprintf rad_win_dprintf

/* Provide strcasecmp / strncasecmp even when <strings.h> is not explicitly included. */
static inline int strcasecmp(const char* a, const char* b) { return _stricmp(a, b); }
static inline int strncasecmp(const char* a, const char* b, size_t n) { return _strnicmp(a, b, n); }
static inline int stricmp(const char* a, const char* b) { return _stricmp(a, b); }
static inline int strnicmp(const char* a, const char* b, size_t n) { return _strnicmp(a, b, n); }

/* GNU libm sincosf/sincos missing from Windows UCRT (host C/C++ only; HIP/CUDA provide their own). */
#if !defined(__HIP__) && !defined(__CUDACC__)
static inline void sincosf(float x, float* s, float* c) { *s = sinf(x); *c = cosf(x); }
static inline void sincos(double x, double* s, double* c) { *s = sin(x); *c = cos(x); }
#endif

#endif /* !__HIP_DEVICE_COMPILE__ */

#endif /* _WIN32 */
#endif /* RAD_WIN_PRELUDE_H */
