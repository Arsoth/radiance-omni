/* sys/file.h -- Win32 flock() shim over LockFileEx/UnlockFileEx (strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32

#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8

#ifdef __cplusplus
extern "C" {
#endif

int flock(int fd, int operation);

#ifdef __cplusplus
}
#endif

#endif /* _WIN32 */
