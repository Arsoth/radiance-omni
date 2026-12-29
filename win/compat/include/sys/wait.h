/* sys/wait.h -- Win32 waitpid & WIFEXITED/WEXITSTATUS/WIFSIGNALED macros (strictly #ifdef _WIN32). */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#include "../rad_win_prelude.h"

#include <stdint.h>

#define WNOHANG 1

/* Status encoding matching POSIX wait status bit layout:
 *   bits 0..6: terminating signal (0 if normal exit)
 *   bits 8..15: exit code (0..255) */
#define WIFEXITED(s)   (((s) & 0x7f) == 0)
#define WEXITSTATUS(s) (((s) >> 8) & 0xff)
#define WIFSIGNALED(s) (((s) & 0x7f) != 0 && ((s) & 0x7f) != 0x7f)
#define WTERMSIG(s)    ((s) & 0x7f)

#ifdef __cplusplus
extern "C" {
#endif

pid_t waitpid(pid_t pid, int* status, int options);

#ifdef __cplusplus
}
#endif

#endif /* _WIN32 */
