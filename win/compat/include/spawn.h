/* spawn.h -- Win32 posix_spawn / posix_spawnp shim using CreateProcessW +
 * PROC_THREAD_ATTRIBUTE_HANDLE_LIST (strictly #ifdef _WIN32).
 */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)

#include "rad_win_prelude.h"

#include <stddef.h>
#include <stdint.h>

#define POSIX_SPAWN_RESETIDS      0x01
#define POSIX_SPAWN_SETPGROUP     0x02
#define POSIX_SPAWN_SETSIGDEF     0x04
#define POSIX_SPAWN_SETSIGMASK    0x08
#define POSIX_SPAWN_SETSCHEDPARAM 0x10
#define POSIX_SPAWN_SETSCHEDULER  0x20

typedef struct rad_win_spawn_action {
    int   kind; /* 0 = dup2, 1 = close, 2 = open */
    int   fd;
    int   newfd;
    int   oflag;
    int   mode;
    char* path;
} rad_win_spawn_action_t;

typedef struct {
    rad_win_spawn_action_t* actions;
    size_t                  count;
    size_t                  cap;
} posix_spawn_file_actions_t;

typedef struct {
    short flags;
    pid_t pgroup;
} posix_spawnattr_t;

#ifdef __cplusplus
extern "C" {
#endif

int posix_spawn_file_actions_init(posix_spawn_file_actions_t* fa);
int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t* fa);
int posix_spawn_file_actions_addclose(posix_spawn_file_actions_t* fa, int fd);
int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t* fa, int fd, int newfd);
int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t* fa, int fd,
                                     const char* path, int oflag, mode_t mode);

int posix_spawnattr_init(posix_spawnattr_t* attr);
int posix_spawnattr_destroy(posix_spawnattr_t* attr);
int posix_spawnattr_setflags(posix_spawnattr_t* attr, short flags);
int posix_spawnattr_setpgroup(posix_spawnattr_t* attr, pid_t pgroup);

int posix_spawn(pid_t* pid, const char* path,
                const posix_spawn_file_actions_t* fa,
                const posix_spawnattr_t* attr,
                char* const argv[], char* const envp[]);
int posix_spawnp(pid_t* pid, const char* file,
                 const posix_spawn_file_actions_t* fa,
                 const posix_spawnattr_t* attr,
                 char* const argv[], char* const envp[]);

#ifdef __cplusplus
}
#endif

#endif /* _WIN32 */
