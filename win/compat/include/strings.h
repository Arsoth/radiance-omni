/* strings.h -- Win32 POSIX strings.h shim (strictly #ifdef _WIN32). */
#pragma once
#ifdef _WIN32
#include <string.h>
/* strcasecmp / strncasecmp are already provided by rad_win_prelude.h. */
#endif /* _WIN32 */
