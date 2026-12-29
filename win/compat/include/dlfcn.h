/* dlfcn.h -- Win32 dlopen/dlsym/dlclose/dlerror/dladdr shim (strictly #ifdef _WIN32). */
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#include "rad_win_prelude.h"

#define RTLD_LAZY   0x0001
#define RTLD_NOW    0x0002
#define RTLD_NOLOAD 0x0004
#define RTLD_LOCAL  0x0000
#define RTLD_GLOBAL 0x0100

#define RTLD_DEFAULT ((void*)0)
#define RTLD_NEXT    ((void*)-1)

typedef struct Dl_info {
    const char* dli_fname;
    void*       dli_fbase;
    const char* dli_sname;
    void*       dli_saddr;
} Dl_info;

#ifdef __cplusplus
extern "C" {
#endif

void* dlopen(const char* filename, int flags);
void* dlsym(void* handle, const char* symbol);
int   dlclose(void* handle);
char* dlerror(void);
int   dladdr(const void* addr, Dl_info* info);

#ifdef __cplusplus
}
#endif

#endif /* _WIN32 */
