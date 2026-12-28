/* rad_delayload_hook.cpp -- Win32 /DELAYLOAD hook binding virtual `radiance_host.dll`
 * imports inside plugin DLLs back to the running host executable (`radiance.exe`,
 * `rad-info.exe`, `rad-convert.exe`, unit test binaries, etc.).
 *
 * Adapted from the Apache-2.0 delay-load host import pattern in `adamczhang/Brilliance`
 * so `rad_core` stays a static library, `RAD_ABI_VERSION` stays frozen, and plugins never
 * trigger the PE 65,535 export table limit.
 */
#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <delayimp.h>

#include <cstdio>
#include <cstring>

namespace {

bool is_virtual_host_dll(const char* name) {
    if (!name) return false;
    return _stricmp(name, "radiance_host.dll") == 0;
}

HMODULE host_exe_module() {
    static HMODULE exe = []() -> HMODULE {
        HMODULE h = nullptr;
        /* GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: main process module lives
         * for the entire process lifetime and must not be FreeLibrary'd. */
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, nullptr, &h)) {
            return GetModuleHandleW(nullptr);
        }
        return h;
    }();
    return exe;
}

FARPROC WINAPI rad_dli_notify_hook(unsigned dliNotify, PDelayLoadInfo pdli) {
    if (!pdli || !is_virtual_host_dll(pdli->szDll)) return nullptr;

    switch (dliNotify) {
    case dliNotePreLoadLibrary:
        /* Redirect virtual `radiance_host.dll` directly to the host executable module. */
        return reinterpret_cast<FARPROC>(host_exe_module());

    case dliNotePreGetProcAddress: {
        HMODULE exe = host_exe_module();
        if (!exe) return nullptr;
        if (pdli->dlp.fImportByName && pdli->dlp.szProcName) {
            return GetProcAddress(exe, pdli->dlp.szProcName);
        }
        if (!pdli->dlp.fImportByName) {
            return GetProcAddress(exe, MAKEINTRESOURCEA(pdli->dlp.dwOrdinal));
        }
        return nullptr;
    }

    default:
        return nullptr;
    }
}

FARPROC WINAPI rad_dli_failure_hook(unsigned dliNotify, PDelayLoadInfo pdli) {
    if (pdli && is_virtual_host_dll(pdli->szDll)) {
        const char* sym = (pdli->dlp.fImportByName && pdli->dlp.szProcName)
                              ? pdli->dlp.szProcName
                              : "<ordinal>";
        std::fprintf(stderr,
                     "radiance: plugin delay-load failed (%u) resolving host symbol '%s' "
                     "from host executable (missing export in host binary?)\n",
                     dliNotify, sym);
        std::fflush(stderr);
    }
    return nullptr;
}

}  /* namespace */

/* Linker hooks read by delayimp.lib's __delayLoadHelper2. */
extern "C" {
const PfnDliHook __pfnDliNotifyHook2  = rad_dli_notify_hook;
const PfnDliHook __pfnDliFailureHook2 = rad_dli_failure_hook;
}

#endif /* _WIN32 */
