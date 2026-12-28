/* compat_dl.cpp -- Win32 dlopen/dlsym/dlclose/dlerror/dladdr shim. */
#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>

#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

thread_local std::string g_dl_err;
thread_local bool        g_dl_has_err = false;
thread_local std::string g_dladdr_fname;

void set_dl_err(const std::string& msg) {
    g_dl_err = msg;
    g_dl_has_err = true;
}

void set_dl_err_win(const char* what, const char* path, DWORD code) {
    char* msg = nullptr;
    const DWORD n = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, 0, reinterpret_cast<LPSTR>(&msg), 0, nullptr);
    std::string detail;
    if (n > 0 && msg) {
        detail.assign(msg, n);
        while (!detail.empty() && (detail.back() == '\r' || detail.back() == '\n' || detail.back() == ' '))
            detail.pop_back();
    }
    if (msg) LocalFree(msg);
    std::string out = std::string(what ? what : "") + "(" + (path ? path : "") +
                      ") failed (Win32 error " + std::to_string(static_cast<unsigned long>(code)) +
                      (detail.empty() ? "" : (": " + detail)) + ")";
    set_dl_err(out);
}

std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

std::string wide_to_utf8(const wchar_t* w) {
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

HMODULE try_load_one(const std::string& path_utf8, DWORD* out_err) {
    std::string norm = path_utf8;
    for (char& c : norm) if (c == '/') c = '\\';
    const std::wstring wpath = utf8_to_wide(norm.c_str());
    if (wpath.empty()) {
        if (out_err) *out_err = ERROR_INVALID_PARAMETER;
        return nullptr;
    }

    const bool has_sep = norm.find('\\') != std::string::npos || norm.find(':') != std::string::npos;
    std::wstring load_path = wpath;
    if (has_sep) {
        /* LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR requires an absolute path (fails with
         * ERROR_INVALID_PARAMETER on relative paths containing '\\'). */
        wchar_t full[4096];
        const DWORD fn = GetFullPathNameW(wpath.c_str(),
                                          static_cast<DWORD>(sizeof(full) / sizeof(full[0])),
                                          full, nullptr);
        if (fn > 0 && fn < sizeof(full) / sizeof(full[0])) {
            load_path.assign(full, fn);
        }
    }

    DWORD old_mode = 0;
    const BOOL mode_ok = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &old_mode);

    HMODULE h = nullptr;
    if (has_sep) {
        h = LoadLibraryExW(load_path.c_str(), nullptr,
                           LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!h) {
            h = LoadLibraryExW(load_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
    } else {
        h = LoadLibraryW(load_path.c_str());
    }
    const DWORD err = h ? 0 : GetLastError();
    if (mode_ok) SetThreadErrorMode(old_mode, nullptr);
    if (out_err) *out_err = err;
    return h;
}

HMODULE try_noload_one(const std::string& path_utf8, DWORD* out_err) {
    std::string norm = path_utf8;
    for (char& c : norm) if (c == '/') c = '\\';
    const std::wstring wpath = utf8_to_wide(norm.c_str());
    if (wpath.empty()) {
        if (out_err) *out_err = ERROR_INVALID_PARAMETER;
        return nullptr;
    }
    wchar_t full[4096];
    const DWORD fn = GetFullPathNameW(wpath.c_str(),
                                      static_cast<DWORD>(sizeof(full) / sizeof(full[0])),
                                      full, nullptr);
    HMODULE h = nullptr;
    if (fn > 0 && fn < sizeof(full) / sizeof(full[0]) && GetModuleHandleExW(0, full, &h)) return h;
    if (GetModuleHandleExW(0, wpath.c_str(), &h)) return h;
    if (out_err) *out_err = GetLastError();
    return nullptr;
}

}  /* namespace */

extern "C" {

void* dlopen(const char* filename, int flags) {
    g_dl_has_err = false;
    if (!filename) {
        HMODULE h = nullptr;
        if (!GetModuleHandleExW(0, nullptr, &h)) {
            set_dl_err_win("GetModuleHandleExW", nullptr, GetLastError());
            return nullptr;
        }
        return reinterpret_cast<void*>(h);
    }

    const bool noload = (flags & RTLD_NOLOAD) != 0;
    auto probe = [&](const std::string& p, DWORD* e) -> HMODULE {
        return noload ? try_noload_one(p, e) : try_load_one(p, e);
    };

    DWORD err = 0;
    HMODULE h = probe(filename, &err);
    if (!h) {
        /* Fallback: if caller passed a `.so` path (e.g. legacy test or config), try `.dll`. */
        const std::string p(filename);
        if (p.size() > 3 && p.compare(p.size() - 3, 3, ".so") == 0) {
            const std::string dll = p.substr(0, p.size() - 3) + ".dll";
            DWORD err2 = 0;
            h = probe(dll, &err2);
            if (!h) err = err2;
        }
    }
    if (!h) {
        set_dl_err_win(noload ? "GetModuleHandleExW" : "LoadLibraryW", filename, err);
        return nullptr;
    }
    return reinterpret_cast<void*>(h);
}

void* dlsym(void* handle, const char* symbol) {
    g_dl_has_err = false;
    if (!symbol) {
        set_dl_err("dlsym: null symbol");
        return nullptr;
    }
    if (handle == RTLD_DEFAULT || handle == nullptr || handle == RTLD_NEXT) {
        const bool skip_self = (handle == RTLD_NEXT);
        HMODULE self_exe = GetModuleHandleW(nullptr);
        if (!skip_self && self_exe) {
            if (FARPROC p = GetProcAddress(self_exe, symbol)) return reinterpret_cast<void*>(p);
        }
        DWORD needed = 0;
        std::vector<HMODULE> mods(128);
        if (EnumProcessModules(GetCurrentProcess(), mods.data(),
                               static_cast<DWORD>(mods.size() * sizeof(HMODULE)), &needed)) {
            if (needed > mods.size() * sizeof(HMODULE)) {
                mods.resize(needed / sizeof(HMODULE));
                if (!EnumProcessModules(GetCurrentProcess(), mods.data(),
                                        static_cast<DWORD>(mods.size() * sizeof(HMODULE)), &needed)) {
                    needed = 0;
                }
            }
            const size_t count = needed / sizeof(HMODULE);
            for (size_t i = 0; i < count; ++i) {
                if (skip_self && mods[i] == self_exe) continue;
                if (FARPROC p = GetProcAddress(mods[i], symbol)) return reinterpret_cast<void*>(p);
            }
        }
        set_dl_err_win("GetProcAddress", symbol, ERROR_PROC_NOT_FOUND);
        return nullptr;
    }
    FARPROC p = GetProcAddress(reinterpret_cast<HMODULE>(handle), symbol);
    if (!p) {
        set_dl_err_win("GetProcAddress", symbol, GetLastError());
        return nullptr;
    }
    return reinterpret_cast<void*>(p);
}

int dlclose(void* handle) {
    g_dl_has_err = false;
    if (!handle) return 0;
    HMODULE self = GetModuleHandleW(nullptr);
    if (reinterpret_cast<HMODULE>(handle) == self) return 0;
    if (!FreeLibrary(reinterpret_cast<HMODULE>(handle))) {
        set_dl_err_win("FreeLibrary", nullptr, GetLastError());
        return -1;
    }
    return 0;
}

char* dlerror(void) {
    if (!g_dl_has_err) return nullptr;
    g_dl_has_err = false;
    return g_dl_err.empty() ? nullptr : g_dl_err.data();
}

int dladdr(const void* addr, Dl_info* info) {
    if (!addr || !info) return 0;
    std::memset(info, 0, sizeof(*info));
    HMODULE h = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(addr), &h) || !h) {
        return 0;
    }
    wchar_t wbuf[4096];
    const DWORD n = GetModuleFileNameW(h, wbuf, static_cast<DWORD>(sizeof(wbuf) / sizeof(wbuf[0])));
    if (n > 0 && n < sizeof(wbuf) / sizeof(wbuf[0])) {
        g_dladdr_fname = wide_to_utf8(wbuf);
        info->dli_fname = g_dladdr_fname.c_str();
    }
    info->dli_fbase = reinterpret_cast<void*>(h);
    return 1;
}

}  /* extern "C" */

#endif /* _WIN32 */
