/* compat_mman.cpp -- Win32 mmap/munmap/mprotect/mlock/madvise/memfd_create implementation.
 *
 * CRITICAL FIX for `.omni` v1.0 containers (`core/format/omni.h`):
 *   `.omni` embeds the RAD2 weights section at 4 KiB (`0x1000`) alignment, whereas Win32
 *   `MapViewOfFile` strictly requires 64 KiB (`dwAllocationGranularity`) file offset alignment.
 *   `mmap()` rounds `offset` down to `dwAllocationGranularity`, maps `length + delta`, returns
 *   `(char*)view + delta`, and records `returned_ptr -> {view, mapped_bytes}` so `munmap()`
 *   unmaps `view` cleanly via `UnmapViewOfFile(view)`.
 */
#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#include <io.h>
#include <fcntl.h>

#include <sys/mman.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

uint64_t alloc_granularity() {
    static const uint64_t g = []() -> uint64_t {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwAllocationGranularity >= 4096u ? si.dwAllocationGranularity : 65536u;
    }();
    return g;
}

uint64_t page_size() {
    static const uint64_t p = []() -> uint64_t {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize >= 4096u ? si.dwPageSize : 4096u;
    }();
    return p;
}

DWORD prot_to_page_protect(int prot, bool copy_on_write) {
    if (prot == PROT_NONE) return PAGE_NOACCESS;
    const bool r = (prot & PROT_READ) != 0;
    const bool w = (prot & PROT_WRITE) != 0;
    const bool x = (prot & PROT_EXEC) != 0;
    if (copy_on_write && w) {
        return x ? PAGE_EXECUTE_WRITECOPY : PAGE_WRITECOPY;
    }
    if (x) {
        if (w) return PAGE_EXECUTE_READWRITE;
        return r ? PAGE_EXECUTE_READ : PAGE_EXECUTE;
    }
    if (w) return PAGE_READWRITE;
    if (r) return PAGE_READONLY;
    return PAGE_NOACCESS;
}

int win_err_to_errno(DWORD err) {
    switch (err) {
    case ERROR_ACCESS_DENIED:    return EACCES;
    case ERROR_INVALID_HANDLE:   return EBADF;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY:
    case ERROR_COMMITMENT_LIMIT: return ENOMEM;
    case ERROR_INVALID_PARAMETER:
    case ERROR_MAPPED_ALIGNMENT: return EINVAL;
    default:                     return EIO;
    }
}

struct MappingRec {
    void*  view_base    = nullptr;
    size_t mapped_bytes = 0;
    bool   is_file_view = false;
};

struct LockSpan {
    uintptr_t base = 0;
    size_t    len  = 0;
};

std::mutex& map_mu() {
    static auto* m = new std::mutex();
    return *m;
}

std::unordered_map<void*, MappingRec>& map_table() {
    static auto* t = new std::unordered_map<void*, MappingRec>();
    return *t;
}

std::mutex& lock_mu() {
    static auto* m = new std::mutex();
    return *m;
}

std::vector<LockSpan>& lock_spans() {
    static auto* v = new std::vector<LockSpan>();
    return *v;
}

size_t g_ws_locked_total = 0;
SIZE_T g_ws_min_base = 0;
SIZE_T g_ws_max_base = 0;
bool   g_ws_base_init = false;

void sync_working_set(size_t target_locked) {
    HANDLE proc = GetCurrentProcess();
    if (!g_ws_base_init) {
        DWORD flags = 0;
        if (!GetProcessWorkingSetSizeEx(proc, &g_ws_min_base, &g_ws_max_base, &flags)) return;
        g_ws_base_init = true;
    }
    constexpr SIZE_T kHeadroom = 16u << 20;
    const SIZE_T need_min = g_ws_min_base + target_locked + (target_locked > 0 ? kHeadroom : 0);
    const SIZE_T need_max = std::max(g_ws_max_base, need_min + kHeadroom);
    (void)SetProcessWorkingSetSizeEx(proc, need_min, need_max,
                                     QUOTA_LIMITS_HARDWS_MIN_DISABLE |
                                     QUOTA_LIMITS_HARDWS_MAX_DISABLE);
}

void reconcile_lock_spans_unlocked(uintptr_t lo, uintptr_t hi) {
    size_t freed = 0;
    auto& spans = lock_spans();
    std::vector<LockSpan> next;
    next.reserve(spans.size());
    for (const LockSpan& s : spans) {
        const uintptr_t s_lo = s.base;
        const uintptr_t s_hi = s.base + s.len;
        if (s_hi <= lo || s_lo >= hi) {
            next.push_back(s);
            continue;
        }
        const uintptr_t cut_lo = std::max(s_lo, lo);
        const uintptr_t cut_hi = std::min(s_hi, hi);
        freed += static_cast<size_t>(cut_hi - cut_lo);
        if (s_lo < cut_lo) next.push_back(LockSpan{s_lo, static_cast<size_t>(cut_lo - s_lo)});
        if (cut_hi < s_hi) next.push_back(LockSpan{cut_hi, static_cast<size_t>(s_hi - cut_hi)});
    }
    spans.swap(next);
    if (freed > 0) {
        g_ws_locked_total = (freed < g_ws_locked_total) ? (g_ws_locked_total - freed) : 0;
        sync_working_set(g_ws_locked_total);
    }
}

}  /* namespace */

extern "C" {

void* mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) {
    if (length == 0) {
        errno = EINVAL;
        return MAP_FAILED;
    }

    const bool is_anon = (flags & MAP_ANONYMOUS) != 0 || fd < 0;
    if (is_anon) {
        if ((flags & MAP_FIXED) != 0 && addr != nullptr) {
            /* Re-protect or commit/decommit inside an existing VirtualAlloc reservation. */
            if (prot == PROT_NONE) {
                if (!VirtualFree(addr, length, MEM_DECOMMIT)) {
                    DWORD oldp = 0;
                    if (!VirtualProtect(addr, length, PAGE_NOACCESS, &oldp)) {
                        errno = win_err_to_errno(GetLastError());
                        return MAP_FAILED;
                    }
                }
                return addr;
            }
            const DWORD wp = prot_to_page_protect(prot, false);
            void* p = VirtualAlloc(addr, length, MEM_COMMIT, wp);
            if (!p) {
                errno = win_err_to_errno(GetLastError());
                return MAP_FAILED;
            }
            return p;
        }

        const bool reserve_only = (prot == PROT_NONE) || ((flags & MAP_NORESERVE) != 0 && prot == PROT_NONE);
        const DWORD alloc_type = reserve_only ? MEM_RESERVE : (MEM_RESERVE | MEM_COMMIT);
        const DWORD wp = reserve_only ? PAGE_NOACCESS : prot_to_page_protect(prot, false);
        void* p = VirtualAlloc(addr, length, alloc_type, wp);
        if (!p) {
            errno = win_err_to_errno(GetLastError());
            return MAP_FAILED;
        }
        {
            std::lock_guard<std::mutex> lk(map_mu());
            map_table()[p] = MappingRec{p, length, false};
        }
        return p;
    }

    /* File-backed mapping with 64 KiB floor alignment (critical for .omni 0x1000 offsets!). */
    if (offset < 0) {
        errno = EINVAL;
        return MAP_FAILED;
    }
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1 || osfh == 0) {
        errno = EBADF;
        return MAP_FAILED;
    }
    HANDLE hfile = reinterpret_cast<HANDLE>(osfh);

    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(hfile, &fsz) || fsz.QuadPart <= 0) {
        errno = EINVAL;
        return MAP_FAILED;
    }

    const uint64_t pg   = page_size();
    const uint64_t gran = alloc_granularity();
    const uint64_t uoff = static_cast<uint64_t>(offset);
    if ((uoff & (pg - 1u)) != 0 || uoff >= static_cast<uint64_t>(fsz.QuadPart)) {
        errno = EINVAL;
        return MAP_FAILED;
    }
    const uint64_t aligned_off = uoff & ~(gran - 1u);
    const uint64_t delta = uoff - aligned_off;
    if (length > std::numeric_limits<size_t>::max() - static_cast<size_t>(delta)) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    uint64_t map_len = static_cast<uint64_t>(length) + delta;
    const uint64_t max_avail = static_cast<uint64_t>(fsz.QuadPart) - aligned_off;
    if (map_len > max_avail) {
        map_len = max_avail;
    }

    const bool is_private = (flags & MAP_PRIVATE) != 0;
    const bool want_write = (prot & PROT_WRITE) != 0;
    const bool want_exec  = (prot & PROT_EXEC) != 0;

    DWORD fl_protect = PAGE_READONLY;
    DWORD dw_access  = FILE_MAP_READ;
    if (want_write) {
        if (is_private) {
            fl_protect = want_exec ? PAGE_EXECUTE_READ : PAGE_READONLY;
            dw_access  = FILE_MAP_COPY | (want_exec ? FILE_MAP_EXECUTE : 0u);
        } else {
            fl_protect = want_exec ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE;
            dw_access  = FILE_MAP_WRITE | FILE_MAP_READ | (want_exec ? FILE_MAP_EXECUTE : 0u);
        }
    } else if (want_exec) {
        fl_protect = PAGE_EXECUTE_READ;
        dw_access  = FILE_MAP_READ | FILE_MAP_EXECUTE;
    }

    /* Reopen with FILE_SHARE_DELETE when possible so concurrent unlink/rename behaves like POSIX. */
    HANDLE hmap_src = hfile;
    HANDLE hreopen  = INVALID_HANDLE_VALUE;
    const DWORD reopen_access = (want_write && !is_private)
                                    ? (GENERIC_READ | GENERIC_WRITE)
                                    : GENERIC_READ;
    hreopen = ReOpenFile(hfile, reopen_access,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);
    if (hreopen != INVALID_HANDLE_VALUE) {
        hmap_src = hreopen;
    }

    HANDLE hmap = CreateFileMappingW(hmap_src, nullptr, fl_protect, 0, 0, nullptr);
    if (!hmap) {
        const DWORD err = GetLastError();
        if (hreopen != INVALID_HANDLE_VALUE) CloseHandle(hreopen);
        errno = win_err_to_errno(err);
        return MAP_FAILED;
    }

    void* view = MapViewOfFile(hmap, dw_access,
                               static_cast<DWORD>(aligned_off >> 32),
                               static_cast<DWORD>(aligned_off & 0xffffffffu),
                               static_cast<SIZE_T>(map_len));
    const DWORD map_err = view ? 0 : GetLastError();
    CloseHandle(hmap);
    if (hreopen != INVALID_HANDLE_VALUE) CloseHandle(hreopen);

    if (!view) {
        errno = win_err_to_errno(map_err);
        return MAP_FAILED;
    }

    void* ret = static_cast<uint8_t*>(view) + delta;
    {
        std::lock_guard<std::mutex> lk(map_mu());
        map_table()[ret] = MappingRec{view, static_cast<size_t>(map_len), true};
    }
    return ret;
}

int munmap(void* addr, size_t length) {
    if (!addr || length == 0) {
        errno = EINVAL;
        return -1;
    }
    MappingRec rec{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(map_mu());
        auto it = map_table().find(addr);
        if (it != map_table().end()) {
            rec = it->second;
            found = true;
        }
    }
    if (found) {
        BOOL ok = rec.is_file_view
            ? UnmapViewOfFile(rec.view_base)
            : VirtualFree(rec.view_base, 0, MEM_RELEASE);
        if (!ok) {
            errno = win_err_to_errno(GetLastError());
            return -1;
        }
        {
            std::lock_guard<std::mutex> lk(map_mu());
            map_table().erase(addr);
        }
        {
            std::lock_guard<std::mutex> lk(lock_mu());
            const uintptr_t lo = reinterpret_cast<uintptr_t>(rec.view_base);
            const uintptr_t hi = lo + rec.mapped_bytes;
            if (hi > lo) reconcile_lock_spans_unlocked(lo, hi);
        }
        return 0;
    }
    /* Fallback for untracked pointers: try file view first, then VirtualFree. */
    if (UnmapViewOfFile(addr)) return 0;
    if (VirtualFree(addr, 0, MEM_RELEASE)) return 0;
    errno = win_err_to_errno(GetLastError());
    return -1;
}

int mprotect(void* addr, size_t length, int prot) {
    if (!addr || length == 0) {
        errno = EINVAL;
        return -1;
    }
    uintptr_t cur = reinterpret_cast<uintptr_t>(addr);
    if (length > std::numeric_limits<uintptr_t>::max() - cur) {
        errno = ENOMEM;
        return -1;
    }
    const uintptr_t end = cur + length;
    while (cur < end) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(reinterpret_cast<void*>(cur), &mbi, sizeof(mbi)) == 0) {
            errno = win_err_to_errno(GetLastError());
            return -1;
        }
        const uintptr_t reg_end = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
        const size_t chunk = static_cast<size_t>(std::min(end, reg_end) - cur);
        const bool is_cow_file =
            (mbi.Type == MEM_MAPPED) &&
            (mbi.AllocationProtect == PAGE_READONLY ||
             mbi.AllocationProtect == PAGE_WRITECOPY ||
             mbi.AllocationProtect == PAGE_EXECUTE_READ ||
             mbi.AllocationProtect == PAGE_EXECUTE_WRITECOPY);
        const DWORD wp = prot_to_page_protect(prot, is_cow_file);
        if (mbi.State == MEM_RESERVE) {
            if (prot != PROT_NONE) {
                if (!VirtualAlloc(reinterpret_cast<void*>(cur), chunk, MEM_COMMIT, wp)) {
                    errno = win_err_to_errno(GetLastError());
                    return -1;
                }
            }
        } else if (mbi.State == MEM_COMMIT) {
            DWORD oldp = 0;
            if (!VirtualProtect(reinterpret_cast<void*>(cur), chunk, wp, &oldp)) {
                errno = win_err_to_errno(GetLastError());
                return -1;
            }
        } else {
            errno = ENOMEM;
            return -1;
        }
        cur += chunk;
    }
    return 0;
}

int madvise(void* addr, size_t length, int advice) {
    if (!addr || length == 0) return 0;
    if (advice == MADV_WILLNEED) {
        WIN32_MEMORY_RANGE_ENTRY entry{};
        entry.VirtualAddress = addr;
        entry.NumberOfBytes  = length;
        (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
    }
    /* MADV_DONTNEED / MADV_SEQUENTIAL / MADV_RANDOM / MADV_NORMAL are advisory no-ops on Win32. */
    return 0;
}

int mlock(const void* addr, size_t len) {
    if (!addr || len == 0) return 0;
    const uint64_t pg = page_size();
    const uintptr_t lo = reinterpret_cast<uintptr_t>(addr) & ~(static_cast<uintptr_t>(pg) - 1u);
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(addr) + len + static_cast<uintptr_t>(pg) - 1u) &
                         ~(static_cast<uintptr_t>(pg) - 1u);
    const size_t span = static_cast<size_t>(hi - lo);

    std::lock_guard<std::mutex> lk(lock_mu());
    sync_working_set(g_ws_locked_total + span);
    if (!VirtualLock(reinterpret_cast<void*>(lo), span)) {
        const DWORD err = GetLastError();
        sync_working_set(g_ws_locked_total);
        errno = (err == ERROR_WORKING_SET_QUOTA || err == ERROR_NOT_ENOUGH_QUOTA)
                    ? ENOMEM
                    : win_err_to_errno(err);
        return -1;
    }
    lock_spans().push_back(LockSpan{lo, span});
    g_ws_locked_total += span;
    return 0;
}

int mlock2(const void* addr, size_t len, unsigned int flags) {
    /* MLOCK_ONFAULT: Win32 has no fault-on-lock equivalent; fall back to VirtualLock. */
    (void)flags;
    return mlock(addr, len);
}

int munlock(const void* addr, size_t len) {
    if (!addr || len == 0) return 0;
    const uint64_t pg = page_size();
    const uintptr_t lo = reinterpret_cast<uintptr_t>(addr) & ~(static_cast<uintptr_t>(pg) - 1u);
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(addr) + len + static_cast<uintptr_t>(pg) - 1u) &
                         ~(static_cast<uintptr_t>(pg) - 1u);
    const size_t span = static_cast<size_t>(hi - lo);

    std::lock_guard<std::mutex> lk(lock_mu());
    if (!VirtualUnlock(reinterpret_cast<void*>(lo), span)) {
        const DWORD err = GetLastError();
        if (err != ERROR_NOT_LOCKED) {
            errno = win_err_to_errno(err);
            return -1;
        }
    }
    /* Reconcile tracked lock spans (handles exact AND partial munlock without leaking g_ws_locked_total). */
    reconcile_lock_spans_unlocked(lo, hi);
    return 0;
}

int msync(void* addr, size_t length, int flags) {
    (void)flags;
    if (!addr || length == 0) return 0;
    if (!FlushViewOfFile(addr, length)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    return 0;
}

int mincore(void* addr, size_t length, unsigned char* vec) {
    if (!addr || !vec || length == 0) {
        errno = EINVAL;
        return -1;
    }
    const size_t pg = static_cast<size_t>(page_size());
    const uintptr_t raw = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t base = raw & ~(static_cast<uintptr_t>(pg) - 1u);
    const size_t lead = static_cast<size_t>(raw - base);
    const size_t npages = (lead + length + pg - 1) / pg;
    std::memset(vec, 0, npages);
    /* Query actual residency via QueryWorkingSetEx in chunks of 256 pages. */
    constexpr size_t kBatch = 256;
    PSAPI_WORKING_SET_EX_INFORMATION info[kBatch];
    for (size_t i = 0; i < npages; i += kBatch) {
        const size_t n = std::min(kBatch, npages - i);
        for (size_t k = 0; k < n; ++k) {
            info[k].VirtualAddress = reinterpret_cast<void*>(base + (i + k) * pg);
            info[k].VirtualAttributes.Flags = 0;
        }
        if (!QueryWorkingSetEx(GetCurrentProcess(), info, static_cast<DWORD>(n * sizeof(info[0])))) {
            errno = win_err_to_errno(GetLastError());
            return -1;
        }
        for (size_t k = 0; k < n; ++k) {
            vec[i + k] = info[k].VirtualAttributes.Valid ? 1u : 0u;
        }
    }
    return 0;
}

int memfd_create(const char* name, unsigned int flags) {
    (void)name;
    wchar_t tmp_dir[4096];
    const DWORD dlen = GetTempPathW(static_cast<DWORD>(sizeof(tmp_dir) / sizeof(tmp_dir[0])), tmp_dir);
    if (dlen == 0 || dlen >= sizeof(tmp_dir) / sizeof(tmp_dir[0])) {
        errno = EIO;
        return -1;
    }
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = (flags & MFD_CLOEXEC) ? FALSE : TRUE;

    LARGE_INTEGER ctr{};
    for (int attempt = 0; attempt < 128; ++attempt) {
        QueryPerformanceCounter(&ctr);
        wchar_t fname[96];
        std::swprintf(fname, sizeof(fname) / sizeof(fname[0]), L"rad-memfd-%lu-%llx-%d.tmp",
                      static_cast<unsigned long>(GetCurrentProcessId()),
                      static_cast<unsigned long long>(ctr.QuadPart), attempt);
        std::wstring full(tmp_dir, dlen);
        if (!full.empty() && full.back() != L'\\') full.push_back(L'\\');
        full += fname;
        HANDLE h = CreateFileW(full.c_str(),
                               GENERIC_READ | GENERIC_WRITE | FILE_READ_ATTRIBUTES,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               &sa,
                               CREATE_NEW,
                               FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                               nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD err = GetLastError();
            if (err == ERROR_FILE_EXISTS) continue;
            errno = win_err_to_errno(err);
            return -1;
        }
        const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDWR | _O_BINARY);
        if (fd < 0) {
            CloseHandle(h);
            errno = EMFILE;
            return -1;
        }
        return fd;
    }
    errno = EEXIST;
    return -1;
}

}  /* extern "C" */

#endif /* _WIN32 */
