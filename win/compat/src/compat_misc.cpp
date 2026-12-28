/* compat_misc.cpp -- Win32 POSIX file I/O, stat, flock, dirent, temp files, time, and thread shims.
 *
 * Key design choices (fixing bugs audited in external Windows ports):
 *   - 64-bit FILETIME -> timespec/int64_t (Y2038-safe).
 *   - Concurrent pread via ReOpenFile(FILE_FLAG_OVERLAPPED); pwrite & ftruncate issue
 *     FSCTL_SET_SPARSE before file growth to avoid NTFS synchronous multi-GB zero-fill stalls.
 *   - Real LockFileEx/UnlockFileEx for flock() (LOCK_SH/LOCK_EX/LOCK_NB/LOCK_UN).
 *   - Real CreateHardLinkW for link(); never destructive rename().
 *   - Cryptographic random suffix + CREATE_NEW retry for mkdtemp/mkstemp/mkostemp, using %TEMP%
 *     for "/tmp/..." fallback paths instead of hardcoding C:\tmp.
 */
#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#include <psapi.h>
#include <io.h>
#include <direct.h>
#include <process.h>
#include <share.h>

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" BOOLEAN WINAPI SystemFunction036(PVOID RandomBuffer, ULONG RandomBufferLength);

namespace {

int win_err_to_errno(DWORD err) {
    switch (err) {
    case ERROR_SUCCESS:            return 0;
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
    case ERROR_INVALID_DRIVE:      return ENOENT;
    case ERROR_TOO_MANY_OPEN_FILES:return EMFILE;
    case ERROR_ACCESS_DENIED:
    case ERROR_WRITE_PROTECT:
    case ERROR_SHARING_VIOLATION:  return EACCES;
    case ERROR_LOCK_VIOLATION:     return EWOULDBLOCK;
    case ERROR_INVALID_HANDLE:     return EBADF;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY:        return ENOMEM;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS:     return EEXIST;
    case ERROR_DIR_NOT_EMPTY:      return ENOTEMPTY;
    case ERROR_DIRECTORY:          return ENOTDIR;
    case ERROR_INVALID_PARAMETER:
    case ERROR_INVALID_NAME:       return EINVAL;
    case ERROR_DISK_FULL:          return ENOSPC;
    case ERROR_BROKEN_PIPE:
    case ERROR_NO_DATA:            return EPIPE;
    case ERROR_NOT_SAME_DEVICE:    return EXDEV;
    case ERROR_CANT_RESOLVE_FILENAME:
    case ERROR_REPARSE_TAG_INVALID:return ELOOP;
    default:                       return EIO;
    }
}

std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

std::string wide_to_utf8(const wchar_t* w, int wlen = -1) {
    if (!w) return {};
    if (wlen == 0 || (wlen < 0 && !*w)) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, wlen, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    const size_t out_len = (wlen < 0) ? static_cast<size_t>(n - 1) : static_cast<size_t>(n);
    std::string s(out_len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, wlen, s.data(), n, nullptr, nullptr);
    return s;
}

std::string get_temp_dir_utf8() {
    wchar_t buf[MAX_PATH + 1];
    const DWORD n = GetTempPathW(MAX_PATH, buf);
    if (n == 0 || n > MAX_PATH) return ".";
    std::string s = wide_to_utf8(buf, static_cast<int>(n));
    while (s.size() > 1 && (s.back() == '\\' || s.back() == '/')) s.pop_back();
    return s;
}

/* Translate POSIX "/dev/null" -> "NUL" and normalize slashes. */
std::wstring path_to_wide(const char* path) {
    if (!path || !*path) return {};
    if (std::strcmp(path, "/dev/null") == 0) return L"NUL";
    std::string p(path);
    /* If caller passed a POSIX /tmp/... path and C:\tmp does not exist, redirect to %TEMP%. */
    if ((p == "/tmp" || p.rfind("/tmp/", 0) == 0) &&
        GetFileAttributesW(L"\\tmp") == INVALID_FILE_ATTRIBUTES) {
        const std::string td = get_temp_dir_utf8();
        p = td + p.substr(4);
    }
    for (char& c : p) if (c == '/') c = '\\';
    return utf8_to_wide(p.c_str());
}

/* Convert Windows FILETIME (100ns intervals since 1601-01-01) to POSIX timespec (since 1970-01-01). */
void filetime_to_timespec(const FILETIME& ft, struct timespec* ts, int64_t* sec_out) {
    constexpr uint64_t kEpochDiff100ns = 116444736000000000ULL;
    const uint64_t t = (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
    int64_t sec = 0;
    long nsec = 0;
    if (t >= kEpochDiff100ns) {
        const uint64_t unix100 = t - kEpochDiff100ns;
        sec  = static_cast<int64_t>(unix100 / 10000000ULL);
        nsec = static_cast<long>((unix100 % 10000000ULL) * 100ULL);
    }
    if (ts) {
        ts->tv_sec  = static_cast<time_t>(sec);
        ts->tv_nsec = nsec;
    }
    if (sec_out) *sec_out = sec;
}

std::string normalize_win_final_path(const wchar_t* wout, DWORD n) {
    if (!wout || n == 0) return {};
    std::wstring norm;
    if (n > 8 && std::wcsncmp(wout, L"\\\\?\\UNC\\", 8) == 0) {
        norm = L"\\\\";
        norm.append(wout + 8, n - 8);
    } else if (n > 4 && std::wcsncmp(wout, L"\\\\?\\", 4) == 0) {
        norm.assign(wout + 4, n - 4);
    } else {
        norm.assign(wout, n);
    }
    return wide_to_utf8(norm.data(), static_cast<int>(norm.size()));
}

void fill_stat_from_bhfi(const BY_HANDLE_FILE_INFORMATION& bi, bool is_symlink, struct stat* st) {
    std::memset(st, 0, sizeof(*st));
    st->st_dev   = static_cast<uint64_t>(bi.dwVolumeSerialNumber);
    st->st_ino   = (static_cast<uint64_t>(bi.nFileIndexHigh) << 32) | bi.nFileIndexLow;
    /* Preserve exact nNumberOfLinks (including 0 after NTFS POSIX unlink so table_share detects
     * unlinked orphan files cleanly). */
    st->st_nlink = bi.nNumberOfLinks;
    st->st_uid   = 0;
    st->st_gid   = 0;
    st->st_size  = (static_cast<int64_t>(bi.nFileSizeHigh) << 32) | bi.nFileSizeLow;
    st->st_blksize = 4096;
    st->st_blocks  = (st->st_size + 511) / 512;

    if (is_symlink) {
        st->st_mode = S_IFLNK | 0700u;
    } else if (bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
        st->st_mode = S_IFDIR | 0700u;
    } else {
        st->st_mode = S_IFREG | ((bi.dwFileAttributes & FILE_ATTRIBUTE_READONLY) ? 0400u : 0600u);
    }
    filetime_to_timespec(bi.ftLastAccessTime, &st->st_atim, &st->st_atime);
    filetime_to_timespec(bi.ftLastWriteTime,  &st->st_mtim, &st->st_mtime);
    filetime_to_timespec(bi.ftCreationTime,   &st->st_ctim, &st->st_ctime);
}

int stat_path_impl(const char* path, bool follow_links, struct stat* st) {
    if (!path || !*path || !st) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wpath = path_to_wide(path);
    if (wpath.empty()) {
        errno = EINVAL;
        return -1;
    }
    DWORD flags = FILE_FLAG_BACKUP_SEMANTICS;
    if (!follow_links) flags |= FILE_FLAG_OPEN_REPARSE_POINT;

    HANDLE h = CreateFileW(wpath.c_str(),
                           FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr,
                           OPEN_EXISTING,
                           flags,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    BY_HANDLE_FILE_INFORMATION bi{};
    const BOOL ok = GetFileInformationByHandle(h, &bi);
    const DWORD err = ok ? 0 : GetLastError();
    CloseHandle(h);
    if (!ok) {
        errno = win_err_to_errno(err);
        return -1;
    }
    const bool is_link = !follow_links && ((bi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0);
    fill_stat_from_bhfi(bi, is_link, st);
    return 0;
}

void try_set_sparse(HANDLE h) {
    DWORD ret = 0;
    (void)DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr);
}

std::mutex& pread_fallback_mu() {
    static auto* m = new std::mutex();
    return *m;
}

struct FlockRec {
    int      mode = 0;
    uint64_t tag_off = 0;
};
std::mutex& flock_state_mu() {
    static auto* mu = new std::mutex();
    return *mu;
}
std::unordered_map<int, FlockRec>& flock_state_map() {
    static auto* m = new std::unordered_map<int, FlockRec>();
    return *m;
}
void flock_clear_fd(int fd) {
    if (fd < 0) return;
    std::lock_guard<std::mutex> lk(flock_state_mu());
    flock_state_map().erase(fd);
}
uint64_t flock_alloc_tag() {
    static std::atomic<uint64_t> seq{1};
    const uint64_t pid16 = static_cast<uint64_t>(GetCurrentProcessId() & 0xFFFFu);
    const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed) & 0xFFFFFFFFFFULL;
    /* Distinct byte offset in [0x70000000_00000000, 0x7FFEFFFF_FFFFFFFF] — far beyond any real
     * file size and disjoint from the advisory lock sentinel at 0x7FFFFFFF_FFFFFFFF. */
    return 0x7000000000000000ULL | (pid16 << 40) | n;
}
constexpr DWORD kFlockOffLo = 0xFFFFFFFFu;
constexpr DWORD kFlockOffHi = 0x7FFFFFFFu;

}  /* namespace */

struct rad_win_dir {
    HANDLE          hfind = INVALID_HANDLE_VALUE;
    WIN32_FIND_DATAW fdata{};
    bool            first = true;
    bool            eof   = false;
    std::wstring    pattern;
    struct dirent   ent{};
};

extern "C" {

/* ------------------------------------------------------------------ env / time / string */

int rad_win_setenv(const char* name, const char* value, int overwrite) {
    if (!name || !*name || std::strchr(name, '=') != nullptr) {
        errno = EINVAL;
        return -1;
    }
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    if (_putenv_s(name, value ? value : "") != 0) {
        errno = EINVAL;
        return -1;
    }
    return 0;
}

int rad_win_unsetenv(const char* name) {
    if (!name || !*name || std::strchr(name, '=') != nullptr) {
        errno = EINVAL;
        return -1;
    }
    if (_putenv_s(name, "") != 0) {
        errno = EINVAL;
        return -1;
    }
    return 0;
}

struct tm* rad_win_gmtime_r(const time_t* timer, struct tm* result) {
    if (!timer || !result) return nullptr;
    return gmtime_s(result, timer) == 0 ? result : nullptr;
}

struct tm* rad_win_localtime_r(const time_t* timer, struct tm* result) {
    if (!timer || !result) return nullptr;
    return localtime_s(result, timer) == 0 ? result : nullptr;
}

time_t rad_win_timegm(struct tm* tm) {
    if (!tm) return static_cast<time_t>(-1);
    return _mkgmtime64(tm);
}

char* rad_win_strndup(const char* s, size_t n) {
    if (!s) return nullptr;
    size_t len = 0;
    while (len < n && s[len] != '\0') ++len;
    char* p = static_cast<char*>(std::malloc(len + 1));
    if (!p) return nullptr;
    std::memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

char* rad_win_strtok_r(char* str, const char* delim, char** saveptr) {
    return strtok_s(str, delim, saveptr);
}

ssize_t rad_win_getline(char** lineptr, size_t* n, FILE* stream) {
    if (!lineptr || !n || !stream) {
        errno = EINVAL;
        return -1;
    }
    if (*lineptr == nullptr || *n == 0) {
        *n = 128;
        *lineptr = static_cast<char*>(std::malloc(*n));
        if (!*lineptr) {
            errno = ENOMEM;
            return -1;
        }
    }
    size_t pos = 0;
    for (;;) {
        const int c = std::fgetc(stream);
        if (c == EOF) {
            if (pos == 0) return -1;
            break;
        }
        if (pos + 2 > *n) {
            const size_t new_n = (*n) * 2;
            char* np = static_cast<char*>(std::realloc(*lineptr, new_n));
            if (!np) {
                errno = ENOMEM;
                return -1;
            }
            *lineptr = np;
            *n = new_n;
        }
        (*lineptr)[pos++] = static_cast<char>(c);
        if (c == '\n') break;
    }
    (*lineptr)[pos] = '\0';
    return static_cast<ssize_t>(pos);
}

int rad_win_dprintf(int fd, const char* fmt, ...) {
    if (fd < 0 || !fmt) {
        errno = EINVAL;
        return -1;
    }
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    const int needed = std::vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    if (needed < 0) {
        va_end(ap2);
        return -1;
    }
    std::string buf(static_cast<size_t>(needed) + 1, '\0');
    std::vsnprintf(buf.data(), buf.size(), fmt, ap2);
    va_end(ap2);
    size_t off = 0;
    const size_t total = static_cast<size_t>(needed);
    while (off < total) {
        const ssize_t w = rad_win_write(fd, buf.data() + off, total - off);
        if (w <= 0) return -1;
        off += static_cast<size_t>(w);
    }
    return needed;
}

int rad_win_gettimeofday_i64(int64_t* sec, int64_t* usec) {
    FILETIME ft{};
    GetSystemTimePreciseAsFileTime(&ft);
    struct timespec ts{};
    int64_t s = 0;
    filetime_to_timespec(ft, &ts, &s);
    if (sec)  *sec  = s;
    if (usec) *usec = static_cast<int64_t>(ts.tv_nsec / 1000);
    return 0;
}

int rad_win_gettimeofday(struct timeval* tv, void* tz) {
    (void)tz;
    if (!tv) return 0;
    int64_t s = 0, us = 0;
    rad_win_gettimeofday_i64(&s, &us);
    tv->tv_sec  = static_cast<long>(s);
    tv->tv_usec = static_cast<long>(us);
    return 0;
}

int rad_win_clock_gettime(int clk_id, struct timespec* tp) {
    if (!tp) {
        errno = EINVAL;
        return -1;
    }
    if (clk_id == CLOCK_MONOTONIC) {
        static const LARGE_INTEGER freq = []() {
            LARGE_INTEGER f{};
            QueryPerformanceFrequency(&f);
            return f;
        }();
        LARGE_INTEGER ctr{};
        QueryPerformanceCounter(&ctr);
        const int64_t sec = ctr.QuadPart / freq.QuadPart;
        const int64_t rem = ctr.QuadPart % freq.QuadPart;
        tp->tv_sec  = static_cast<time_t>(sec);
        tp->tv_nsec = static_cast<long>((rem * 1000000000LL) / freq.QuadPart);
        return 0;
    }
    if (clk_id == CLOCK_PROCESS_CPUTIME_ID || clk_id == CLOCK_THREAD_CPUTIME_ID) {
        FILETIME ct{}, et{}, kt{}, ut{};
        const BOOL ok = (clk_id == CLOCK_PROCESS_CPUTIME_ID)
            ? GetProcessTimes(GetCurrentProcess(), &ct, &et, &kt, &ut)
            : GetThreadTimes(GetCurrentThread(), &ct, &et, &kt, &ut);
        if (!ok) {
            errno = win_err_to_errno(GetLastError());
            return -1;
        }
        const uint64_t t100 =
            ((static_cast<uint64_t>(kt.dwHighDateTime) << 32) | kt.dwLowDateTime) +
            ((static_cast<uint64_t>(ut.dwHighDateTime) << 32) | ut.dwLowDateTime);
        tp->tv_sec  = static_cast<time_t>(t100 / 10000000ULL);
        tp->tv_nsec = static_cast<long>((t100 % 10000000ULL) * 100ULL);
        return 0;
    }
    FILETIME ft{};
    GetSystemTimePreciseAsFileTime(&ft);
    filetime_to_timespec(ft, tp, nullptr);
    return 0;
}

/* ------------------------------------------------------------------ open / fd / pread / pwrite */

int rad_win_open(const char* path, int flags, ...) {
    if (!path || !*path) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wpath = path_to_wide(path);
    if (wpath.empty()) {
        errno = EINVAL;
        return -1;
    }

    const int acc = flags & 3;
    DWORD access = GENERIC_READ | FILE_READ_ATTRIBUTES;
    if (acc == O_WRONLY)      access = GENERIC_WRITE | FILE_READ_ATTRIBUTES;
    else if (acc == O_RDWR)   access = GENERIC_READ | GENERIC_WRITE | FILE_READ_ATTRIBUTES;
    if (flags & O_APPEND) {
        access = (acc == O_RDWR ? GENERIC_READ : 0u) |
                 FILE_APPEND_DATA | FILE_WRITE_ATTRIBUTES | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
        if (flags & O_TRUNC) access |= FILE_WRITE_DATA;
    }

    /* Never combine CREATE_ALWAYS / TRUNCATE_EXISTING with O_NOFOLLOW before verifying the target
     * is not a reparse point (prevents clobbering symlinks). */
    DWORD disp = OPEN_EXISTING;
    bool deferred_trunc = false;
    if ((flags & O_NOFOLLOW) && (flags & O_TRUNC) && !(flags & O_EXCL)) {
        disp = (flags & O_CREAT) ? OPEN_ALWAYS : OPEN_EXISTING;
        deferred_trunc = true;
    } else if ((flags & O_CREAT) && (flags & O_EXCL)) {
        disp = CREATE_NEW;
    } else if ((flags & O_CREAT) && (flags & O_TRUNC)) {
        disp = CREATE_ALWAYS;
    } else if (flags & O_CREAT) {
        disp = OPEN_ALWAYS;
    } else if (flags & O_TRUNC) {
        disp = TRUNCATE_EXISTING;
    }

    DWORD attr = FILE_ATTRIBUTE_NORMAL;
    if (flags & O_DIRECTORY) {
        attr |= FILE_FLAG_BACKUP_SEMANTICS;
        access = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
    }
    if (flags & O_NOFOLLOW) {
        attr |= FILE_FLAG_OPEN_REPARSE_POINT;
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = (flags & O_CLOEXEC) ? FALSE : TRUE;

    HANDLE h = CreateFileW(wpath.c_str(),
                           access,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           &sa,
                           disp,
                           attr,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        /* Support POSIX open(dir, O_RDONLY) (e.g., callers opening then fstat-checking S_ISREG). */
        if (err == ERROR_ACCESS_DENIED && acc == O_RDONLY && !(flags & (O_CREAT | O_TRUNC | O_DIRECTORY))) {
            const DWORD fattr = GetFileAttributesW(wpath.c_str());
            if (fattr != INVALID_FILE_ATTRIBUTES && (fattr & FILE_ATTRIBUTE_DIRECTORY)) {
                h = CreateFileW(wpath.c_str(),
                                FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                &sa, OPEN_EXISTING,
                                attr | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
            }
        }
        if (h == INVALID_HANDLE_VALUE) {
            errno = win_err_to_errno(err);
            return -1;
        }
    }

    if (flags & O_NOFOLLOW) {
        BY_HANDLE_FILE_INFORMATION bi{};
        if (!GetFileInformationByHandle(h, &bi)) {
            const DWORD err = GetLastError();
            CloseHandle(h);
            errno = win_err_to_errno(err);
            return -1;
        }
        if (bi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
            CloseHandle(h);
            errno = ELOOP;
            return -1;
        }
    }

    if (deferred_trunc) {
        FILE_END_OF_FILE_INFO eof{};
        eof.EndOfFile.QuadPart = 0;
        if (!SetFileInformationByHandle(h, FileEndOfFileInfo, &eof, sizeof(eof))) {
            const DWORD err = GetLastError();
            CloseHandle(h);
            errno = win_err_to_errno(err);
            return -1;
        }
    }

    if (flags & O_DIRECTORY) {
        BY_HANDLE_FILE_INFORMATION bi{};
        if (!GetFileInformationByHandle(h, &bi) ||
            !(bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
            CloseHandle(h);
            errno = ENOTDIR;
            return -1;
        }
    }

    int crt_flags = _O_BINARY;
    if (acc == O_RDONLY)    crt_flags |= _O_RDONLY;
    else if (acc == O_WRONLY) crt_flags |= _O_WRONLY;
    else                    crt_flags |= _O_RDWR;
    if (flags & O_APPEND)   crt_flags |= _O_APPEND;

    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), crt_flags);
    if (fd < 0) {
        CloseHandle(h);
        errno = EMFILE;
        return -1;
    }
    flock_clear_fd(fd);
    return fd;
}

int rad_win_fcntl(int fd, int cmd, ...) {
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) {
        errno = EBADF;
        return -1;
    }
    HANDLE h = reinterpret_cast<HANDLE>(osfh);
    int arg = 0;
    if (cmd == F_SETFD || cmd == F_SETFL || cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) {
        va_list ap;
        va_start(ap, cmd);
        arg = va_arg(ap, int);
        va_end(ap);
    }
    switch (cmd) {
    case F_GETFD: {
        DWORD fl = 0;
        if (!GetHandleInformation(h, &fl)) return 0;
        return (fl & HANDLE_FLAG_INHERIT) ? 0 : FD_CLOEXEC;
    }
    case F_SETFD: {
        const DWORD val = (arg & FD_CLOEXEC) ? 0u : HANDLE_FLAG_INHERIT;
        (void)SetHandleInformation(h, HANDLE_FLAG_INHERIT, val);
        return 0;
    }
    case F_GETFL:
        return 0;
    case F_SETFL:
        return 0;
    case F_DUPFD:
    case F_DUPFD_CLOEXEC: {
        const int nfd = _dup(fd);
        if (nfd < 0) return -1;
        if (cmd == F_DUPFD_CLOEXEC) {
            const intptr_t nh = _get_osfhandle(nfd);
            if (nh != -1) SetHandleInformation(reinterpret_cast<HANDLE>(nh), HANDLE_FLAG_INHERIT, 0);
        }
        return nfd;
    }
    default:
        errno = EINVAL;
        return -1;
    }
}

ssize_t rad_win_pread(int fd, void* buf, size_t count, off_t offset) {
    if (!buf && count > 0) {
        errno = EINVAL;
        return -1;
    }
    if (offset < 0) {
        errno = EINVAL;
        return -1;
    }
    if (count == 0) return 0;
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) {
        errno = EBADF;
        return -1;
    }
    HANDLE horig = reinterpret_cast<HANDLE>(osfh);

    /* Concurrent stateless read via ReOpenFile(FILE_FLAG_OVERLAPPED) so multi-threaded pread
     * calls never contend on or mutate the CRT file pointer. */
    HANDLE hov = ReOpenFile(horig, GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            FILE_FLAG_OVERLAPPED);
    if (hov != INVALID_HANDLE_VALUE) {
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ev) {
            CloseHandle(hov);
            errno = ENOMEM;
            return -1;
        }
        size_t done = 0;
        constexpr size_t kChunk = 1u << 30; /* 1 GiB max ReadFile chunk */
        while (done < count) {
            const DWORD want = static_cast<DWORD>(std::min(count - done, kChunk));
            const uint64_t pos = static_cast<uint64_t>(offset) + done;
            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(pos & 0xffffffffu);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ov.hEvent     = ev;
            ResetEvent(ev);
            DWORD got = 0;
            BOOL ok = ReadFile(hov, static_cast<uint8_t*>(buf) + done, want, &got, &ov);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    ok = GetOverlappedResult(hov, &ov, &got, TRUE);
                    if (!ok) {
                        const DWORD err2 = GetLastError();
                        if (err2 == ERROR_HANDLE_EOF) break;
                        CloseHandle(ev);
                        CloseHandle(hov);
                        errno = win_err_to_errno(err2);
                        return -1;
                    }
                } else if (err == ERROR_HANDLE_EOF) {
                    break;
                } else {
                    CloseHandle(ev);
                    CloseHandle(hov);
                    errno = win_err_to_errno(err);
                    return -1;
                }
            }
            if (got == 0) break;
            done += got;
            if (got < want) break;
        }
        CloseHandle(ev);
        CloseHandle(hov);
        return static_cast<ssize_t>(done);
    }

    /* Fallback for handles that cannot be reopened (e.g. non-overlapped devices): mutex + save/restore. */
    std::lock_guard<std::mutex> lk(pread_fallback_mu());
    LARGE_INTEGER zero{}, saved{}, target{};
    if (!SetFilePointerEx(horig, zero, &saved, FILE_CURRENT)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    target.QuadPart = offset;
    if (!SetFilePointerEx(horig, target, nullptr, FILE_BEGIN)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    size_t done = 0;
    constexpr size_t kChunk = 1u << 30;
    while (done < count) {
        const DWORD want = static_cast<DWORD>(std::min(count - done, kChunk));
        DWORD got = 0;
        if (!ReadFile(horig, static_cast<uint8_t*>(buf) + done, want, &got, nullptr)) {
            const DWORD err = GetLastError();
            (void)SetFilePointerEx(horig, saved, nullptr, FILE_BEGIN);
            if (err == ERROR_HANDLE_EOF) break;
            errno = win_err_to_errno(err);
            return -1;
        }
        if (got == 0) break;
        done += got;
        if (got < want) break;
    }
    (void)SetFilePointerEx(horig, saved, nullptr, FILE_BEGIN);
    return static_cast<ssize_t>(done);
}

ssize_t rad_win_pwrite(int fd, const void* buf, size_t count, off_t offset) {
    if (!buf && count > 0) {
        errno = EINVAL;
        return -1;
    }
    if (offset < 0) {
        errno = EINVAL;
        return -1;
    }
    if (count == 0) return 0;
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) {
        errno = EBADF;
        return -1;
    }
    HANDLE horig = reinterpret_cast<HANDLE>(osfh);

    /* Mark sparse before extending past EOF to avoid multi-GB synchronous NTFS zero-fill stalls. */
    LARGE_INTEGER cur_sz{};
    if (GetFileSizeEx(horig, &cur_sz) && offset > cur_sz.QuadPart + (1LL << 20)) {
        try_set_sparse(horig);
    }

    HANDLE hov = ReOpenFile(horig, GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            FILE_FLAG_OVERLAPPED);
    if (hov != INVALID_HANDLE_VALUE) {
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ev) {
            CloseHandle(hov);
            errno = ENOMEM;
            return -1;
        }
        size_t done = 0;
        constexpr size_t kChunk = 1u << 30;
        while (done < count) {
            const DWORD want = static_cast<DWORD>(std::min(count - done, kChunk));
            const uint64_t pos = static_cast<uint64_t>(offset) + done;
            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(pos & 0xffffffffu);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ov.hEvent     = ev;
            ResetEvent(ev);
            DWORD wrote = 0;
            BOOL ok = WriteFile(hov, static_cast<const uint8_t*>(buf) + done, want, &wrote, &ov);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    ok = GetOverlappedResult(hov, &ov, &wrote, TRUE);
                }
                if (!ok) {
                    const DWORD err2 = GetLastError();
                    CloseHandle(ev);
                    CloseHandle(hov);
                    errno = win_err_to_errno(err2);
                    return -1;
                }
            }
            done += wrote;
            if (wrote < want) break;
        }
        CloseHandle(ev);
        CloseHandle(hov);
        return static_cast<ssize_t>(done);
    }

    std::lock_guard<std::mutex> lk(pread_fallback_mu());
    LARGE_INTEGER zero{}, saved{}, target{};
    if (!SetFilePointerEx(horig, zero, &saved, FILE_CURRENT)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    target.QuadPart = offset;
    if (!SetFilePointerEx(horig, target, nullptr, FILE_BEGIN)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    size_t done = 0;
    constexpr size_t kChunk = 1u << 30;
    while (done < count) {
        const DWORD want = static_cast<DWORD>(std::min(count - done, kChunk));
        DWORD wrote = 0;
        if (!WriteFile(horig, static_cast<const uint8_t*>(buf) + done, want, &wrote, nullptr)) {
            const DWORD err = GetLastError();
            (void)SetFilePointerEx(horig, saved, nullptr, FILE_BEGIN);
            errno = win_err_to_errno(err);
            return -1;
        }
        done += wrote;
        if (wrote < want) break;
    }
    (void)SetFilePointerEx(horig, saved, nullptr, FILE_BEGIN);
    return static_cast<ssize_t>(done);
}

int rad_win_ftruncate(int fd, off_t length) {
    if (length < 0) {
        errno = EINVAL;
        return -1;
    }
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) {
        errno = EBADF;
        return -1;
    }
    HANDLE h = reinterpret_cast<HANDLE>(osfh);
    LARGE_INTEGER cur_sz{};
    if (GetFileSizeEx(h, &cur_sz) && length > cur_sz.QuadPart + (1LL << 20)) {
        try_set_sparse(h);
    }
    FILE_END_OF_FILE_INFO eof{};
    eof.EndOfFile.QuadPart = length;
    if (!SetFileInformationByHandle(h, FileEndOfFileInfo, &eof, sizeof(eof))) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    return 0;
}

int rad_win_truncate(const char* path, off_t length) {
    if (!path || length < 0) {
        errno = EINVAL;
        return -1;
    }
    const int fd = rad_win_open(path, O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    const int rc = rad_win_ftruncate(fd, length);
    const int saved = errno;
    _close(fd);
    errno = saved;
    return rc;
}

int rad_win_fsync(int fd) {
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) {
        errno = EBADF;
        return -1;
    }
    HANDLE h = reinterpret_cast<HANDLE>(osfh);
    /* Directories on Windows cannot be FlushFileBuffers'd without admin privileges; treat
     * directory handles as a clean no-op (NTFS metadata journal is already durable). */
    BY_HANDLE_FILE_INFORMATION bi{};
    if (GetFileInformationByHandle(h, &bi) && (bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
        return 0;
    }
    if (!FlushFileBuffers(h)) {
        const DWORD err = GetLastError();
        if (err == ERROR_ACCESS_DENIED || err == ERROR_INVALID_HANDLE) return 0;
        errno = win_err_to_errno(err);
        return -1;
    }
    return 0;
}

off_t rad_win_lseek(int fd, off_t offset, int whence) {
    return _lseeki64(fd, offset, whence);
}

ssize_t rad_win_read(int fd, void* buf, size_t count) {
    if (count == 0) return 0;
    const unsigned int want = count > 0x7fffffffu ? 0x7fffffffu : static_cast<unsigned int>(count);
    return static_cast<ssize_t>(_read(fd, buf, want));
}

ssize_t rad_win_write(int fd, const void* buf, size_t count) {
    if (count == 0) return 0;
    const unsigned int want = count > 0x7fffffffu ? 0x7fffffffu : static_cast<unsigned int>(count);
    return static_cast<ssize_t>(_write(fd, buf, want));
}

int rad_win_close(int fd) {
    flock_clear_fd(fd);
    return _close(fd);
}
int rad_win_dup(int fd) {
    const int nfd = _dup(fd);
    if (nfd >= 0) flock_clear_fd(nfd);
    return nfd;
}
int rad_win_dup2(int oldfd, int newfd) {
    flock_clear_fd(newfd);
    return _dup2(oldfd, newfd) == 0 ? newfd : -1;
}
int rad_win_isatty(int fd) { return _isatty(fd); }

int rad_win_access(const char* path, int mode) {
    if (!path || !*path) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wpath = path_to_wide(path);
    const DWORD attr = GetFileAttributesW(wpath.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    if ((mode & W_OK) && (attr & FILE_ATTRIBUTE_READONLY) && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        errno = EACCES;
        return -1;
    }
    return 0;
}

int rad_win_unlink(const char* path) {
    if (!path || !*path) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wpath = path_to_wide(path);
    /* Try NTFS POSIX unlink first (Windows 10 1903+ / Windows 11): removes the directory entry
     * immediately even when another handle still holds the file open, matching POSIX unlink(2)
     * and avoiding NTFS delete-pending ERROR_ACCESS_DENIED on immediate recreate at the same path. */
    HANDLE h = CreateFileW(
        wpath.c_str(),
        DELETE | FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
        nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        BY_HANDLE_FILE_INFORMATION bi{};
        const bool is_real_dir = GetFileInformationByHandle(h, &bi) &&
                                 (bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                                 !(bi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT);
        if (is_real_dir) {
            CloseHandle(h);
            errno = EISDIR;
            return -1;
        }
        FILE_DISPOSITION_INFO_EX fdi{};
        fdi.Flags = FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS |
                    FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE;
        const BOOL ok = SetFileInformationByHandle(h, FileDispositionInfoEx, &fdi, sizeof(fdi));
        CloseHandle(h);
        if (ok) return 0;
    }
    if (DeleteFileW(wpath.c_str())) return 0;
    DWORD err = GetLastError();
    const DWORD attr = GetFileAttributesW(wpath.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES) {
        if ((attr & FILE_ATTRIBUTE_DIRECTORY) && (attr & FILE_ATTRIBUTE_REPARSE_POINT)) {
            if (RemoveDirectoryW(wpath.c_str())) return 0;
            err = GetLastError();
        } else if (err == ERROR_ACCESS_DENIED && (attr & FILE_ATTRIBUTE_READONLY)) {
            /* Read-only files on Windows fail DeleteFileW unless READONLY attribute is cleared. */
            SetFileAttributesW(wpath.c_str(), attr & ~FILE_ATTRIBUTE_READONLY);
            if (DeleteFileW(wpath.c_str())) return 0;
            err = GetLastError();
        }
    }
    errno = win_err_to_errno(err);
    return -1;
}

int rad_win_rename(const char* oldpath, const char* newpath) {
    if (!oldpath || !newpath) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wo = path_to_wide(oldpath);
    const std::wstring wn = path_to_wide(newpath);
    /* Try NTFS POSIX rename first (Windows 10 1903+ / Windows 11): replaces destinations even
     * while held open by concurrent readers/AV scanners or marked read-only. */
    HANDLE h = CreateFileW(wo.c_str(), DELETE | FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        const size_t name_bytes = wn.size() * sizeof(wchar_t);
        std::vector<uint8_t> buf(sizeof(FILE_RENAME_INFO) + name_bytes, 0);
        auto* fri = reinterpret_cast<FILE_RENAME_INFO*>(buf.data());
        fri->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS |
                     FILE_RENAME_FLAG_POSIX_SEMANTICS;
        fri->RootDirectory  = nullptr;
        fri->FileNameLength = static_cast<DWORD>(name_bytes);
        std::memcpy(fri->FileName, wn.data(), name_bytes);
        const BOOL ok = SetFileInformationByHandle(h, FileRenameInfoEx, fri,
                                                   static_cast<DWORD>(buf.size()));
        CloseHandle(h);
        if (ok) return 0;
    }
    if (!MoveFileExW(wo.c_str(), wn.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DWORD err = GetLastError();
        if (err == ERROR_ACCESS_DENIED) {
            const DWORD dst_attr = GetFileAttributesW(wn.c_str());
            if (dst_attr != INVALID_FILE_ATTRIBUTES && (dst_attr & FILE_ATTRIBUTE_READONLY)) {
                SetFileAttributesW(wn.c_str(), dst_attr & ~FILE_ATTRIBUTE_READONLY);
                if (MoveFileExW(wo.c_str(), wn.c_str(),
                                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                    return 0;
                }
                err = GetLastError();
            }
        }
        errno = win_err_to_errno(err);
        return -1;
    }
    return 0;
}

int rad_win_rmdir(const char* path) {
    if (!path || !*path) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wpath = path_to_wide(path);
    if (!RemoveDirectoryW(wpath.c_str())) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    return 0;
}

int rad_win_chdir(const char* path) {
    if (!path || !*path) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wpath = path_to_wide(path);
    if (!SetCurrentDirectoryW(wpath.c_str())) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    return 0;
}

char* rad_win_getcwd(char* buf, size_t size) {
    wchar_t wbuf[4096];
    const DWORD n = GetCurrentDirectoryW(static_cast<DWORD>(sizeof(wbuf) / sizeof(wbuf[0])), wbuf);
    if (n == 0 || n >= sizeof(wbuf) / sizeof(wbuf[0])) {
        errno = ERANGE;
        return nullptr;
    }
    const std::string u8 = wide_to_utf8(wbuf, static_cast<int>(n));
    if (!buf) {
        char* p = static_cast<char*>(std::malloc(u8.size() + 1));
        if (!p) { errno = ENOMEM; return nullptr; }
        std::memcpy(p, u8.c_str(), u8.size() + 1);
        return p;
    }
    if (u8.size() + 1 > size) {
        errno = ERANGE;
        return nullptr;
    }
    std::memcpy(buf, u8.c_str(), u8.size() + 1);
    return buf;
}

int rad_win_gethostname(char* name, size_t len) {
    if (!name || len == 0) {
        errno = EINVAL;
        return -1;
    }
    wchar_t wbuf[256];
    DWORD sz = 256;
    if (!GetComputerNameExW(ComputerNameDnsHostname, wbuf, &sz)) {
        errno = EIO;
        return -1;
    }
    const std::string u8 = wide_to_utf8(wbuf, static_cast<int>(sz));
    if (u8.size() + 1 > len) {
        errno = ENAMETOOLONG;
        return -1;
    }
    std::memcpy(name, u8.c_str(), u8.size() + 1);
    return 0;
}

pid_t rad_win_getpid(void) { return static_cast<pid_t>(GetCurrentProcessId()); }
pid_t rad_win_getppid(void) { return 0; }
uid_t rad_win_getuid(void) { return 0; }
uid_t rad_win_geteuid(void) { return 0; }
gid_t rad_win_getgid(void) { return 0; }

/* ------------------------------------------------------------------ stat / link / readlink / realpath */

int rad_win_stat(const char* path, struct stat* st)  { return stat_path_impl(path, true, st); }
int rad_win_lstat(const char* path, struct stat* st) { return stat_path_impl(path, false, st); }

int rad_win_fstat(int fd, struct stat* st) {
    if (!st) {
        errno = EINVAL;
        return -1;
    }
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) {
        errno = EBADF;
        return -1;
    }
    HANDLE h = reinterpret_cast<HANDLE>(osfh);
    BY_HANDLE_FILE_INFORMATION bi{};
    if (!GetFileInformationByHandle(h, &bi)) {
        const DWORD err = GetLastError();
        const DWORD ftype = GetFileType(h);
        std::memset(st, 0, sizeof(*st));
        if (ftype == FILE_TYPE_PIPE)      st->st_mode = S_IFIFO | 0600u;
        else if (ftype == FILE_TYPE_CHAR) st->st_mode = S_IFCHR | 0600u;
        else {
            errno = win_err_to_errno(err);
            return -1;
        }
        return 0;
    }
    fill_stat_from_bhfi(bi, false, st);
    return 0;
}

int rad_win_mkdir(const char* path, mode_t mode) {
    (void)mode;
    if (!path || !*path) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wpath = path_to_wide(path);
    if (!CreateDirectoryW(wpath.c_str(), nullptr)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    return 0;
}

int rad_win_chmod(const char* path, mode_t mode) {
    if (!path || !*path) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wpath = path_to_wide(path);
    const DWORD attr = GetFileAttributesW(wpath.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    DWORD next = attr;
    if (mode & S_IWUSR) next &= ~FILE_ATTRIBUTE_READONLY;
    else                next |= FILE_ATTRIBUTE_READONLY;
    if (next != attr && !SetFileAttributesW(wpath.c_str(), next)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    return 0;
}

int rad_win_fchmod(int fd, mode_t mode) {
    (void)mode;
    if (_get_osfhandle(fd) == -1) {
        errno = EBADF;
        return -1;
    }
    return 0;
}

mode_t rad_win_umask(mode_t mask) {
    (void)mask;
    return 0022u;
}

int rad_win_link(const char* oldpath, const char* newpath) {
    if (!oldpath || !newpath) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wo = path_to_wide(oldpath);
    const std::wstring wn = path_to_wide(newpath);
    if (!CreateHardLinkW(wn.c_str(), wo.c_str(), nullptr)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    return 0;
}

int rad_win_symlink(const char* target, const char* linkpath) {
    if (!target || !linkpath) {
        errno = EINVAL;
        return -1;
    }
    const std::wstring wt = path_to_wide(target);
    const std::wstring wl = path_to_wide(linkpath);
    DWORD flags = SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE;
    const DWORD attr = GetFileAttributesW(wt.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
        flags |= SYMBOLIC_LINK_FLAG_DIRECTORY;
    }
    if (!CreateSymbolicLinkW(wl.c_str(), wt.c_str(), flags)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    return 0;
}

ssize_t rad_win_readlink(const char* path, char* buf, size_t bufsiz) {
    if (!path || !buf || bufsiz == 0) {
        errno = EINVAL;
        return -1;
    }
    if (std::strcmp(path, "/proc/self/exe") == 0) {
        wchar_t wexe[4096];
        const DWORD n = GetModuleFileNameW(nullptr, wexe,
                                           static_cast<DWORD>(sizeof(wexe) / sizeof(wexe[0])));
        if (n == 0 || n >= sizeof(wexe) / sizeof(wexe[0])) {
            errno = EIO;
            return -1;
        }
        const std::string u8 = wide_to_utf8(wexe, static_cast<int>(n));
        const size_t copy = std::min(u8.size(), bufsiz);
        std::memcpy(buf, u8.data(), copy);
        return static_cast<ssize_t>(copy);
    }
    const std::wstring wpath = path_to_wide(path);
    HANDLE h = CreateFileW(wpath.c_str(),
                           FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr,
                           OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    BY_HANDLE_FILE_INFORMATION bi{};
    if (!GetFileInformationByHandle(h, &bi) ||
        !(bi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        CloseHandle(h);
        errno = EINVAL;
        return -1;
    }
    /* Read the stored symlink/mount-point target directly via FSCTL_GET_REPARSE_POINT
     * (matches POSIX readlink(2): returns raw link target, works on dangling links, and
     * returns EINVAL on regular non-symlink files). */
    struct ReparseDataBuf {
        ULONG  ReparseTag;
        USHORT ReparseDataLength;
        USHORT Reserved;
        union {
            struct {
                USHORT SubstituteNameOffset;
                USHORT SubstituteNameLength;
                USHORT PrintNameOffset;
                USHORT PrintNameLength;
                ULONG  Flags;
                WCHAR  PathBuffer[1];
            } SymbolicLinkReparseBuffer;
            struct {
                USHORT SubstituteNameOffset;
                USHORT SubstituteNameLength;
                USHORT PrintNameOffset;
                USHORT PrintNameLength;
                WCHAR  PathBuffer[1];
            } MountPointReparseBuffer;
        };
    };
    std::vector<uint8_t> rbuf(16384);
    DWORD bytes_ret = 0;
    const BOOL got = DeviceIoControl(h, FSCTL_GET_REPARSE_POINT, nullptr, 0,
                                     rbuf.data(), static_cast<DWORD>(rbuf.size()),
                                     &bytes_ret, nullptr);
    CloseHandle(h);
    if (!got || bytes_ret < 16) {
        errno = EINVAL;
        return -1;
    }
    const auto* rd = reinterpret_cast<const ReparseDataBuf*>(rbuf.data());
    const wchar_t* target_w = nullptr;
    size_t target_chars = 0;
    if (rd->ReparseTag == IO_REPARSE_TAG_SYMLINK) {
        const auto& sl = rd->SymbolicLinkReparseBuffer;
        if (sl.PrintNameLength > 0) {
            target_w = sl.PathBuffer + (sl.PrintNameOffset / sizeof(WCHAR));
            target_chars = sl.PrintNameLength / sizeof(WCHAR);
        } else {
            target_w = sl.PathBuffer + (sl.SubstituteNameOffset / sizeof(WCHAR));
            target_chars = sl.SubstituteNameLength / sizeof(WCHAR);
        }
    } else if (rd->ReparseTag == IO_REPARSE_TAG_MOUNT_POINT) {
        const auto& mp = rd->MountPointReparseBuffer;
        if (mp.PrintNameLength > 0) {
            target_w = mp.PathBuffer + (mp.PrintNameOffset / sizeof(WCHAR));
            target_chars = mp.PrintNameLength / sizeof(WCHAR);
        } else {
            target_w = mp.PathBuffer + (mp.SubstituteNameOffset / sizeof(WCHAR));
            target_chars = mp.SubstituteNameLength / sizeof(WCHAR);
        }
    } else {
        errno = EINVAL;
        return -1;
    }
    const std::string u8 = normalize_win_final_path(target_w, static_cast<DWORD>(target_chars));
    const size_t copy = std::min(u8.size(), bufsiz);
    std::memcpy(buf, u8.data(), copy);
    return static_cast<ssize_t>(copy);
}

char* rad_win_realpath(const char* path, char* resolved_path) {
    if (!path || !*path) {
        errno = EINVAL;
        return nullptr;
    }
    const std::wstring wpath = path_to_wide(path);
    HANDLE h = CreateFileW(wpath.c_str(),
                           FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr,
                           OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS,
                           nullptr);
    std::string u8;
    if (h != INVALID_HANDLE_VALUE) {
        wchar_t wout[4096];
        const DWORD n = GetFinalPathNameByHandleW(h, wout,
                                                  static_cast<DWORD>(sizeof(wout) / sizeof(wout[0])),
                                                  FILE_NAME_NORMALIZED);
        CloseHandle(h);
        if (n == 0 || n >= sizeof(wout) / sizeof(wout[0])) {
            errno = ENOENT;
            return nullptr;
        }
        u8 = normalize_win_final_path(wout, n);
    } else {
        errno = win_err_to_errno(GetLastError());
        return nullptr;
    }
    if (!resolved_path) {
        char* out = static_cast<char*>(std::malloc(u8.size() + 1));
        if (!out) { errno = ENOMEM; return nullptr; }
        std::memcpy(out, u8.c_str(), u8.size() + 1);
        return out;
    }
    if (u8.size() + 1 > PATH_MAX) {
        errno = ENAMETOOLONG;
        return nullptr;
    }
    std::memcpy(resolved_path, u8.c_str(), u8.size() + 1);
    return resolved_path;
}

/* ------------------------------------------------------------------ flock */

/* Advisory POSIX flock(2) emulated via LockFileEx on a 1-byte sentinel at offset 2^63 - 1.
 * Why not lock [0 .. 2^64-1]? Windows byte-range locks are MANDATORY: locking real file offsets
 * blocks ReadFile/WriteFile/ReOpenFile (e.g. pwrite/pread) even on the same process's fd!
 * Locking a single sentinel byte beyond any real file offset gives full cross-process LOCK_SH /
 * LOCK_EX / LOCK_NB / LOCK_UN enforcement without interfering with concurrent I/O or mmap, and
 * tracking per-fd lock state lets LOCK_SH <-> LOCK_EX upgrades unlock first instead of deadlocking. */
int flock(int fd, int operation) {
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) {
        errno = EBADF;
        return -1;
    }
    HANDLE h = reinterpret_cast<HANDLE>(osfh);
    const int mode = operation & (LOCK_SH | LOCK_EX | LOCK_UN);
    /* Reject invalid combinations (0 or multiple mutually exclusive modes such as LOCK_SH|LOCK_EX). */
    if (mode != LOCK_SH && mode != LOCK_EX && mode != LOCK_UN) {
        errno = EINVAL;
        return -1;
    }

    OVERLAPPED ov{};
    ov.Offset     = kFlockOffLo;
    ov.OffsetHigh = kFlockOffHi;

    if (mode == LOCK_UN) {
        uint64_t old_tag = 0;
        {
            std::lock_guard<std::mutex> lk(flock_state_mu());
            auto it = flock_state_map().find(fd);
            if (it != flock_state_map().end()) {
                old_tag = it->second.tag_off;
                flock_state_map().erase(it);
            }
        }
        if (old_tag != 0) {
            OVERLAPPED tov{};
            tov.Offset     = static_cast<DWORD>(old_tag & 0xFFFFFFFFu);
            tov.OffsetHigh = static_cast<DWORD>(old_tag >> 32);
            (void)UnlockFileEx(h, 0, 1u, 0u, &tov);
        }
        if (!UnlockFileEx(h, 0, 1u, 0u, &ov)) {
            const DWORD err = GetLastError();
            if (err == ERROR_NOT_LOCKED) return 0;
            errno = win_err_to_errno(err);
            return -1;
        }
        return 0;
    }

    FlockRec rec{};
    {
        std::lock_guard<std::mutex> lk(flock_state_mu());
        auto it = flock_state_map().find(fd);
        if (it != flock_state_map().end()) rec = it->second;
    }
    if (rec.mode != 0 && rec.tag_off != 0) {
        /* Kernel-verify that THIS exact open FILE_OBJECT still owns the cached lock (immune to
         * fclose(fdopen(fd)) followed by UCRT fd reuse AND Windows LIFO HANDLE-value reuse on the
         * same file): UnlockFileEx(tag_off) succeeds iff this FILE_OBJECT holds the tag byte,
         * without ever releasing the main advisory sentinel at kFlockOff. */
        OVERLAPPED tov{};
        tov.Offset     = static_cast<DWORD>(rec.tag_off & 0xFFFFFFFFu);
        tov.OffsetHigh = static_cast<DWORD>(rec.tag_off >> 32);
        if (UnlockFileEx(h, 0, 1u, 0u, &tov)) {
            if (rec.mode == mode) {
                /* Re-arm the shared tag byte and return 0 while keeping the main lock intact. */
                if (!LockFileEx(h, LOCKFILE_FAIL_IMMEDIATELY, 0, 1u, 0u, &tov)) {
                    flock_clear_fd(fd);
                }
                return 0;
            }
            /* Drop prior lock before acquiring upgraded/downgraded lock (matches flock(2) semantics
             * and prevents Windows self-deadlock on LOCK_SH -> LOCK_EX on the same handle). */
            (void)UnlockFileEx(h, 0, 1u, 0u, &ov);
            flock_clear_fd(fd);
        } else {
            /* Stale entry from a closed/reused fd+HANDLE; discard and acquire cleanly. */
            flock_clear_fd(fd);
        }
    } else if (rec.mode != 0) {
        flock_clear_fd(fd);
    }

    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    ov.hEvent = ev;
    DWORD flags = 0;
    if (mode == LOCK_EX) flags |= LOCKFILE_EXCLUSIVE_LOCK;
    if (operation & LOCK_NB) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    BOOL ok = LockFileEx(h, flags, 0, 1u, 0u, &ov);
    DWORD err = ok ? 0 : GetLastError();
    if (!ok && err == ERROR_IO_PENDING) {
        DWORD dummy = 0;
        ok = GetOverlappedResult(h, &ov, &dummy, TRUE);
        err = ok ? 0 : GetLastError();
    }
    if (ev) CloseHandle(ev);
    if (!ok) {
        errno = (err == ERROR_LOCK_VIOLATION) ? EWOULDBLOCK : win_err_to_errno(err);
        return -1;
    }
    const uint64_t tag_off = flock_alloc_tag();
    OVERLAPPED tov{};
    tov.Offset     = static_cast<DWORD>(tag_off & 0xFFFFFFFFu);
    tov.OffsetHigh = static_cast<DWORD>(tag_off >> 32);
    const bool tag_ok = LockFileEx(h, LOCKFILE_FAIL_IMMEDIATELY, 0, 1u, 0u, &tov) != 0;
    {
        std::lock_guard<std::mutex> lk(flock_state_mu());
        flock_state_map()[fd] = FlockRec{mode, tag_ok ? tag_off : 0u};
    }
    return 0;
}

/* ------------------------------------------------------------------ mkdtemp / mkstemp / mkostemp */

namespace {
void fill_random_6(char out[6]) {
    static constexpr char kAlpha[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    unsigned char rnd[6];
    if (!SystemFunction036(rnd, sizeof(rnd))) {
        LARGE_INTEGER ctr{};
        QueryPerformanceCounter(&ctr);
        uint64_t x = static_cast<uint64_t>(ctr.QuadPart) ^
                     (static_cast<uint64_t>(GetCurrentProcessId()) << 32) ^
                     static_cast<uint64_t>(GetCurrentThreadId());
        for (int i = 0; i < 6; ++i) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            rnd[i] = static_cast<unsigned char>(x & 0xffu);
        }
    }
    for (int i = 0; i < 6; ++i) out[i] = kAlpha[rnd[i] % (sizeof(kAlpha) - 1)];
}
}  /* namespace */

char* rad_win_mkdtemp(char* tmpl) {
    if (!tmpl) { errno = EINVAL; return nullptr; }
    const size_t len = std::strlen(tmpl);
    if (len < 6 || std::strcmp(tmpl + len - 6, "XXXXXX") != 0) {
        errno = EINVAL;
        return nullptr;
    }
    for (int attempt = 0; attempt < 256; ++attempt) {
        fill_random_6(tmpl + len - 6);
        const std::wstring wpath = path_to_wide(tmpl);
        if (CreateDirectoryW(wpath.c_str(), nullptr)) return tmpl;
        const DWORD err = GetLastError();
        if (err != ERROR_ALREADY_EXISTS) {
            errno = win_err_to_errno(err);
            return nullptr;
        }
    }
    errno = EEXIST;
    return nullptr;
}

int rad_win_mkostemp(char* tmpl, int flags) {
    if (!tmpl) { errno = EINVAL; return -1; }
    const size_t len = std::strlen(tmpl);
    if (len < 6 || std::strcmp(tmpl + len - 6, "XXXXXX") != 0) {
        errno = EINVAL;
        return -1;
    }
    for (int attempt = 0; attempt < 256; ++attempt) {
        fill_random_6(tmpl + len - 6);
        const int fd = rad_win_open(tmpl, O_RDWR | O_CREAT | O_EXCL | (flags & O_CLOEXEC), 0600);
        if (fd >= 0) return fd;
        if (errno != EEXIST) return -1;
    }
    errno = EEXIST;
    return -1;
}

int rad_win_mkstemp(char* tmpl) {
    return rad_win_mkostemp(tmpl, O_CLOEXEC);
}

/* ------------------------------------------------------------------ pipe / sleep / sysconf / statvfs */

int rad_win_pipe2(int fds[2], int flags) {
    if (!fds) { errno = EINVAL; return -1; }
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = (flags & O_CLOEXEC) ? FALSE : TRUE;
    HANDLE hr = nullptr, hw = nullptr;
    if (!CreatePipe(&hr, &hw, &sa, 0)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    const int rfd = _open_osfhandle(reinterpret_cast<intptr_t>(hr), _O_RDONLY | _O_BINARY);
    if (rfd < 0) { CloseHandle(hr); CloseHandle(hw); errno = EMFILE; return -1; }
    const int wfd = _open_osfhandle(reinterpret_cast<intptr_t>(hw), _O_WRONLY | _O_BINARY);
    if (wfd < 0) { _close(rfd); CloseHandle(hw); errno = EMFILE; return -1; }
    flock_clear_fd(rfd);
    flock_clear_fd(wfd);
    fds[0] = rfd;
    fds[1] = wfd;
    return 0;
}

int rad_win_pipe(int fds[2]) { return rad_win_pipe2(fds, 0); }

int rad_win_usleep(unsigned int usec) {
    if (usec == 0) {
        SwitchToThread();
        return 0;
    }
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr,
                                          CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                          TIMER_ALL_ACCESS);
    if (timer) {
        LARGE_INTEGER due{};
        due.QuadPart = -static_cast<LONGLONG>(usec) * 10LL;
        if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) {
            WaitForSingleObject(timer, INFINITE);
        }
        CloseHandle(timer);
        return 0;
    }
    Sleep((usec + 999u) / 1000u);
    return 0;
}

unsigned int rad_win_sleep(unsigned int seconds) {
    Sleep(seconds * 1000u);
    return 0;
}

long rad_win_sysconf(int name) {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    switch (name) {
    case _SC_PAGESIZE:
        return static_cast<long>(si.dwPageSize ? si.dwPageSize : 4096u);
    case _SC_NPROCESSORS_ONLN: {
        DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        return static_cast<long>(n ? n : (si.dwNumberOfProcessors ? si.dwNumberOfProcessors : 1u));
    }
    case _SC_PHYS_PAGES: {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return -1;
        const uint64_t pg = si.dwPageSize ? si.dwPageSize : 4096u;
        return static_cast<long>(ms.ullTotalPhys / pg);
    }
    case _SC_OPEN_MAX:
        return 2048;
    default:
        errno = EINVAL;
        return -1;
    }
}

int statvfs(const char* path, struct statvfs* buf) {
    if (!path || !buf) { errno = EINVAL; return -1; }
    std::memset(buf, 0, sizeof(*buf));
    const std::wstring wpath = path_to_wide(path);
    ULARGE_INTEGER avail{}, total{}, free_b{};
    if (!GetDiskFreeSpaceExW(wpath.c_str(), &avail, &total, &free_b)) {
        errno = win_err_to_errno(GetLastError());
        return -1;
    }
    constexpr uint64_t kBlk = 4096u;
    buf->f_bsize   = kBlk;
    buf->f_frsize  = kBlk;
    buf->f_blocks  = total.QuadPart / kBlk;
    buf->f_bfree   = free_b.QuadPart / kBlk;
    buf->f_bavail  = avail.QuadPart / kBlk;
    buf->f_namemax = 255;
    return 0;
}

int fstatvfs(int fd, struct statvfs* buf) {
    if (!buf) { errno = EINVAL; return -1; }
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) { errno = EBADF; return -1; }
    wchar_t wout[4096];
    const DWORD n = GetFinalPathNameByHandleW(reinterpret_cast<HANDLE>(osfh), wout,
                                              static_cast<DWORD>(sizeof(wout) / sizeof(wout[0])),
                                              FILE_NAME_NORMALIZED);
    if (n == 0 || n >= sizeof(wout) / sizeof(wout[0])) {
        errno = EIO;
        return -1;
    }
    /* GetDiskFreeSpaceExW requires a directory or volume root (fails with ERROR_DIRECTORY on
     * regular files), so resolve the volume mount point first. */
    wchar_t wvol[4096];
    if (GetVolumePathNameW(wout, wvol, static_cast<DWORD>(sizeof(wvol) / sizeof(wvol[0])))) {
        const std::string u8 = wide_to_utf8(wvol, -1);
        return statvfs(u8.c_str(), buf);
    }
    std::wstring dir(wout, n);
    const size_t sep = dir.find_last_of(L"\\/");
    if (sep != std::wstring::npos && sep > 0) dir.resize(sep);
    const std::string u8 = normalize_win_final_path(dir.data(), static_cast<DWORD>(dir.size()));
    return statvfs(u8.c_str(), buf);
}

/* ------------------------------------------------------------------ dirent */

DIR* opendir(const char* name) {
    if (!name || !*name) { errno = ENOENT; return nullptr; }
    std::wstring wdir = path_to_wide(name);
    const DWORD attr = GetFileAttributesW(wdir.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) {
        errno = win_err_to_errno(GetLastError());
        return nullptr;
    }
    if (!(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        errno = ENOTDIR;
        return nullptr;
    }
    if (!wdir.empty() && wdir.back() != L'\\' && wdir.back() != L'/') wdir.push_back(L'\\');
    wdir.push_back(L'*');

    auto* d = new (std::nothrow) rad_win_dir();
    if (!d) { errno = ENOMEM; return nullptr; }
    d->pattern = wdir;
    d->hfind = FindFirstFileExW(wdir.c_str(), FindExInfoBasic, &d->fdata,
                                FindExSearchNameMatch, nullptr, 0);
    if (d->hfind == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND) {
            d->eof = true;
            return d;
        }
        delete d;
        errno = win_err_to_errno(err);
        return nullptr;
    }
    d->first = true;
    return d;
}

struct dirent* readdir(DIR* dirp) {
    if (!dirp || dirp->eof || dirp->hfind == INVALID_HANDLE_VALUE) return nullptr;
    if (!dirp->first) {
        if (!FindNextFileW(dirp->hfind, &dirp->fdata)) {
            dirp->eof = true;
            return nullptr;
        }
    } else {
        dirp->first = false;
    }
    const std::string u8 = wide_to_utf8(dirp->fdata.cFileName);
    std::memset(&dirp->ent, 0, sizeof(dirp->ent));
    const size_t copy = std::min(u8.size(), sizeof(dirp->ent.d_name) - 1);
    std::memcpy(dirp->ent.d_name, u8.data(), copy);
    dirp->ent.d_name[copy] = '\0';
    if (dirp->fdata.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)
        dirp->ent.d_type = DT_LNK;
    else if (dirp->fdata.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
        dirp->ent.d_type = DT_DIR;
    else
        dirp->ent.d_type = DT_REG;
    return &dirp->ent;
}

int closedir(DIR* dirp) {
    if (!dirp) { errno = EBADF; return -1; }
    if (dirp->hfind != INVALID_HANDLE_VALUE) FindClose(dirp->hfind);
    delete dirp;
    return 0;
}

void rewinddir(DIR* dirp) {
    if (!dirp) return;
    if (dirp->hfind != INVALID_HANDLE_VALUE) FindClose(dirp->hfind);
    dirp->hfind = FindFirstFileExW(dirp->pattern.c_str(), FindExInfoBasic, &dirp->fdata,
                                   FindExSearchNameMatch, nullptr, 0);
    dirp->first = true;
    dirp->eof   = (dirp->hfind == INVALID_HANDLE_VALUE);
}

/* ------------------------------------------------------------------ pthread / sched / resource / random */

int rad_win_nanosleep(const struct timespec* req, struct timespec* rem) {
    (void)rem;
    if (!req || req->tv_sec < 0 || req->tv_nsec < 0 || req->tv_nsec >= 1000000000L) {
        errno = EINVAL;
        return -1;
    }
    const int64_t total_100ns = static_cast<int64_t>(req->tv_sec) * 10000000LL +
                                (static_cast<int64_t>(req->tv_nsec) + 99LL) / 100LL;
    if (total_100ns <= 0) return 0;
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr,
                                          CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                          TIMER_ALL_ACCESS);
    if (!timer) timer = CreateWaitableTimerW(nullptr, TRUE, nullptr);
    if (timer) {
        LARGE_INTEGER due{};
        due.QuadPart = -total_100ns;
        if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) {
            WaitForSingleObject(timer, INFINITE);
            CloseHandle(timer);
            return 0;
        }
        CloseHandle(timer);
    }
    const DWORD ms = static_cast<DWORD>((total_100ns + 9999LL) / 10000LL);
    Sleep(ms > 0 ? ms : 1u);
    return 0;
}

extern "C++" {
namespace {
struct RadWinThreadRec {
    HANDLE h = nullptr;
    void*  retval = nullptr;
    bool   joining = false;
};
struct RadWinThreadStart {
    void* (*fn)(void*) = nullptr;
    void*  arg = nullptr;
    bool   detached = false;
};

std::mutex& pthread_table_mu() {
    static auto* mu = new std::mutex();
    return *mu;
}
std::unordered_map<DWORD, RadWinThreadRec>& pthread_table() {
    static auto* tbl = new std::unordered_map<DWORD, RadWinThreadRec>();
    return *tbl;
}
}  /* namespace */
}  /* extern "C++" */

namespace {
unsigned __stdcall rad_win_thread_trampoline(void* raw) {
    RadWinThreadStart* st = static_cast<RadWinThreadStart*>(raw);
    auto fn = st->fn;
    void* arg = st->arg;
    const bool detached = st->detached;
    delete st;
    void* ret = fn(arg);
    if (!detached) {
        const DWORD tid = GetCurrentThreadId();
        std::lock_guard<std::mutex> lk(pthread_table_mu());
        auto it = pthread_table().find(tid);
        if (it != pthread_table().end()) it->second.retval = ret;
    }
    return 0;
}
}  /* namespace */

int rad_win_pthread_attr_init(pthread_attr_t* attr) {
    if (!attr) return EINVAL;
    attr->stacksize = 8u << 20;
    attr->detachstate = PTHREAD_CREATE_JOINABLE;
    return 0;
}

int rad_win_pthread_attr_destroy(pthread_attr_t* attr) {
    return attr ? 0 : EINVAL;
}

int rad_win_pthread_attr_getstacksize(const pthread_attr_t* attr, size_t* stacksize) {
    if (!attr || !stacksize) return EINVAL;
    *stacksize = attr->stacksize;
    return 0;
}

int rad_win_pthread_attr_setstacksize(pthread_attr_t* attr, size_t stacksize) {
    if (!attr || stacksize < 16384u) return EINVAL;
    attr->stacksize = stacksize;
    return 0;
}

int rad_win_pthread_create(pthread_t* thread, const pthread_attr_t* attr,
                           void* (*start_routine)(void*), void* arg) {
    if (!thread || !start_routine) return EINVAL;
    const size_t stacksize = attr ? attr->stacksize : 0u;
    const bool detached = attr && (attr->detachstate == PTHREAD_CREATE_DETACHED);
    auto* st = new (std::nothrow) RadWinThreadStart{ start_routine, arg, detached };
    if (!st) return ENOMEM;
    unsigned win_tid = 0;
    /* Reserve (not eagerly commit) stacksize so 8 MiB worker stacks do not burn pagefile upfront. */
    const unsigned initflag = CREATE_SUSPENDED |
                              (stacksize > 0 ? STACK_SIZE_PARAM_IS_A_RESERVATION : 0u);
    const uintptr_t raw_h = _beginthreadex(
        nullptr,
        static_cast<unsigned>(std::min<size_t>(stacksize, 0x7fffffffu)),
        &rad_win_thread_trampoline,
        st,
        initflag,
        &win_tid);
    if (raw_h == 0) {
        delete st;
        return EAGAIN;
    }
    HANDLE h = reinterpret_cast<HANDLE>(raw_h);
    if (!detached) {
        std::lock_guard<std::mutex> lk(pthread_table_mu());
        pthread_table()[static_cast<DWORD>(win_tid)] = RadWinThreadRec{ h, nullptr, false };
    }
    *thread = static_cast<pthread_t>(win_tid);
    ResumeThread(h);
    if (detached) CloseHandle(h);
    return 0;
}

int rad_win_pthread_join(pthread_t thread, void** retval) {
    const DWORD tid = static_cast<DWORD>(thread);
    if (tid == GetCurrentThreadId()) return EDEADLK;
    HANDLE h = nullptr;
    {
        std::lock_guard<std::mutex> lk(pthread_table_mu());
        auto it = pthread_table().find(tid);
        if (it == pthread_table().end() || it->second.joining) return EINVAL;
        it->second.joining = true;
        h = it->second.h;
    }
    const DWORD wr = WaitForSingleObject(h, INFINITE);
    void* ret = nullptr;
    {
        std::lock_guard<std::mutex> lk(pthread_table_mu());
        auto it = pthread_table().find(tid);
        if (it != pthread_table().end()) {
            ret = it->second.retval;
            pthread_table().erase(it);
        }
    }
    CloseHandle(h);
    if (wr != WAIT_OBJECT_0) return EINVAL;
    if (retval) *retval = ret;
    return 0;
}

int rad_win_pthread_detach(pthread_t thread) {
    const DWORD tid = static_cast<DWORD>(thread);
    HANDLE h = nullptr;
    {
        std::lock_guard<std::mutex> lk(pthread_table_mu());
        auto it = pthread_table().find(tid);
        if (it == pthread_table().end() || it->second.joining) return EINVAL;
        h = it->second.h;
        pthread_table().erase(it);
    }
    CloseHandle(h);
    return 0;
}

pthread_t rad_win_pthread_self(void) {
    return static_cast<pthread_t>(GetCurrentThreadId());
}

namespace {
HANDLE open_target_thread(pthread_t thread, DWORD access, bool* should_close) {
    *should_close = false;
    const DWORD tid = static_cast<DWORD>(thread);
    if (tid == 0 || tid == GetCurrentThreadId()) return GetCurrentThread();
    HANDLE h = OpenThread(access, FALSE, tid);
    if (h) *should_close = true;
    return h;
}
}  /* namespace */

int rad_win_pthread_setname_np(pthread_t thread, const char* name) {
    if (!name) return EINVAL;
    using SetDescFn = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (k32) {
        auto fn = reinterpret_cast<SetDescFn>(GetProcAddress(k32, "SetThreadDescription"));
        if (fn) {
            bool close_h = false;
            HANDLE h = open_target_thread(thread, THREAD_SET_LIMITED_INFORMATION, &close_h);
            if (!h) return ESRCH;
            const std::wstring wn = utf8_to_wide(name);
            (void)fn(h, wn.c_str());
            if (close_h) CloseHandle(h);
        }
    }
    return 0;
}

int rad_win_pthread_setaffinity_np(pthread_t thread, size_t cpusetsize, const cpu_set_t* cpuset) {
    if (!cpuset || cpusetsize == 0) return EINVAL;
    bool close_h = false;
    HANDLE h = open_target_thread(thread, THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, &close_h);
    if (!h) return ESRCH;
    int first_cpu = -1;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, cpuset)) { first_cpu = i; break; }
    }
    if (first_cpu < 0) {
        if (close_h) CloseHandle(h);
        return EINVAL;
    }
    const WORD grp = static_cast<WORD>(first_cpu / 64);
    KAFFINITY mask = 0;
    for (int i = grp * 64; i < (grp + 1) * 64 && i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, cpuset)) mask |= (static_cast<KAFFINITY>(1) << (i - grp * 64));
    }
    BOOL ok = FALSE;
    if (grp == 0) {
        ok = SetThreadAffinityMask(h, mask) != 0;
    } else {
        GROUP_AFFINITY ga{};
        ga.Mask = mask;
        ga.Group = grp;
        ok = SetThreadGroupAffinity(h, &ga, nullptr);
    }
    if (close_h) CloseHandle(h);
    return ok ? 0 : EINVAL;
}

int rad_win_pthread_getaffinity_np(pthread_t thread, size_t cpusetsize, cpu_set_t* cpuset) {
    if (!cpuset || cpusetsize < sizeof(cpu_set_t)) return EINVAL;
    bool close_h = false;
    HANDLE h = open_target_thread(thread, THREAD_QUERY_INFORMATION, &close_h);
    if (h) {
        GROUP_AFFINITY ga{};
        if (GetThreadGroupAffinity(h, &ga)) {
            CPU_ZERO(cpuset);
            for (int bit = 0; bit < 64; ++bit) {
                const int cpu = static_cast<int>(ga.Group) * 64 + bit;
                if (cpu < CPU_SETSIZE && (ga.Mask & (static_cast<KAFFINITY>(1) << bit))) {
                    CPU_SET(cpu, cpuset);
                }
            }
            if (close_h) CloseHandle(h);
            return 0;
        }
        if (close_h) CloseHandle(h);
    }
    return rad_win_sched_getaffinity(0, cpusetsize, cpuset) == 0 ? 0 : EINVAL;
}

int rad_win_sched_yield(void) {
    SwitchToThread();
    return 0;
}

int rad_win_sched_getaffinity(pid_t pid, size_t cpusetsize, cpu_set_t* mask) {
    (void)pid;
    if (!mask || cpusetsize < sizeof(cpu_set_t)) { errno = EINVAL; return -1; }
    CPU_ZERO(mask);
    DWORD_PTR pm = 0, sm = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm)) {
        for (int i = 0; i < 64; ++i) {
            if (pm & (static_cast<DWORD_PTR>(1) << i)) CPU_SET(i, mask);
        }
        return 0;
    }
    const long n = rad_win_sysconf(_SC_NPROCESSORS_ONLN);
    for (long i = 0; i < n && i < CPU_SETSIZE; ++i) CPU_SET(static_cast<int>(i), mask);
    return 0;
}

int getrlimit(int resource, struct rlimit* rlim) {
    if (!rlim) { errno = EINVAL; return -1; }
    if (resource == RLIMIT_NOFILE) {
        rlim->rlim_cur = 2048;
        rlim->rlim_max = 8192;
        return 0;
    }
    rlim->rlim_cur = RLIM_INFINITY;
    rlim->rlim_max = RLIM_INFINITY;
    return 0;
}

int setrlimit(int resource, const struct rlimit* rlim) {
    (void)resource;
    (void)rlim;
    return 0;
}

int getrusage(int who, struct rusage* usage) {
    (void)who;
    if (!usage) { errno = EINVAL; return -1; }
    std::memset(usage, 0, sizeof(*usage));
    FILETIME ct{}, et{}, kt{}, ut{};
    if (GetProcessTimes(GetCurrentProcess(), &ct, &et, &kt, &ut)) {
        auto to_tv = [](const FILETIME& ft, struct timeval* tv) {
            const uint64_t t100 = (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
            const uint64_t us = t100 / 10ULL;
            tv->tv_sec  = static_cast<long>(us / 1000000ULL);
            tv->tv_usec = static_cast<long>(us % 1000000ULL);
        };
        to_tv(ut, &usage->ru_utime);
        to_tv(kt, &usage->ru_stime);
    }
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        usage->ru_maxrss = static_cast<long>(pmc.PeakWorkingSetSize / 1024u);
    }
    return 0;
}

ssize_t getrandom(void* buf, size_t buflen, unsigned int flags) {
    (void)flags;
    if (!buf && buflen > 0) { errno = EINVAL; return -1; }
    size_t done = 0;
    while (done < buflen) {
        const ULONG chunk = static_cast<ULONG>(std::min<size_t>(buflen - done, 0x40000000u));
        if (!SystemFunction036(static_cast<uint8_t*>(buf) + done, chunk)) {
            errno = EIO;
            return -1;
        }
        done += chunk;
    }
    return static_cast<ssize_t>(done);
}

}  /* extern "C" */

#endif /* _WIN32 */
