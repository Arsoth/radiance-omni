/* directio.cpp -- see directio.h for why the page cache is not wanted here. */
#include "directio.h"
#include "../rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#include <io.h>
#include <malloc.h>
#include <string>
#endif

namespace rad {
namespace {

/* Bounce buffer size; allocated on first misaligned use only. */
constexpr int64_t kBounceBytes = 1 << 20;

int64_t align_down(int64_t v, int64_t a) { return v / a * a; }

/* Reads up to `bytes`, stopping at end of file. Returns the byte count, or a negative error. */
int64_t pread_some(int fd, void* dst, int64_t bytes, int64_t off) {
#ifdef _WIN32
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) return RAD_E_IO;
    HANDLE h = reinterpret_cast<HANDLE>(osfh);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) return RAD_E_NOMEM;
    int64_t done = 0;
    constexpr int64_t kChunk = 1LL << 30;
    while (done < bytes) {
        const DWORD want = static_cast<DWORD>(std::min<int64_t>(bytes - done, kChunk));
        const uint64_t pos = static_cast<uint64_t>(off + done);
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(pos & 0xffffffffu);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        ov.hEvent     = ev;
        ResetEvent(ev);
        DWORD got = 0;
        BOOL ok = ReadFile(h, static_cast<uint8_t*>(dst) + done, want, &got, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(h, &ov, &got, TRUE);
                if (!ok) {
                    const DWORD err2 = GetLastError();
                    if (err2 == ERROR_HANDLE_EOF) break;
                    CloseHandle(ev);
                    return RAD_E_IO;
                }
            } else if (err == ERROR_HANDLE_EOF) {
                break;
            } else {
                CloseHandle(ev);
                return RAD_E_IO;
            }
        }
        if (got == 0) break;
        done += got;
    }
    CloseHandle(ev);
    return done;
#else
    int64_t done = 0;
    while (done < bytes) {
        ssize_t r = ::pread(fd, (uint8_t*)dst + done, (size_t)(bytes - done), (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return RAD_E_IO;
        }
        if (r == 0) break;
        done += r;
    }
    return done;
#endif
}

/* Fill `bytes` exactly. A short pread inside the file is a torn read, not a smaller one: end of
 * file inside a range the caller said was there is an error. */
int pread_exact(int fd, void* dst, int64_t bytes, int64_t off) {
    const int64_t got = pread_some(fd, dst, bytes, off);
    if (got < 0) return (int)got;
    if (got != bytes) return RAD_E_IO;
    dio_progress.fetch_add((uint64_t)bytes, std::memory_order_relaxed);
    const int o = rad::engine_owner();
    if (o > 0)
        dio_progress_owner[(unsigned)o % kDioOwnerSlots].fetch_add((uint64_t)bytes,
                                                                   std::memory_order_relaxed);
    return RAD_OK;
}

int pwrite_exact(int fd, const void* src, int64_t bytes, int64_t off) {
#ifdef _WIN32
    const intptr_t osfh = _get_osfhandle(fd);
    if (osfh == -1) return RAD_E_IO;
    HANDLE h = reinterpret_cast<HANDLE>(osfh);
    LARGE_INTEGER cur_sz{};
    if (GetFileSizeEx(h, &cur_sz) && off > cur_sz.QuadPart + (1LL << 20)) {
        DWORD ret = 0;
        (void)DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr);
    }
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) return RAD_E_NOMEM;
    int64_t done = 0;
    constexpr int64_t kChunk = 1LL << 30;
    while (done < bytes) {
        const DWORD want = static_cast<DWORD>(std::min<int64_t>(bytes - done, kChunk));
        const uint64_t pos = static_cast<uint64_t>(off + done);
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(pos & 0xffffffffu);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        ov.hEvent     = ev;
        ResetEvent(ev);
        DWORD wrote = 0;
        BOOL ok = WriteFile(h, static_cast<const uint8_t*>(src) + done, want, &wrote, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(h, &ov, &wrote, TRUE);
            }
            if (!ok) {
                CloseHandle(ev);
                return RAD_E_IO;
            }
        }
        if (wrote == 0) {
            CloseHandle(ev);
            return RAD_E_IO;
        }
        done += wrote;
    }
    CloseHandle(ev);
    return RAD_OK;
#else
    int64_t done = 0;
    while (done < bytes) {
        ssize_t w = ::pwrite(fd, (const uint8_t*)src + done, (size_t)(bytes - done),
                             (off_t)(off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return RAD_E_IO;
        }
        done += w;
    }
    return RAD_OK;
#endif
}

#ifdef _WIN32
std::wstring dio_utf8_to_wide(const char* path) {
    if (!path || !*path) return {};
    std::string p(path);
    for (char& c : p) if (c == '/') c = '\\';
    const int n = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, w.data(), n);
    return w;
}

int dio_win_open_handle(const char* path, DWORD access, bool want_create, bool want_excl,
                        bool want_trunc, bool want_direct, bool nofollow, DWORD* err_out) {
    const std::wstring wpath = dio_utf8_to_wide(path);
    if (wpath.empty()) { if (err_out) *err_out = ERROR_INVALID_PARAMETER; return -1; }
    access |= FILE_READ_ATTRIBUTES;
    DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
    if (want_direct) flags |= FILE_FLAG_NO_BUFFERING;
    if (nofollow)    flags |= FILE_FLAG_OPEN_REPARSE_POINT;

    /* Never combine CREATE_ALWAYS / TRUNCATE_EXISTING with FILE_FLAG_OPEN_REPARSE_POINT before
     * verifying the target is not a reparse point (avoids clobbering symlinks). */
    DWORD disp = OPEN_EXISTING;
    bool deferred_trunc = false;
    if (want_create && want_excl) {
        disp = CREATE_NEW;
    } else if (nofollow && want_trunc) {
        disp = want_create ? OPEN_ALWAYS : OPEN_EXISTING;
        deferred_trunc = true;
    } else if (want_create && want_trunc) {
        disp = CREATE_ALWAYS;
    } else if (want_create) {
        disp = OPEN_ALWAYS;
    } else if (want_trunc) {
        disp = TRUNCATE_EXISTING;
    }

    HANDLE h = CreateFileW(wpath.c_str(), access,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, disp, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        if (err_out) *err_out = GetLastError();
        return -1;
    }
    if (nofollow) {
        BY_HANDLE_FILE_INFORMATION bi{};
        if (!GetFileInformationByHandle(h, &bi)) {
            const DWORD err = GetLastError();
            CloseHandle(h);
            if (err_out) *err_out = err;
            return -1;
        }
        if (bi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
            CloseHandle(h);
            if (err_out) *err_out = ERROR_CANT_RESOLVE_FILENAME;
            return -1;
        }
    }
    if (deferred_trunc) {
        FILE_END_OF_FILE_INFO eof{};
        eof.EndOfFile.QuadPart = 0;
        if (!SetFileInformationByHandle(h, FileEndOfFileInfo, &eof, sizeof(eof))) {
            const DWORD err = GetLastError();
            CloseHandle(h);
            if (err_out) *err_out = err;
            return -1;
        }
    }
    const int crt_flags = _O_BINARY | ((access & GENERIC_WRITE) ? _O_RDWR : _O_RDONLY);
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), crt_flags);
    if (fd < 0) {
        CloseHandle(h);
        if (err_out) *err_out = ERROR_TOO_MANY_OPEN_FILES;
        return -1;
    }
    return fd;
}
#endif

}  /* namespace */

DirectFile::~DirectFile() { close(); }

int DirectFile::open(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();

    const bool want_write = (flags & RAD_DIO_WRITE) != 0;
    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;
#ifdef _WIN32
    const DWORD access = want_write ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
    const bool want_create = (flags & RAD_DIO_CREATE) != 0;
    const bool want_trunc  = (flags & RAD_DIO_TRUNC) != 0;
    const bool nofollow    = (flags & RAD_DIO_NOFOLLOW) != 0;

    DWORD err = 0;
    fd_ = dio_win_open_handle(path, access, want_create, false, want_trunc, want_direct, nofollow, &err);
    direct_ = want_direct && fd_ >= 0;
    if (want_direct && fd_ < 0 && (flags & RAD_DIO_ALLOW_BUFFERED) &&
        err != ERROR_FILE_NOT_FOUND && err != ERROR_PATH_NOT_FOUND &&
        err != ERROR_CANT_RESOLVE_FILENAME) {
        fd_ = dio_win_open_handle(path, access, want_create, false, want_trunc, false, nofollow, &err);
        direct_ = false;
        if (fd_ >= 0)
            RAD_WARN("directio: %s could not open with FILE_FLAG_NO_BUFFERING; opened buffered.",
                     path);
    }
    if (fd_ < 0) {
        RAD_ERR("directio: cannot open %s (Win32 error %lu)", path, (unsigned long)err);
        return RAD_E_IO;
    }
    return RAD_OK;
#else
    /* O_RDWR whenever writing: a partial-block write reads the block first (see write_at). */
    int oflags = (want_write ? O_RDWR : O_RDONLY) | O_CLOEXEC;
    if (flags & RAD_DIO_CREATE)   oflags |= O_CREAT;
    if (flags & RAD_DIO_TRUNC)    oflags |= O_TRUNC;
    if (flags & RAD_DIO_NOFOLLOW) oflags |= O_NOFOLLOW;

    fd_ = ::open(path, want_direct ? (oflags | O_DIRECT) : oflags, 0600);
    direct_ = want_direct && fd_ >= 0;

    if (want_direct && fd_ < 0 && (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
        /* tmpfs and some network mounts refuse O_DIRECT outright. */
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            fd_ = ::open(path, oflags, 0600);
            direct_ = false;
            if (fd_ >= 0)
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Reads will go "
                         "through the page cache, which is a second copy of every byte and evicts "
                         "the weight pool's own pages.", path);
        } else {
            RAD_ERR("directio: cannot open %s with O_DIRECT: %s. The tier directory must be on a "
                    "filesystem that supports it.", path, std::strerror(errno));
            return RAD_E_IO;
        }
    }
    if (fd_ < 0) {
        RAD_ERR("directio: cannot open %s: %s", path, std::strerror(errno));
        return RAD_E_IO;
    }
    return RAD_OK;
#endif
}

int DirectFile::open_named(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();

    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;
#ifdef _WIN32
    DWORD err = 0;
    fd_ = dio_win_open_handle(path, GENERIC_READ | GENERIC_WRITE, true, true, false, want_direct, true, &err);
    direct_ = want_direct && fd_ >= 0;
    if (want_direct && fd_ < 0 && err != ERROR_FILE_EXISTS && err != ERROR_ALREADY_EXISTS &&
        (flags & RAD_DIO_ALLOW_BUFFERED)) {
        fd_ = dio_win_open_handle(path, GENERIC_READ | GENERIC_WRITE, true, true, false, false, true, &err);
        direct_ = false;
    }
    if (fd_ < 0) {
        if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) {
            errno = EEXIST;
        } else {
            RAD_ERR("directio: cannot create %s (Win32 error %lu)", path, (unsigned long)err);
            errno = EIO;
        }
        return RAD_E_IO;
    }
    return RAD_OK;
#else
    const int base = O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC;
    fd_ = ::open(path, want_direct ? (base | O_DIRECT) : base, 0600);
    direct_ = want_direct && fd_ >= 0;

    if (want_direct && fd_ < 0 &&
        (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
        const int err = errno;
        /* Some filesystems (e.g. tmpfs) create the inode before rejecting O_DIRECT. */
        ::unlink(path);
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            fd_ = ::open(path, base, 0600);
            if (fd_ >= 0)
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Checkpoint I/O "
                         "will go through the page cache.", path);
        } else {
            RAD_ERR("directio: cannot create %s with O_DIRECT: %s. The checkpoint directory must "
                    "be on a filesystem that supports O_DIRECT.", path, std::strerror(err));
            errno = err;
            return RAD_E_IO;
        }
    }
    if (fd_ < 0) {
        const int err = errno;
        if (err != EEXIST) RAD_ERR("directio: cannot create %s: %s", path, std::strerror(err));
        errno = err;
        return RAD_E_IO;
    }
    return RAD_OK;
#endif
}

void DirectFile::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    direct_ = false;
#ifdef _WIN32
    _aligned_free(bounce_);
#else
    std::free(bounce_);
#endif
    bounce_ = nullptr;
    bounce_bytes_ = 0;
}

int64_t DirectFile::size() const {
    if (fd_ < 0) return -1;
    struct stat st{};
    if (::fstat(fd_, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

bool DirectFile::is_owned_regular(uint64_t* dev, uint64_t* ino) const {
    if (fd_ < 0) return false;
    struct stat st{};
    if (::fstat(fd_, &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    if (st.st_uid != ::geteuid()) return false;
    if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) return false;
    if (dev) *dev = (uint64_t)st.st_dev;
    if (ino) *ino = (uint64_t)st.st_ino;
    return true;
}

int DirectFile::bounce_ready() {
    if (bounce_) return RAD_OK;
    void* p = nullptr;
#ifdef _WIN32
    p = _aligned_malloc((size_t)kBounceBytes, (size_t)alignment());
    if (!p) return RAD_E_NOMEM;
#else
    if (posix_memalign(&p, (size_t)alignment(), (size_t)kBounceBytes) != 0 || !p)
        return RAD_E_NOMEM;
#endif
    bounce_ = (uint8_t*)p;
    bounce_bytes_ = kBounceBytes;
    return RAD_OK;
}

/* ------------------------------------------------------------------ read */

int DirectFile::read_at(void* dst, int64_t off, int64_t bytes) {
    if (fd_ < 0) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;

    /* Fast path: one pread straight into the caller's pinned buffer. Every .rad extent lands here
     * (movement units and rad_dev_alloc pools are both RAD_ALIGN_UNIT-aligned). */
    if (aligned) return pread_exact(fd_, dst, bytes, off);

    /* O_DIRECT rejects unaligned transfers with EINVAL, so read an aligned superset through the
     * bounce and copy out. This serves file tails and header/footer reads, never the mover; a
     * step-path read landing here indicates a layout bug. */
    RAD_TRY(bounce_ready());

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e <= s) continue;

        const int64_t got = pread_some(fd_, bounce_, span, base);
        if (got < 0) return (int)got;
        /* A short read is fine only if it still covers the requested slice. */
        if (got < e - base) return RAD_E_IO;
        std::memcpy((uint8_t*)dst + (s - off), bounce_ + (s - base), (size_t)(e - s));
    }
    return RAD_OK;
}

int DirectFile::read_covering(void* dst, int64_t off, int64_t bytes, int64_t need) {
    if (fd_ < 0) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0 || need < 0 || need > bytes) return RAD_E_INVAL;
    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;
    if (!aligned) return read_at(dst, off, need);
    const int64_t got = pread_some(fd_, dst, bytes, off);
    if (got < 0) return (int)got;
    return got >= need ? RAD_OK : RAD_E_IO;
}

/* ------------------------------------------------------------------ write */

/* Aligned writes go straight through; anything else is a read-modify-write of whole blocks. */
int DirectFile::write_at(const void* src, int64_t off, int64_t bytes) {
    if (fd_ < 0) return RAD_E_STATE;
    if (!src || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)src % (uintptr_t)A) == 0;
    if (aligned) return pwrite_exact(fd_, src, bytes, off);

    RAD_TRY(bounce_ready());
    const int64_t old_size = size();
    if (old_size < 0) return RAD_E_IO;

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        /* Read-modify-write the whole chunk, including fully covered interior blocks. The extra
         * reads are deliberate: this path is for correctness at boundaries, not throughput. */
        const int64_t got = pread_some(fd_, bounce_, span, base);
        if (got < 0) return (int)got;
        if (got < span) std::memset(bounce_ + got, 0, (size_t)(span - got));

        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e > s)
            std::memcpy(bounce_ + (s - base), (const uint8_t*)src + (s - off), (size_t)(e - s));
        RAD_TRY(pwrite_exact(fd_, bounce_, span, base));
    }

    /* The last chunk padded the file to a block boundary; truncate back to the real end. */
    const int64_t want = std::max(old_size, off + bytes);
    if (size() > want && ::ftruncate(fd_, (off_t)want) != 0) return RAD_E_IO;
    return RAD_OK;
}

}  /* namespace rad */
