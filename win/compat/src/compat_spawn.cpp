/* compat_spawn.cpp -- Win32 posix_spawn / posix_spawnp / waitpid / kill implementation
 * using CreateProcessW + PROC_THREAD_ATTRIBUTE_HANDLE_LIST.
 */
#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

std::mutex& proc_mu() {
    static auto* m = new std::mutex();
    return *m;
}

std::unordered_map<pid_t, HANDLE>& proc_table() {
    static auto* t = new std::unordered_map<pid_t, HANDLE>();
    return *t;
}

std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

/* Windows CreateProcessW command-line quoting (Microsoft CommandLineToArgvW rules). */
std::wstring quote_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out;
    out.push_back(L'"');
    for (size_t i = 0; i < arg.size(); ++i) {
        size_t nbs = 0;
        while (i < arg.size() && arg[i] == L'\\') { ++nbs; ++i; }
        if (i == arg.size()) {
            out.append(nbs * 2, L'\\');
            break;
        }
        if (arg[i] == L'"') {
            out.append(nbs * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(nbs, L'\\');
            out.push_back(arg[i]);
        }
    }
    out.push_back(L'"');
    return out;
}

std::wstring build_env_block(char* const envp[]) {
    if (!envp) return {};
    std::vector<std::wstring> entries;
    for (size_t i = 0; envp[i] != nullptr; ++i) {
        if (envp[i][0] == '\0') continue;
        std::wstring w = utf8_to_wide(envp[i]);
        if (!w.empty()) entries.push_back(std::move(w));
    }
    /* CreateProcessW requires Unicode environment blocks to be sorted case-insensitively by name. */
    std::sort(entries.begin(), entries.end(), [](const std::wstring& a, const std::wstring& b) {
        const size_t ea = a.find(L'=');
        const size_t eb = b.find(L'=');
        const size_t la = (ea == std::wstring::npos) ? a.size() : ea;
        const size_t lb = (eb == std::wstring::npos) ? b.size() : eb;
        const int cmp = _wcsnicmp(a.c_str(), b.c_str(), std::min(la, lb));
        if (cmp != 0) return cmp < 0;
        return la < lb;
    });
    std::wstring block;
    for (const std::wstring& e : entries) {
        block += e;
        block.push_back(L'\0');
    }
    if (block.empty()) block.push_back(L'\0');
    block.push_back(L'\0');
    return block;
}

constexpr DWORD kRadKillSigMask = 0xE0524100u;

int ntstatus_to_wait_status(DWORD exit_code) {
    /* Private signal sentinel emitted by rad_win_kill(): decode directly as WIFSIGNALED. */
    if ((exit_code & 0xFFFFFF00u) == kRadKillSigMask) {
        return static_cast<int>(exit_code & 0x7fu);
    }
    /* Map common NTSTATUS crash codes to POSIX signal status bits. */
    switch (exit_code) {
    case 0xC0000005u: /* STATUS_ACCESS_VIOLATION */
    case 0xC00000FDu: /* STATUS_STACK_OVERFLOW */
        return 11; /* SIGSEGV */
    case 0xC000001Du: /* STATUS_ILLEGAL_INSTRUCTION */
        return 4;  /* SIGILL */
    case 0xC0000094u: /* STATUS_INTEGER_DIVIDE_BY_ZERO */
    case 0xC000008Eu: /* STATUS_FLOAT_DIVIDE_BY_ZERO */
        return 8;  /* SIGFPE */
    case 0xC0000409u: /* STATUS_STACK_BUFFER_OVERRUN / abort */
        return 6;  /* SIGABRT */
    case 0xC000013Au: /* STATUS_CONTROL_C_EXIT */
        return 2;  /* SIGINT */
    default:
        /* Never misreport an unmapped NTSTATUS crash (>= 0x80000000) as normal exit 0! */
        if (exit_code >= 0x80000000u) return 6; /* SIGABRT */
        return static_cast<int>((exit_code & 0xffu) << 8);
    }
}

int spawn_impl(pid_t* out_pid, const char* path, bool search_path,
               const posix_spawn_file_actions_t* fa,
               const posix_spawnattr_t* attr,
               char* const argv[], char* const envp[]) {
    (void)attr;
    if (!path || !*path || !argv) return EINVAL;

    std::wstring app_w = utf8_to_wide(path);
    for (wchar_t& c : app_w) if (c == L'/') c = L'\\';
    if (search_path && app_w.find(L'\\') == std::wstring::npos && app_w.find(L':') == std::wstring::npos) {
        wchar_t resolved[4096];
        const DWORD rn = SearchPathW(nullptr, app_w.c_str(), L".exe",
                                     static_cast<DWORD>(sizeof(resolved) / sizeof(resolved[0])),
                                     resolved, nullptr);
        if (rn > 0 && rn < sizeof(resolved) / sizeof(resolved[0])) {
            app_w.assign(resolved, rn);
        }
    }

    std::wstring cmdline;
    for (size_t i = 0; argv[i] != nullptr; ++i) {
        if (i > 0) cmdline.push_back(L' ');
        cmdline += quote_arg(utf8_to_wide(argv[i]));
    }
    if (cmdline.empty()) cmdline = quote_arg(app_w);

    /* Resolve standard handle redirections from posix_spawn_file_actions_t. */
    HANDLE std_handles[3] = {
        GetStdHandle(STD_INPUT_HANDLE),
        GetStdHandle(STD_OUTPUT_HANDLE),
        GetStdHandle(STD_ERROR_HANDLE),
    };
    bool std_owned[3] = {false, false, false};

    auto set_std = [&](int target_fd, HANDLE h, bool owned) {
        if (target_fd < 0 || target_fd > 2) return;
        if (std_owned[target_fd] && std_handles[target_fd] &&
            std_handles[target_fd] != INVALID_HANDLE_VALUE) {
            CloseHandle(std_handles[target_fd]);
        }
        std_handles[target_fd] = h;
        std_owned[target_fd]   = owned;
    };

    auto cleanup_std = [&]() {
        for (int i = 0; i < 3; ++i) {
            if (std_owned[i] && std_handles[i] && std_handles[i] != INVALID_HANDLE_VALUE) {
                CloseHandle(std_handles[i]);
            }
        }
    };

    if (fa) {
        for (size_t i = 0; i < fa->count; ++i) {
            const rad_win_spawn_action_t& a = fa->actions[i];
            if (a.kind == 0) {
                /* dup2(a.fd, a.newfd) */
                if (a.newfd < 0 || a.newfd > 2) { cleanup_std(); return ENOSYS; }
                HANDLE src_h = INVALID_HANDLE_VALUE;
                if (a.fd >= 0 && a.fd <= 2 && std_owned[a.fd]) {
                    src_h = std_handles[a.fd];
                } else {
                    const intptr_t osfh = _get_osfhandle(a.fd);
                    if (osfh == -1) { cleanup_std(); return EBADF; }
                    src_h = reinterpret_cast<HANDLE>(osfh);
                }
                if (!src_h || src_h == INVALID_HANDLE_VALUE) { cleanup_std(); return EBADF; }
                HANDLE dup_h = nullptr;
                if (!DuplicateHandle(GetCurrentProcess(), src_h,
                                     GetCurrentProcess(), &dup_h, 0, TRUE, DUPLICATE_SAME_ACCESS)) {
                    cleanup_std();
                    return EBADF;
                }
                set_std(a.newfd, dup_h, true);
            } else if (a.kind == 1) {
                /* close(a.fd) */
                if (a.fd >= 0 && a.fd <= 2) set_std(a.fd, INVALID_HANDLE_VALUE, false);
            } else if (a.kind == 2 && a.path) {
                /* open(a.path, a.oflag, a.mode) -> a.fd */
                if (a.fd < 0 || a.fd > 2) { cleanup_std(); return ENOSYS; }
                const int tmp_fd = rad_win_open(a.path, a.oflag, a.mode);
                if (tmp_fd < 0) { cleanup_std(); return errno ? errno : EIO; }
                HANDLE dup_h = nullptr;
                const BOOL ok = DuplicateHandle(
                    GetCurrentProcess(), reinterpret_cast<HANDLE>(_get_osfhandle(tmp_fd)),
                    GetCurrentProcess(), &dup_h, 0, TRUE, DUPLICATE_SAME_ACCESS);
                _close(tmp_fd);
                if (!ok) { cleanup_std(); return EIO; }
                set_std(a.fd, dup_h, true);
            }
        }
    }

    /* Duplicate any non-owned standard handles as inheritable so HANDLE_LIST succeeds cleanly. */
    std::vector<HANDLE> inherit_list;
    for (int i = 0; i < 3; ++i) {
        if (!std_handles[i] || std_handles[i] == INVALID_HANDLE_VALUE) continue;
        if (!std_owned[i]) {
            HANDLE dup_h = nullptr;
            if (DuplicateHandle(GetCurrentProcess(), std_handles[i],
                                GetCurrentProcess(), &dup_h, 0, TRUE, DUPLICATE_SAME_ACCESS)) {
                set_std(i, dup_h, true);
            } else {
                std_handles[i] = INVALID_HANDLE_VALUE;
                continue;
            }
        }
        if (std::find(inherit_list.begin(), inherit_list.end(), std_handles[i]) == inherit_list.end()) {
            inherit_list.push_back(std_handles[i]);
        }
    }

    STARTUPINFOEXW si{};
    si.StartupInfo.cb         = sizeof(si);
    si.StartupInfo.dwFlags    = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput  = std_handles[0];
    si.StartupInfo.hStdOutput = std_handles[1];
    si.StartupInfo.hStdError  = std_handles[2];

    /* Fail closed if PROC_THREAD_ATTRIBUTE_HANDLE_LIST cannot be installed (never fall back to
     * bInheritHandles=TRUE without HANDLE_LIST, which would leak unrelated parent handles). */
    std::vector<uint8_t> attr_buf;
    bool have_attr_list = false;
    if (!inherit_list.empty()) {
        SIZE_T sz = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &sz);
        if (sz == 0) {
            cleanup_std();
            return EIO;
        }
        attr_buf.resize(sz);
        si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
        if (!InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &sz)) {
            cleanup_std();
            return EIO;
        }
        have_attr_list = true;
        if (!UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                       inherit_list.data(),
                                       inherit_list.size() * sizeof(HANDLE), nullptr, nullptr)) {
            DeleteProcThreadAttributeList(si.lpAttributeList);
            cleanup_std();
            return EIO;
        }
    }

    std::wstring env_block = build_env_block(envp);
    DWORD creation_flags = CREATE_NO_WINDOW;
    if (have_attr_list) creation_flags |= EXTENDED_STARTUPINFO_PRESENT;
    if (envp)           creation_flags |= CREATE_UNICODE_ENVIRONMENT;

    std::vector<wchar_t> cmd_mut(cmdline.begin(), cmdline.end());
    cmd_mut.push_back(L'\0');

    PROCESS_INFORMATION pi{};
    const LPCWSTR app_arg = (!search_path || app_w.find(L'\\') != std::wstring::npos)
                                ? app_w.c_str()
                                : nullptr;
    const BOOL ok = CreateProcessW(
        app_arg,
        cmd_mut.data(),
        nullptr,
        nullptr,
        !inherit_list.empty(),
        creation_flags,
        envp ? env_block.data() : nullptr,
        nullptr,
        &si.StartupInfo,
        &pi);
    const DWORD err = ok ? 0 : GetLastError();

    if (have_attr_list) DeleteProcThreadAttributeList(si.lpAttributeList);
    cleanup_std();

    if (!ok) {
        return (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) ? ENOENT : EIO;
    }

    CloseHandle(pi.hThread);
    const pid_t cpid = static_cast<pid_t>(pi.dwProcessId);
    {
        std::lock_guard<std::mutex> lk(proc_mu());
        proc_table()[cpid] = pi.hProcess;
    }
    if (out_pid) *out_pid = cpid;
    return 0;
}

}  /* namespace */

extern "C" {

int posix_spawn_file_actions_init(posix_spawn_file_actions_t* fa) {
    if (!fa) return EINVAL;
    fa->actions = nullptr;
    fa->count   = 0;
    fa->cap     = 0;
    return 0;
}

int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t* fa) {
    if (!fa) return EINVAL;
    for (size_t i = 0; i < fa->count; ++i) std::free(fa->actions[i].path);
    std::free(fa->actions);
    fa->actions = nullptr;
    fa->count   = 0;
    fa->cap     = 0;
    return 0;
}

static int fa_push(posix_spawn_file_actions_t* fa, const rad_win_spawn_action_t& a) {
    if (!fa) return EINVAL;
    if (fa->count == fa->cap) {
        const size_t ncap = fa->cap ? fa->cap * 2 : 8;
        auto* np = static_cast<rad_win_spawn_action_t*>(
            std::realloc(fa->actions, ncap * sizeof(rad_win_spawn_action_t)));
        if (!np) return ENOMEM;
        fa->actions = np;
        fa->cap     = ncap;
    }
    fa->actions[fa->count++] = a;
    return 0;
}

int posix_spawn_file_actions_addclose(posix_spawn_file_actions_t* fa, int fd) {
    rad_win_spawn_action_t a{};
    a.kind = 1;
    a.fd   = fd;
    return fa_push(fa, a);
}

int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t* fa, int fd, int newfd) {
    rad_win_spawn_action_t a{};
    a.kind  = 0;
    a.fd    = fd;
    a.newfd = newfd;
    return fa_push(fa, a);
}

int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t* fa, int fd,
                                     const char* path, int oflag, mode_t mode) {
    rad_win_spawn_action_t a{};
    a.kind  = 2;
    a.fd    = fd;
    a.oflag = oflag;
    a.mode  = static_cast<int>(mode);
    a.path  = path ? _strdup(path) : nullptr;
    if (path && !a.path) return ENOMEM;
    return fa_push(fa, a);
}

int posix_spawnattr_init(posix_spawnattr_t* attr) {
    if (!attr) return EINVAL;
    attr->flags  = 0;
    attr->pgroup = 0;
    return 0;
}

int posix_spawnattr_destroy(posix_spawnattr_t* attr) {
    (void)attr;
    return 0;
}

int posix_spawnattr_setflags(posix_spawnattr_t* attr, short flags) {
    if (!attr) return EINVAL;
    attr->flags = flags;
    return 0;
}

int posix_spawnattr_setpgroup(posix_spawnattr_t* attr, pid_t pgroup) {
    if (!attr) return EINVAL;
    attr->pgroup = pgroup;
    return 0;
}

int posix_spawn(pid_t* pid, const char* path,
                const posix_spawn_file_actions_t* fa,
                const posix_spawnattr_t* attr,
                char* const argv[], char* const envp[]) {
    return spawn_impl(pid, path, false, fa, attr, argv, envp);
}

int posix_spawnp(pid_t* pid, const char* file,
                 const posix_spawn_file_actions_t* fa,
                 const posix_spawnattr_t* attr,
                 char* const argv[], char* const envp[]) {
    return spawn_impl(pid, file, true, fa, attr, argv, envp);
}

pid_t waitpid(pid_t pid, int* status, int options) {
    const DWORD timeout = (options & WNOHANG) ? 0u : INFINITE;
    if (pid == -1) {
        std::vector<pid_t> pids;
        std::vector<HANDLE> handles;
        {
            std::lock_guard<std::mutex> lk(proc_mu());
            if (proc_table().empty()) {
                errno = ECHILD;
                return -1;
            }
            for (const auto& kv : proc_table()) {
                if (handles.size() >= MAXIMUM_WAIT_OBJECTS) break;
                HANDLE dup_h = nullptr;
                if (DuplicateHandle(GetCurrentProcess(), kv.second, GetCurrentProcess(), &dup_h,
                                    SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, 0)) {
                    pids.push_back(kv.first);
                    handles.push_back(dup_h);
                }
            }
        }
        if (handles.empty()) {
            errno = ECHILD;
            return -1;
        }
        const DWORD wr = WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(),
                                                FALSE, timeout);
        for (HANDLE dh : handles) CloseHandle(dh);
        if (wr == WAIT_TIMEOUT) return 0;
        if (wr >= WAIT_OBJECT_0 && wr < WAIT_OBJECT_0 + handles.size()) {
            const pid_t done_pid = pids[wr - WAIT_OBJECT_0];
            HANDLE own_h = nullptr;
            {
                std::lock_guard<std::mutex> lk(proc_mu());
                auto it = proc_table().find(done_pid);
                if (it == proc_table().end()) {
                    errno = ECHILD;
                    return -1;
                }
                own_h = it->second;
                proc_table().erase(it);
            }
            DWORD ec = 0;
            GetExitCodeProcess(own_h, &ec);
            if (status) *status = ntstatus_to_wait_status(ec);
            CloseHandle(own_h);
            return done_pid;
        }
        errno = ECHILD;
        return -1;
    }

    HANDLE wait_h = nullptr;
    {
        std::lock_guard<std::mutex> lk(proc_mu());
        auto it = proc_table().find(pid);
        if (it == proc_table().end()) {
            errno = ECHILD;
            return -1;
        }
        if (!DuplicateHandle(GetCurrentProcess(), it->second, GetCurrentProcess(), &wait_h,
                             SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, 0)) {
            errno = ECHILD;
            return -1;
        }
    }
    const DWORD wr = WaitForSingleObject(wait_h, timeout);
    if (wr == WAIT_TIMEOUT) {
        CloseHandle(wait_h);
        return 0;
    }
    HANDLE own_h = nullptr;
    {
        std::lock_guard<std::mutex> lk(proc_mu());
        auto it = proc_table().find(pid);
        if (it != proc_table().end()) {
            own_h = it->second;
            proc_table().erase(it);
        }
    }
    if (wr != WAIT_OBJECT_0) {
        CloseHandle(wait_h);
        if (own_h) CloseHandle(own_h);
        errno = ECHILD;
        return -1;
    }
    DWORD ec = 0;
    GetExitCodeProcess(wait_h, &ec);
    if (status) *status = ntstatus_to_wait_status(ec);
    CloseHandle(wait_h);
    if (own_h) CloseHandle(own_h);
    return pid;
}

int rad_win_kill(pid_t pid, int sig) {
    if (pid <= 0) {
        errno = ESRCH;
        return -1;
    }
    if (sig == 0) {
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
        if (!h) {
            errno = (GetLastError() == ERROR_ACCESS_DENIED) ? EPERM : ESRCH;
            return -1;
        }
        DWORD ec = 0;
        const bool alive = GetExitCodeProcess(h, &ec) && ec == STILL_ACTIVE;
        CloseHandle(h);
        if (!alive) {
            errno = ESRCH;
            return -1;
        }
        return 0;
    }
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        errno = (GetLastError() == ERROR_ACCESS_DENIED) ? EPERM : ESRCH;
        return -1;
    }
    const BOOL ok = TerminateProcess(h, kRadKillSigMask | static_cast<DWORD>(sig & 0x7f));
    const DWORD err = ok ? 0 : GetLastError();
    CloseHandle(h);
    if (!ok) {
        errno = (err == ERROR_ACCESS_DENIED) ? EPERM : ESRCH;
        return -1;
    }
    return 0;
}

}  /* extern "C" */

#endif /* _WIN32 */
