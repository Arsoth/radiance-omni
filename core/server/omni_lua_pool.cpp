/* core/server/omni_lua_pool.cpp -- Process-isolated worker pool for native `omni_lua`.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 */
#ifdef RAD_OMNI_ONLY

#include "server/omni_lua_pool.h"

#include "rad_internal.h"
#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <regex>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>
extern "C" BOOLEAN WINAPI SystemFunction036(PVOID RandomBuffer, ULONG RandomBufferLength);
#elif defined(__linux__) || defined(__unix__)
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace rad {
namespace server {

namespace {

constexpr std::string_view kOmniLuaPrelude =
    "local __orig_print = print\n"
    "local __io_buf, __bin_hex = {}, nil\n"
    "local function __u8ok(s, i, n)\n"
    "  local b = s:byte(i)\n"
    "  if b < 0x80 then return (b >= 0x20 and b ~= 0x7F) or b == 9 or b == 10 or b == 13, 1 end\n"
    "  if b >= 0xC2 and b <= 0xDF and i + 1 <= n then\n"
    "    local c1 = s:byte(i + 1); if (c1 & 0xC0) == 0x80 then return true, 2 end\n"
    "  elseif b >= 0xE0 and b <= 0xEF and i + 2 <= n then\n"
    "    local c1, c2 = s:byte(i + 1), s:byte(i + 2)\n"
    "    if (c2 & 0xC0) == 0x80 and ((b == 0xE0 and c1 >= 0xA0 and c1 <= 0xBF) or (b == 0xED and c1 >= 0x80 and c1 <= 0x9F) or (b ~= 0xE0 and b ~= 0xED and (c1 & 0xC0) == 0x80)) then return true, 3 end\n"
    "  elseif b >= 0xF0 and b <= 0xF4 and i + 3 <= n then\n"
    "    local c1, c2, c3 = s:byte(i + 1), s:byte(i + 2), s:byte(i + 3)\n"
    "    if (c2 & 0xC0) == 0x80 and (c3 & 0xC0) == 0x80 and ((b == 0xF0 and c1 >= 0x90 and c1 <= 0xBF) or (b == 0xF4 and c1 >= 0x80 and c1 <= 0x8F) or (b > 0xF0 and b < 0xF4 and (c1 & 0xC0) == 0x80)) then return true, 4 end\n"
    "  end\n"
    "  return false, 1\n"
    "end\n"
    "local function __safe_s(s)\n"
    "  local n, i, bad, out = #s, 1, false, {}\n"
    "  while i <= n do\n"
    "    local ok, step = __u8ok(s, i, n)\n"
    "    if ok then out[#out + 1] = s:sub(i, i + step - 1); i = i + step\n"
    "    else bad = true; out[#out + 1] = string.format(\"\\\\x%02x\", s:byte(i)); i = i + 1 end\n"
    "  end\n"
    "  if bad and not __bin_hex then\n"
    "    local h, lim = {}, n < 64 and n or 64\n"
    "    for j = 1, lim do h[j] = string.format(\"%02x\", s:byte(j)) end\n"
    "    __bin_hex = table.concat(h)\n"
    "  end\n"
    "  return bad and table.concat(out) or s\n"
    "end\n"
    "local function __pp(v, d, seen)\n"
    "  d = d or 0; local ty = type(v)\n"
    "  if ty == \"string\" then return __safe_s(v) end\n"
    "  if ty ~= \"table\" then return tostring(v) end\n"
    "  local mt = getmetatable(v); if mt and mt.__tostring then return __safe_s(tostring(v)) end\n"
    "  if d >= 4 then return \"{...}\" end\n"
    "  seen = seen or {}; if seen[v] then return \"{<cycle>}\" end; seen[v] = true\n"
    "  local n, cnt, seq = #v, 0, true\n"
    "  for k in pairs(v) do cnt = cnt + 1; if type(k) ~= \"number\" or k % 1 ~= 0 or k < 1 or k > n then seq = false end; if cnt > 64 then break end end\n"
    "  local p = {}\n"
    "  if seq and n > 0 and cnt == n then\n"
    "    for i = 1, (n < 64 and n or 64) do p[i] = __pp(v[i], d + 1, seen) end\n"
    "    if n > 64 then p[#p + 1] = \"...\" end\n"
    "  else\n"
    "    local ks = {}; for k in pairs(v) do ks[#ks + 1] = k end\n"
    "    table.sort(ks, function(a, b) return tostring(a) < tostring(b) end)\n"
    "    for i = 1, (#ks < 32 and #ks or 32) do p[i] = __safe_s(tostring(ks[i])) .. \"=\" .. __pp(v[ks[i]], d + 1, seen) end\n"
    "    if #ks > 32 then p[#p + 1] = \"...\" end\n"
    "  end\n"
    "  seen[v] = nil; return \"{\" .. table.concat(p, \", \") .. \"}\"\n"
    "end\n"
    "local function __flush_io()\n"
    "  if #__io_buf > 0 then local s = table.concat(__io_buf); __io_buf = {}; if s:sub(-1) == \"\\n\" then s = s:sub(1, -2) end; __orig_print(s) end\n"
    "end\n"
    "print = function(...)\n"
    "  __flush_io(); local a = {}\n"
    "  for i = 1, select(\"#\", ...) do a[i] = __pp(select(i, ...)) end\n"
    "  __orig_print(table.unpack(a, 1, select(\"#\", ...)))\n"
    "end\n"
    "io = { write = function(...) for i = 1, select(\"#\", ...) do __io_buf[#__io_buf + 1] = __pp(select(i, ...)) end; return io end, flush = function() __flush_io(); return true end }\n"
    "unpack = table.unpack\n"
    "local function __u32(x) return (math.tointeger(x) or math.floor(x)) & 0xFFFFFFFF end\n"
    "bit32 = {\n"
    "  band = function(...) local r = 0xFFFFFFFF; for i = 1, select(\"#\", ...) do r = r & __u32(select(i, ...)) end; return r end,\n"
    "  bor = function(...) local r = 0; for i = 1, select(\"#\", ...) do r = r | __u32(select(i, ...)) end; return r end,\n"
    "  bxor = function(...) local r = 0; for i = 1, select(\"#\", ...) do r = r ~ __u32(select(i, ...)) end; return r end,\n"
    "  bnot = function(x) return (~__u32(x)) & 0xFFFFFFFF end,\n"
    "  btest = function(...) return bit32.band(...) ~= 0 end,\n"
    "  lshift = function(x, d) return d >= 32 and 0 or (d <= -32 and 0 or (d >= 0 and ((__u32(x) << d) & 0xFFFFFFFF) or (__u32(x) >> (-d)))) end,\n"
    "  rshift = function(x, d) return d >= 32 and 0 or (d <= -32 and 0 or (d >= 0 and (__u32(x) >> d) or ((__u32(x) << (-d)) & 0xFFFFFFFF))) end,\n"
    "  arshift = function(x, d) local u = __u32(x); if d < 0 then return bit32.lshift(u, -d) end; if d >= 32 then return (u & 0x80000000) ~= 0 and 0xFFFFFFFF or 0 end; local r = u >> d; if (u & 0x80000000) ~= 0 then r = r | ((0xFFFFFFFF << (32 - d)) & 0xFFFFFFFF) end; return r end,\n"
    "  lrotate = function(x, d) d = d % 32; local u = __u32(x); return d == 0 and u or (((u << d) | (u >> (32 - d))) & 0xFFFFFFFF) end,\n"
    "  rrotate = function(x, d) return bit32.lrotate(x, -d) end,\n"
    "  extract = function(n, f, w) w = w or 1; return (__u32(n) >> f) & ((1 << w) - 1) end,\n"
    "  replace = function(n, v, f, w) w = w or 1; local m = ((1 << w) - 1) << f; return ((__u32(n) & (~m)) | ((__u32(v) << f) & m)) & 0xFFFFFFFF end,\n"
    "}\n"
    "function tohex(v)\n"
    "  if type(v) == \"number\" then return string.format(\"%x\", v) end\n"
    "  local s = tostring(v); local o = {}; for i = 1, #s do o[i] = string.format(\"%02x\", s:byte(i)) end; return table.concat(o)\n"
    "end\n"
    "function fromhex(s)\n"
    "  local c = tostring(s):gsub(\"^0[xX]\", \"\"):gsub(\"%s+\", \"\")\n"
    "  assert(#c % 2 == 0, \"fromhex: odd hex length\")\n"
    "  return (c:gsub(\"..\", function(cc) local b = tonumber(cc, 16); assert(b, \"fromhex: invalid hex\"); return string.char(b) end))\n"
    "end\n"
    "local __res = table.pack(pcall(function()\n";

constexpr std::string_view kOmniLuaPostlude =
    "\nend))\n"
    "__flush_io()\n"
    "if not __res[1] then error(__res[2], 0) end\n"
    "local __out = {}\n"
    "for __i = 2, __res.n do __out[#__out + 1] = __pp(__res[__i]) end\n"
    "if __bin_hex then __orig_print(\"[hex_preview=\" .. __bin_hex .. \"]\") end\n"
    "if #__out > 0 then return table.unpack(__out, 1, #__out) end\n";

int count_newlines(std::string_view s) {
    int n = 0;
    for (char c : s) if (c == '\n') ++n;
    return n;
}

std::string escape_tab_nl(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 32);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

std::string sys_err_str(int err) {
    return std::system_category().message(err);
}

std::string extract_envelope_body(std::string_view env) {
    if (env.size() >= 6 && env.front() == '<') {
        const size_t gt = env.find('>');
        const size_t close = env.rfind("</");
        if (gt != std::string_view::npos && close != std::string_view::npos && close > gt) {
            return std::string(env.substr(gt + 1, close - (gt + 1)));
        }
    }
    return std::string(env);
}

#if defined(_WIN32)
std::wstring win_utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int need = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (need <= 0) return {};
    std::wstring out(static_cast<size_t>(need), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), need);
    return out;
}

std::string win_wide_to_utf8(std::wstring_view w) {
    if (w.empty()) return {};
    const int need = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                                         nullptr, 0, nullptr, nullptr);
    if (need <= 0) return {};
    std::string out(static_cast<size_t>(need), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                        out.data(), need, nullptr, nullptr);
    return out;
}

std::string win_err_str(DWORD err) {
    return "win32 error " + std::to_string(static_cast<unsigned long>(err));
}

std::wstring win_quote_arg(std::wstring_view arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring_view::npos) {
        return std::wstring(arg);
    }
    std::wstring out;
    out.push_back(L'"');
    size_t backslashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
        } else if (c == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
            backslashes = 0;
        } else {
            if (backslashes > 0) {
                out.append(backslashes, L'\\');
                backslashes = 0;
            }
            out.push_back(c);
        }
    }
    if (backslashes > 0) out.append(backslashes * 2, L'\\');
    out.push_back(L'"');
    return out;
}

std::wstring win_get_env_wide(const wchar_t* name) {
    const DWORD need = GetEnvironmentVariableW(name, nullptr, 0);
    if (need == 0 || need > 32768) return {};
    std::wstring out(need, L'\0');
    const DWORD got = GetEnvironmentVariableW(name, out.data(), need);
    if (got == 0 || got >= need) return {};
    out.resize(got);
    return out;
}

std::wstring win_system_root_wide() {
    /* Use GetWindowsDirectoryW (cannot be tainted via process environment). */
    std::wstring dir(MAX_PATH + 1, L'\0');
    const UINT n = GetWindowsDirectoryW(dir.data(), static_cast<UINT>(dir.size()));
    if (n > 0 && n < dir.size()) {
        dir.resize(n);
        return dir;
    }
    std::wstring env_sr = win_get_env_wide(L"SystemRoot");
    if (!env_sr.empty()) return env_sr;
    return L"C:\\Windows";
}

std::vector<wchar_t> win_build_scrubbed_env(const std::wstring& sysroot) {
    /* Strictly scrubbed minimal environment: LC_ALL=C and SystemRoot only
     * (ZERO API keys / HF tokens / HSA/CUDA secrets). */
    std::vector<wchar_t> block;
    auto push_var = [&](std::wstring_view kv) {
        block.insert(block.end(), kv.begin(), kv.end());
        block.push_back(L'\0');
    };
    push_var(L"LC_ALL=C");
    push_var(L"SystemRoot=" + sysroot);
    block.push_back(L'\0');
    return block;
}

std::wstring win_random_hex32() {
    uint8_t raw[16] = {};
    if (!SystemFunction036(raw, static_cast<ULONG>(sizeof(raw)))) {
        static std::atomic<uint64_t> fallback_seq{0};
        const uint64_t a = fallback_seq.fetch_add(1, std::memory_order_relaxed) ^ GetTickCount64();
        const uint64_t b = static_cast<uint64_t>(GetCurrentProcessId()) ^
                           static_cast<uint64_t>(GetCurrentThreadId()) * 0x9e3779b97f4a7c15ULL;
        std::memcpy(raw, &a, 8);
        std::memcpy(raw + 8, &b, 8);
    }
    static constexpr wchar_t kHex[] = L"0123456789abcdef";
    std::wstring out;
    out.reserve(32);
    for (uint8_t byte : raw) {
        out.push_back(kHex[(byte >> 4) & 0xFu]);
        out.push_back(kHex[byte & 0xFu]);
    }
    return out;
}

bool win_create_overlapped_pipe_pair(bool parent_writes,
                                     HANDLE* out_parent,
                                     HANDLE* out_child,
                                     std::string* out_err) {
    *out_parent = INVALID_HANDLE_VALUE;
    *out_child  = INVALID_HANDLE_VALUE;

    /* 128-bit cryptographic random pipe name prevents local pipe squatting DoS. */
    const DWORD pid = GetCurrentProcessId();
    const std::wstring name =
        L"\\\\.\\pipe\\rad-omni-lua-" + std::to_wstring(static_cast<unsigned long>(pid)) +
        (parent_writes ? L"-in-" : L"-out-") + win_random_hex32();

    /* Restrict pipe DACL strictly to Owner + LocalSystem (blocks Everyone/Anonymous read). */
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
            L"D:P(A;;GA;;;OW)(A;;GA;;;SY)", SDDL_REVISION_1, &sd, nullptr)) {
        *out_err = "ConvertStringSecurityDescriptorToSecurityDescriptorW failed: " +
                   win_err_str(GetLastError());
        return false;
    }
    SECURITY_ATTRIBUTES sa_srv{};
    sa_srv.nLength = sizeof(sa_srv);
    sa_srv.lpSecurityDescriptor = sd;
    sa_srv.bInheritHandle = FALSE; /* parent end is NEVER inheritable */

    const DWORD open_mode =
        (parent_writes ? PIPE_ACCESS_OUTBOUND : PIPE_ACCESS_INBOUND) |
        FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE;
    const DWORD pipe_mode =
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS;

    HANDLE server = CreateNamedPipeW(
        name.c_str(), open_mode, pipe_mode,
        1 /* nMaxInstances */, 65536, 65536, 0, &sa_srv);
    const DWORD pipe_err = (server == INVALID_HANDLE_VALUE) ? GetLastError() : ERROR_SUCCESS;
    LocalFree(sd);
    if (server == INVALID_HANDLE_VALUE) {
        *out_err = "CreateNamedPipeW failed: " + win_err_str(pipe_err);
        return false;
    }

    HANDLE conn_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (conn_ev == nullptr) {
        *out_err = "CreateEventW(pipe connect) failed: " + win_err_str(GetLastError());
        CloseHandle(server);
        return false;
    }

    OVERLAPPED ov{};
    ov.hEvent = conn_ev;
    const BOOL conn_ok = ConnectNamedPipe(server, &ov);
    const DWORD conn_err = conn_ok ? ERROR_SUCCESS : GetLastError();
    /* Before our own CreateFileW runs, only ERROR_IO_PENDING is legitimate; ERROR_PIPE_CONNECTED
     * here would indicate an unexpected external client connected first. */
    if (conn_ok || conn_err != ERROR_IO_PENDING) {
        *out_err = "ConnectNamedPipe unexpected state before client connect: " + win_err_str(conn_err);
        CloseHandle(conn_ev);
        CloseHandle(server);
        return false;
    }

    SECURITY_ATTRIBUTES sa_inh{};
    sa_inh.nLength = sizeof(sa_inh);
    sa_inh.lpSecurityDescriptor = nullptr;
    sa_inh.bInheritHandle = TRUE;

    HANDLE client = CreateFileW(
        name.c_str(),
        parent_writes ? GENERIC_READ : GENERIC_WRITE,
        0,
        &sa_inh,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL /* child end stays synchronous/blocking */,
        nullptr);
    if (client == INVALID_HANDLE_VALUE) {
        const DWORD ce = GetLastError();
        (void)CancelIoEx(server, &ov);
        DWORD dummy = 0;
        (void)GetOverlappedResult(server, &ov, &dummy, TRUE);
        CloseHandle(conn_ev);
        CloseHandle(server);
        *out_err = "CreateFileW(named pipe client) failed: " + win_err_str(ce);
        return false;
    }

    DWORD dummy = 0;
    if (!GetOverlappedResult(server, &ov, &dummy, TRUE)) {
        const DWORD ge = GetLastError();
        CloseHandle(client);
        CloseHandle(conn_ev);
        CloseHandle(server);
        *out_err = "GetOverlappedResult(ConnectNamedPipe) failed: " + win_err_str(ge);
        return false;
    }

    /* Verify that our own process (not a racing local process) connected to the server pipe. */
    ULONG client_pid = 0;
    if (!GetNamedPipeClientProcessId(server, &client_pid) || client_pid != pid) {
        CloseHandle(client);
        CloseHandle(conn_ev);
        CloseHandle(server);
        *out_err = "GetNamedPipeClientProcessId mismatch (unexpected peer)";
        return false;
    }

    CloseHandle(conn_ev);
    *out_parent = server;
    *out_child  = client;
    return true;
}
#endif

bool is_executable_file(const std::string& p) {
    if (p.empty()) return false;
#if defined(_WIN32)
    const std::wstring wp = win_utf8_to_wide(p);
    if (wp.empty()) return false;
    const DWORD attrs = GetFileAttributesW(wp.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
#elif defined(__linux__) || defined(__unix__)
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return ::access(p.c_str(), X_OK) == 0;
#else
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec);
#endif
}

std::string self_exe_dir() {
#if defined(_WIN32)
    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n > 0 && n < buf.size()) {
        buf.resize(n);
        return win_wide_to_utf8(std::filesystem::path(buf).parent_path().wstring());
    }
#elif defined(__linux__)
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::error_code ec;
        return std::filesystem::path(buf).parent_path().string();
    }
#endif
    return {};
}

#if defined(__linux__) || defined(__unix__)
/* Ensure FD is >= 3 so dup2() to stdin/stdout/stderr never collides with FD_CLOEXEC no-op. */
int ensure_fd_ge3(int fd) {
    if (fd < 0 || fd >= 3) return fd;
    const int nfd = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
    ::close(fd);
    return nfd;
}

bool set_nonblock(int fd) {
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl < 0) return false;
    return ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0;
}
#endif

bool looks_like_sandbox_blocked_global(std::string_view text) {
    std::string lo(text);
    for (char& c : lo) c = (char)std::tolower((unsigned char)c);
    if (lo.find("attempt to index a nil value (global '") != std::string::npos ||
        lo.find("attempt to call a nil value (global '") != std::string::npos) {
        static constexpr std::string_view kBlocked[] = {
            "'os'", "'require'", "'package'", "'debug'", "'load'",
            "'loadfile'", "'dofile'", "'collectgarbage'", "'io'"
        };
        for (std::string_view b : kBlocked) {
            if (lo.find(b) != std::string::npos) return true;
        }
    }
    if (lo.find("attempt to call a nil value (field '") != std::string::npos) {
        static constexpr std::string_view kIoFields[] = {
            "'open'", "'popen'", "'lines'", "'input'", "'output'", "'read'", "'tmpfile'"
        };
        for (std::string_view f : kIoFields) {
            if (lo.find(f) != std::string::npos) return true;
        }
    }
    return false;
}

size_t utf8_floor_boundary(std::string_view s, size_t pos) {
    if (pos >= s.size()) return s.size();
    while (pos > 0 && ((unsigned char)s[pos] & 0xC0u) == 0x80u) --pos;
    return pos;
}

size_t utf8_ceil_boundary(std::string_view s, size_t pos) {
    if (pos >= s.size()) return s.size();
    while (pos < s.size() && ((unsigned char)s[pos] & 0xC0u) == 0x80u) ++pos;
    return pos;
}

}  /* namespace */

std::string_view omni_lua_prelude()  { return kOmniLuaPrelude; }
std::string_view omni_lua_postlude() { return kOmniLuaPostlude; }
int omni_lua_prelude_lines()         { static const int n = count_newlines(kOmniLuaPrelude); return n; }

std::string discover_cos_exec_cli(const std::string& explicit_path) {
#if defined(_WIN32)
    auto is_exec_w = [](const std::filesystem::path& p) -> bool {
        const std::wstring ws = p.wstring();
        if (ws.empty()) return false;
        const DWORD attrs = GetFileAttributesW(ws.c_str());
        return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
    };
    constexpr const wchar_t* kBinNameW = L"cos_exec_cli.exe";
    if (!explicit_path.empty()) {
        if (is_executable_file(explicit_path)) return explicit_path;
        const std::string with_exe = explicit_path + ".exe";
        if (is_executable_file(with_exe)) return with_exe;
        return {};
    }
    if (const std::wstring env_cli = win_get_env_wide(L"RADIANCE_COS_EXEC_CLI"); !env_cli.empty()) {
        const std::filesystem::path p(env_cli);
        if (is_exec_w(p)) return win_wide_to_utf8(p.wstring());
        const std::filesystem::path p_exe(env_cli + L".exe");
        if (is_exec_w(p_exe)) return win_wide_to_utf8(p_exe.wstring());
    }
    {
        std::wstring buf(32768, L'\0');
        const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (n > 0 && n < buf.size()) {
            buf.resize(n);
            const std::filesystem::path ed = std::filesystem::path(buf).parent_path();
            const std::filesystem::path beside = ed / kBinNameW;
            if (is_exec_w(beside)) return win_wide_to_utf8(beside.wstring());
            const std::filesystem::path parent_bin = (ed / L".." / L"bin" / kBinNameW).lexically_normal();
            if (is_exec_w(parent_bin)) return win_wide_to_utf8(parent_bin.wstring());
        }
    }
    if (const std::wstring rad_home = win_get_env_wide(L"RADIANCE_HOME"); !rad_home.empty()) {
        const std::filesystem::path rh(rad_home);
        const std::filesystem::path cands[] = {
            rh / L"bin" / kBinNameW,
            (rh / L".." / L"bin" / kBinNameW).lexically_normal(),
            (rh / L".." / L".." / L"bin" / kBinNameW).lexically_normal(),
        };
        for (const auto& c : cands) {
            if (is_exec_w(c)) return win_wide_to_utf8(c.wstring());
        }
    }
    return {};
#else
    constexpr const char* kBinName = "cos_exec_cli";
    if (!explicit_path.empty()) {
        return is_executable_file(explicit_path) ? explicit_path : std::string{};
    }
    if (const char* env_cli = std::getenv("RADIANCE_COS_EXEC_CLI"); env_cli && *env_cli) {
        if (is_executable_file(env_cli)) return std::string(env_cli);
    }
    const std::string exe_dir = self_exe_dir();
    if (!exe_dir.empty()) {
        const std::string beside = (std::filesystem::path(exe_dir) / kBinName).string();
        if (is_executable_file(beside)) return beside;
        const std::string parent_bin = (std::filesystem::path(exe_dir) / ".." / "bin" / kBinName).lexically_normal().string();
        if (is_executable_file(parent_bin)) return parent_bin;
    }
    if (const char* rad_home = std::getenv("RADIANCE_HOME"); rad_home && *rad_home) {
        const std::string home_cli = (std::filesystem::path(rad_home) / "bin" / kBinName).string();
        if (is_executable_file(home_cli)) return home_cli;
        const std::string parent_home_cli = (std::filesystem::path(rad_home) / ".." / "bin" / kBinName).lexically_normal().string();
        if (is_executable_file(parent_home_cli)) return parent_home_cli;
    }
    static constexpr const char* kSystemPaths[] = {
        "/opt/radiance/bin/cos_exec_cli",
        "/usr/local/bin/cos_exec_cli",
    };
    for (const char* p : kSystemPaths) {
        if (is_executable_file(p)) return std::string(p);
    }
    return {};
#endif
}

std::string utf8_safe_head_tail_cap(std::string_view s, size_t max_bytes,
                                    size_t* out_truncated_bytes) {
    if (out_truncated_bytes) *out_truncated_bytes = 0;
    if (max_bytes == 0 || s.size() <= max_bytes) return std::string(s);

    const size_t min_marker_overhead = 40;
    if (max_bytes <= min_marker_overhead + 16) {
        const size_t cut = utf8_floor_boundary(s, max_bytes);
        if (out_truncated_bytes) *out_truncated_bytes = s.size() - cut;
        return std::string(s.substr(0, cut));
    }

    const size_t budget = max_bytes - min_marker_overhead;
    const size_t head_target = (budget * 3) / 4;
    const size_t tail_target = budget - head_target;

    size_t head_end = utf8_floor_boundary(s, head_target);
    size_t tail_start = utf8_ceil_boundary(s, s.size() - tail_target);
    if (tail_start < head_end) tail_start = head_end;

    const size_t omitted = tail_start - head_end;
    std::string marker = "\n... [truncated " + std::to_string(omitted) + " bytes] ...\n";
    /* Shrink head/tail slightly if marker itself pushed over max_bytes. */
    while (head_end + marker.size() + (s.size() - tail_start) > max_bytes && head_end > 0) {
        const size_t over = (head_end + marker.size() + (s.size() - tail_start)) - max_bytes;
        const size_t new_head = (over < head_end) ? utf8_floor_boundary(s, head_end - over) : 0;
        if (new_head == head_end) {
            if (head_end > 0) head_end = utf8_floor_boundary(s, head_end - 1);
            else break;
        } else {
            head_end = new_head;
        }
        marker = "\n... [truncated " + std::to_string(tail_start - head_end) + " bytes] ...\n";
    }
    if (out_truncated_bytes) *out_truncated_bytes = tail_start - head_end;
    std::string out;
    out.reserve(head_end + marker.size() + (s.size() - tail_start));
    out.append(s.data(), head_end);
    out.append(marker);
    out.append(s.data() + tail_start, s.size() - tail_start);
    return out;
}

std::string adjust_omni_lua_error(std::string_view text, int prelude_lines) {
    auto shift_prefix = [&](std::string_view src, std::string_view needle) {
        std::string res;
        res.reserve(src.size() + 32);
        size_t pos = 0;
        while (pos < src.size()) {
            const size_t hit = src.find(needle, pos);
            if (hit == std::string_view::npos) {
                res.append(src.data() + pos, src.size() - pos);
                break;
            }
            res.append(src.data() + pos, hit - pos);
            res.append(needle);
            const size_t num_start = hit + needle.size();
            size_t num_end = num_start;
            while (num_end < src.size() && src[num_end] >= '0' && src[num_end] <= '9') ++num_end;
            if (num_end > num_start && num_end < src.size() && src[num_end] == ':') {
                const int ln = std::atoi(std::string(src.substr(num_start, num_end - num_start)).c_str());
                const int shifted = std::max(1, ln - prelude_lines);
                res += std::to_string(shifted);
                res.push_back(':');
                pos = num_end + 1;
            } else {
                pos = num_start;
            }
        }
        return res;
    };

    std::string out = shift_prefix(text, "[string \"=lua\"]:");
    out = shift_prefix(out, " lua:");
    if (looks_like_sandbox_blocked_global(out)) {
        out += "\n[sandbox hint: omni_lua is air-gapped — no os/io files/require/debug/network; "
               "available: math, string, table, utf8, bit32, io.write, tohex, fromhex]";
    }
    return out;
}

OmniLuaPool::OmniLuaPool(OmniLuaConfig cfg) : cfg_(std::move(cfg)) {
#if defined(__linux__) || defined(__unix__)
    /* Ensure broken worker pipes return EPIPE rather than terminating the process even when
     * OmniLuaPool is used outside HttpTransport::serve() (e.g. unit tests / in-process calls). */
    std::signal(SIGPIPE, SIG_IGN);
#endif
    cfg_.max_workers = std::clamp(cfg_.max_workers, 1, 16);
    cfg_.timeout_ms  = std::clamp(cfg_.timeout_ms, 100, 30000);
    if (cfg_.max_input_bytes == 0)  cfg_.max_input_bytes  = 32768;
    if (cfg_.max_wire_bytes == 0)   cfg_.max_wire_bytes   = 262144;
    if (cfg_.max_output_bytes == 0) cfg_.max_output_bytes = 4096;

    slots_.reserve((size_t)cfg_.max_workers);
    for (int i = 0; i < cfg_.max_workers; ++i) {
        slots_.push_back(std::make_unique<WorkerSlot>());
        free_slots_.push_back(i);
    }
    if (!cfg_.cos_exec_cli_path.empty()) {
        manager_thread_ = std::thread([this] { manager_loop(); });
    }
}

OmniLuaPool::~OmniLuaPool() {
    shutdown();
}

void OmniLuaPool::shutdown() {
    {
        std::unique_lock<std::mutex> lk(pool_mu_);
        if (stopping_) {
            active_cv_.wait(lk, [&] { return shutdown_done_; });
            return;
        }
        stopping_ = true;
    }
    pool_cv_.notify_all();

    /* Stop manager thread cleanly first so no new spawns can race teardown. */
    {
        std::lock_guard<std::mutex> lk(mgr_mu_);
        mgr_stop_ = true;
        while (!spawn_queue_.empty()) {
            auto req = std::move(spawn_queue_.front());
            spawn_queue_.pop_front();
            std::lock_guard<std::mutex> rlk(req->mu);
            req->err = "OmniLuaPool shutting down";
            req->done = true;
            req->cv.notify_one();
        }
    }
    mgr_cv_.notify_all();

    /* Wait for all in-flight execute()/execute_raw_lua() calls to drain BEFORE tearing down
     * manager_thread_ and slots_ (eliminates shutdown/execute UAF race). */
    {
        std::unique_lock<std::mutex> lk(pool_mu_);
        active_cv_.wait(lk, [&] { return active_calls_ == 0; });
    }

    if (manager_thread_.joinable()) {
        manager_thread_.join();
    }

    /* Kill and reap every worker slot under its single-owner mutex. */
    for (auto& slot : slots_) {
        std::lock_guard<std::mutex> lk(slot->mu);
        kill_and_reap_locked(*slot);
    }

    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        shutdown_done_ = true;
    }
    active_cv_.notify_all();
}

int64_t OmniLuaPool::worker_pid_for_test(size_t idx) const {
    if (idx >= slots_.size()) return -1;
    std::lock_guard<std::mutex> lk(slots_[idx]->mu);
    return slots_[idx]->pid;
}

void OmniLuaPool::kill_and_reap_locked(WorkerSlot& slot) {
#if defined(_WIN32)
    if (slot.in_pipe != nullptr) {
        CloseHandle(static_cast<HANDLE>(slot.in_pipe));
        slot.in_pipe = nullptr;
    }
    if (slot.out_pipe != nullptr) {
        CloseHandle(static_cast<HANDLE>(slot.out_pipe));
        slot.out_pipe = nullptr;
    }
    if (slot.rd_event != nullptr) {
        CloseHandle(static_cast<HANDLE>(slot.rd_event));
        slot.rd_event = nullptr;
    }
    if (slot.wr_event != nullptr) {
        CloseHandle(static_cast<HANDLE>(slot.wr_event));
        slot.wr_event = nullptr;
    }
    slot.read_buf.clear();
    if (slot.job_handle != nullptr) {
        (void)TerminateJobObject(static_cast<HANDLE>(slot.job_handle), 137);
        CloseHandle(static_cast<HANDLE>(slot.job_handle));
        slot.job_handle = nullptr;
    } else if (slot.proc_handle != nullptr) {
        (void)TerminateProcess(static_cast<HANDLE>(slot.proc_handle), 137);
    }
    if (slot.proc_handle != nullptr) {
        (void)WaitForSingleObject(static_cast<HANDLE>(slot.proc_handle), 2000);
        CloseHandle(static_cast<HANDLE>(slot.proc_handle));
        slot.proc_handle = nullptr;
    }
    slot.pid = -1;
#elif defined(__linux__) || defined(__unix__)
    if (slot.in_fd >= 0)  { ::close(slot.in_fd);  slot.in_fd  = -1; }
    if (slot.out_fd >= 0) { ::close(slot.out_fd); slot.out_fd = -1; }
    slot.read_buf.clear();
    if (slot.pid > 0) {
        const pid_t pid = static_cast<pid_t>(slot.pid);
        int status = 0;
        /* Check WNOHANG FIRST: if child already exited and is reaped now (or was reaped),
         * skip kill() completely so we can never signal a reused PID. */
        const pid_t wr0 = ::waitpid(pid, &status, WNOHANG);
        if (wr0 == 0) {
            /* Child is confirmed alive & unreaped (its PID cannot be reused until waitpid). */
            (void)::kill(-pid, SIGKILL);
#if defined(__linux__) && defined(SYS_pidfd_send_signal)
            if (slot.pidfd >= 0) {
                (void)::syscall(SYS_pidfd_send_signal, slot.pidfd, SIGKILL, nullptr, 0u);
            } else {
                (void)::kill(pid, SIGKILL);
            }
#else
            (void)::kill(pid, SIGKILL);
#endif
            while (::waitpid(pid, &status, 0) < 0) {
                if (errno == EINTR) continue;
                break;
            }
        }
        slot.pid = -1;
    }
    if (slot.pidfd >= 0) { ::close(slot.pidfd); slot.pidfd = -1; }
#else
    (void)slot;
#endif
}

void OmniLuaPool::manager_loop() {
    std::unique_lock<std::mutex> lk(mgr_mu_);
    for (;;) {
        mgr_cv_.wait(lk, [&] { return mgr_stop_ || !spawn_queue_.empty(); });
        if (mgr_stop_ && spawn_queue_.empty()) break;
        auto req = std::move(spawn_queue_.front());
        spawn_queue_.pop_front();
        lk.unlock();

        bool already_abandoned = false;
        {
            std::lock_guard<std::mutex> rlk(req->mu);
            already_abandoned = req->abandoned;
        }
        if (already_abandoned) {
            lk.lock();
            continue;
        }

        SpawnHandles handles;
        std::string err;
        (void)spawn_child_on_manager(req->exec_timeout_ms, &handles, &err);

        bool cleanup_abandoned = false;
        {
            std::lock_guard<std::mutex> rlk(req->mu);
            if (req->abandoned) {
                cleanup_abandoned = true;
            } else {
                req->handles = handles;
                req->err = std::move(err);
                req->done = true;
            }
        }
        if (cleanup_abandoned) {
            WorkerSlot tmp;
            tmp.pid = handles.pid;
            tmp.pidfd = handles.pidfd;
            tmp.in_fd = handles.in_fd;
            tmp.out_fd = handles.out_fd;
#ifdef _WIN32
            tmp.job_handle  = handles.job_handle;
            tmp.proc_handle = handles.proc_handle;
            tmp.in_pipe     = handles.in_pipe;
            tmp.out_pipe    = handles.out_pipe;
#endif
            kill_and_reap_locked(tmp);
        } else {
            req->cv.notify_one();
        }
        lk.lock();
    }
}

bool OmniLuaPool::spawn_child_on_manager(int exec_timeout_ms,
                                         SpawnHandles* out_handles,
                                         std::string* out_err) {
    *out_handles = SpawnHandles{};
#if defined(_WIN32)
    const std::wstring wide_exe = win_utf8_to_wide(cfg_.cos_exec_cli_path);
    if (wide_exe.empty()) {
        *out_err = "invalid cos_exec_cli_path";
        return false;
    }

    /* 1. Create hardened Windows Job Object (512 MiB cap, active_process=1, UI limits,
     *    KILL_ON_JOB_CLOSE so parent crash atomically kills every worker). */
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job == nullptr) {
        *out_err = "CreateJobObjectW failed: " + win_err_str(GetLastError());
        return false;
    }

    JOBOBJECT_EXTENDED_LIMIT_INFORMATION ext{};
    ext.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
        JOB_OBJECT_LIMIT_ACTIVE_PROCESS |
        JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
    ext.BasicLimitInformation.ActiveProcessLimit = 1;
#if !defined(__SANITIZE_ADDRESS__)
    ext.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    ext.ProcessMemoryLimit = 512ULL * 1024ULL * 1024ULL;
#endif
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &ext, sizeof(ext))) {
        *out_err = "SetInformationJobObject(ExtendedLimit) failed: " + win_err_str(GetLastError());
        CloseHandle(job);
        return false;
    }

    JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
    ui.UIRestrictionsClass =
        JOB_OBJECT_UILIMIT_DESKTOP |
        JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
        JOB_OBJECT_UILIMIT_EXITWINDOWS |
        JOB_OBJECT_UILIMIT_GLOBALATOMS |
        JOB_OBJECT_UILIMIT_HANDLES |
        JOB_OBJECT_UILIMIT_READCLIPBOARD |
        JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS |
        JOB_OBJECT_UILIMIT_WRITECLIPBOARD;
    if (!SetInformationJobObject(job, JobObjectBasicUIRestrictions, &ui, sizeof(ui))) {
        *out_err = "SetInformationJobObject(BasicUIRestrictions) failed: " + win_err_str(GetLastError());
        CloseHandle(job);
        return false;
    }

    /* 2. Create unique overlapped named pipe pairs (PIPE_REJECT_REMOTE_CLIENTS) + NUL stderr. */
    HANDLE parent_in  = INVALID_HANDLE_VALUE;
    HANDLE child_in   = INVALID_HANDLE_VALUE;
    HANDLE parent_out = INVALID_HANDLE_VALUE;
    HANDLE child_out  = INVALID_HANDLE_VALUE;
    if (!win_create_overlapped_pipe_pair(/*parent_writes=*/true, &parent_in, &child_in, out_err)) {
        CloseHandle(job);
        return false;
    }
    if (!win_create_overlapped_pipe_pair(/*parent_writes=*/false, &parent_out, &child_out, out_err)) {
        CloseHandle(parent_in);
        CloseHandle(child_in);
        CloseHandle(job);
        return false;
    }

    SECURITY_ATTRIBUTES sa_nul{};
    sa_nul.nLength = sizeof(sa_nul);
    sa_nul.lpSecurityDescriptor = nullptr;
    sa_nul.bInheritHandle = TRUE;
    HANDLE child_err = CreateFileW(
        L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
        &sa_nul, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (child_err == INVALID_HANDLE_VALUE) {
        *out_err = "CreateFileW(NUL) failed: " + win_err_str(GetLastError());
        CloseHandle(parent_in); CloseHandle(child_in);
        CloseHandle(parent_out); CloseHandle(child_out);
        CloseHandle(job);
        return false;
    }

    /* 3. Build argv and Unicode command line. */
    std::vector<std::wstring> wargs;
    wargs.push_back(wide_exe);
    if (!cfg_.extra_args_override.empty()) {
        for (const std::string& a : cfg_.extra_args_override) wargs.push_back(win_utf8_to_wide(a));
    } else {
        wargs.push_back(L"--no-kb");
        wargs.push_back(L"--sandbox-worker");
        wargs.push_back(L"--expected-ppid");
        wargs.push_back(std::to_wstring(static_cast<unsigned long>(GetCurrentProcessId())));
        wargs.push_back(L"--exec-timeout-ms");
        const int child_timer = std::clamp(exec_timeout_ms + 2000, 1000, 60000);
        wargs.push_back(std::to_wstring(child_timer));
    }
    std::wstring cmdline;
    for (size_t i = 0; i < wargs.size(); ++i) {
        if (i > 0) cmdline.push_back(L' ');
        cmdline += win_quote_arg(wargs[i]);
    }
    std::vector<wchar_t> cmdline_buf(cmdline.begin(), cmdline.end());
    cmdline_buf.push_back(L'\0');

    /* 4. Configure PROC_THREAD_ATTRIBUTE_HANDLE_LIST (strictly inherit ONLY stdin/stdout/NUL). */
    HANDLE inherit_list[3] = { child_in, child_out, child_err };
    SIZE_T attr_size = 0;
    (void)InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || attr_size == 0) {
        *out_err = "InitializeProcThreadAttributeList(size) failed: " + win_err_str(GetLastError());
        CloseHandle(child_in); CloseHandle(child_out); CloseHandle(child_err);
        CloseHandle(parent_in); CloseHandle(parent_out);
        CloseHandle(job);
        return false;
    }
    std::vector<uintptr_t> attr_buf((attr_size + sizeof(uintptr_t) - 1) / sizeof(uintptr_t));
    auto* attr_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    if (!InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size)) {
        *out_err = "InitializeProcThreadAttributeList failed: " + win_err_str(GetLastError());
        CloseHandle(child_in); CloseHandle(child_out); CloseHandle(child_err);
        CloseHandle(parent_in); CloseHandle(parent_out);
        CloseHandle(job);
        return false;
    }
    if (!UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   inherit_list, sizeof(inherit_list), nullptr, nullptr)) {
        const DWORD ue = GetLastError();
        DeleteProcThreadAttributeList(attr_list);
        CloseHandle(child_in); CloseHandle(child_out); CloseHandle(child_err);
        CloseHandle(parent_in); CloseHandle(parent_out);
        CloseHandle(job);
        *out_err = "UpdateProcThreadAttribute(HANDLE_LIST) failed: " + win_err_str(ue);
        return false;
    }

    STARTUPINFOEXW siex{};
    siex.StartupInfo.cb = sizeof(siex);
    siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    siex.StartupInfo.hStdInput  = child_in;
    siex.StartupInfo.hStdOutput = child_out;
    siex.StartupInfo.hStdError  = child_err;
    siex.lpAttributeList = attr_list;

    const std::wstring sysroot = win_system_root_wide();
    std::vector<wchar_t> env_block = win_build_scrubbed_env(sysroot);
    PROCESS_INFORMATION pi{};
    const DWORD create_flags =
        CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT;

    const BOOL created = CreateProcessW(
        wide_exe.c_str(),
        cmdline_buf.data(),
        nullptr,
        nullptr,
        TRUE /* bInheritHandles: strictly filtered by PROC_THREAD_ATTRIBUTE_HANDLE_LIST */,
        create_flags,
        env_block.data(),
        sysroot.c_str() /* detach CWD before DLL resolution */,
        &siex.StartupInfo,
        &pi);
    const DWORD create_err = created ? ERROR_SUCCESS : GetLastError();

    DeleteProcThreadAttributeList(attr_list);
    CloseHandle(child_in);
    CloseHandle(child_out);
    CloseHandle(child_err);

    if (!created) {
        CloseHandle(parent_in);
        CloseHandle(parent_out);
        CloseHandle(job);
        *out_err = "CreateProcessW failed: " + win_err_str(create_err);
        return false;
    }

    /* 5. Assign suspended worker to Job Object (FAIL CLOSED if assignment fails!). */
    if (!AssignProcessToJobObject(job, pi.hProcess)) {
        const DWORD ae = GetLastError();
        (void)TerminateProcess(pi.hProcess, 1);
        (void)WaitForSingleObject(pi.hProcess, 2000);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(parent_in);
        CloseHandle(parent_out);
        CloseHandle(job);
        *out_err = "AssignProcessToJobObject failed (fail-closed): " + win_err_str(ae);
        return false;
    }

    /* 6. Resume worker only after Job Object constraints are active. */
    if (ResumeThread(pi.hThread) == static_cast<DWORD>(-1)) {
        const DWORD re = GetLastError();
        (void)TerminateJobObject(job, 1);
        (void)TerminateProcess(pi.hProcess, 1);
        (void)WaitForSingleObject(pi.hProcess, 2000);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(parent_in);
        CloseHandle(parent_out);
        CloseHandle(job);
        *out_err = "ResumeThread failed: " + win_err_str(re);
        return false;
    }
    CloseHandle(pi.hThread);

    out_handles->pid         = static_cast<int64_t>(pi.dwProcessId);
    out_handles->job_handle  = static_cast<void*>(job);
    out_handles->proc_handle = static_cast<void*>(pi.hProcess);
    out_handles->in_pipe     = static_cast<void*>(parent_in);
    out_handles->out_pipe    = static_cast<void*>(parent_out);
    return true;
#elif defined(__linux__) || defined(__unix__)
    int p_in[2]  = { -1, -1 };
    int p_out[2] = { -1, -1 };
#if defined(__linux__)
    if (::pipe2(p_in, O_CLOEXEC) != 0) {
        *out_err = "pipe2(in) failed: " + sys_err_str(errno);
        return false;
    }
    if (::pipe2(p_out, O_CLOEXEC) != 0) {
        *out_err = "pipe2(out) failed: " + sys_err_str(errno);
        ::close(p_in[0]); ::close(p_in[1]);
        return false;
    }
#else
    if (::pipe(p_in) != 0 || ::pipe(p_out) != 0) {
        *out_err = "pipe failed: " + sys_err_str(errno);
        if (p_in[0] >= 0) ::close(p_in[0]);
        if (p_in[1] >= 0) ::close(p_in[1]);
        return false;
    }
    for (int fd : { p_in[0], p_in[1], p_out[0], p_out[1] }) {
        (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
#endif

    p_in[0]  = ensure_fd_ge3(p_in[0]);
    p_in[1]  = ensure_fd_ge3(p_in[1]);
    p_out[0] = ensure_fd_ge3(p_out[0]);
    p_out[1] = ensure_fd_ge3(p_out[1]);
    if (p_in[0] < 0 || p_in[1] < 0 || p_out[0] < 0 || p_out[1] < 0) {
        *out_err = "failed to relocate pipe FDs >= 3";
        for (int fd : { p_in[0], p_in[1], p_out[0], p_out[1] }) if (fd >= 0) ::close(fd);
        return false;
    }

    /* Only parent-side pipe ends are O_NONBLOCK; child stdin/stdout stay blocking! */
    if (!set_nonblock(p_in[1]) || !set_nonblock(p_out[0])) {
        *out_err = "failed to set O_NONBLOCK on parent pipe ends";
        for (int fd : { p_in[0], p_in[1], p_out[0], p_out[1] }) ::close(fd);
        return false;
    }

    posix_spawn_file_actions_t fa;
    posix_spawnattr_t attr;
    if (posix_spawn_file_actions_init(&fa) != 0) {
        *out_err = "posix_spawn_file_actions_init failed";
        for (int fd : { p_in[0], p_in[1], p_out[0], p_out[1] }) ::close(fd);
        return false;
    }
    if (posix_spawnattr_init(&attr) != 0) {
        posix_spawn_file_actions_destroy(&fa);
        *out_err = "posix_spawnattr_init failed";
        for (int fd : { p_in[0], p_in[1], p_out[0], p_out[1] }) ::close(fd);
        return false;
    }

    const int fa_rc =
        posix_spawn_file_actions_adddup2(&fa, p_in[0], STDIN_FILENO) |
        posix_spawn_file_actions_adddup2(&fa, p_out[1], STDOUT_FILENO) |
        posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0) |
        posix_spawn_file_actions_addclose(&fa, p_in[0]) |
        posix_spawn_file_actions_addclose(&fa, p_in[1]) |
        posix_spawn_file_actions_addclose(&fa, p_out[0]) |
        posix_spawn_file_actions_addclose(&fa, p_out[1]) |
        posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP) |
        posix_spawnattr_setpgroup(&attr, 0);
    if (fa_rc != 0) {
        posix_spawn_file_actions_destroy(&fa);
        posix_spawnattr_destroy(&attr);
        for (int fd : { p_in[0], p_in[1], p_out[0], p_out[1] }) ::close(fd);
        *out_err = "posix_spawn setup failed";
        return false;
    }

    std::vector<std::string> arg_storage;
    arg_storage.push_back(cfg_.cos_exec_cli_path);
    if (!cfg_.extra_args_override.empty()) {
        for (const std::string& a : cfg_.extra_args_override) arg_storage.push_back(a);
    } else {
        arg_storage.push_back("--no-kb");
        arg_storage.push_back("--sandbox-worker");
        arg_storage.push_back("--expected-ppid");
        arg_storage.push_back(std::to_string(static_cast<long>(::getpid())));
        arg_storage.push_back("--exec-timeout-ms");
        const int child_timer = std::clamp(exec_timeout_ms + 2000, 1000, 60000);
        arg_storage.push_back(std::to_string(child_timer));
    }
    std::vector<char*> argv;
    argv.reserve(arg_storage.size() + 1);
    for (std::string& a : arg_storage) argv.push_back(a.data());
    argv.push_back(nullptr);

    /* Strictly scrubbed minimal environment (ZERO API keys / HF tokens / HSA/CUDA vars). */
    char env_lc[] = "LC_ALL=C";
    char* const envp[] = { env_lc, nullptr };

    pid_t pid = -1;
    const int rc = ::posix_spawn(&pid, cfg_.cos_exec_cli_path.c_str(), &fa, &attr, argv.data(), envp);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&attr);
    ::close(p_in[0]);
    ::close(p_out[1]);

    if (rc != 0 || pid <= 0) {
        ::close(p_in[1]);
        ::close(p_out[0]);
        *out_err = "posix_spawn failed: " + sys_err_str(rc);
        return false;
    }

#if defined(__linux__) && defined(SYS_pidfd_open)
    const int pfd = static_cast<int>(::syscall(SYS_pidfd_open, pid, 0u));
    if (pfd >= 0) {
        (void)::fcntl(pfd, F_SETFD, FD_CLOEXEC);
        out_handles->pidfd = pfd;
    }
#endif

    out_handles->pid    = static_cast<int64_t>(pid);
    out_handles->in_fd  = p_in[1];
    out_handles->out_fd = p_out[0];
    return true;
#else
    (void)exec_timeout_ms;
    *out_err = "OmniLuaPool unsupported on this platform";
    return false;
#endif
}

bool OmniLuaPool::request_spawn(int exec_timeout_ms,
                                std::atomic<bool>* cancel,
                                std::chrono::steady_clock::time_point deadline,
                                SpawnHandles* out_handles, std::string* out_err) {
    *out_handles = SpawnHandles{};
    auto req = std::make_shared<SpawnReq>();
    req->exec_timeout_ms = exec_timeout_ms;
    {
        std::lock_guard<std::mutex> lk(mgr_mu_);
        if (mgr_stop_ || !manager_thread_.joinable()) {
            *out_err = "OmniLuaPool manager unavailable";
            return false;
        }
        spawn_queue_.push_back(req);
    }
    mgr_cv_.notify_one();

    std::unique_lock<std::mutex> rlk(req->mu);
    while (!req->done) {
        if (cancel && cancel->load(std::memory_order_acquire)) {
            req->abandoned = true;
            *out_err = "cancelled";
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            req->abandoned = true;
            *out_err = "omni_lua worker spawn timed out";
            return false;
        }
        const auto slice = std::min(deadline - now,
                                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                        std::chrono::milliseconds(20)));
        req->cv.wait_for(rlk, slice);
    }
    *out_handles = req->handles;
    *out_err = req->err;
    return req->handles.valid();
}

int OmniLuaPool::acquire_slot(std::atomic<bool>* cancel, intptr_t wake_eventfd,
                              std::chrono::steady_clock::time_point deadline) {
    (void)wake_eventfd;
    std::unique_lock<std::mutex> lk(pool_mu_);
    for (;;) {
        if (stopping_) return -1;
        if (cancel && cancel->load(std::memory_order_acquire)) return -1;
        if (!free_slots_.empty()) {
            const int idx = free_slots_.front();
            free_slots_.pop_front();
            return idx;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return -1;
        const auto slice = std::min(deadline - now,
                                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                        std::chrono::milliseconds(20)));
        pool_cv_.wait_for(lk, slice);
    }
}

void OmniLuaPool::release_slot(int idx) {
    if (idx < 0) return;
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        free_slots_.push_back(idx);
    }
    pool_cv_.notify_one();
}

OmniLuaPool::IoStatus OmniLuaPool::roundtrip_locked(
    WorkerSlot& slot, const std::string& wire_line,
    std::atomic<bool>* cancel, intptr_t wake_eventfd,
    std::chrono::steady_clock::time_point deadline,
    std::string* out_line, std::string* out_err) {
#if defined(_WIN32)
    HANDLE in_pipe  = static_cast<HANDLE>(slot.in_pipe);
    HANDLE out_pipe = static_cast<HANDLE>(slot.out_pipe);
    HANDLE proc     = static_cast<HANDLE>(slot.proc_handle);
    if (!in_pipe || !out_pipe || !proc) {
        *out_err = "invalid omni_lua worker handles";
        return IoStatus::EofBeforeWrite;
    }

    size_t written = 0;
    bool wrote_any = false;
    slot.read_buf.clear();

    /* Fast pre-write liveness check: if child already died while idle, report EofBeforeWrite. */
    if (WaitForSingleObject(proc, 0) == WAIT_OBJECT_0) {
        *out_err = "idle worker exited before dispatch";
        return IoStatus::EofBeforeWrite;
    }

    if (slot.rd_event == nullptr) {
        slot.rd_event = static_cast<void*>(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    }
    if (slot.wr_event == nullptr) {
        slot.wr_event = static_cast<void*>(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    }
    HANDLE rd_ev = static_cast<HANDLE>(slot.rd_event);
    HANDLE wr_ev = static_cast<HANDLE>(slot.wr_event);
    if (rd_ev == nullptr || wr_ev == nullptr) {
        *out_err = "CreateEventW(overlapped IO) failed: " + win_err_str(GetLastError());
        return IoStatus::Error;
    }

    HANDLE wake_ev = (wake_eventfd != 0 && wake_eventfd != static_cast<intptr_t>(-1))
                         ? reinterpret_cast<HANDLE>(wake_eventfd)
                         : nullptr;
    bool poll_wake = (wake_ev != nullptr);

    char rbuf[4096];
    OVERLAPPED rd_ov{};
    OVERLAPPED wr_ov{};
    bool rd_pending = false;
    bool wr_pending = false;
    bool proc_exited = false;
    auto proc_exit_deadline = deadline;

    /* Mandatory RAII guard: cancel and drain any in-flight overlapped I/O before stack
     * OVERLAPPED structs and `rbuf` go out of scope on any exit path. */
    struct PendingIoGuard {
        HANDLE in_h;
        HANDLE out_h;
        OVERLAPPED* wr_ovp;
        OVERLAPPED* rd_ovp;
        bool* wr_pend;
        bool* rd_pend;
        ~PendingIoGuard() {
            DWORD dummy = 0;
            if (*wr_pend) {
                (void)CancelIoEx(in_h, wr_ovp);
                (void)GetOverlappedResult(in_h, wr_ovp, &dummy, TRUE);
                *wr_pend = false;
            }
            if (*rd_pend) {
                (void)CancelIoEx(out_h, rd_ovp);
                (void)GetOverlappedResult(out_h, rd_ovp, &dummy, TRUE);
                *rd_pend = false;
            }
        }
    } io_guard{ in_pipe, out_pipe, &wr_ov, &rd_ov, &wr_pending, &rd_pending };

    auto consume_read_bytes = [&](DWORD got) -> IoStatus {
        if (got == 0) {
            if (!slot.read_buf.empty()) {
                const size_t nl = slot.read_buf.find('\n');
                if (nl != std::string::npos) {
                    *out_line = slot.read_buf.substr(0, nl);
                    if (!out_line->empty() && out_line->back() == '\r') out_line->pop_back();
                    slot.read_buf.clear();
                    return IoStatus::Ok;
                }
            }
            *out_err = "omni_lua worker terminated unexpectedly";
            return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
        }
        if (slot.read_buf.size() + static_cast<size_t>(got) > cfg_.max_wire_bytes) {
            *out_err = "omni_lua wire response exceeded 256 KiB limit";
            return IoStatus::WireLimit;
        }
        slot.read_buf.append(rbuf, static_cast<size_t>(got));
        const size_t nl = slot.read_buf.find('\n');
        if (nl != std::string::npos) {
            *out_line = slot.read_buf.substr(0, nl);
            if (!out_line->empty() && out_line->back() == '\r') out_line->pop_back();
            slot.read_buf.erase(0, nl + 1);
            return IoStatus::Ok;
        }
        return IoStatus::Error; /* sentinel: need more bytes */
    };

    for (;;) {
        if (cancel && cancel->load(std::memory_order_acquire)) {
            *out_err = "cancelled";
            return IoStatus::Cancelled;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            *out_err = "omni_lua execution timed out";
            return IoStatus::Timeout;
        }
        if (proc_exited && now >= proc_exit_deadline) {
            *out_err = "omni_lua worker terminated unexpectedly";
            return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
        }

        /* Issue overlapped write chunk if request bytes remain (lpNumberOfBytesWritten=nullptr per MSDN). */
        if (written < wire_line.size() && !wr_pending) {
            ResetEvent(wr_ev);
            wr_ov = OVERLAPPED{};
            wr_ov.hEvent = wr_ev;
            const DWORD chunk = static_cast<DWORD>(
                std::min<size_t>(wire_line.size() - written, 65536u));
            if (WriteFile(in_pipe, wire_line.data() + written, chunk, nullptr, &wr_ov)) {
                DWORD got = 0;
                if (GetOverlappedResult(in_pipe, &wr_ov, &got, FALSE)) {
                    written += static_cast<size_t>(got);
                    if (got > 0) wrote_any = true;
                    continue;
                }
                const DWORD we = GetLastError();
                *out_err = "write completion to omni_lua worker failed: " + win_err_str(we);
                return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
            }
            const DWORD we = GetLastError();
            if (we == ERROR_IO_PENDING) {
                wr_pending = true;
            } else {
                *out_err = "write to omni_lua worker failed: " + win_err_str(we);
                return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
            }
        }

        /* Issue overlapped read if none is currently pending (lpNumberOfBytesRead=nullptr per MSDN). */
        if (!rd_pending) {
            ResetEvent(rd_ev);
            rd_ov = OVERLAPPED{};
            rd_ov.hEvent = rd_ev;
            if (ReadFile(out_pipe, rbuf, static_cast<DWORD>(sizeof(rbuf)), nullptr, &rd_ov)) {
                DWORD got = 0;
                if (!GetOverlappedResult(out_pipe, &rd_ov, &got, FALSE)) {
                    const DWORD re = GetLastError();
                    if (re == ERROR_BROKEN_PIPE || re == ERROR_PIPE_NOT_CONNECTED || re == ERROR_NO_DATA) {
                        return consume_read_bytes(0);
                    }
                    *out_err = "read completion from omni_lua worker failed: " + win_err_str(re);
                    return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
                }
                const IoStatus cs = consume_read_bytes(got);
                if (cs != IoStatus::Error) {
                    if (cs == IoStatus::Ok && written < wire_line.size()) {
                        *out_err = "omni_lua worker replied before request write completed";
                        return IoStatus::Error;
                    }
                    return cs;
                }
                continue;
            }
            const DWORD re = GetLastError();
            if (re == ERROR_IO_PENDING) {
                rd_pending = true;
            } else if (re == ERROR_BROKEN_PIPE || re == ERROR_PIPE_NOT_CONNECTED || re == ERROR_NO_DATA) {
                return consume_read_bytes(0);
            } else {
                *out_err = "read from omni_lua worker failed: " + win_err_str(re);
                return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
            }
        }

        HANDLE waits[4];
        DWORD nwaits = 0;
        DWORD idx_rd = 0xFFFFFFFFu, idx_wr = 0xFFFFFFFFu, idx_wake = 0xFFFFFFFFu, idx_proc = 0xFFFFFFFFu;
        if (rd_pending) { idx_rd = nwaits; waits[nwaits++] = rd_ev; }
        if (wr_pending) { idx_wr = nwaits; waits[nwaits++] = wr_ev; }
        if (poll_wake)  { idx_wake = nwaits; waits[nwaits++] = wake_ev; }
        if (!proc_exited) { idx_proc = nwaits; waits[nwaits++] = proc; }

        const auto eff_dl = proc_exited ? std::min(deadline, proc_exit_deadline) : deadline;
        const int64_t rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(eff_dl - now).count();
        const int64_t cap_ms = proc_exited ? 50 : (poll_wake ? 50 : 20);
        const DWORD wait_ms = static_cast<DWORD>(std::clamp<int64_t>(rem_ms, 1, cap_ms));

        const DWORD wr = WaitForMultipleObjects(nwaits, waits, FALSE, wait_ms);
        if (wr == WAIT_TIMEOUT) continue;
        if (wr == WAIT_FAILED) {
            *out_err = "WaitForMultipleObjects failed: " + win_err_str(GetLastError());
            return IoStatus::Error;
        }
        const DWORD hit = wr - WAIT_OBJECT_0;

        if (hit == idx_wake) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                *out_err = "cancelled";
                return IoStatus::Cancelled;
            }
            /* Stop waiting on a spurious/already-set wake handle so it cannot busy-spin. */
            poll_wake = false;
            continue;
        }

        if (hit == idx_wr) {
            DWORD got = 0;
            const BOOL ok = GetOverlappedResult(in_pipe, &wr_ov, &got, TRUE);
            wr_pending = false;
            if (ok) {
                written += static_cast<size_t>(got);
                if (got > 0) wrote_any = true;
            } else {
                const DWORD we = GetLastError();
                *out_err = "write to omni_lua worker failed: " + win_err_str(we);
                return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
            }
            continue;
        }

        if (hit == idx_rd) {
            DWORD got = 0;
            const BOOL ok = GetOverlappedResult(out_pipe, &rd_ov, &got, TRUE);
            rd_pending = false;
            if (ok) {
                const IoStatus cs = consume_read_bytes(got);
                if (cs != IoStatus::Error) {
                    if (cs == IoStatus::Ok && written < wire_line.size()) {
                        *out_err = "omni_lua worker replied before request write completed";
                        return IoStatus::Error;
                    }
                    return cs;
                }
            } else {
                const DWORD re = GetLastError();
                if (re == ERROR_BROKEN_PIPE || re == ERROR_PIPE_NOT_CONNECTED || re == ERROR_NO_DATA) {
                    return consume_read_bytes(0);
                }
                *out_err = "read from omni_lua worker failed: " + win_err_str(re);
                return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
            }
            continue;
        }

        if (hit == idx_proc) {
            proc_exited = true;
            proc_exit_deadline = std::min(deadline,
                std::chrono::steady_clock::now() + std::chrono::milliseconds(50));
            continue;
        }
    }
#elif defined(__linux__) || defined(__unix__)
    size_t written = 0;
    bool wrote_any = false;
    slot.read_buf.clear();

    /* Fast pre-write liveness check: if child already died while idle, report EofBeforeWrite. */
    {
        struct pollfd pre{};
        pre.fd = slot.out_fd;
        pre.events = POLLIN;
        if (::poll(&pre, 1, 0) > 0 && (pre.revents & (POLLHUP | POLLERR | POLLNVAL))) {
            *out_err = "idle worker exited before dispatch";
            return IoStatus::EofBeforeWrite;
        }
    }

    char rbuf[4096];
    const int wake_fd = static_cast<int>(wake_eventfd);
    bool poll_wake = (wake_fd >= 0);
    for (;;) {
        if (cancel && cancel->load(std::memory_order_acquire)) {
            *out_err = "cancelled";
            return IoStatus::Cancelled;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            *out_err = "omni_lua execution timed out";
            return IoStatus::Timeout;
        }
        const int rem_ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int poll_ms = std::clamp(rem_ms, 1, 25);

        struct pollfd pfds[3];
        nfds_t nfds = 0;
        int idx_out = -1, idx_in = -1, idx_wake = -1;

        idx_out = (int)nfds;
        pfds[nfds].fd = slot.out_fd;
        pfds[nfds].events = POLLIN;
        pfds[nfds].revents = 0;
        ++nfds;

        if (written < wire_line.size()) {
            idx_in = (int)nfds;
            pfds[nfds].fd = slot.in_fd;
            pfds[nfds].events = POLLOUT;
            pfds[nfds].revents = 0;
            ++nfds;
        }

        if (poll_wake) {
            idx_wake = (int)nfds;
            pfds[nfds].fd = wake_fd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            ++nfds;
        }

        const int pr = ::poll(pfds, nfds, poll_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            *out_err = "poll failed: " + sys_err_str(errno);
            return IoStatus::Error;
        }
        if (pr == 0) continue;

        if (idx_wake >= 0 && (pfds[idx_wake].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                *out_err = "cancelled";
                return IoStatus::Cancelled;
            }
            /* Stop polling a spurious/invalid wake_eventfd so it cannot busy-spin. */
            poll_wake = false;
        }

        if (idx_in >= 0 && (pfds[idx_in].revents & POLLNVAL)) {
            *out_err = "invalid omni_lua worker input fd";
            return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
        }
        if (pfds[idx_out].revents & POLLNVAL) {
            *out_err = "invalid omni_lua worker output fd";
            return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
        }

        if (idx_in >= 0 && (pfds[idx_in].revents & (POLLOUT | POLLERR | POLLHUP))) {
            while (written < wire_line.size()) {
                const ssize_t n = ::write(slot.in_fd, wire_line.data() + written,
                                          wire_line.size() - written);
                if (n > 0) {
                    written += (size_t)n;
                    wrote_any = true;
                } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    break;
                } else if (n < 0 && errno == EINTR) {
                    continue;
                } else {
                    *out_err = "write to omni_lua worker failed: " + sys_err_str(errno);
                    return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
                }
            }
        }

        if (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR)) {
            for (;;) {
                const ssize_t n = ::read(slot.out_fd, rbuf, sizeof(rbuf));
                if (n > 0) {
                    if (slot.read_buf.size() + (size_t)n > cfg_.max_wire_bytes) {
                        *out_err = "omni_lua wire response exceeded 256 KiB limit";
                        return IoStatus::WireLimit;
                    }
                    slot.read_buf.append(rbuf, (size_t)n);
                    const size_t nl = slot.read_buf.find('\n');
                    if (nl != std::string::npos) {
                        *out_line = slot.read_buf.substr(0, nl);
                        if (!out_line->empty() && out_line->back() == '\r') out_line->pop_back();
                        slot.read_buf.erase(0, nl + 1);
                        return IoStatus::Ok;
                    }
                } else if (n == 0) {
                    if (!slot.read_buf.empty()) {
                        const size_t nl = slot.read_buf.find('\n');
                        if (nl != std::string::npos) {
                            *out_line = slot.read_buf.substr(0, nl);
                            slot.read_buf.clear();
                            return IoStatus::Ok;
                        }
                    }
                    *out_err = "omni_lua worker terminated unexpectedly";
                    return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                } else if (errno == EINTR) {
                    continue;
                } else {
                    *out_err = "read from omni_lua worker failed: " + sys_err_str(errno);
                    return wrote_any ? IoStatus::EofAfterWrite : IoStatus::EofBeforeWrite;
                }
            }
        }
    }
#else
    (void)slot; (void)wire_line; (void)cancel; (void)wake_eventfd; (void)deadline; (void)out_line;
    *out_err = "OmniLuaPool unsupported on this platform";
    return IoStatus::Error;
#endif
}

OmniLuaResult OmniLuaPool::exec_once(std::string_view lua_source,
                                     std::atomic<bool>* cancel, intptr_t wake_eventfd,
                                     std::chrono::steady_clock::time_point deadline,
                                     int timeout_ms) {
    OmniLuaResult res;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish_latency = [&]() {
        res.latency_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();
    };

    if (!available()) {
        res.text = "ERROR: omni_lua unavailable (cos_exec_cli binary not found)";
        res.code = "UNAVAILABLE";
        res.transient_error = true;
        finish_latency();
        return res;
    }

    const int slot_idx = acquire_slot(cancel, wake_eventfd, deadline);
    if (slot_idx < 0) {
        const bool is_cancel = cancel && cancel->load(std::memory_order_acquire);
        res.text = is_cancel ? "ERROR: omni_lua cancelled" : "ERROR: omni_lua worker pool busy (timeout)";
        res.code = is_cancel ? "CANCELLED" : "TIMEOUT";
        res.transient_error = true;
        finish_latency();
        return res;
    }

    struct SlotRelease {
        OmniLuaPool* p;
        int idx;
        ~SlotRelease() { p->release_slot(idx); }
    } guard{this, slot_idx};

    WorkerSlot& slot = *slots_[(size_t)slot_idx];
    std::lock_guard<std::mutex> lk(slot.mu);

    const std::string wire_line = "EXEC lua\t" + escape_tab_nl(lua_source) + "\n";

    std::string raw_line;
    std::string io_err;
    IoStatus st = IoStatus::Error;

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!slot.is_alive()) {
            kill_and_reap_locked(slot);
            SpawnHandles h;
            std::string serr;
            /* Always spawn reusable workers with pool-configured cfg_.timeout_ms (NEVER a transient
             * per-call rem_wall-clamped timeout_ms that would poison future calls on this slot!). */
            if (!request_spawn(cfg_.timeout_ms, cancel, deadline, &h, &serr)) {
                res.text = "ERROR: failed to spawn omni_lua worker: " + serr;
                res.code = (cancel && cancel->load(std::memory_order_acquire)) ? "CANCELLED"
                         : (serr.find("timed out") != std::string::npos) ? "TIMEOUT"
                         : "SPAWN_FAILED";
                res.transient_error = true;
                finish_latency();
                return res;
            }
            slot.pid    = h.pid;
            slot.pidfd  = h.pidfd;
            slot.in_fd  = h.in_fd;
            slot.out_fd = h.out_fd;
#ifdef _WIN32
            slot.job_handle  = h.job_handle;
            slot.proc_handle = h.proc_handle;
            slot.in_pipe     = h.in_pipe;
            slot.out_pipe    = h.out_pipe;
#endif
        }
        (void)timeout_ms;
        st = roundtrip_locked(slot, wire_line, cancel, wake_eventfd, deadline, &raw_line, &io_err);
        if (st == IoStatus::Ok) break;

        /* Kill and reap broken/timed-out/cancelled worker immediately under slot mutex. */
        kill_and_reap_locked(slot);

        /* Ambiguous-EOF non-retry rule: ONLY respawn + retry if EOF happened BEFORE writing EXEC. */
        if (st == IoStatus::EofBeforeWrite && attempt == 0) {
            continue;
        }
        break;
    }

    if (st != IoStatus::Ok) {
        res.ok = false;
        res.is_error = true;
        res.transient_error = (st != IoStatus::WireLimit);
        res.status = "ERR";
        res.code = (st == IoStatus::Timeout)     ? "TIMEOUT"
                 : (st == IoStatus::Cancelled)   ? "CANCELLED"
                 : (st == IoStatus::WireLimit)   ? "LIMIT_EXCEEDED"
                 : "WORKER_EXIT";
        res.text = "ERROR: " + io_err;
        finish_latency();
        return res;
    }

    Json j = Json::parse(raw_line, nullptr, false);
    if (!j.is_object()) {
        kill_and_reap_locked(slot);
        res.ok = false;
        res.is_error = true;
        res.transient_error = true;
        res.code = "BAD_PROTOCOL";
        res.text = "ERROR: malformed JSON response from omni_lua worker";
        finish_latency();
        return res;
    }

    auto str_field = [&](const char* k, const std::string& def = "") -> std::string {
        auto it = j.find(k);
        if (it != j.end() && it->is_string()) return it->get<std::string>();
        return def;
    };

    res.status = str_field("status", "ERR");
    res.code   = str_field("code", "UNKNOWN");
    res.binary_sanitized = j.contains("binary_sanitized") && j["binary_sanitized"].is_boolean()
                           && j["binary_sanitized"].get<bool>();
    res.hex_preview = str_field("hex_preview");
    const bool raw_trunc = j.contains("truncated") && j["truncated"].is_boolean()
                           && j["truncated"].get<bool>();

    std::string body = extract_envelope_body(str_field("envelope"));
    if (res.binary_sanitized && !res.hex_preview.empty()) {
        const std::string expected_trailer = "[hex_preview=" + res.hex_preview + "]";
        if (body.size() < expected_trailer.size() ||
            body.compare(body.size() - expected_trailer.size(), expected_trailer.size(), expected_trailer) != 0) {
            if (!body.empty()) body.push_back('\n');
            body += expected_trailer;
        }
    }

    size_t tbytes = 0;
    body = utf8_safe_head_tail_cap(body, cfg_.max_output_bytes, &tbytes);
    res.truncated = raw_trunc || (tbytes > 0);
    res.truncated_bytes = tbytes;
    res.is_error = !(res.status == "OK" || res.status == "PARTIAL" || res.status == "EMPTY");
    res.ok = !res.is_error;
    res.transient_error = false;
    res.text = std::move(body);
    finish_latency();
    return res;
}

OmniLuaResult OmniLuaPool::execute_raw_lua(std::string_view raw_lua_code,
                                           std::atomic<bool>* cancel, intptr_t wake_eventfd,
                                           int timeout_ms) {
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (stopping_) {
            OmniLuaResult r;
            r.code = "SHUTTING_DOWN";
            r.transient_error = true;
            r.text = "ERROR: OmniLuaPool is shutting down";
            return r;
        }
        ++active_calls_;
    }
    struct ActiveGuard {
        OmniLuaPool* p;
        ~ActiveGuard() {
            std::lock_guard<std::mutex> lk(p->pool_mu_);
            if (--p->active_calls_ == 0) p->active_cv_.notify_all();
        }
    } active_guard{this};

    const int eff_ms = std::clamp(timeout_ms > 0 ? timeout_ms : cfg_.timeout_ms, 100, 30000);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_ms);
    if (raw_lua_code.empty() || raw_lua_code.size() > cfg_.max_input_bytes) {
        OmniLuaResult r;
        r.code = "INVALID_QUERY";
        r.text = raw_lua_code.empty()
                     ? "ERROR: parameter 'code' must be a non-empty string"
                     : ("ERROR: parameter 'code' exceeds " + std::to_string(cfg_.max_input_bytes) + " bytes");
        return r;
    }
    return exec_once(raw_lua_code, cancel, wake_eventfd, deadline, eff_ms);
}

OmniLuaResult OmniLuaPool::execute(std::string_view code,
                                   std::atomic<bool>* cancel, intptr_t wake_eventfd,
                                   int timeout_ms) {
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (stopping_) {
            OmniLuaResult r;
            r.code = "SHUTTING_DOWN";
            r.transient_error = true;
            r.text = "ERROR: OmniLuaPool is shutting down";
            return r;
        }
        ++active_calls_;
    }
    struct ActiveGuard {
        OmniLuaPool* p;
        ~ActiveGuard() {
            std::lock_guard<std::mutex> lk(p->pool_mu_);
            if (--p->active_calls_ == 0) p->active_cv_.notify_all();
        }
    } active_guard{this};

    const auto t0 = std::chrono::steady_clock::now();
    const int eff_ms = std::clamp(timeout_ms > 0 ? timeout_ms : cfg_.timeout_ms, 100, 30000);
    const auto deadline = t0 + std::chrono::milliseconds(eff_ms);

    if (code.empty() || code.size() > cfg_.max_input_bytes) {
        OmniLuaResult r;
        r.code = "INVALID_QUERY";
        r.text = code.empty()
                     ? "ERROR: parameter 'code' must be a non-empty string"
                     : ("ERROR: parameter 'code' exceeds " + std::to_string(cfg_.max_input_bytes) + " bytes");
        return r;
    }

    /* When running against default `--sandbox-worker`, `LuaCoprocessor::omni_sandbox_mode` runs the
     * hermetic prelude in a separate pre-chunk and compiles user `code` as its own isolated chunk
     * (exact 1-based user line numbers, immune to `end))` wrapper escape, global clobber, and
     * stdout `ERR lua:` / `[hex_preview=...]` spoofing). Custom `extra_args_override` tests still
     * run through `exec_once` directly. */
    OmniLuaResult res = exec_once(code, cancel, wake_eventfd, deadline, eff_ms);

    /* Append helpful sandbox hint strictly on structured Lua runtime/syntax errors (never on
     * successful output that happens to print "ERR lua:"). */
    if (res.is_error && !res.transient_error && looks_like_sandbox_blocked_global(res.text)) {
        res.text += "\n[sandbox hint: omni_lua is air-gapped — no os/io files/require/debug/network; "
                    "available: math, string, table, utf8, bit32, io.write, tohex, fromhex]";
        size_t tbytes = 0;
        res.text = utf8_safe_head_tail_cap(res.text, cfg_.max_output_bytes, &tbytes);
        if (tbytes > 0) {
            res.truncated = true;
            res.truncated_bytes += tbytes;
        }
    }

    res.latency_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count();
    return res;
}

}  /* namespace server */
}  /* namespace rad */

#endif /* RAD_OMNI_ONLY */
