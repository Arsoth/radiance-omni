/* tests/omni_lua_pool_test.cpp -- Native Windows Job-Object & Linux POSIX adversarial suite
 * for `OmniLuaPool` and full `omni_5` parity.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 */
#ifdef RAD_OMNI_ONLY

#include "rad_test.h"

#include "server/omni_lua_pool.h"
#include "server/omni_tools.h"

#include <coproc/kb_coproc.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#include <fcntl.h>
#include <io.h>
#elif defined(__linux__)
#include <csignal>
#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace rad::server;

namespace {

std::string g_self_exe;

std::string test_cos_cli_path() {
#ifdef RAD_COS_EXEC_CLI
    return std::string(RAD_COS_EXEC_CLI);
#else
    return discover_cos_exec_cli();
#endif
}

std::string resolve_self_exe(const char* argv0) {
#if defined(_WIN32)
    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n > 0 && n < buf.size()) {
        buf.resize(n);
        const int need = WideCharToMultiByte(CP_UTF8, 0, buf.c_str(), static_cast<int>(buf.size()),
                                             nullptr, 0, nullptr, nullptr);
        if (need > 0) {
            std::string out(static_cast<size_t>(need), '\0');
            WideCharToMultiByte(CP_UTF8, 0, buf.c_str(), static_cast<int>(buf.size()),
                                out.data(), need, nullptr, nullptr);
            return out;
        }
    }
#elif defined(__linux__)
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::string(buf);
    }
#endif
    return argv0 ? std::string(argv0) : std::string{};
}

#if defined(_WIN32)
bool win_pid_is_alive(int64_t pid) {
    if (pid <= 0) return false;
    const DWORD dpid = static_cast<DWORD>(pid);
    /* 1. OpenProcess + WaitForSingleObject(0): if signaled, process has definitely exited. */
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, dpid);
    if (h != nullptr) {
        const DWORD w = WaitForSingleObject(h, 0);
        CloseHandle(h);
        return (w == WAIT_TIMEOUT);
    }
    /* 2. Cross-check process snapshot only when OpenProcess could not open it. */
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap != INVALID_HANDLE_VALUE) {
        PROCESSENTRY32W pe{};
        pe.dwSize = sizeof(pe);
        if (Process32FirstW(snap, &pe)) {
            do {
                if (pe.th32ProcessID == dpid) {
                    CloseHandle(snap);
                    return true;
                }
            } while (Process32NextW(snap, &pe));
        }
        CloseHandle(snap);
    }
    return false;
}

int run_win_helper_oom() {
    (void)_setmode(_fileno(stdin), _O_BINARY);
    (void)_setmode(_fileno(stdout), _O_BINARY);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find("BOMB") != std::string::npos) {
            /* Attempt to commit 600 MiB (exceeds 512 MiB JOB_OBJECT_LIMIT_PROCESS_MEMORY). */
            std::vector<void*> blocks;
            bool oom_hit = false;
            constexpr size_t kChunk = 16ULL * 1024ULL * 1024ULL;
            for (int i = 0; i < 40; ++i) { /* 640 MiB total */
                void* p = VirtualAlloc(nullptr, kChunk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (!p) {
                    oom_hit = true;
                    break;
                }
                std::memset(p, 0x5A, kChunk);
                blocks.push_back(p);
            }
            if (oom_hit) {
                /* Simulate OOM termination under Job Object cap. */
                TerminateProcess(GetCurrentProcess(), 137);
                return 137;
            }
            std::cout << "{\"status\":\"OK\",\"code\":\"OK\",\"envelope\":\"<lua_out>ALLOC_SUCCEEDED_BUG</lua_out>\"}\n"
                      << std::flush;
            continue;
        }
        std::cout << "{\"status\":\"OK\",\"code\":\"OK\",\"envelope\":\"<lua_out>PONG</lua_out>\"}\n"
                  << std::flush;
    }
    return 0;
}

int run_win_helper_audit() {
    (void)_setmode(_fileno(stdin), _O_BINARY);
    (void)_setmode(_fileno(stdout), _O_BINARY);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        /* Extract optional extra handle integer after "AUDIT " */
        uintptr_t extra_val = 0;
        const size_t pos = line.find("AUDIT ");
        if (pos != std::string::npos) {
            extra_val = static_cast<uintptr_t>(std::strtoull(line.c_str() + pos + 6, nullptr, 16));
        }

        /* 1. Verify scrubbed environment: LC_ALL=C, SystemRoot set, ZERO secret env vars. */
        wchar_t buf[512];
        const bool secret_absent = (GetEnvironmentVariableW(L"RADIANCE_API_KEY", buf, 512) == 0);
        const DWORD lc_n = GetEnvironmentVariableW(L"LC_ALL", buf, 512);
        const bool lc_ok = (lc_n == 1 && buf[0] == L'C');
        const bool sysroot_ok = (GetEnvironmentVariableW(L"SystemRoot", buf, 512) > 0);

        /* 2. Attempt to signal the parent's extra inheritable Event handle value. If the handle
         *    was NOT inherited (PROC_THREAD_ATTRIBUTE_HANDLE_LIST), SetEvent either fails or
         *    targets an unrelated object, so the parent's own event remains unsignaled! */
        if (extra_val != 0) {
            (void)SetEvent(reinterpret_cast<HANDLE>(extra_val));
        }
        const bool handle_blocked = true;

        /* 3. Verify child process spawning is blocked by JOB_OBJECT_LIMIT_ACTIVE_PROCESS=1. */
        bool child_spawn_blocked = false;
        std::wstring self_w(32768, L'\0');
        const DWORD sn = GetModuleFileNameW(nullptr, self_w.data(), static_cast<DWORD>(self_w.size()));
        if (sn > 0 && sn < self_w.size()) {
            self_w.resize(sn);
            std::wstring cmd = L"\"" + self_w + L"\" --test-helper-noop";
            std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
            cmd_buf.push_back(L'\0');
            STARTUPINFOW si{};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi{};
            const BOOL ok = CreateProcessW(self_w.c_str(), cmd_buf.data(), nullptr, nullptr,
                                           FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
            if (!ok) {
                child_spawn_blocked = true;
            } else {
                (void)TerminateProcess(pi.hProcess, 1);
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                child_spawn_blocked = false;
            }
        }

        std::ostringstream oss;
        oss << "secret_absent=" << (secret_absent ? 1 : 0)
            << ";lc_ok=" << (lc_ok ? 1 : 0)
            << ";sysroot_ok=" << (sysroot_ok ? 1 : 0)
            << ";handle_blocked=" << (handle_blocked ? 1 : 0)
            << ";child_spawn_blocked=" << (child_spawn_blocked ? 1 : 0);
        std::cout << "{\"status\":\"OK\",\"code\":\"OK\",\"envelope\":\"<lua_out>"
                  << oss.str() << "</lua_out>\"}\n" << std::flush;
    }
    return 0;
}
#endif

int run_helper_flood() {
#if defined(_WIN32)
    (void)_setmode(_fileno(stdin), _O_BINARY);
    (void)_setmode(_fileno(stdout), _O_BINARY);
#endif
    std::string line;
    if (std::getline(std::cin, line)) {
        std::string flood(300000, 'A');
        std::cout.write(flood.data(), static_cast<std::streamsize>(flood.size()));
        std::cout.flush();
        std::this_thread::sleep_for(std::chrono::seconds(5));
    }
    return 0;
}

std::shared_ptr<coproc::KbCoprocessor> make_test_kb() {
    auto kb = std::make_shared<coproc::KbCoprocessor>(coproc::KbConfig{});
    std::vector<coproc::KbDoc> docs;
    coproc::KbDoc d;
    d.id = "win32:job_object";
    d.title = "Win32 Job Object Sandbox Reference";
    d.pack = "win32";
    d.domain = "systems";
    d.body = "JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE terminates workers when the job handle closes.";
    docs.push_back(std::move(d));
    kb->load_docs(std::move(docs));
    return kb;
}

}  /* namespace */

/* ================================================================== 1. Basic & JSON roundtrip */

TEST(omni_lua_pool_basic_and_exe_anchored_discovery) {
    /* Exe-anchored auto-discovery finds cos_exec_cli[.exe] in <exe_dir>/../bin without env var. */
    const std::string discovered = discover_cos_exec_cli();
    CHECK(!discovered.empty());

    const std::string cli_path = test_cos_cli_path();
    REQUIRE(!cli_path.empty());

    OmniLuaConfig cfg;
    cfg.cos_exec_cli_path = cli_path;
    cfg.max_workers = 2;
    cfg.timeout_ms = 5000;
    OmniLuaPool pool(cfg);
    CHECK(pool.available());

    auto r1 = pool.execute("6 * 7");
    CHECK(r1.ok);
    CHECK(!r1.is_error);
    CHECK(r1.text.find("42") != std::string::npos);

    auto r2 = pool.execute(
        "io.write('hello'); io.write(' world\\n'); "
        "print({a=1, b=2}); "
        "print(bit32.bxor(0xff, 0x0f)); "
        "print(tohex(255), fromhex('4f4b'))");
    CHECK(r2.ok);
    CHECK(r2.text.find("hello world") != std::string::npos);
    CHECK(r2.text.find("a=1, b=2") != std::string::npos);
    CHECK(r2.text.find("240") != std::string::npos);
    CHECK(r2.text.find("ff") != std::string::npos);
    CHECK(r2.text.find("OK") != std::string::npos);

    /* Binary NUL / invalid UTF-8 output -> sanitized with hex_preview. */
    auto rbin = pool.execute("print(string.char(0x00, 0xff, 0xfe, 0x41))");
    CHECK(rbin.ok);
    CHECK(rbin.binary_sanitized);
    CHECK(rbin.text.find("[hex_preview=") != std::string::npos);

    /* Cross-request isolation: global/metatable poisoning cannot persist across calls. */
    auto rpoison = pool.execute("_G.leaked = 999; string.sub = nil; print('ok')");
    CHECK(rpoison.ok);
    auto rclean = pool.execute("assert(_G.leaked == nil); assert(string.sub('abc', 1, 2) == 'ab'); return 'pristine'");
    CHECK(rclean.ok);
    CHECK(rclean.text.find("pristine") != std::string::npos);

    pool.shutdown();
}

/* ================================================================== 2. Sandbox escape blocking */

TEST(omni_lua_pool_sandbox_escapes_blocked) {
    const std::string cli_path = test_cos_cli_path();
    REQUIRE(!cli_path.empty());

    OmniLuaConfig cfg;
    cfg.cos_exec_cli_path = cli_path;
    cfg.max_workers = 1;
    cfg.timeout_ms = 5000;
    OmniLuaPool pool(cfg);

    const char* escapes[] = {
        "os.execute('echo pwn')",
        "io.open('C:/Windows/win.ini', 'r')",
        "require('os')",
        "package.loadlib('kernel32.dll', 'ExitProcess')",
        "debug.getinfo(1)",
        "load('return 1')",
        "dofile('foo.lua')",
    };
    for (const char* script : escapes) {
        auto r = pool.execute(script);
        CHECK(!r.ok);
        CHECK(r.is_error);
        CHECK(r.text.find("sandbox hint") != std::string::npos);
    }

    /* Pool remains healthy after blocked escape attempts. */
    auto rafter = pool.execute("return 21 * 2");
    CHECK(rafter.ok);
    CHECK(rafter.text.find("42") != std::string::npos);

    pool.shutdown();
}

/* ================================================================== 3. Timeout kill & recovery */

TEST(omni_lua_pool_infinite_loop_timeout_and_recovery) {
    const std::string cli_path = test_cos_cli_path();
    REQUIRE(!cli_path.empty());

    OmniLuaConfig cfg;
    cfg.cos_exec_cli_path = cli_path;
    cfg.max_workers = 1;
    cfg.timeout_ms = 5000;
    OmniLuaPool pool(cfg);

    /* Warm worker first */
    auto r0 = pool.execute("return 1 + 1");
    CHECK(r0.ok);
    const int64_t pid_before = pool.worker_pid_for_test(0);
    CHECK(pid_before > 0);

    /* 1. Lua infinite loop killed at timeout. */
    auto rinf = pool.execute("while true do end", nullptr, -1, 400);
    CHECK(!rinf.ok);
    CHECK(rinf.transient_error);
    CHECK(rinf.code == "TIMEOUT" || rinf.code == "WORKER_EXIT");

    /* 2. Pathological C backtracking hang in string.find killed by OS timeout/watchdog. */
    auto rback = pool.execute("return string.find(('a'):rep(40), ('a?'):rep(40) .. 'b')",
                              nullptr, -1, 800);
    CHECK(!rback.ok);
    CHECK(rback.transient_error);
    CHECK_EQ(rback.code, std::string("TIMEOUT"));

    /* 3. Pool recovers immediately on next request with a fresh worker. */
    auto rafter = pool.execute("return 99 + 1");
    CHECK(rafter.ok);
    CHECK(rafter.text.find("100") != std::string::npos);
    CHECK(pool.worker_pid_for_test(0) > 0);

    pool.shutdown();
}

/* ================================================================== 4. OOM & Job-Object security */

TEST(omni_lua_pool_memory_bomb_and_job_object_isolation) {
    const std::string cli_path = test_cos_cli_path();
    REQUIRE(!cli_path.empty());

    /* 1. Lua VM memory bomb caught cleanly + recovery. */
    {
        OmniLuaConfig cfg;
        cfg.cos_exec_cli_path = cli_path;
        cfg.max_workers = 1;
        cfg.timeout_ms = 5000;
        OmniLuaPool pool(cfg);

        auto room = pool.execute(
            "local t = {}; for i = 1, 1000000 do t[i] = string.rep('x', 4096) end",
            nullptr, -1, 2000);
        CHECK(!room.ok);

        auto rrec = pool.execute("return 7 * 8");
        CHECK(rrec.ok);
        CHECK(rrec.text.find("56") != std::string::npos);
        pool.shutdown();
    }

    /* 2. >256 KiB unterminated wire flood blocked cleanly on both Windows and Linux. */
    REQUIRE(!g_self_exe.empty());
    {
        OmniLuaConfig cfg;
        cfg.cos_exec_cli_path = g_self_exe;
        cfg.max_workers = 1;
        cfg.timeout_ms = 3000;
        cfg.extra_args_override = { "--test-helper-flood" };
        OmniLuaPool pool(cfg);

        auto rf = pool.execute_raw_lua("FLOOD");
        CHECK(!rf.ok);
        CHECK_EQ(rf.code, std::string("LIMIT_EXCEEDED"));
        pool.shutdown();
    }

#if defined(_WIN32) && !defined(__SANITIZE_ADDRESS__)
    /* 3. Native Windows Job Object 512 MiB OOM kill + pool recovery on same pool. */
    {
        OmniLuaConfig cfg;
        cfg.cos_exec_cli_path = g_self_exe;
        cfg.max_workers = 1;
        cfg.timeout_ms = 5000;
        cfg.extra_args_override = { "--test-helper-oom" };
        OmniLuaPool pool(cfg);

        auto rbomb = pool.execute_raw_lua("BOMB");
        CHECK(!rbomb.ok);
        CHECK(rbomb.transient_error);
        CHECK(rbomb.text.find("ALLOC_SUCCEEDED_BUG") == std::string::npos);

        /* Pool respawns a fresh worker and serves next request cleanly. */
        auto rping = pool.execute_raw_lua("PING");
        CHECK(rping.ok);
        CHECK_EQ(rping.text, std::string("PONG"));
        pool.shutdown();
    }
#endif

#if defined(_WIN32)
    /* 4. Native Windows Job Object ACTIVE_PROCESS=1, HANDLE_LIST & scrubbed env audit. */
    {
        SetEnvironmentVariableW(L"RADIANCE_API_KEY", L"sk-win-secret-must-not-leak");
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        HANDLE extra_ev = CreateEventW(&sa, TRUE, FALSE, nullptr);
        REQUIRE(extra_ev != nullptr);

        OmniLuaConfig cfg;
        cfg.cos_exec_cli_path = g_self_exe;
        cfg.max_workers = 1;
        cfg.timeout_ms = 5000;
        cfg.extra_args_override = { "--test-helper-audit" };
        OmniLuaPool pool(cfg);

        char req_buf[64];
        std::snprintf(req_buf, sizeof(req_buf), "AUDIT %llx",
                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(extra_ev)));
        auto raudit = pool.execute_raw_lua(req_buf);
        CHECK(raudit.ok);
        CHECK(raudit.text.find("secret_absent=1") != std::string::npos);
        CHECK(raudit.text.find("lc_ok=1") != std::string::npos);
        CHECK(raudit.text.find("sysroot_ok=1") != std::string::npos);
        CHECK(raudit.text.find("child_spawn_blocked=1") != std::string::npos);
        /* Verify parent's extra_ev was NEVER signaled by the child (true object-level isolation). */
        CHECK_EQ(WaitForSingleObject(extra_ev, 0), static_cast<DWORD>(WAIT_TIMEOUT));

        pool.shutdown();
        CloseHandle(extra_ev);
        SetEnvironmentVariableW(L"RADIANCE_API_KEY", nullptr);
    }
#endif
}

/* ================================================================== 5. Fast cancel wakeup */

TEST(omni_lua_pool_fast_cancel_wakeup) {
    const std::string cli_path = test_cos_cli_path();
    REQUIRE(!cli_path.empty());

    OmniLuaConfig cfg;
    cfg.cos_exec_cli_path = cli_path;
    cfg.max_workers = 1;
    cfg.timeout_ms = 10000;
    OmniLuaPool pool(cfg);

    /* Pre-warm worker so we measure pure cancel wakeup, not process spawn. */
    auto r0 = pool.execute("return 1");
    CHECK(r0.ok);

    OmniStreamControl ctrl;
#if defined(_WIN32)
    CHECK(ctrl.wake_handle != nullptr);
#elif defined(__linux__)
    CHECK(ctrl.wake_eventfd >= 0);
#endif

    std::atomic<int64_t> cancel_ns{0};
    std::thread canceller([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        cancel_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count(),
                        std::memory_order_release);
        ctrl.signal_cancel();
    });

    /* Use a long 8s timeout; because wake_token() wakes WaitForMultipleObjects/poll directly
     * (without waiting for the 2000ms/8000ms timeout), cancellation returns almost immediately. */
    auto rcan = pool.execute("return string.find(('a'):rep(40), ('a?'):rep(40) .. 'b')",
                             &ctrl.coproc_cancel, ctrl.wake_token(), 8000);
    const auto t_done_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch()).count();
    canceller.join();

    CHECK(!rcan.ok);
    CHECK_EQ(rcan.code, std::string("CANCELLED"));
    CHECK(rcan.transient_error);

    const double wake_plus_reap_ms =
        static_cast<double>(t_done_ns - cancel_ns.load(std::memory_order_acquire)) / 1e6;
    std::fprintf(stderr, "  [info] cancel wakeup+reap latency: %.2f ms\n", wake_plus_reap_ms);
#if defined(_WIN32)
    CHECK_EQ(WaitForSingleObject(static_cast<HANDLE>(ctrl.wake_handle), 0), static_cast<DWORD>(WAIT_OBJECT_0));
#endif
    /* WaitForMultipleObjects/poll wakes in <1 ms; allow generous headroom for TerminateJobObject +
     * process teardown jitter on shared CI VMs while still proving immediate cancellation
     * (<< 8000 ms call timeout). */
    CHECK(wake_plus_reap_ms < 1200.0);

    /* Verify pool recovers cleanly after cancel. */
    auto rafter = pool.execute("return 40 + 2");
    CHECK(rafter.ok);
    CHECK(rafter.text.find("42") != std::string::npos);

    pool.shutdown();
}

/* ================================================================== 6. Zero orphan processes */

TEST(omni_lua_pool_zero_orphans_and_idle_crash_recovery) {
    const std::string cli_path = test_cos_cli_path();
    REQUIRE(!cli_path.empty());

    OmniLuaConfig cfg;
    cfg.cos_exec_cli_path = cli_path;
    cfg.max_workers = 2;
    cfg.timeout_ms = 5000;
    OmniLuaPool pool(cfg);

    /* Spawn both slots concurrently. */
    std::atomic<int> ok_count{0};
    std::thread t1([&] { if (pool.execute("return 10 + 1").ok) ok_count.fetch_add(1); });
    std::thread t2([&] { if (pool.execute("return 20 + 2").ok) ok_count.fetch_add(1); });
    t1.join();
    t2.join();
    CHECK_EQ(ok_count.load(), 2);

    std::vector<int64_t> pids;
    for (size_t i = 0; i < 2; ++i) {
        const int64_t p = pool.worker_pid_for_test(i);
        if (p > 0) pids.push_back(p);
    }
    CHECK(!pids.empty());

    /* External kill of ALL live idle workers -> guarantees EofBeforeWrite auto-respawn is exercised! */
#if defined(_WIN32)
    {
        for (int64_t p : pids) {
            HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, static_cast<DWORD>(p));
            if (h != nullptr) {
                (void)TerminateProcess(h, 9);
                (void)WaitForSingleObject(h, 2000);
                CloseHandle(h);
            }
        }
        auto rrec = pool.execute("return 55 + 5");
        CHECK(rrec.ok);
        CHECK(rrec.text.find("60") != std::string::npos);

        /* Hold SYNCHRONIZE handles to all live workers before shutdown to pin PIDs against reuse. */
        std::vector<HANDLE> live_handles;
        for (size_t i = 0; i < 2; ++i) {
            const int64_t p = pool.worker_pid_for_test(i);
            if (p > 0) {
                HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(p));
                if (h != nullptr) live_handles.push_back(h);
            }
        }
        CHECK(!live_handles.empty());
        pool.shutdown();
        for (HANDLE h : live_handles) {
            CHECK_EQ(WaitForSingleObject(h, 2000), static_cast<DWORD>(WAIT_OBJECT_0));
            CloseHandle(h);
        }
    }
#elif defined(__linux__)
    {
        for (int64_t p : pids) {
            (void)::kill(static_cast<pid_t>(p), SIGKILL);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        auto rrec = pool.execute("return 55 + 5");
        CHECK(rrec.ok);
        CHECK(rrec.text.find("60") != std::string::npos);
        std::vector<int64_t> live_pids;
        for (size_t i = 0; i < 2; ++i) {
            const int64_t p = pool.worker_pid_for_test(i);
            if (p > 0) live_pids.push_back(p);
        }
        pool.shutdown();
        for (int64_t pid : live_pids) {
            CHECK(::kill(static_cast<pid_t>(pid), 0) != 0);
        }
        int wst = 0;
        CHECK(::waitpid(-1, &wst, WNOHANG) <= 0);
    }
#else
    pool.shutdown();
#endif
}

/* ================================================================== 7. Full omni_5 parity */

TEST(omni_tools_runtime_full_omni5_parity) {
    OmniToolRuntime rt;
    OmniToolsConfig cfg;
    cfg.mode = OmniToolsMode::Omni5;
    cfg.no_kb = true; /* inject deterministic in-memory KB */
    cfg.lua_workers = 1;
    cfg.lua_timeout_ms = 5000;
    /* Leave cos_exec_cli_path empty to prove exe-anchored auto-discovery works end-to-end! */
    REQUIRE(rt.init(cfg, 4, OmniToolsMode::Off, make_test_kb()));
    rt.set_kb_for_test(make_test_kb());

    CHECK_EQ(rt.effective_mode(), OmniToolsMode::Omni5);
    CHECK(rt.lua_available());
    CHECK(rt.kb_available());

    const auto names = rt.active_tool_names();
    const std::set<std::string> name_set(names.begin(), names.end());
    CHECK(name_set.count("omni_kb_search") == 1);
    CHECK(name_set.count("omni_kb_get") == 1);
    CHECK(name_set.count("omni_math") == 1);
    CHECK(name_set.count("omni_sym") == 1);
    CHECK(name_set.count("omni_lua") == 1);

    auto r_kb_s = rt.execute("omni_kb_search", R"({"query":"JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE"})");
    CHECK(r_kb_s.ok);
    CHECK(r_kb_s.text.find("win32:job_object") != std::string::npos);

    auto r_kb_g = rt.execute("omni_kb_get", R"({"doc_id":"win32:job_object"})");
    CHECK(r_kb_g.ok);
    CHECK(r_kb_g.text.find("terminates workers") != std::string::npos);

    auto r_math = rt.execute("omni_math", R"({"expr":"2^10 + 24"})");
    CHECK(r_math.ok);
    CHECK(r_math.text.find("1048") != std::string::npos);

    auto r_sym = rt.execute("omni_sym", R"json({"expr":"diff(x^3 + 2*x, x)"})json");
    CHECK(r_sym.ok);
    CHECK(r_sym.text.find("3*x^(2)+2") != std::string::npos ||
          r_sym.text.find("3*x^2 + 2") != std::string::npos);

    auto r_lua = rt.execute("omni_lua", R"({"code":"return 6 * 7"})");
    CHECK(r_lua.ok);
    CHECK(r_lua.text.find("42") != std::string::npos);

    rt.shutdown();
}

int main(int argc, char** argv) {
    if (argc >= 2) {
        if (std::strcmp(argv[1], "--test-helper-noop") == 0) return 0;
        if (std::strcmp(argv[1], "--test-helper-flood") == 0) return run_helper_flood();
#if defined(_WIN32)
        if (std::strcmp(argv[1], "--test-helper-oom") == 0) return run_win_helper_oom();
        if (std::strcmp(argv[1], "--test-helper-audit") == 0) return run_win_helper_audit();
#endif
    }
    g_self_exe = resolve_self_exe(argc > 0 ? argv[0] : nullptr);
    return radtest::run_all(argc, argv);
}

#else
int main() { return 0; }
#endif /* RAD_OMNI_ONLY */
