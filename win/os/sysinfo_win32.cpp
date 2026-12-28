/* sysinfo_win32.cpp -- Centralized Win32 host hardware & memory queries. */
#ifdef _WIN32

#include "sysinfo_win32.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>

#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace rad {
namespace win {

bool query_mem_info(WinMemInfo* out) {
    if (!out) return false;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    out->total_phys     = static_cast<int64_t>(ms.ullTotalPhys);
    out->avail_phys     = static_cast<int64_t>(ms.ullAvailPhys);
    out->total_pagefile = static_cast<int64_t>(ms.ullTotalPageFile);
    out->avail_pagefile = static_cast<int64_t>(ms.ullAvailPageFile);
    return true;
}

std::string query_cpu_brand() {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0x80000000u, &eax, &ebx, &ecx, &edx) || eax < 0x80000004u) {
        return "x86_64 CPU";
    }
    char brand[49];
    std::memset(brand, 0, sizeof(brand));
    for (unsigned i = 0; i < 3; ++i) {
        __get_cpuid(0x80000002u + i, &eax, &ebx, &ecx, &edx);
        std::memcpy(brand + i * 16 + 0,  &eax, 4);
        std::memcpy(brand + i * 16 + 4,  &ebx, 4);
        std::memcpy(brand + i * 16 + 8,  &ecx, 4);
        std::memcpy(brand + i * 16 + 12, &edx, 4);
    }
    const char* s = brand;
    while (*s == ' ' || *s == '\t') ++s;
    std::string out(s);
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    return out.empty() ? "x86_64 CPU" : out;
#else
    return "Windows CPU";
#endif
}

int query_logical_cpus() {
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n == 0) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        n = si.dwNumberOfProcessors ? si.dwNumberOfProcessors : 1u;
    }
    return static_cast<int>(n);
}

int query_physical_cores() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return query_logical_cpus();
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
            &len)) {
        return query_logical_cpus();
    }
    int cores = 0;
    size_t off = 0;
    while (off + sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) <= len) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buf.data() + off);
        if (info->Size == 0) break;
        if (info->Relationship == RelationProcessorCore) ++cores;
        off += info->Size;
    }
    return cores > 0 ? cores : query_logical_cpus();
}

std::string query_os_version() {
    using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (ntdll) {
        auto fn = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(ntdll, "RtlGetVersion"));
        if (fn) {
            OSVERSIONINFOW osv{};
            osv.dwOSVersionInfoSize = sizeof(osv);
            if (fn(&osv) == 0) {
                char buf[96];
                const char* name = (osv.dwMajorVersion == 10 && osv.dwBuildNumber >= 22000)
                                       ? "Windows 11"
                                       : "Windows";
                std::snprintf(buf, sizeof(buf), "%s (%lu.%lu.%lu)",
                              name,
                              (unsigned long)osv.dwMajorVersion,
                              (unsigned long)osv.dwMinorVersion,
                              (unsigned long)osv.dwBuildNumber);
                return std::string(buf);
            }
        }
    }
    return "Windows x64";
}

int64_t query_process_rss_bytes() {
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return -1;
    return static_cast<int64_t>(pmc.WorkingSetSize);
}

}  /* namespace win */
}  /* namespace rad */

#endif /* _WIN32 */
