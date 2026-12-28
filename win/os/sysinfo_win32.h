/* sysinfo_win32.h -- Centralized Win32 host hardware & memory queries replacing
 * Linux /proc/meminfo, /proc/cpuinfo, and /proc/self/statm readers.
 */
#pragma once
#ifdef _WIN32

#include <cstdint>
#include <string>

namespace rad {
namespace win {

struct WinMemInfo {
    int64_t total_phys = -1;
    int64_t avail_phys = -1;
    int64_t total_pagefile = -1;
    int64_t avail_pagefile = -1;
};

/* Query GlobalMemoryStatusEx(). Returns true on success. */
bool query_mem_info(WinMemInfo* out);

/* Query CPU brand string via __cpuid(0x80000002..0x80000004). */
std::string query_cpu_brand();

/* Query active logical processor count across all processor groups. */
int query_logical_cpus();

/* Query physical core count via GetLogicalProcessorInformationEx. */
int query_physical_cores();

/* Query Windows OS version string (e.g. "Windows 11 / 10.0.22631"). */
std::string query_os_version();

/* Query current process RSS (WorkingSetSize) in bytes, or -1 on error. */
int64_t query_process_rss_bytes();

}  /* namespace win */
}  /* namespace rad */

#endif /* _WIN32 */
