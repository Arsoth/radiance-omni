/* hip_copy.h -- Windows pure-HIP compute-queue copy, fill, ranged-copy, and 2D-convert kernels.
 *
 * Used by core/device/hip_win32.cpp to avoid Windows RDNA4 SDMA write-after-read hazards
 * (rocm-systems#12571) and to execute rad_memcpy_ranges_async / rad_memcpy_2d_cvt_async natively
 * on the compute queue inside Windows HIP Graphs.
 */
#pragma once

#include <cstdint>

struct RadCopyRange;

extern "C" {

int rad_win_hip_copy(void* dst, const void* src, uint64_t bytes, void* stream, bool link = false);
int rad_win_hip_copy2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch,
                       uint64_t width, uint64_t height, void* stream);
int rad_win_hip_fill(void* dst, int value, uint64_t bytes, void* stream);
int rad_win_hip_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src, uint64_t spitch,
                      int src_dtype, uint64_t n, uint64_t height, void* stream);
int rad_win_hip_ranges(void* dst, const void* src, uint64_t prefix, const RadCopyRange* ranges,
                       int n, void* stream);

}  /* extern "C" */
