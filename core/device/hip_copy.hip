/* hip_copy.hip -- Pure-HIP compute-queue copy, fill, ranged-copy, and dtype-converting 2D copy
 * kernels for the Windows HIP backend (core/device/hip_win32.cpp).
 *
 * All kernels run on the caller's HIP compute stream (never the SDMA engine), avoiding Windows
 * gfx1201 SDMA write-after-read races (rocm-systems#12571) and keeping every transfer natively
 * capturable inside Windows HIP Graphs.
 *
 * Adapted from core/device/aql_blit.hip (Apache-2.0) and Apache-2.0 patterns in
 * `adamczhang/Brilliance` without Linux HSA/AQL or chained-launch dependencies.
 */
#include <hip/hip_runtime.h>

#include <cstdint>

#include "cvt.h"
#include "device.h"
#include "hip_copy.h"

namespace {

constexpr int kThreads = 256;
constexpr uint64_t kMaxBlocks = 2048;
constexpr int kLinkThreads = 128;
constexpr int kLinkDepth = 16;
constexpr uint64_t kLinkByteBlocks = 16;
constexpr int kRangeWords = 16;

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

__global__ __launch_bounds__(kThreads) void win_hip_copy16(const u32x4* __restrict__ src,
                                                           u32x4* __restrict__ dst, uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const u32x4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
        dst[i] = a; dst[i + stride] = b; dst[i + 2 * stride] = c; dst[i + 3 * stride] = d;
    }
    for (; i < n; i += stride) dst[i] = src[i];
}

/* Narrow 1-workgroup copy across PCIe / pinned host memory so link transfers saturate PCIe
 * bandwidth without holding CU slots away from concurrent compute kernels. */
__global__ __launch_bounds__(kLinkThreads) void win_hip_copy_link(const u32x4* __restrict__ src,
                                                                  u32x4* __restrict__ dst,
                                                                  uint64_t n) {
    uint64_t i = threadIdx.x;
    for (; i + (uint64_t)(kLinkDepth - 1) * kLinkThreads < n;
         i += (uint64_t)kLinkDepth * kLinkThreads) {
        u32x4 v[kLinkDepth];
#pragma unroll
        for (int k = 0; k < kLinkDepth; ++k) v[k] = src[i + (uint64_t)k * kLinkThreads];
#pragma unroll
        for (int k = 0; k < kLinkDepth; ++k) dst[i + (uint64_t)k * kLinkThreads] = v[k];
    }
    if (i >= n) return;
    u32x4 v[kLinkDepth];
#pragma unroll
    for (int k = 0; k < kLinkDepth; ++k) {
        const uint64_t j = i + (uint64_t)k * kLinkThreads;
        v[k] = src[j < n ? j : n - 1];
    }
#pragma unroll
    for (int k = 0; k < kLinkDepth; ++k) {
        const uint64_t j = i + (uint64_t)k * kLinkThreads;
        if (j < n) dst[j] = v[k];
    }
}

__global__ __launch_bounds__(kThreads) void win_hip_copy1(const unsigned char* __restrict__ src,
                                                          unsigned char* __restrict__ dst,
                                                          uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride)
        dst[i] = src[i];
}

__global__ __launch_bounds__(kThreads) void win_hip_copy2d16(const u32x4* __restrict__ src,
                                                             u32x4* __restrict__ dst,
                                                             uint64_t spitch16, uint64_t dpitch16,
                                                             uint64_t w16, uint64_t height) {
    const uint64_t cstride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t r = blockIdx.y; r < height; r += gridDim.y) {
        const u32x4* s = src + r * spitch16;
        u32x4* d = dst + r * dpitch16;
        for (uint64_t c = (uint64_t)blockIdx.x * kThreads + threadIdx.x; c < w16; c += cstride)
            d[c] = s[c];
    }
}

__global__ __launch_bounds__(kThreads) void win_hip_copy2d1(const unsigned char* __restrict__ src,
                                                            unsigned char* __restrict__ dst,
                                                            uint64_t spitch, uint64_t dpitch,
                                                            uint64_t width, uint64_t height) {
    const uint64_t cstride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t r = blockIdx.y; r < height; r += gridDim.y) {
        const unsigned char* s = src + r * spitch;
        unsigned char* d = dst + r * dpitch;
        for (uint64_t c = (uint64_t)blockIdx.x * kThreads + threadIdx.x; c < width; c += cstride)
            d[c] = s[c];
    }
}

__global__ __launch_bounds__(kThreads) void win_hip_fill16(u32x4* __restrict__ dst, unsigned v,
                                                           uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    const u32x4 w = { v, v, v, v };
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride)
        dst[i] = w;
}

__global__ __launch_bounds__(kThreads) void win_hip_fill1(unsigned char* __restrict__ dst,
                                                          unsigned char v, uint64_t n) {
    const uint64_t stride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += stride)
        dst[i] = v;
}

__global__ __launch_bounds__(kThreads) void win_hip_copy_ranges(const u32x4* __restrict__ src16,
                                                                u32x4* __restrict__ dst16,
                                                                uint64_t n16,
                                                                unsigned prefix_blocks,
                                                                const RadCopyRange* __restrict__ r) {
    if (blockIdx.x < prefix_blocks) {
        const uint64_t stride = (uint64_t)prefix_blocks * kThreads;
        uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
        for (; i + 3 * stride < n16; i += 4 * stride) {
            const u32x4 a = src16[i], b = src16[i + stride], c = src16[i + 2 * stride],
                        d = src16[i + 3 * stride];
            dst16[i] = a; dst16[i + stride] = b; dst16[i + 2 * stride] = c;
            dst16[i + 3 * stride] = d;
        }
        for (; i < n16; i += stride) dst16[i] = src16[i];
        return;
    }
    const RadCopyRange g = r[blockIdx.x - prefix_blocks];
    const unsigned* s4 = (const unsigned*)((const char*)src16 + g.src);
    unsigned* d4 = (unsigned*)((char*)dst16 + g.dst);
    const int64_t n = g.bytes / 4;
    if (n <= 0) return;
    for (int64_t base = 0; base < n; base += (int64_t)kThreads * kRangeWords) {
        unsigned v[kRangeWords];
#pragma unroll
        for (int k = 0; k < kRangeWords; ++k) {
            const int64_t w = base + (int64_t)k * kThreads + threadIdx.x;
            v[k] = s4[w < n ? w : n - 1];
        }
#pragma unroll
        for (int k = 0; k < kRangeWords; ++k) {
            const int64_t w = base + (int64_t)k * kThreads + threadIdx.x;
            if (w < n) d4[w] = v[k];
        }
    }
}

template <bool F16>
__device__ inline unsigned cvt_narrow(unsigned f32_bits) {
    const float f = rad_cvt::real(f32_bits);
    return F16 ? rad_cvt::f32_to_f16_sat(f) : rad_cvt::f32_to_bf16(f);
}

template <bool F16>
__device__ inline unsigned cvt_widen(unsigned h) {
    const uint16_t x = (uint16_t)h;
    return rad_cvt::bits(F16 ? rad_cvt::f16_to_f32(x) : rad_cvt::bf16_to_f32(x));
}

template <bool F16>
__global__ __launch_bounds__(kThreads) void win_hip_narrow2d8(const u32x4* __restrict__ src,
                                                              u32x4* __restrict__ dst,
                                                              uint64_t spitch16, uint64_t dpitch16,
                                                              uint64_t n8, uint64_t height) {
    const uint64_t cstride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t r = blockIdx.y; r < height; r += gridDim.y) {
        const u32x4* s = src + r * spitch16;
        u32x4* d = dst + r * dpitch16;
        for (uint64_t c = (uint64_t)blockIdx.x * kThreads + threadIdx.x; c < n8; c += cstride) {
            const u32x4 a = s[2 * c], b = s[2 * c + 1];
            u32x4 o;
            o.x = cvt_narrow<F16>(a.x) | (cvt_narrow<F16>(a.y) << 16);
            o.y = cvt_narrow<F16>(a.z) | (cvt_narrow<F16>(a.w) << 16);
            o.z = cvt_narrow<F16>(b.x) | (cvt_narrow<F16>(b.y) << 16);
            o.w = cvt_narrow<F16>(b.z) | (cvt_narrow<F16>(b.w) << 16);
            d[c] = o;
        }
    }
}

template <bool F16>
__global__ __launch_bounds__(kThreads) void win_hip_widen2d8(const u32x4* __restrict__ src,
                                                             u32x4* __restrict__ dst,
                                                             uint64_t spitch16, uint64_t dpitch16,
                                                             uint64_t n8, uint64_t height) {
    const uint64_t cstride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t r = blockIdx.y; r < height; r += gridDim.y) {
        const u32x4* s = src + r * spitch16;
        u32x4* d = dst + r * dpitch16;
        for (uint64_t c = (uint64_t)blockIdx.x * kThreads + threadIdx.x; c < n8; c += cstride) {
            const u32x4 v = s[c];
            u32x4 a, b;
            a.x = cvt_widen<F16>(v.x & 0xffffu); a.y = cvt_widen<F16>(v.x >> 16);
            a.z = cvt_widen<F16>(v.y & 0xffffu); a.w = cvt_widen<F16>(v.y >> 16);
            b.x = cvt_widen<F16>(v.z & 0xffffu); b.y = cvt_widen<F16>(v.z >> 16);
            b.z = cvt_widen<F16>(v.w & 0xffffu); b.w = cvt_widen<F16>(v.w >> 16);
            d[2 * c] = a;
            d[2 * c + 1] = b;
        }
    }
}

template <bool NARROW, bool F16>
__global__ __launch_bounds__(kThreads) void win_hip_cvt2d1(const unsigned char* __restrict__ src,
                                                           unsigned char* __restrict__ dst,
                                                           uint64_t spitch, uint64_t dpitch,
                                                           uint64_t n, uint64_t height) {
    const uint64_t cstride = (uint64_t)gridDim.x * kThreads;
    for (uint64_t r = blockIdx.y; r < height; r += gridDim.y) {
        const unsigned char* s = src + r * spitch;
        unsigned char* d = dst + r * dpitch;
        for (uint64_t c = (uint64_t)blockIdx.x * kThreads + threadIdx.x; c < n; c += cstride) {
            if (NARROW) ((uint16_t*)d)[c] = (uint16_t)cvt_narrow<F16>(((const unsigned*)s)[c]);
            else        ((unsigned*)d)[c] = cvt_widen<F16>(((const uint16_t*)s)[c]);
        }
    }
}

inline unsigned blocks_for(uint64_t n, uint64_t per_block, uint64_t cap = kMaxBlocks) {
    uint64_t b = (n + per_block - 1) / per_block;
    if (b < 1) b = 1;
    if (b > cap) b = cap;
    return (unsigned)b;
}

inline bool aligned16(uint64_t v) { return (v & 15u) == 0; }

inline int launched() { return (int)hipGetLastError(); }

inline void clear_sticky() { (void)hipGetLastError(); }

template <bool NARROW, bool F16>
void launch_cvt2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch, uint64_t n,
                  uint64_t height, hipStream_t s) {
    const unsigned by = (unsigned)(height < 65535 ? height : 65535);
    if (n % 8 == 0 &&
        aligned16((uint64_t)(uintptr_t)dst | (uint64_t)(uintptr_t)src | dpitch | spitch)) {
        const uint64_t n8 = n / 8;
        const dim3 grid(blocks_for(n8, kThreads), by);
        if (NARROW)
            hipLaunchKernelGGL(win_hip_narrow2d8<F16>, grid, dim3(kThreads), 0, s,
                               (const u32x4*)src, (u32x4*)dst, spitch / 16, dpitch / 16, n8,
                               height);
        else
            hipLaunchKernelGGL(win_hip_widen2d8<F16>, grid, dim3(kThreads), 0, s,
                               (const u32x4*)src, (u32x4*)dst, spitch / 16, dpitch / 16, n8,
                               height);
    } else {
        hipLaunchKernelGGL((win_hip_cvt2d1<NARROW, F16>), dim3(blocks_for(n, kThreads), by),
                           dim3(kThreads), 0, s, (const unsigned char*)src, (unsigned char*)dst,
                           spitch, dpitch, n, height);
    }
}

}  // namespace

extern "C" int rad_win_hip_copy(void* dst, const void* src, uint64_t bytes, void* stream,
                                bool link) {
    if (bytes == 0) return 0;
    clear_sticky();
    const hipStream_t s = (hipStream_t)stream;
    if (aligned16((uint64_t)(uintptr_t)dst | (uint64_t)(uintptr_t)src | bytes)) {
        const uint64_t n = bytes / 16;
        if (link)
            hipLaunchKernelGGL(win_hip_copy_link, dim3(1), dim3(kLinkThreads), 0, s,
                               (const u32x4*)src, (u32x4*)dst, n);
        else
            hipLaunchKernelGGL(win_hip_copy16, dim3(blocks_for(n, 4 * kThreads)), dim3(kThreads),
                               0, s, (const u32x4*)src, (u32x4*)dst, n);
    } else {
        const uint64_t cap = link ? kLinkByteBlocks : kMaxBlocks;
        hipLaunchKernelGGL(win_hip_copy1, dim3(blocks_for(bytes, 4 * kThreads, cap)),
                           dim3(kThreads), 0, s, (const unsigned char*)src, (unsigned char*)dst,
                           bytes);
    }
    return launched();
}

extern "C" int rad_win_hip_copy2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch,
                                  uint64_t width, uint64_t height, void* stream) {
    if (width == 0 || height == 0) return 0;
    clear_sticky();
    const hipStream_t s = (hipStream_t)stream;
    const unsigned by = (unsigned)(height < 65535 ? height : 65535);
    if (aligned16((uint64_t)(uintptr_t)dst | (uint64_t)(uintptr_t)src | dpitch | spitch | width)) {
        const uint64_t w16 = width / 16;
        const unsigned bx = blocks_for(w16, kThreads);
        hipLaunchKernelGGL(win_hip_copy2d16, dim3(bx, by), dim3(kThreads), 0, s,
                           (const u32x4*)src, (u32x4*)dst, spitch / 16, dpitch / 16, w16, height);
    } else {
        hipLaunchKernelGGL(win_hip_copy2d1, dim3(blocks_for(width, kThreads), by), dim3(kThreads),
                           0, s, (const unsigned char*)src, (unsigned char*)dst, spitch, dpitch,
                           width, height);
    }
    return launched();
}

extern "C" int rad_win_hip_fill(void* dst, int value, uint64_t bytes, void* stream) {
    if (bytes == 0) return 0;
    clear_sticky();
    const hipStream_t s = (hipStream_t)stream;
    const unsigned char b = (unsigned char)value;
    if (aligned16((uint64_t)(uintptr_t)dst | bytes)) {
        const unsigned v = 0x01010101u * b;
        const uint64_t n = bytes / 16;
        hipLaunchKernelGGL(win_hip_fill16, dim3(blocks_for(n, 4 * kThreads)), dim3(kThreads), 0, s,
                           (u32x4*)dst, v, n);
    } else {
        hipLaunchKernelGGL(win_hip_fill1, dim3(blocks_for(bytes, 4 * kThreads)), dim3(kThreads), 0,
                           s, (unsigned char*)dst, b, bytes);
    }
    return launched();
}

extern "C" int rad_win_hip_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src,
                                 uint64_t spitch, int src_dtype, uint64_t n, uint64_t height,
                                 void* stream) {
    if (n == 0 || height == 0) return 0;
    clear_sticky();
    const hipStream_t s = (hipStream_t)stream;
    const bool narrow = src_dtype == RAD_F32;
    const bool f16 = (narrow ? dst_dtype : src_dtype) == RAD_F16;
    if (narrow && f16) launch_cvt2d<true, true>(dst, dpitch, src, spitch, n, height, s);
    else if (narrow)   launch_cvt2d<true, false>(dst, dpitch, src, spitch, n, height, s);
    else if (f16)      launch_cvt2d<false, true>(dst, dpitch, src, spitch, n, height, s);
    else               launch_cvt2d<false, false>(dst, dpitch, src, spitch, n, height, s);
    return launched();
}

extern "C" int rad_win_hip_ranges(void* dst, const void* src, uint64_t prefix,
                                  const RadCopyRange* ranges, int n, void* stream) {
    const uint64_t n16 = prefix / 16;
    const unsigned pb = n16 ? blocks_for(n16, 4 * kThreads) : 0;
    if (pb == 0 && n == 0) return 0;
    clear_sticky();
    hipLaunchKernelGGL(win_hip_copy_ranges, dim3(pb + (unsigned)n), dim3(kThreads), 0,
                       (hipStream_t)stream, (const u32x4*)src, (u32x4*)dst, n16, pb, ranges);
    return launched();
}
