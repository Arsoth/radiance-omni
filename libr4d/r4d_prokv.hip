/* r4d_prokv.hip -- OMNI-ONLY RDNA4 (gfx1201) HIP kernels for Gemma-4 global-layer
 * lossless <bos> sink tokens + PRO-KV (arXiv:2612.19709, mu_K = mu_V * w_kn + V-centering).
 *
 * Implements:
 *   - gemma4_prokv_update    (freezes per-sequence mu_V and mu_K = mu_V * w_kn on chunk 1)
 *   - gemma4_prokv_qnr_store (fused QKV norm + RoPE + <bos> sink capture + PRO-KV centering
 *                             + paged KV store for bf16, i8, i4r, i6r, i6-4r at HD=512)
 *   - attn_paged_prokv       (scalar split-KV decode/verify + WMMA prefill, h512 gqa 1/2/4/8/16)
 *   - attn_paged_prokv_tree  (scalar split-KV tree verify with spec_parent, h512 gqa 1/2/4/8/16)
 */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_kv_i4r.h"
#include "r4d_launch.h"
#include "r4d_plugin.h"
#include "rad_builder.h"
#include "rad_kv_i4r.h"
#include "rad_plugin.h"

#ifdef RAD_OMNI_ONLY

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_prokv.hip is written for wave32 (RDNA): build without -mwavefrontsize64"
#endif

namespace r4d_prokv {

constexpr int kWave     = 32;
constexpr int kThreads  = 256;
constexpr int kWaves    = kThreads / kWave;
constexpr int kWThreads = 512;
constexpr int kWWaves   = kWThreads / kWave;
constexpr int kWmmaMinQ = 64;
/* 256 partials = 2 full waves of 4 WGs/WGP on 32-WGP RDNA4 (eliminates 4+2 wave-tail cliff
 * on i8/i4r/i6r/i6-4r decode; bf16 still caps at 192 = 2 full waves of 3 WGs/WGP). */
constexpr int kPartBudget = 256;
constexpr int kTinfoMax   = 128;
constexpr int kMaxSplit   = 64;

/* Per-(slot, kv_head) byte layout in RAD_KV_LINEAR prokv_state [n_states, nkv, 7, HD] i32:
 *   [0 * HD .. 1 * HD)  float    mu_k[HD]
 *   [1 * HD .. 2 * HD)  float    mu_v[HD]
 *   [2 * HD .. 4 * HD)  uint16_t sink_k[4][HD]
 *   [4 * HD .. 6 * HD)  uint16_t sink_v[4][HD]
 *   [6 * HD .. 7 * HD)  int32_t  flags (word 0)
 */
__device__ __forceinline__ uint8_t* state_head_ptr(void* base, int slot, int kh, int nkv, int hd) {
    const size_t off = ((size_t)slot * (size_t)nkv + (size_t)kh) *
                       (size_t)RAD_PROKV_STATE_ROWS * (size_t)hd * sizeof(int32_t);
    return (uint8_t*)base + off;
}
__device__ __forceinline__ const uint8_t* state_head_cptr(const void* base, int slot, int kh,
                                                          int nkv, int hd) {
    const size_t off = ((size_t)slot * (size_t)nkv + (size_t)kh) *
                       (size_t)RAD_PROKV_STATE_ROWS * (size_t)hd * sizeof(int32_t);
    return (const uint8_t*)base + off;
}
__device__ __forceinline__ float*    pk_mu_k(uint8_t* h)             { return (float*)h; }
__device__ __forceinline__ float*    pk_mu_v(uint8_t* h, int hd)     { return (float*)(h + 4 * hd); }
__device__ __forceinline__ uint16_t* pk_sink_k(uint8_t* h, int hd, int j) { return (uint16_t*)(h + (8 + 2 * j) * hd); }
__device__ __forceinline__ uint16_t* pk_sink_v(uint8_t* h, int hd, int j) { return (uint16_t*)(h + (16 + 2 * j) * hd); }
__device__ __forceinline__ int32_t*  pk_flags(uint8_t* h, int hd)    { return (int32_t*)(h + 24 * hd); }

__device__ __forceinline__ const float*    pk_mu_kc(const uint8_t* h)             { return (const float*)h; }
__device__ __forceinline__ const float*    pk_mu_vc(const uint8_t* h, int hd)     { return (const float*)(h + 4 * hd); }
__device__ __forceinline__ const uint16_t* pk_sink_kc(const uint8_t* h, int hd, int j) { return (const uint16_t*)(h + (8 + 2 * j) * hd); }
__device__ __forceinline__ const uint16_t* pk_sink_vc(const uint8_t* h, int hd, int j) { return (const uint16_t*)(h + (16 + 2 * j) * hd); }
__device__ __forceinline__ const int32_t*  pk_flagsc(const uint8_t* h, int hd)    { return (const int32_t*)(h + 24 * hd); }

__device__ __forceinline__ int lane_id() { return (int)(threadIdx.x & 31u); }
__device__ __forceinline__ float shfl_xor(float v, int m) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute((lane_id() ^ m) << 2, __float_as_int(v)));
}
__device__ __forceinline__ int shfl_up(int v, int d) {
    const int l = lane_id();
    return __builtin_amdgcn_ds_bpermute((l >= d ? l - d : l) << 2, v);
}
__device__ __forceinline__ float readlane(float v, int l) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l));
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v = __builtin_fmaxf(v, shfl_xor(v, d));
    return v;
}
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v += shfl_xor(v, d);
    return v;
}
__device__ __forceinline__ float ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}
/* Fast 7-instruction hardware Cody-Waite + v_sin_f32/v_cos_f32 (vs ~250-insn ocml_sincos_f32).
 * k2PiHi (8-bit mantissa) and k2PiMid (9-bit mantissa) keep q * k2PiHi exact and FMA-fused
 * range reduction accurate to < 2e-6 rad for positions up to ~411K at freq 0. */
__device__ __forceinline__ void fast_sincos_rad(float ang, float& sn, float& cs) {
#if defined(__GFX12__) || defined(__AMDGCN__)
    constexpr float kInv2Pi = 0.15915494309189535f;
    constexpr float k2PiHi  = 6.28125f;
    constexpr float k2PiMid = 0.001934051513671875f;
    constexpr float k2PiLo  = 1.2556659146019258e-6f;
    const float q = rintf(ang * kInv2Pi);
    float r = __builtin_fmaf(-q, k2PiHi, ang);
    r = __builtin_fmaf(-q, k2PiMid, r);
    r = __builtin_fmaf(-q, k2PiLo, r);
    const float turns = r * kInv2Pi;
    sn = __builtin_amdgcn_sinf(turns);
    cs = __builtin_amdgcn_cosf(turns);
#else
    sincosf(ang, &sn, &cs);
#endif
}
__device__ __forceinline__ void wave_lds_fence() {
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif defined(__AMDGCN__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}
__device__ __forceinline__ uint32_t pack_f16_lo(uint32_t ua, uint32_t ub) {
#if defined(__AMDGCN__)
    return __builtin_amdgcn_perm(ub, ua, 0x05040100u);
#else
    return (ua & 0xffffu) | ((ub & 0xffffu) << 16);
#endif
}
__device__ __forceinline__ uint32_t pack_f16_hi(uint32_t ua, uint32_t ub) {
#if defined(__AMDGCN__)
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
    return (ua >> 16) | (ub & 0xffff0000u);
#endif
}
/* Prevent LLVM LICM from hoisting 16 unpacked 0x80000000 sign masks out of the WMMA kt loop
 * (which otherwise causes 16 VGPR spills at amdgpu_waves_per_eu(8)). */
template <int VPL>
__device__ __forceinline__ void flip_nohoist(float* v, int e0) {
#if defined(__AMDGCN__)
    asm volatile("" : "+v"(e0));
#endif
    uint32_t bits = r4d_i4r::sign_bits(e0, VPL);
#if defined(__AMDGCN__)
    asm volatile("" : "+v"(bits));
#endif
#pragma unroll
    for (int j = 0; j < VPL; ++j)
        v[j] = __uint_as_float(__float_as_uint(v[j]) ^ (((bits >> j) & 1u) << 31));
}
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

__device__ __forceinline__ void bf16x4(uint2 w, float (&f)[4]) {
    f[0] = __uint_as_float(w.x << 16);
    f[1] = __uint_as_float(w.x & 0xffff0000u);
    f[2] = __uint_as_float(w.y << 16);
    f[3] = __uint_as_float(w.y & 0xffff0000u);
}
__device__ __forceinline__ void i8x4(unsigned w, float (&f)[4]) {
    f[0] = (float)(signed char)(w & 0xffu);
    f[1] = (float)(signed char)((w >> 8) & 0xffu);
    f[2] = (float)(signed char)((w >> 16) & 0xffu);
    f[3] = (float)(signed char)((w >> 24) & 0xffu);
}
__device__ __forceinline__ unsigned bf16_rtne(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
    return bf16_rtne(a) | (bf16_rtne(b) << 16);
}
__device__ __forceinline__ float f16_at(const unsigned char* p) {
    return (float)__builtin_bit_cast(_Float16, *(const unsigned short*)p);
}
__device__ __forceinline__ unsigned f16_bits(float f) {
    if (f == f) f = __builtin_fminf(__builtin_fmaxf(f, -65504.0f), 65504.0f);
    return (unsigned)__builtin_bit_cast(unsigned short, (_Float16)f);
}
__device__ __forceinline__ unsigned f16x2_exact(float a, float b) {
#if defined(__GFX12__)
    return __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(a, b));
#else
    return f16_bits(a) | (f16_bits(b) << 16);
#endif
}

template <int I> struct Ic { static constexpr int value = I; };
template <int I, int N> struct StaticFor {
    template <typename F> __device__ __forceinline__ static void run(F& f) {
        if constexpr (I < N) {
            f(Ic<I>{});
            StaticFor<I + 1, N>::run(f);
        }
    }
};

template <int HD>
__device__ __forceinline__ float block_sum_f32(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < (uint32_t)(HD / kWave); ++w) s += lds[w];
    return s;
}

template <int HD>
__device__ __forceinline__ float block_max_f32(float v, float* lds) {
    v = r4d_wave_max(v);
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float m = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < (uint32_t)(HD / kWave); ++w) m = fmaxf(m, lds[w]);
    return m;
}

/* Binary search cu_seqlens [n_seq + 1] for token index m. */
__device__ __forceinline__ int find_seq_bs(const int32_t* __restrict__ cu, int n_seq, int m) {
    int lo = 0, hi = n_seq - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (m < cu[mid + 1]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

/* ================================================================== 1. gemma4_prokv_update */
template <int HD>
__global__ __launch_bounds__(HD)
void prokv_update_kernel(const uint16_t* __restrict__ k, const void* __restrict__ kw,
                         const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
                         const int32_t* __restrict__ sidx, int32_t* __restrict__ st,
                         int n_seq, int nkv, int n_states, int sidx_rs, uint32_t k_ld,
                         int m_rows, float eps, float wadd, int n_sink, int prokv, int wf32) {
    __shared__ float lds[HD / kWave];
    const int idx = (int)blockIdx.x;
    const int s = idx / nkv, kh = idx % nkv;
    const int t = (int)threadIdx.x;
    if (s >= n_seq) return;
    const int slot = sidx[s * sidx_rs];
    if (slot < 0 || slot >= n_states) return;

    uint8_t* hp = state_head_ptr(st, slot, kh, nkv, HD);
    int32_t* fl = pk_flags(hp, HD);
    const int r0 = cu[s];
    const int r1 = imin(cu[s + 1], m_rows);
    if (r0 < 0 || r0 >= m_rows || r0 >= r1) return;
    /* Fail closed: only compute/reset PRO-KV state on a fresh chunk starting at pos 0.
     * Subsequent chunks and prefix-resumed suffixes keep frozen state (or remain inactive). */
    if (pos[r0] != 0) return;

    if (!prokv) {
        if (t == 0) *fl = RAD_PROKV_F_FROZEN;
        return;
    }

    float acc = 0.0f;
    int cnt = 0;
    for (int r = r0; r < r1; ++r) {
        if (pos[r] < n_sink) continue;
        const float x = bf16_to_f32(k[(size_t)r * k_ld + (size_t)kh * HD + t]);
        const float ss = block_sum_f32<HD>(x * x, lds);
        __syncthreads();
        const float sv = rsqrtf(ss / (float)HD + eps);
        const float vn = bf16_to_f32(f32_to_bf16(x * sv));
        acc += vn;
        ++cnt;
    }

    float* muk = pk_mu_k(hp);
    float* muv = pk_mu_v(hp, HD);
    if (cnt > 0) {
        const float mv = acc / (float)cnt;
        const float wk = (wf32 ? ((const float*)kw)[t] : bf16_to_f32(((const uint16_t*)kw)[t])) + wadd;
        muv[t] = mv;
        muk[t] = mv * wk;
        __threadfence_block();
        __syncthreads();
        if (t == 0) *fl = (RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE);
    } else {
        muv[t] = 0.0f;
        muk[t] = 0.0f;
        __threadfence_block();
        __syncthreads();
        if (t == 0) *fl = RAD_PROKV_F_FROZEN;
    }
}

/* ================================================================== 2. gemma4_prokv_qnr_store */
template <int HD, int KV_MODE>
__global__ __launch_bounds__(HD)
void prokv_qnr_store_kernel(uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                            uint16_t* __restrict__ v, const int32_t* __restrict__ pos,
                            const void* __restrict__ qw, const void* __restrict__ kw,
                            const int32_t* __restrict__ slot_map, void* __restrict__ kvc,
                            const int32_t* __restrict__ cu, const int32_t* __restrict__ seqused,
                            const int32_t* __restrict__ sidx, int32_t* __restrict__ st,
                            int nq, int nkv, int n_seq, int n_states, int sidx_rs,
                            uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, int m_rows,
                            uint32_t block_size, uint32_t n_blocks,
                            float eps, float wadd, uint32_t rot_l, uint32_t nfreq, int den,
                            float theta, float rscale, int wf32, int n_sink, int prokv,
                            float wht_norm, int rot_mask) {
    constexpr int VPL = HD / 32;
    constexpr int K_BITS = (KV_MODE == 4 || KV_MODE == 5) ? 6 : (KV_MODE == 3 ? 4 : 0);
    constexpr int V_BITS = (KV_MODE == 4) ? 6 : ((KV_MODE == 3 || KV_MODE == 5) ? 4 : 0);
    constexpr size_t ROW_BYTES =
        KV_MODE == 5 ? ((size_t)HD * 5 / 4 + 4)
      : KV_MODE == 4 ? ((size_t)HD * 3 / 2 + 4)
      : KV_MODE == 3 ? ((size_t)HD + 4)
      : KV_MODE == 2 ? ((size_t)2 * HD + 4)
                     : ((size_t)2 * HD * 2);

    __shared__ float lds[HD / kWave];
    __shared__ float sk_f[HD];
    __shared__ float sv_f[HD];
    __shared__ float s_tmp[HD];

    const uint32_t heads = (uint32_t)(nq + nkv);
    const uint32_t m = blockIdx.x / heads;
    const uint32_t hh = blockIdx.x % heads;
    const uint32_t t = threadIdx.x;
    if ((int)m >= m_rows) return;

    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const uint32_t half = rot_l / 2;

    if ((int)hh < nq) {
        uint16_t* __restrict__ x = q + (size_t)m * q_ld + (size_t)hh * HD;
        const float xv = bf16_to_f32(x[t]);
        const float ss = block_sum_f32<HD>(xv * xv, lds);
        const float sc = rsqrtf(ss / (float)HD + eps);
        const float g = (wf32 ? ((const float*)qw)[t] : bf16_to_f32(((const uint16_t*)qw)[t])) + wadd;
        s_tmp[t] = bf16_to_f32(f32_to_bf16(xv * sc * g));
        __syncthreads();
        if (t < half) {
            float inv = (t < nfreq) ? (1.0f / powf(theta, (float)(2 * t) / (float)den)) : 0.0f;
            float c, s;
            fast_sincos_rad(p0 * inv, s, c);
            const float x0 = s_tmp[t], x1 = s_tmp[t + half];
            x[t]        = f32_to_bf16(x0 * c - x1 * s);
            x[t + half] = f32_to_bf16(x0 * s + x1 * c);
        } else if (t >= rot_l) {
            x[t] = f32_to_bf16(s_tmp[t]);
        }
        return;
    }

    const int h = (int)hh - nq;
    uint16_t* __restrict__ xk = k + (size_t)m * k_ld + (size_t)h * HD;
    uint16_t* __restrict__ xv_out = v + (size_t)m * v_ld + (size_t)h * HD;
    const float xraw = bf16_to_f32(xk[t]);
    const float ss = block_sum_f32<HD>(xraw * xraw, lds);
    const float sc = rsqrtf(ss / (float)HD + eps);

    const uint16_t v_b16 = f32_to_bf16(xraw * sc);
    xv_out[t] = v_b16;
    const float v_norm = bf16_to_f32(v_b16);

    const float g = (wf32 ? ((const float*)kw)[t] : bf16_to_f32(((const uint16_t*)kw)[t])) + wadd;
    const uint16_t k_b16 = f32_to_bf16(xraw * sc * g);
    const float k_norm = bf16_to_f32(k_b16);
    s_tmp[t] = k_norm;
    __syncthreads();

    /* Uncentered rotated K (written back to k and used for sink / uncentered store).
     * Save (cos_t, sin_t) in registers so do_center reuses them with zero duplicate powf/sincos. */
    float cos_t = 1.0f, sin_t = 0.0f;
    if (t < half) {
        const float inv = (t < nfreq) ? (1.0f / powf(theta, (float)(2 * t) / (float)den)) : 0.0f;
        fast_sincos_rad(p0 * inv, sin_t, cos_t);
        const float x0 = s_tmp[t], x1 = s_tmp[t + half];
        const uint16_t y0 = f32_to_bf16(x0 * cos_t - x1 * sin_t);
        const uint16_t y1 = f32_to_bf16(x0 * sin_t + x1 * cos_t);
        xk[t]        = y0;
        xk[t + half] = y1;
        sk_f[t]        = bf16_to_f32(y0);
        sk_f[t + half] = bf16_to_f32(y1);
    } else if (t >= rot_l) {
        xk[t]   = k_b16;
        sk_f[t] = k_norm;
    }
    sv_f[t] = v_norm;
    __syncthreads();

    const int32_t sl = slot_map[m];
    const bool put = (sl >= 0 && (uint32_t)sl / block_size < n_blocks);
    const int seq = find_seq_bs(cu, n_seq, (int)m);
    const int qlen = cu[seq + 1] - cu[seq];
    const int rel = (int)m - cu[seq];
    const int kv_pos = seqused[seq] - qlen + rel;
    const int st_slot = sidx[seq * sidx_rs];
    uint8_t* hp = (st_slot >= 0 && st_slot < n_states)
                      ? state_head_ptr(st, st_slot, h, nkv, HD)
                      : nullptr;
    const int32_t flags = hp ? __atomic_load_n(pk_flags(hp, HD), __ATOMIC_RELAXED) : 0;
    /* Never capture unaccepted speculative draft branches (tbase > 0 && rel > 0) or
     * masked-out tokens (slot_mapping < 0) into the lossless <bos> sink slots. */
    const bool sink_safe = put && ((kv_pos - rel == 0) || (rel == 0));
    const bool do_sink = (hp && sink_safe && n_sink > 0 && kv_pos >= 0 && kv_pos < n_sink);
    const bool do_center = (hp && prokv != 0 && !do_sink && (flags & RAD_PROKV_F_ACTIVE) != 0);

    if (do_sink) {
        pk_sink_k(hp, HD, kv_pos)[t] = f32_to_bf16(sk_f[t]);
        pk_sink_v(hp, HD, kv_pos)[t] = v_b16;
        __threadfence_block();
        __syncthreads();
        if (t == 0) atomicOr((int*)pk_flags(hp, HD), 1 << (4 + kv_pos));
    } else if (do_center) {
        const float* muk = pk_mu_k(hp);
        const float* muv = pk_mu_v(hp, HD);
        s_tmp[t] = k_norm - muk[t];
        sv_f[t]  = v_norm - muv[t];
        __syncthreads();
        if (t < half) {
            const float x0 = s_tmp[t], x1 = s_tmp[t + half];
            sk_f[t]        = x0 * cos_t - x1 * sin_t;
            sk_f[t + half] = x0 * sin_t + x1 * cos_t;
        } else if (t >= rot_l) {
            sk_f[t] = s_tmp[t];
        }
        __syncthreads();
    }

    if (!put) return;
    const size_t blk = (size_t)((uint32_t)sl / block_size);
    const size_t off = (size_t)((uint32_t)sl % block_size);
    uint8_t* r0 = (uint8_t*)kvc + ((blk * (size_t)nkv + (size_t)h) * (size_t)block_size + off) * ROW_BYTES;

    if constexpr (KV_MODE == 0) {
        uint16_t* dst = (uint16_t*)r0;
        dst[t]      = f32_to_bf16(sk_f[t]);
        dst[HD + t] = f32_to_bf16(sv_f[t]);
    } else if constexpr (KV_MODE == 2) {
        const float amk = block_max_f32<HD>(fabsf(sk_f[t]), lds);
        __syncthreads();
        const float amv = block_max_f32<HD>(fabsf(sv_f[t]), lds);
        const _Float16 h16k = (_Float16)fminf(amk / 127.0f, 515.0f);
        const _Float16 h16v = (_Float16)fminf(amv / 127.0f, 515.0f);
        const float sck = (float)h16k, scv = (float)h16v;
        const float rk = sck > 0.0f ? rintf(sk_f[t] / sck) : 0.0f;
        const float rv = scv > 0.0f ? rintf(sv_f[t] / scv) : 0.0f;
        ((int8_t*)r0)[t]      = (int8_t)fminf(fmaxf(rk, -127.0f), 127.0f);
        ((int8_t*)r0)[HD + t] = (int8_t)fminf(fmaxf(rv, -127.0f), 127.0f);
        if (t == 0) {
            *(uint16_t*)(r0 + 2 * HD)     = __builtin_bit_cast(uint16_t, h16k);
            *(uint16_t*)(r0 + 2 * HD + 2) = __builtin_bit_cast(uint16_t, h16v);
        }
    } else {
        const int lane = (int)(t & 31u), wave = (int)(t >> 5);
        if (wave == 0) {
            float xkv[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xkv[j] = sk_f[lane * VPL + j];
            r4d_i4r::store_head_kv<HD, K_BITS, K_BITS, V_BITS>(
                xkv, lane, 0, wht_norm, rot_mask & 1, r0, nullptr);
        } else if (wave == 1) {
            float xkv[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xkv[j] = sv_f[lane * VPL + j];
            r4d_i4r::store_head_kv<HD, V_BITS, K_BITS, V_BITS>(
                xkv, lane, 1, wht_norm, (rot_mask >> 1) & 1, r0, nullptr);
        }
    }
}

/* ================================================================== 3. attn_paged_prokv[_tree] */
/* Fast packed f16x2 midrise decode of 4 contiguous i4r (BITS=4) or i6r (BITS=6) elements
 * (code + 0.5 exact in f16) for RDNA4 v_dot2_f32_f16 (fdot2) & V accumulation. */
typedef _Float16 p_h2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fdot2_f16(p_h2 a, p_h2 b, float acc) {
#if defined(__GFX12__) || defined(__AMDGCN__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return __builtin_fmaf((float)a[0], (float)b[0], __builtin_fmaf((float)a[1], (float)b[1], acc));
#endif
}

template <int HD, int BITS>
__device__ __forceinline__ void lds4_kvr_h2(const unsigned char* row, int half, int c, int lane,
                                            p_h2 (&out)[2]) {
    const int lo_byte = half * (HD / 2) + c * 64 + lane * 2;
    const uint32_t lo_w = *(const uint32_t*)(row + (lo_byte & ~3));
    const uint32_t lo16 = (lo_byte & 2) ? (lo_w >> 16) : (lo_w & 0xffffu);
    uint32_t ev, od;
    p_h2 bias;
    if constexpr (BITS == 6) {
        const uint32_t hb = *(const uint32_t*)(row + HD + half * (HD / 4) +
                                               4 * (c * 8 + (lane >> 2)));
        const uint32_t hq = hb >> (((lane & 1) << 4) | ((lane & 2) << 1));
        ev = ((lo16 & 0x0F0Fu) | ((hq << 4) & 0x3030u)) ^ 0x2020u;
        od = (((lo16 >> 4) & 0x0F0Fu) | ((hq << 2) & 0x3030u)) ^ 0x2020u;
        bias = { (_Float16)544.0f, (_Float16)544.0f };
    } else {
        const uint32_t u = lo16 ^ 0x8888u;
        ev = u & 0x0F0Fu;
        od = (u >> 4) & 0x0F0Fu;
        bias = { (_Float16)520.0f, (_Float16)520.0f };
    }
#if defined(__AMDGCN__)
    const uint32_t x0 = (__builtin_amdgcn_perm(od, ev, 0x0c040c00u) << 1) | 0x60016001u;
    const uint32_t x1 = (__builtin_amdgcn_perm(od, ev, 0x0c050c01u) << 1) | 0x60016001u;
#else
    const uint32_t x0 = (((ev & 0xffu) | ((od & 0xffu) << 16)) << 1) | 0x60016001u;
    const uint32_t x1 = ((((ev >> 8) & 0xffu) | (((od >> 8) & 0xffu) << 16)) << 1) | 0x60016001u;
#endif
    out[0] = __builtin_bit_cast(p_h2, x0) - bias;
    out[1] = __builtin_bit_cast(p_h2, x1) - bias;
}

/* 64-point FWHT across 32 lanes (2 elements/lane: p0 = 2*lane, p1 = 2*lane + 1) in 10 shuffles. */
__device__ __forceinline__ void fwht64_pair(float& a, float& b, int lane) {
    {
        const float u = a, v = b;
        a = u + v;
        b = u - v;
    }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float pa = shfl_xor(a, d);
        const float pb = shfl_xor(b, d);
        const bool hi = (lane & d) != 0;
        a = hi ? (pa - a) : (a + pa);
        b = hi ? (pb - b) : (b + pb);
    }
}

template <int HD, int BITS, bool ADD_HALF = true>
__device__ __forceinline__ void lds4_kvr(const unsigned char* row, int half, int c, int lane,
                                         float (&f)[4]) {
    const int lo_byte = half * (HD / 2) + c * 64 + lane * 2;
    const uint32_t lo_w = *(const uint32_t*)(row + (lo_byte & ~3));
    const uint32_t lo16 = (lo_byte & 2) ? (lo_w >> 16) : (lo_w & 0xffffu);
    if constexpr (BITS == 6) {
        const uint32_t hb = *(const uint32_t*)(row + HD + half * (HD / 4) +
                                               4 * (c * 8 + (lane >> 2)));
        const uint32_t hq = hb >> (((lane & 1) << 4) | ((lane & 2) << 1));
        constexpr int kHiOff[4] = { 0, 2, 8, 10 };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int hi_s = ((int)(hq << (30 - kHiOff[e]))) >> 30;
            const uint32_t lo_u = (lo16 >> (4 * e)) & 15u;
            const int code = (int)(((uint32_t)hi_s << 4) | lo_u);
            f[e] = ADD_HALF ? ((float)code + 0.5f) : (float)code;
        }
    } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int code = ((int)(lo16 << (28 - 4 * e))) >> 28;
            f[e] = ADD_HALF ? ((float)code + 0.5f) : (float)code;
        }
    }
}

template <int HD, int K_BITS, int V_BITS>
__device__ __forceinline__ float kvr_scale(const unsigned char* row, int half) {
    constexpr int SOFF = HD * (K_BITS + V_BITS) / 8;
    const uint32_t pair = *(const uint32_t*)(row + SOFF);
    const uint16_t h16 = (uint16_t)(half ? (pair >> 16) : (pair & 0xffffu));
    return (float)__builtin_bit_cast(_Float16, h16);
}

template <int H, int N>
__device__ __forceinline__ void reduce_scatter(float (&v)[N], int lane) {
    if constexpr (H >= 1) {
        const bool up = (lane & H) != 0;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float lo = v[i], hi = v[i + H];
            const float keep = up ? hi : lo;
            const float send = up ? lo : hi;
            v[i] = keep + shfl_xor(send, H);
        }
        reduce_scatter<H / 2, N>(v, lane);
    }
}

template <int BQ, int NT = kThreads>
__device__ void find_tile(const int* cu, int n_seq, int tile, int* s_scan, int* s_res, int& s_out,
                          int& lt_out) {
    constexpr int NW = NT / 32;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if (tid == 0) { s_res[0] = -1; s_res[1] = 0; }
    __syncthreads();
    int base = 0;
    for (int c0 = 0; c0 < n_seq; c0 += NT) {
        const int s = c0 + tid;
        int nt = 0;
        if (s < n_seq) {
            const int ql = cu[s + 1] - cu[s];
            nt = ql > 0 ? (ql + BQ - 1) / BQ : 0;
        }
        int x = nt;
        for (int d = 1; d < 32; d <<= 1) {
            const int y = shfl_up(x, d);
            if (lane >= d) x += y;
        }
        if (lane == 31) s_scan[wave] = x;
        __syncthreads();
        int before = 0, total = 0;
        for (int w = 0; w < NW; ++w) {
            const int v = s_scan[w];
            before += (w < wave) ? v : 0;
            total += v;
        }
        const int incl = base + before + x;
        if (nt > 0 && tile >= incl - nt && tile < incl) { s_res[0] = s; s_res[1] = tile - (incl - nt); }
        base += total;
        __syncthreads();
        if (s_res[0] >= 0 || base > tile) break;
    }
    s_out = s_res[0];
    lt_out = s_res[1];
}

struct ProkvAttnArgs {
    const uint16_t*      q;      long long q_rs, q_hs;
    const unsigned char* kv;     long long kv_sb, kv_sh;
    const int*           bt;     long long bt_rs;
    const int*           seqused;
    const int*           cu;
    const float*         kdes;
    const float*         vdes;
    uint16_t*            out;    long long o_rs, o_hs;
    float*               part;
    int*                 tinfo;
    const int*           tpar;
    const int*           sidx;   int sidx_rs;
    const int32_t*       st;     int n_states;
    float qscale;
    float theta;
    float rscale;
    int   nfreq, den;
    int   n_sink, prokv;
    int   max_blocks, n_seq, q_len, tps, kv_heads, causal, window, n_split;
    int   rot_mask;
    float wht_norm;
};

/* Scalar + Split-KV body for HD=512 (R=16, BK=16, RW=2, NC=4, EL=4).
 * Optimizations vs v3.3.0:
 *   1. Pre-loop lossless sink pass (k0==0 only): deletes 16 KiB s_sink_k/v LDS and removes all
 *      per-key is_sink_j branches & 128 dead ds_load_b128s from the unrolled main kt loop.
 *   2. Union s_muk[512] with s_kv (prologue-only) -> LDS drops 31 KiB -> ~13.4 KiB for i6-4r.
 *   3. Distribute 64 RoPE frequency pairs across all 32 lanes (2 pairs/lane, LDS invf/cstep/sstep)
 *      -> saves 28 VGPRs (drops from 219-248 -> <=192, restoring full 4 WG/WGP occupancy!).
 *   4. Replace ~250-insn ocml sincosf with 7-insn fast_sincos_rad + precomputed s_tdepth[64] and
 *      separate Delta_s from the K-decode loop -> cuts code size ~4x so inner loop fits L1 I$. */
template <int GQA, int KV8, bool TREE>
__device__ __forceinline__ void prokv_attn_scalar_body(ProkvAttnArgs A) {
    constexpr int HD = 512;
    constexpr int R = 16, BK = 16, RW = R / kWaves, BQ = R / GQA;
    constexpr int EL = 4, NC = HD / (32 * EL);
    constexpr int ESZ = KV8 ? 1 : 2;
    constexpr int KVR_K_BITS = (KV8 == 4 || KV8 == 5) ? 6 : (KV8 == 3 ? 4 : 0);
    constexpr int KVR_V_BITS = (KV8 == 4) ? 6 : ((KV8 == 3 || KV8 == 5) ? 4 : 0);
    constexpr int TAIL = KV8 >= 2 ? 4 : 0;
    constexpr int KEY_BYTES = KV8 == 5 ? (HD * 5 / 4 + 4)
                            : KV8 == 4 ? (HD * 3 / 2 + 4)
                            : KV8 == 3 ? (HD + 4)
                                       : (2 * HD * ESZ + TAIL);
    constexpr int TILE_U4 = BK * KEY_BYTES / 16;
    constexpr int NPT = (TILE_U4 + kThreads - 1) / kThreads;
    constexpr int BLK_U4 = 16 * KEY_BYTES / 16;

    __shared__ alignas(16) union {
        uint4 kv[NPT * kThreads];
        float muk[HD];
    } u_skv;
    __shared__ float s_invf[64];
    __shared__ float s_cstep[64];
    __shared__ float s_sstep[64];
    __shared__ int s_scan[kWaves];
    __shared__ int s_res[2];
    __shared__ int s_tpar[TREE ? 64 : 1];
    __shared__ int s_tdepth[TREE ? 64 : 1];

    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int tile = (int)blockIdx.x, kh = (int)blockIdx.y, z = (int)blockIdx.z;

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
    } else {
        s = tile / A.tps;
        lt = tile - s * A.tps;
        if (s >= A.n_seq) s = -1;
    }
    int qlen = 0, tokb = 0, ctx = 0;
    if (s >= 0) {
        if (A.cu) { tokb = A.cu[s]; qlen = A.cu[s + 1] - tokb; }
        else      { tokb = s * A.q_len; qlen = A.q_len; }
        ctx = A.seqused[s];
    }
    const int pfirst = lt * BQ;
    const int npos = s >= 0 ? imax(0, imin(BQ, qlen - pfirst)) : 0;
    if (A.n_split > 1 && kh == 0 && z == 0 && tid == 0) {
        A.tinfo[3 * tile + 0] = tokb + pfirst;
        A.tinfo[3 * tile + 1] = npos;
        A.tinfo[3 * tile + 2] = s;
    }
    if (npos <= 0) return;

    const int tok0 = tokb + pfirst;
    const int qbase = ctx - qlen + pfirst;
    const int plast = qbase + npos - 1;
    const int tbase = ctx - qlen;
    const int causal = A.causal, window = A.window;
    const int window_base = (TREE && A.tpar) ? tbase : qbase;

    if constexpr (TREE) {
        if (A.tpar) {
            const int nst = imin(qlen, 64);
            for (int r = tid; r < 64; r += kThreads)
                s_tpar[r] = (r < nst) ? A.tpar[tokb + r] : -2;
        }
    }

    const int st_slot = A.sidx[s * A.sidx_rs];
    const uint8_t* hp = (st_slot >= 0 && st_slot < A.n_states)
                            ? state_head_cptr(A.st, st_slot, kh, A.kv_heads, HD)
                            : nullptr;
    const int32_t flags = hp ? *pk_flagsc(hp, HD) : 0;
    const bool mu_act = (hp && A.prokv != 0 && (flags & RAD_PROKV_F_ACTIVE) != 0);
    const bool has_sink = (hp && A.n_sink > 0);
    const float div = A.rscale != 0.0f ? A.rscale : 1.0f;

    if (mu_act) {
        const float* muk_g = pk_mu_kc(hp);
        for (int d = tid; d < HD; d += kThreads) u_skv.muk[d] = muk_g[d];
        if (tid < 64) {
            if (tid < A.nfreq) {
                const float iv = (1.0f / powf(A.theta, (float)(2 * tid) / (float)A.den)) / div;
                float sn, cs;
                fast_sincos_rad(iv, sn, cs);
                s_invf[tid]  = iv;
                s_cstep[tid] = cs;
                s_sstep[tid] = sn;
            } else {
                s_invf[tid]  = 0.0f;
                s_cstep[tid] = 1.0f;
                s_sstep[tid] = 0.0f;
            }
        }
    }
    __syncthreads();

    if constexpr (TREE) {
        if (A.tpar && tid < 64) {
            int par = s_tpar[tid];
            if (par != -2) {
                int dep = 0;
                for (int at = tid; par >= 0 && par < at; ) {
                    ++dep;
                    at = par;
                    par = s_tpar[par];
                }
                s_tdepth[tid] = tbase + dep;
            } else {
                s_tdepth[tid] = tbase + tid;
            }
        }
        if (A.tpar) __syncthreads();
    }

    int hi = causal ? (plast + 1) : ctx;
    if (!causal && window > 0) hi = imin(hi, plast + window);
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo = window > 0 ? imax(0, window_base - window + 1) : 0;
    const int lo_a = lo & ~(BK - 1);
    const int nkt = hi > lo_a ? (hi - lo_a + BK - 1) / BK : 0;
    const int per = (nkt + A.n_split - 1) / A.n_split;
    const int kt_lo = imin(nkt, z * per), kt_hi = imin(nkt, kt_lo + per);

    const float kds = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;

    float qf[KV8 >= 3 ? 1 : RW][KV8 >= 3 ? 1 : NC][KV8 >= 3 ? 1 : EL];
    p_h2  qf_h2[KV8 >= 3 ? RW : 1][KV8 >= 3 ? NC : 1][KV8 >= 3 ? 2 : 1];
    float q_amax[KV8 >= 3 ? RW : 1] = {};
    float o[RW][NC][EL], m[RW], l[RW], l_cent[RW];
    /* All 32 lanes hold 2 frequency pairs each (64 pairs total -> 10 VGPRs vs 38 before!). */
    float A_rot[RW][2], B_rot[RW][2], C_unrot[RW];
    int pos[RW], wq[RW];
    uint64_t tm[RW];
    bool val[RW], tr[RW];

#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int r = wave * RW + i, p = r / GQA, g = r - p * GQA;
        val[i] = p < npos;
        pos[i] = qbase + p;
        m[i] = -__builtin_inff();
        l[i] = 0.0f;
        l_cent[i] = 0.0f;
        tm[i] = 0;
        wq[i] = pos[i];
        tr[i] = false;
        C_unrot[i] = 0.0f;
        A_rot[i][0] = 0.0f; A_rot[i][1] = 0.0f;
        B_rot[i][0] = 0.0f; B_rot[i][1] = 0.0f;

        if constexpr (TREE) {
            const int rel = pfirst + p;
            if (A.tpar && val[i] && rel < 64) {
                int pj = s_tpar[rel];
                if (pj != -2) {
                    uint64_t mk = 1ull << rel;
                    for (int at = rel; pj >= 0 && pj < at; ) {
                        mk |= 1ull << pj;
                        at = pj;
                        pj = s_tpar[pj];
                    }
                    tr[i] = true;
                    tm[i] = mk;
                    wq[i] = s_tdepth[rel];
                }
            }
        }
        const uint16_t* qp = A.q + (long long)(tok0 + (val[i] ? p : 0)) * A.q_rs +
                             (long long)(kh * GQA + g) * A.q_hs;
        float qtmp[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float f[4] = {};
            if (val[i]) bf16x4(*(const uint2*)(qp + c * 128 + lane * 4), f);
#pragma unroll
            for (int e = 0; e < 4; ++e) { qtmp[c][e] = f[e]; o[i][c][e] = 0.0f; }
        }
        /* Compute A_rot[i][0..1], B_rot[i][0..1] across all 32 lanes (2 pairs/lane) and C_unrot
         * in the UNROTATED model basis BEFORE WHT! */
        if (mu_act && val[i]) {
            float c_part = 0.0f;
            if (lane < 16) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int d0 = lane * 4 + e;
                    if (d0 >= A.nfreq) {
                        c_part = __builtin_fmaf(qtmp[0][e], u_skv.muk[d0], c_part);
                        c_part = __builtin_fmaf(qtmp[2][e], u_skv.muk[256 + d0], c_part);
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int d0 = lane * 4 + e;
                    c_part = __builtin_fmaf(qtmp[0][e], u_skv.muk[d0], c_part);
                    c_part = __builtin_fmaf(qtmp[2][e], u_skv.muk[256 + d0], c_part);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d1 = 128 + lane * 4 + e;
                const int d3 = 384 + lane * 4 + e;
                c_part = __builtin_fmaf(qtmp[1][e], u_skv.muk[d1], c_part);
                c_part = __builtin_fmaf(qtmp[3][e], u_skv.muk[d3], c_part);
            }
            C_unrot[i] = wave_sum(c_part) * A.qscale;

            const int sl2 = (lane >> 1) << 2;
            const int hi2 = lane & 1;
            const float q0_a = __int_as_float(__builtin_amdgcn_ds_bpermute(sl2, __float_as_int(qtmp[0][0])));
            const float q0_b = __int_as_float(__builtin_amdgcn_ds_bpermute(sl2, __float_as_int(qtmp[0][1])));
            const float q0_c = __int_as_float(__builtin_amdgcn_ds_bpermute(sl2, __float_as_int(qtmp[0][2])));
            const float q0_d = __int_as_float(__builtin_amdgcn_ds_bpermute(sl2, __float_as_int(qtmp[0][3])));
            const float q1_a = __int_as_float(__builtin_amdgcn_ds_bpermute(sl2, __float_as_int(qtmp[2][0])));
            const float q1_b = __int_as_float(__builtin_amdgcn_ds_bpermute(sl2, __float_as_int(qtmp[2][1])));
            const float q1_c = __int_as_float(__builtin_amdgcn_ds_bpermute(sl2, __float_as_int(qtmp[2][2])));
            const float q1_d = __int_as_float(__builtin_amdgcn_ds_bpermute(sl2, __float_as_int(qtmp[2][3])));
            const float q0_0 = hi2 ? q0_c : q0_a;
            const float q0_1 = hi2 ? q0_d : q0_b;
            const float q1_0 = hi2 ? q1_c : q1_a;
            const float q1_1 = hi2 ? q1_d : q1_b;
            const int p0 = lane * 2, p1 = p0 + 1;
            if (p0 < A.nfreq) {
                const float m0 = u_skv.muk[p0], m1 = u_skv.muk[256 + p0];
                A_rot[i][0] = (q0_0 * m0 + q1_0 * m1) * A.qscale;
                B_rot[i][0] = (-q0_0 * m1 + q1_0 * m0) * A.qscale;
            }
            if (p1 < A.nfreq) {
                const float m0 = u_skv.muk[p1], m1 = u_skv.muk[256 + p1];
                A_rot[i][1] = (q0_1 * m0 + q1_1 * m1) * A.qscale;
                B_rot[i][1] = (-q0_1 * m1 + q1_1 * m0) * A.qscale;
            }
        }

        const float qs = A.qscale * kds;
        if constexpr (KV8 >= 3) {
            r4d_i4r::fwd_chunked4<HD>(qtmp, lane, A.wht_norm, A.rot_mask & 1);
            float am = 0.0f;
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    qtmp[c][e] *= qs;
                    am = __builtin_fmaxf(am, fabsf(qtmp[c][e]));
                }
            am = wave_max(am);
            const bool am_ok = isfinite(am) && (am >= 1.17549435e-38f);
            const float inv_am = am_ok ? (1.0f / am) : 0.0f;
            q_amax[i] = am_ok ? am : 0.0f;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                qf_h2[i][c][0] = { (_Float16)(qtmp[c][0] * inv_am), (_Float16)(qtmp[c][1] * inv_am) };
                qf_h2[i][c][1] = { (_Float16)(qtmp[c][2] * inv_am), (_Float16)(qtmp[c][3] * inv_am) };
            }
        } else {
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int e = 0; e < 4; ++e) qf[i][c][e] = qtmp[c][e] * qs;
        }
    }

    /* Pre-loop lossless sink pass (ONLY split z==0 when lo_a==0): processes all active sink keys
     * sj in [0, n_sink) BEFORE the main kt loop so the kt loop has ZERO sink LDS/branches! */
    if (__builtin_expect(has_sink && kt_lo < kt_hi && (lo_a + kt_lo * BK) == 0, 0)) {
#pragma nounroll
        for (int sj = 0; sj < A.n_sink; ++sj) {
            if ((flags & (1 << (4 + sj))) == 0) continue;
            if (sj < lo || sj >= hi) continue;
            float psink[RW] = {};
            bool any_s = false;
            {
                const uint16_t* sk_g = pk_sink_kc(hp, HD, sj);
                float sk[NC][4];
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    bf16x4(*(const uint2*)(sk_g + c * 128 + lane * 4), sk[c]);
                if constexpr (KV8 >= 3) {
                    r4d_i4r::fwd_chunked4<HD>(sk, lane, A.wht_norm, A.rot_mask & 1);
                }
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    if (!val[i]) continue;
                    const int pq = pos[i];
                    bool vis = (causal ? sj <= pq : true);
                    if constexpr (TREE)
                        if (tr[i] && vis && sj >= tbase)
                            vis = (sj - tbase < 64) && (((tm[i] >> (sj - tbase)) & 1ull) != 0);
                    const int wpq = TREE ? wq[i] : pq;
                    if (window > 0)
                        vis = vis && (wpq - sj < window) && (causal || sj - wpq < window);
                    if (!vis) continue;
                    const float inv_kds = (A.kdes && kds != 0.0f) ? (1.0f / kds) : 1.0f;
                    float dot = 0.0f;
                    if constexpr (KV8 >= 3) {
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            dot = __builtin_fmaf((float)qf_h2[i][c][0][0], sk[c][0], dot);
                            dot = __builtin_fmaf((float)qf_h2[i][c][0][1], sk[c][1], dot);
                            dot = __builtin_fmaf((float)qf_h2[i][c][1][0], sk[c][2], dot);
                            dot = __builtin_fmaf((float)qf_h2[i][c][1][1], sk[c][3], dot);
                        }
                        dot = wave_sum(dot) * (q_amax[i] * inv_kds);
                    } else {
#pragma unroll
                        for (int c = 0; c < NC; ++c)
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                dot = __builtin_fmaf(qf[i][c][e], sk[c][e], dot);
                        dot = wave_sum(dot) * inv_kds;
                    }
                    const float mn = __builtin_fmaxf(m[i], dot);
                    const float corr = ex2(m[i] - mn);
                    const float p = ex2(dot - mn);
                    l[i] = l[i] * corr + p;
                    l_cent[i] *= corr;
#pragma unroll
                    for (int c = 0; c < NC; ++c)
#pragma unroll
                        for (int e = 0; e < 4; ++e) o[i][c][e] *= corr;
                    m[i] = mn;
                    psink[i] = p;
                    any_s = true;
                }
            }
            if (any_s) {
                const uint16_t* sv_g = pk_sink_vc(hp, HD, sj);
                float sv[NC][4];
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    bf16x4(*(const uint2*)(sv_g + c * 128 + lane * 4), sv[c]);
                if constexpr (KV8 >= 3) {
                    r4d_i4r::fwd_chunked4<HD>(sv, lane, A.wht_norm, (A.rot_mask >> 1) & 1);
                }
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    if (psink[i] == 0.0f) continue;
#pragma unroll
                    for (int c = 0; c < NC; ++c)
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            o[i][c][e] = __builtin_fmaf(psink[i], sv[c][e], o[i][c][e]);
                }
            }
        }
    }

    uint4 pre[NPT];
    bool pre_ok = false;
    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * BK;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        pre_ok = blk >= 0;
        const unsigned char* src =
            A.kv + ((long long)(pre_ok ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            const int gi = tid + i * kThreads;
            pre[i] = make_uint4(0u, 0u, 0u, 0u);
            if (gi < BLK_U4 && pre_ok) pre[i] = ((const uint4*)src)[gi];
        }
    };

    const unsigned char* sb = (const unsigned char*)u_skv.kv;
    if (kt_lo < kt_hi) fetch(kt_lo);
    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NPT; ++i) u_skv.kv[tid + i * kThreads] = pre[i];
        const bool ok0 = pre_ok;
        const int k0 = lo_a + kt * BK;
        __syncthreads();
        if (kt + 1 < kt_hi) fetch(kt + 1);

        const int jl = lane & (BK - 1);
        const int kk = k0 + jl;
        const bool jl_sink = has_sink && kk < A.n_sink && ((flags & (1 << (4 + kk))) != 0);
        const bool kok = ok0 && !jl_sink && kk >= lo && kk < hi;

        float sc[RW][BK];
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
            for (int j = 0; j < BK; ++j) sc[i][j] = 0.0f;

        /* 1. Fast K-decode dot loop: RDNA4 v_dot2_f32_f16 (fdot2) + packed f16 midrise decode
         * for KV8 >= 3 (2x FMA throughput, 16 fewer VGPRs, zero q_half_sum!). */
#pragma unroll
        for (int j = 0; j < BK; ++j) {
            const unsigned char* row = sb + j * KEY_BYTES;
            if constexpr (KV8 >= 3) {
                const float ks_raw = kvr_scale<HD, KVR_K_BITS, KVR_V_BITS>(row, 0);
                const float ks = isfinite(ks_raw) ? ks_raw : 0.0f;
                if (ks != 0.0f) {
                    float acc[RW] = {};
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        p_h2 kh2[2];
                        lds4_kvr_h2<HD, KVR_K_BITS>(row, 0, c, lane, kh2);
#pragma unroll
                        for (int i = 0; i < RW; ++i) {
                            if (!val[i]) continue;
                            acc[i] = fdot2_f16(qf_h2[i][c][0], kh2[0], acc[i]);
                            acc[i] = fdot2_f16(qf_h2[i][c][1], kh2[1], acc[i]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < RW; ++i)
                        if (val[i]) sc[i][j] = acc[i] * (ks * q_amax[i]);
                }
            } else {
                float acc[RW] = {};
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float kv4[4];
                    if constexpr (KV8 == 2) i8x4(*(const unsigned*)(row + c * 128 + lane * 4), kv4);
                    else bf16x4(*(const uint2*)(row + 2 * (c * 128 + lane * 4)), kv4);
#pragma unroll
                    for (int i = 0; i < RW; ++i) {
                        if (!val[i]) continue;
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            acc[i] = __builtin_fmaf(qf[i][c][e], kv4[e], acc[i]);
                    }
                }
                const float ks_r = (KV8 == 2) ? f16_at(row + 2 * HD) : 1.0f;
                const float ks = (KV8 == 2) ? (isfinite(ks_r) ? ks_r : 0.0f) : 1.0f;
#pragma unroll
                for (int i = 0; i < RW; ++i) if (val[i]) sc[i][j] = acc[i] * ks;
            }
        }

        /* 2. Separated PRO-KV Delta_s_rot + C_unrot pass across all 32 lanes (2 pairs/lane).
         * Non-tree tiles (99.9%) fuse directly into sc[i][j] before reduce_scatter; the single
         * last tree_tile adds its exact per-depth Delta_s after reduce_scatter with #pragma nounroll
         * so LLVM never hoists 16x sincos (+30 VGPRs). */
        const bool tree_tile = TREE && A.tpar && (k0 + BK > tbase);
        if (mu_act && __builtin_expect(!tree_tile, 1)) {
            const float iv0 = s_invf[lane * 2 + 0];
            const float iv1 = s_invf[lane * 2 + 1];
            float cs0, sn0, cs1, sn1;
            fast_sincos_rad((float)k0 * iv0, sn0, cs0);
            fast_sincos_rad((float)k0 * iv1, sn1, cs1);
            const float cstep0 = s_cstep[lane * 2 + 0], sstep0 = s_sstep[lane * 2 + 0];
            const float cstep1 = s_cstep[lane * 2 + 1], sstep1 = s_sstep[lane * 2 + 1];
#pragma unroll
            for (int j = 0; j < BK; ++j) {
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    if (!val[i]) continue;
                    float ds = (lane == 0) ? C_unrot[i] : 0.0f;
                    ds = __builtin_fmaf(A_rot[i][0], cs0, __builtin_fmaf(B_rot[i][0], sn0, ds));
                    ds = __builtin_fmaf(A_rot[i][1], cs1, __builtin_fmaf(B_rot[i][1], sn1, ds));
                    sc[i][j] += ds;
                }
                if (j + 1 < BK) {
                    const float c0 = cs0, s0 = sn0, c1 = cs1, s1 = sn1;
                    cs0 = __builtin_fmaf(c0, cstep0, -s0 * sstep0);
                    sn0 = __builtin_fmaf(s0, cstep0,  c0 * sstep0);
                    cs1 = __builtin_fmaf(c1, cstep1, -s1 * sstep1);
                    sn1 = __builtin_fmaf(s1, cstep1,  c1 * sstep1);
                }
            }
        }

        /* 3. Butterfly reduce-scatter + online softmax (all keys here are non-sink!). */
        float p_row[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) p_row[i] = 0.0f;
        auto sm_step = [&](auto ic) __attribute__((always_inline)) {
            constexpr int i = decltype(ic)::value;
            if (!val[i]) return;
#pragma unroll
            for (int j = 0; j < BK; ++j) sc[i][j] += shfl_xor(sc[i][j], 16);
            reduce_scatter<8, BK>(sc[i], lane);
            if constexpr (TREE) {
                if (__builtin_expect(mu_act && tree_tile, 0)) {
                    const float iv0 = s_invf[lane * 2 + 0];
                    const float iv1 = s_invf[lane * 2 + 1];
#pragma nounroll
                    for (int j = 0; j < BK; ++j) {
                        const int kj = k0 + j;
                        const float pj = (kj >= tbase && kj < ctx && kj - tbase < 64)
                                             ? (float)s_tdepth[kj - tbase]
                                             : (float)kj;
                        float cs0, sn0, cs1, sn1;
                        fast_sincos_rad(pj * iv0, sn0, cs0);
                        fast_sincos_rad(pj * iv1, sn1, cs1);
                        float ds = __builtin_fmaf(A_rot[i][0], cs0,
                                                  __builtin_fmaf(B_rot[i][0], sn0, 0.0f));
                        ds = __builtin_fmaf(A_rot[i][1], cs1,
                                            __builtin_fmaf(B_rot[i][1], sn1, ds));
                        const float dsum = wave_sum(ds) + C_unrot[i];
                        if (jl == j) sc[i][0] += dsum;
                    }
                }
            }
            const int pq = pos[i];
            bool vis = kok && (causal ? kk <= pq : true);
            if constexpr (TREE)
                if (tr[i] && vis && kk >= tbase)
                    vis = (kk - tbase < 64) && (((tm[i] >> (kk - tbase)) & 1ull) != 0);
            const int wpq = TREE ? wq[i] : pq;
            if (window > 0)
                vis = vis && (wpq - kk < window) && (causal || kk - wpq < window);
            const float sv = vis ? sc[i][0] : -__builtin_inff();
            const float mn = __builtin_fmaxf(m[i], wave_max(sv));
            if (mn == -__builtin_inff()) return;
            const float corr = ex2(m[i] - mn);
            const float p = vis ? ex2(sv - mn) : 0.0f;
            const float p_sum = wave_sum((lane < 16) ? p : 0.0f);
            l[i] = l[i] * corr + p_sum;
            l_cent[i] = l_cent[i] * corr + p_sum;
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[i][c][e] *= corr;
            p_row[i] = p;
            m[i] = mn;
        };
        StaticFor<0, RW>::run(sm_step);

        /* 4. Pure V-accumulate loop (packed f16 midrise decode for KV8 >= 3, zero pv_bias). */
#pragma unroll
        for (int j = 0; j < BK; ++j) {
            float pj[RW];
            bool any_p = false;
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                pj[i] = readlane(p_row[i], j);
                any_p = any_p || (pj[i] != 0.0f);
            }
            if (!any_p) continue;
            const unsigned char* row = sb + j * KEY_BYTES;
            if constexpr (KV8 >= 3) {
                const float vs_raw = kvr_scale<HD, KVR_K_BITS, KVR_V_BITS>(row, 1);
                const float vs = isfinite(vs_raw) ? vs_raw : 0.0f;
                if (vs != 0.0f) {
                    float pv[RW] = {};
#pragma unroll
                    for (int i = 0; i < RW; ++i) if (val[i]) pv[i] = pj[i] * vs;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        p_h2 vh2[2];
                        lds4_kvr_h2<HD, KVR_V_BITS>(row, 1, c, lane, vh2);
                        const float v0 = (float)vh2[0][0], v1 = (float)vh2[0][1];
                        const float v2 = (float)vh2[1][0], v3 = (float)vh2[1][1];
#pragma unroll
                        for (int i = 0; i < RW; ++i) {
                            if (!val[i]) continue;
                            o[i][c][0] = __builtin_fmaf(pv[i], v0, o[i][c][0]);
                            o[i][c][1] = __builtin_fmaf(pv[i], v1, o[i][c][1]);
                            o[i][c][2] = __builtin_fmaf(pv[i], v2, o[i][c][2]);
                            o[i][c][3] = __builtin_fmaf(pv[i], v3, o[i][c][3]);
                        }
                    }
                }
            } else {
                const float vs = (KV8 == 2) ? f16_at(row + 2 * HD + 2) : 1.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float vv4[4];
                    if constexpr (KV8 == 2) i8x4(*(const unsigned*)(row + HD + c * 128 + lane * 4), vv4);
                    else bf16x4(*(const uint2*)(row + 2 * (HD + c * 128 + lane * 4)), vv4);
#pragma unroll
                    for (int i = 0; i < RW; ++i) {
                        if (!val[i]) continue;
                        const float pv = pj[i] * vs;
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            o[i][c][e] = __builtin_fmaf(pv, vv4[e], o[i][c][e]);
                    }
                }
            }
        }
    }

    const float* muv_g = mu_act ? pk_mu_vc(hp, HD) : nullptr;
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        if (!val[i]) continue;
        const int r = wave * RW + i, p = r / GQA, g = r - p * GQA;
        if (A.n_split == 1) {
            const float inv = l[i] > 0.0f ? (vds / l[i]) : 0.0f;
            const float w_mu = (mu_act && l[i] > 0.0f) ? (vds * l_cent[i] / l[i]) : 0.0f;
            uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    o[i][c][e] = (inv != 0.0f) ? (o[i][c][e] * inv) : 0.0f;
            if constexpr (KV8 >= 3) {
                r4d_i4r::inv_chunked4<HD>(o[i], lane, A.wht_norm, (A.rot_mask >> 1) & 1);
            }
            if (mu_act && w_mu != 0.0f) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 mv4 = *(const float4*)(muv_g + c * 128 + lane * 4);
                    o[i][c][0] = __builtin_fmaf(w_mu, mv4.x, o[i][c][0]);
                    o[i][c][1] = __builtin_fmaf(w_mu, mv4.y, o[i][c][1]);
                    o[i][c][2] = __builtin_fmaf(w_mu, mv4.z, o[i][c][2]);
                    o[i][c][3] = __builtin_fmaf(w_mu, mv4.w, o[i][c][3]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c)
                *(uint2*)(op + c * 128 + lane * 4) =
                    make_uint2(pack2(o[i][c][0], o[i][c][1]), pack2(o[i][c][2], o[i][c][3]));
        } else {
            const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + r;
            float* pp = A.part + slot * (HD + 4);
            if (lane == 0) {
                pp[HD]     = m[i];
                pp[HD + 1] = l[i];
                pp[HD + 2] = l_cent[i] * vds;
            }
            if (m[i] == -__builtin_inff()) continue;
#pragma unroll
            for (int c = 0; c < NC; ++c)
                *(float4*)(pp + c * 128 + lane * 4) =
                    make_float4(o[i][c][0] * vds, o[i][c][1] * vds,
                                o[i][c][2] * vds, o[i][c][3] * vds);
        }
    }
}

template <int GQA, int KV8, bool TREE>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(KV8 == 0 ? 6 : 8)))
void prokv_attn_scalar_kernel(ProkvAttnArgs A) {
    prokv_attn_scalar_body<GQA, KV8, TREE>(A);
}

template <int GQA, int KV8, bool TREE>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(KV8 == 0 ? 6 : 8)))
void r4dchain_attn_prokv(ProkvAttnArgs A) {
    r4d_chain_wait();
    prokv_attn_scalar_body<GQA, KV8, TREE>(A);
    r4d_chain_done();
}

/* Split-KV merge body for HD=512 (R=16 for scalar, R=64 for WMMA) with exact V-centering
 * restoration after R^T un-rotation. */
template <int GQA, bool ROT_OUT, int R = 16>
__device__ __forceinline__ void prokv_merge_body(ProkvAttnArgs A) {
    constexpr int HD = 512, NC = 4;
    const int tile = (int)blockIdx.x, kh = (int)blockIdx.y;
    const int lane = lane_id(), wave = (int)(threadIdx.x >> 5);
    const int tok0 = A.tinfo[3 * tile + 0];
    const int npos = A.tinfo[3 * tile + 1];
    const int seq  = A.tinfo[3 * tile + 2];
    const int ns   = A.n_split;
    const float ninf = -__builtin_inff();

    const int st_slot = (seq >= 0) ? A.sidx[seq * A.sidx_rs] : -1;
    const uint8_t* hp = (st_slot >= 0 && st_slot < A.n_states)
                            ? state_head_cptr(A.st, st_slot, kh, A.kv_heads, HD)
                            : nullptr;
    const int32_t flags = hp ? *pk_flagsc(hp, HD) : 0;
    const bool mu_act = (hp && A.prokv != 0 && (flags & RAD_PROKV_F_ACTIVE) != 0);
    const float* muv_g = mu_act ? pk_mu_vc(hp, HD) : nullptr;

    for (int r = wave; r < npos * GQA; r += kWaves) {
        const int p = r / GQA, g = r - p * GQA;
        const long long base = ((long long)tile * A.kv_heads + kh) * ns * R + r;
        uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;
        float m0 = ninf, m1 = ninf, l0 = 0.0f, l1 = 0.0f, lc0 = 0.0f, lc1 = 0.0f;
        if (lane < ns) {
            const float* pp = A.part + (base + (long long)lane * R) * (HD + 4);
            m0 = pp[HD]; l0 = pp[HD + 1]; lc0 = pp[HD + 2];
        }
        if (lane + 32 < ns) {
            const float* pp = A.part + (base + (long long)(lane + 32) * R) * (HD + 4);
            m1 = pp[HD]; l1 = pp[HD + 1]; lc1 = pp[HD + 2];
        }
        const float mt = wave_max(__builtin_fmaxf(m0, m1));
        if (mt == ninf) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                *(uint2*)(op + c * 128 + lane * 4) = make_uint2(0u, 0u);
            continue;
        }
        const float w0 = ex2(m0 - mt), w1 = ex2(m1 - mt);
        const float lt = wave_sum(__builtin_fmaf(l0, w0, l1 * w1));
        const float lct = wave_sum(__builtin_fmaf(lc0, w0, lc1 * w1));
        const float inv = lt > 0.0f ? (1.0f / lt) : 0.0f;
        const float w_mu = (mu_act && lt > 0.0f) ? (lct / lt) : 0.0f;

        float acc[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[c][e] = 0.0f;

        uint64_t live = (uint64_t)__builtin_amdgcn_ballot_w32(w0 != 0.0f) |
                        ((uint64_t)__builtin_amdgcn_ballot_w32(w1 != 0.0f) << 32);
        while (live) {
            const int zi = __builtin_ctzll(live);
            live &= live - 1;
            const float wj = readlane(zi < 32 ? w0 : w1, zi & 31);
            const float* pp = A.part + (base + (long long)zi * R) * (HD + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 v = *(const float4*)(pp + c * 128 + lane * 4);
                acc[c][0] = __builtin_fmaf(wj, v.x, acc[c][0]);
                acc[c][1] = __builtin_fmaf(wj, v.y, acc[c][1]);
                acc[c][2] = __builtin_fmaf(wj, v.z, acc[c][2]);
                acc[c][3] = __builtin_fmaf(wj, v.w, acc[c][3]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[c][e] = (inv != 0.0f) ? (acc[c][e] * inv) : 0.0f;
        if constexpr (ROT_OUT) {
            r4d_i4r::inv_chunked4<HD>(acc, lane, A.wht_norm, (A.rot_mask >> 1) & 1);
        }
        if (mu_act && w_mu != 0.0f) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 mv4 = *(const float4*)(muv_g + c * 128 + lane * 4);
                acc[c][0] = __builtin_fmaf(w_mu, mv4.x, acc[c][0]);
                acc[c][1] = __builtin_fmaf(w_mu, mv4.y, acc[c][1]);
                acc[c][2] = __builtin_fmaf(w_mu, mv4.z, acc[c][2]);
                acc[c][3] = __builtin_fmaf(w_mu, mv4.w, acc[c][3]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            *(uint2*)(op + c * 128 + lane * 4) =
                make_uint2(pack2(acc[c][0], acc[c][1]), pack2(acc[c][2], acc[c][3]));
    }
}

template <int GQA, bool ROT_OUT, int R = 16>
__global__ __launch_bounds__(kThreads)
void prokv_merge_kernel(ProkvAttnArgs A) {
    prokv_merge_body<GQA, ROT_OUT, R>(A);
}

template <int GQA, bool ROT_OUT, int R = 16>
__global__ __launch_bounds__(kThreads)
void r4dchain_merge_prokv(ProkvAttnArgs A) {
    r4d_chain_wait();
    prokv_merge_body<GQA, ROT_OUT, R>(A);
    r4d_chain_done();
}

/* ---- WMMA Prefill kernel for HD=512 (R=64, 4 row groups x 4 slices, 512 threads) ---- */
typedef short    p_v8s __attribute__((ext_vector_type(8)));
typedef float    p_v8f __attribute__((ext_vector_type(8)));
typedef _Float16 p_v8h __attribute__((ext_vector_type(8)));

__device__ __forceinline__ p_v8f p_wmma_bf16(p_v8s a, p_v8s b, p_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ p_v8f p_wmma_f16(p_v8h a, p_v8h b, p_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

template <int BITS>
__device__ __forceinline__ void p_wmma_decode8_h2(uint32_t lo, uint32_t hb, int half,
                                                  p_h2 (&out)[4]) {
    uint32_t ev, od;
    p_h2 bias;
    if constexpr (BITS == 6) {
        ev = ((lo & 0x0F0F0F0Fu) | ((half ? hb : hb << 4) & 0x30303030u)) ^ 0x20202020u;
        od = (((lo >> 4) & 0x0F0F0F0Fu) | ((half ? hb >> 2 : hb << 2) & 0x30303030u)) ^ 0x20202020u;
        bias = { (_Float16)544.0f, (_Float16)544.0f };
    } else {
        const uint32_t u = lo ^ 0x88888888u;
        ev = u & 0x0F0F0F0Fu;
        od = (u >> 4) & 0x0F0F0F0Fu;
        bias = { (_Float16)520.0f, (_Float16)520.0f };
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t sel = (uint32_t)b | 0x0c00u | ((uint32_t)(4 + b) << 16) | 0x0c000000u;
        const uint32_t x = (__builtin_amdgcn_perm(od, ev, sel) << 1) | 0x60016001u;
        out[b] = __builtin_bit_cast(p_h2, x) - bias;
    }
}

/* Optimized WMMA Prefill & Split-KV Tree-Verify body for HD=512 (R=64, 4 row groups x 4 slices,
 * 512 threads). Optimizations vs v3.3.0:
 *   1. Fuses ksc * K_code + R(RoPE(mu_k, kk)) directly into kb via exact Kronecker H_64 identity
 *      -> eliminates s_mrot (4.3 KiB), 2 extra WMMAs, 2 extra barriers, drops VGPRs <=192 (0 spills!).
 *   2. Eliminates 32-way LDS bank conflicts on V^T stores (8x ds_store_b32, 32 banks, 0 conflicts!).
 *   3. Vectorized float4 LDS loads for s_muk/s_rot_w + prologue isfinite guard + fast_sincos_rad.
 *   4. Supports Split-KV (n_split > 1) and DFlash2 TREE verify (TREE=true) at R=64 rows/tile,
 *      cutting long-context 16-token tree verify from 8 scalar tiles to 2 WMMA tiles (~3x faster!). */
template <int GQA, int KV8, bool TREE = false, bool SPLIT = false>
__device__ __forceinline__ void prokv_attn_wmma_body(ProkvAttnArgs A) {
    constexpr int HD = 512, DQ = 128, NS = 4, RG = 4, R = 64, BQ = R / GQA;
    constexpr int KS = HD * 2 + 16;          /* 1040 B */
    constexpr int VS = 48;                   /* 48 B */
    constexpr int VPL = HD / 32;             /* 16 */
    constexpr int ESZ = KV8 ? 1 : 2;
    constexpr int KVR_K_BITS = (KV8 == 4 || KV8 == 5) ? 6 : (KV8 == 3 ? 4 : 0);
    constexpr int KVR_V_BITS = (KV8 == 4) ? 6 : ((KV8 == 3 || KV8 == 5) ? 4 : 0);
    constexpr int SOFF = (KV8 >= 3) ? (HD * (KVR_K_BITS + KVR_V_BITS) / 8) : (2 * HD);
    constexpr int SLOT = KV8 == 5 ? (HD * 5 / 4 + 4)
                       : KV8 == 4 ? (HD * 3 / 2 + 4)
                       : KV8 == 3 ? (HD + 4)
                                  : (2 * HD * ESZ + (KV8 == 2 ? 4 : 0));

    __shared__ alignas(16) union {
        struct {
            unsigned k[16 * KS / 4];
            unsigned vt[HD * VS / 4];
        } kv;
        float wht[16][HD];
    } u_kv;
    __shared__ float4 s_x[kWWaves * 32 * 2]; /* 16 KiB: S^T slice reduction + intra-wave H_64 scratch */
    __shared__ float  s_vsc[KV8 >= 2 ? 16 : 1];
    __shared__ alignas(16) float s_muk[HD];  /* 2 KiB: pre-rotated R(mu_k_unrot) (or unrot mu_k_unrot) */
    __shared__ float  s_mrot0[128];          /* 512 B: mu_k[0..63] and mu_k[256..319] */
    __shared__ float  s_invf[64];            /* 256 B: inv_freq / div */
    __shared__ int    s_scan[kWWaves];
    __shared__ int    s_res[2];
    __shared__ int    s_tpar[TREE ? 64 : 1];
    __shared__ int    s_tdepth[TREE ? 64 : 1];

    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int rg = wave / NS, sl = wave - rg * NS;
    const int tile = (int)blockIdx.x, kh = (int)blockIdx.y;
    const int z = SPLIT ? (int)blockIdx.z : 0;

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ, kWThreads>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
    } else {
        s = tile / A.tps;
        lt = tile - s * A.tps;
        if (s >= A.n_seq) s = -1;
    }
    int qlen = 0, tokb = 0, ctx = 0;
    if (s >= 0) {
        if (A.cu) { tokb = A.cu[s]; qlen = A.cu[s + 1] - tokb; }
        else      { tokb = s * A.q_len; qlen = A.q_len; }
        ctx = A.seqused[s];
    }
    const int pfirst = lt * BQ;
    const int npos = s >= 0 ? imax(0, imin(BQ, qlen - pfirst)) : 0;
    if constexpr (SPLIT) {
        if (tid == 0 && z == 0 && kh == 0) {
            A.tinfo[3 * tile + 0] = tokb + pfirst;
            A.tinfo[3 * tile + 1] = npos;
            A.tinfo[3 * tile + 2] = s;
        }
    }
    if (npos <= 0) return;

    const int st_slot = A.sidx[s * A.sidx_rs];
    const uint8_t* hp = (st_slot >= 0 && st_slot < A.n_states)
                            ? state_head_cptr(A.st, st_slot, kh, A.kv_heads, HD)
                            : nullptr;
    const int32_t flags = hp ? *pk_flagsc(hp, HD) : 0;
    const bool mu_act = (hp && A.prokv != 0 && (flags & RAD_PROKV_F_ACTIVE) != 0);
    const bool has_sink = (hp && A.n_sink > 0);
    const float* muk_g = mu_act ? pk_mu_kc(hp) : nullptr;
    const float* muv_g = mu_act ? pk_mu_vc(hp, HD) : nullptr;

    /* Prologue ONCE per workgroup: precompute s_invf[0..63], s_mrot0[0..127], and
     * s_muk[0..511] = R(mu_k_unrot) (all finite-guarded so Phase A can use fast pack2). */
    const float div = A.rscale != 0.0f ? A.rscale : 1.0f;
    if (mu_act) {
        if (tid < 64) {
            s_invf[tid] = (tid < A.nfreq)
                              ? (1.0f / powf(A.theta, (float)(2 * tid) / (float)A.den)) / div
                              : 0.0f;
            const float mk0 = muk_g[tid];
            const float mk1 = muk_g[256 + tid];
            s_mrot0[tid]      = isfinite(mk0) ? mk0 : 0.0f;
            s_mrot0[64 + tid] = isfinite(mk1) ? mk1 : 0.0f;
        }
        if (wave == 0) {
            float mu_u[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) {
                const int d = lane * VPL + j;
                const bool is_r = (d < A.nfreq) || (d >= 256 && d < 256 + A.nfreq);
                const float mv = is_r ? 0.0f : muk_g[d];
                mu_u[j] = isfinite(mv) ? mv : 0.0f;
            }
            if constexpr (KV8 >= 3) {
                if (A.rot_mask & 1) {
                    flip_nohoist<VPL>(mu_u, lane * VPL);
                    r4d_fwht_wave<HD>(mu_u, lane);
#pragma unroll
                    for (int j = 0; j < VPL; ++j) mu_u[j] *= A.wht_norm;
                }
            }
#pragma unroll
            for (int j = 0; j < VPL; ++j) s_muk[lane * VPL + j] = mu_u[j];
        }
    }

    const int tok0 = tokb + pfirst;
    const int qbase = ctx - qlen + pfirst;
    const int plast = qbase + npos - 1;
    const int causal = A.causal, window = A.window;
    const int window_base = (TREE && A.tpar) ? (ctx - qlen) : qbase;

    if constexpr (TREE) {
        if (A.tpar) {
            const int tb = ctx - qlen;
            const int nst = imin(qlen, 64);
            if (tid < 64) s_tpar[tid] = (tid < nst) ? A.tpar[tokb + tid] : -2;
            __syncthreads();
            if (tid < 64) {
                int par = s_tpar[tid];
                if (par != -2) {
                    int dep = 0;
                    for (int at = tid; par >= 0 && par < at; ) {
                        ++dep;
                        at = par;
                        par = s_tpar[par];
                    }
                    s_tdepth[tid] = tb + dep;
                } else {
                    s_tdepth[tid] = tb + tid;
                }
            }
            __syncthreads();
        }
    }

    int hi = causal ? (plast + 1) : ctx;
    if (!causal && window > 0) hi = imin(hi, plast + window);
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo = window > 0 ? imax(0, window_base - window + 1) : 0;
    const int lo_a = lo & ~15;
    const int nkt = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;
    const int per = SPLIT ? ((nkt + A.n_split - 1) / A.n_split) : nkt;
    const int kt_lo = SPLIT ? imin(nkt, z * per) : 0;
    const int kt_hi = SPLIT ? imin(nkt, kt_lo + per) : nkt;

    const float kds = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;

    const int n = lane & 15, h = lane >> 4;
    const int r = rg * 16 + n, p = r / GQA, g = r - p * GQA;
    const bool rval = p < npos;
    const int pos = qbase + p;

    /* Load Q into WMMA fragments (rotating via u_kv.wht when KV8 >= 3 && (rot_mask & 1)). */
    p_v8s qf[DQ / 16];
    if constexpr (KV8 >= 3) {
        if (A.rot_mask & 1) {
            for (int rp = 0; rp < RG; ++rp) {
                const int rr = rp * 16 + wave;
                const int pr = rr / GQA, gr = rr - pr * GQA;
                if (pr < npos) {
                    const uint16_t* qpr = A.q + (long long)(tok0 + pr) * A.q_rs +
                                          (long long)(kh * GQA + gr) * A.q_hs + lane * VPL;
                    float x[VPL];
#pragma unroll
                    for (int j = 0; j < VPL; ++j) x[j] = __uint_as_float((unsigned)qpr[j] << 16);
                    flip_nohoist<VPL>(x, lane * VPL);
                    r4d_fwht_wave<HD>(x, lane);
#pragma unroll
                    for (int j = 0; j < VPL; ++j)
                        u_kv.wht[wave][lane * VPL + j] = x[j] * A.wht_norm;
                } else {
#pragma unroll
                    for (int j = 0; j < VPL; ++j) u_kv.wht[wave][lane * VPL + j] = 0.0f;
                }
                __syncthreads();
                if (rg == rp) {
                    const float* qrow = &u_kv.wht[n][sl * DQ + 8 * h];
#pragma unroll
                    for (int kc = 0; kc < DQ / 16; ++kc) {
                        const float* qk = qrow + kc * 16;
                        const uint4 w = make_uint4(pack2(qk[0], qk[1]), pack2(qk[2], qk[3]),
                                                   pack2(qk[4], qk[5]), pack2(qk[6], qk[7]));
                        qf[kc] = __builtin_bit_cast(p_v8s, w);
                    }
                }
                __syncthreads();
            }
        } else {
            const uint16_t* qp = A.q + (long long)(tok0 + (rval ? p : 0)) * A.q_rs +
                                 (long long)(kh * GQA + g) * A.q_hs + sl * DQ + 8 * h;
#pragma unroll
            for (int kc = 0; kc < DQ / 16; ++kc) {
                const uint4 w = rval ? *(const uint4*)(qp + kc * 16) : make_uint4(0u, 0u, 0u, 0u);
                qf[kc] = __builtin_bit_cast(p_v8s, w);
            }
        }
    } else {
        const uint16_t* qp = A.q + (long long)(tok0 + (rval ? p : 0)) * A.q_rs +
                             (long long)(kh * GQA + g) * A.q_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int kc = 0; kc < DQ / 16; ++kc) {
            const uint4 w = rval ? *(const uint4*)(qp + kc * 16) : make_uint4(0u, 0u, 0u, 0u);
            qf[kc] = __builtin_bit_cast(p_v8s, w);
        }
    }

    p_v8f oacc[DQ / 16];
#pragma unroll
    for (int mc = 0; mc < DQ / 16; ++mc)
#pragma unroll
        for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
    float m = -__builtin_inff(), l = 0.0f, l_cent = 0.0f;

    unsigned char* kb = (unsigned char*)u_kv.kv.k;
    unsigned char* vb = (unsigned char*)u_kv.kv.vt;

    /* Load & unpack directly inside the tile loop so K/V packed registers never stay live
     * across the 16-WMMA peak (keeps ALL WMMA kernels <= 192 VGPRs with 0 B spills!). */
    const int w = wave, kl = lane;

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int k0 = lo_a + kt * 16;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        const bool tok = blk >= 0;
        const unsigned char* base =
            A.kv + ((long long)(tok ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
        const bool is_sink_tile = has_sink && (k0 < A.n_sink);
        __syncthreads();

        /* ---- Phase A: Load/Unpack K and fuse ksc * K_code + R(RoPE(mu_k, kpos)) into kb!
         * Uses exact Kronecker H_64 identity: H_512(D * [x0,0,0,0,x4,0,0,0]) = [yp^4, ym^4]
         * where yp = H_64(D0*x0 + D4*x4), ym = H_64(D0*x0 - D4*x4) (4x fewer shuffles!). ---- */
        const int kk = k0 + w;
        const bool keep = tok && kk >= lo && kk < hi;
        const unsigned char* row = base + w * SLOT;
        const float kpos = (TREE && A.tpar && kk >= (ctx - qlen) && kk < ctx &&
                            kk - (ctx - qlen) < 64)
                               ? (float)s_tdepth[kk - (ctx - qlen)]
                               : (float)kk;

        if constexpr (KV8 >= 2) {
            const uint32_t sc_w = keep ? *(const uint32_t*)(row + SOFF) : 0u;
            const float vsc_r = (float)__builtin_bit_cast(_Float16, (uint16_t)(sc_w >> 16));
            if (kl == 0) s_vsc[w] = (keep && isfinite(vsc_r)) ? vsc_r : 0.0f;
            const float ksc_r = (float)__builtin_bit_cast(_Float16, (uint16_t)(sc_w & 0xffffu));
            const float ksc = (keep && isfinite(ksc_r)) ? (ksc_r * kds) : 0.0f;

            float xm[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xm[j] = 0.0f;

            if (mu_act && keep) {
                float* s_rot_w = (float*)s_x + w * 128;
                const int p0 = kl * 2, p1 = p0 + 1;
                float r0_0 = 0.0f, r1_0 = 0.0f, r0_1 = 0.0f, r1_1 = 0.0f;
                if (p0 < A.nfreq) {
                    float sn, cs;
                    fast_sincos_rad(kpos * s_invf[p0], sn, cs);
                    const float m0 = s_mrot0[p0], m1 = s_mrot0[64 + p0];
                    r0_0 = __builtin_fmaf(m0, cs, -m1 * sn);
                    r1_0 = __builtin_fmaf(m0, sn,  m1 * cs);
                }
                if (p1 < A.nfreq) {
                    float sn, cs;
                    fast_sincos_rad(kpos * s_invf[p1], sn, cs);
                    const float m0 = s_mrot0[p1], m1 = s_mrot0[64 + p1];
                    r0_1 = __builtin_fmaf(m0, cs, -m1 * sn);
                    r1_1 = __builtin_fmaf(m0, sn,  m1 * cs);
                }
                if constexpr (KV8 >= 3) {
                    if (A.rot_mask & 1) {
                        const uint32_t sb0 = r4d_i4r::sign_bits(p0, 2);
                        const uint32_t sb4 = r4d_i4r::sign_bits(256 + p0, 2);
                        const float x0_0 = __uint_as_float(__float_as_uint(r0_0) ^ ((sb0 & 1u) << 31));
                        const float x0_1 = __uint_as_float(__float_as_uint(r0_1) ^ (((sb0 >> 1) & 1u) << 31));
                        const float x4_0 = __uint_as_float(__float_as_uint(r1_0) ^ ((sb4 & 1u) << 31));
                        const float x4_1 = __uint_as_float(__float_as_uint(r1_1) ^ (((sb4 >> 1) & 1u) << 31));
                        float yp0 = x0_0 + x4_0, yp1 = x0_1 + x4_1;
                        float ym0 = x0_0 - x4_0, ym1 = x0_1 - x4_1;
                        fwht64_pair(yp0, yp1, kl);
                        fwht64_pair(ym0, ym1, kl);
                        s_rot_w[p0]      = yp0 * A.wht_norm;
                        s_rot_w[p1]      = yp1 * A.wht_norm;
                        s_rot_w[64 + p0] = ym0 * A.wht_norm;
                        s_rot_w[64 + p1] = ym1 * A.wht_norm;
                        wave_lds_fence();
                        const float* rsrc = s_rot_w + (kl >= 16 ? 64 : 0) + (kl & 3) * 16;
                        const float* usrc = s_muk + kl * 16;
#pragma unroll
                        for (int j = 0; j < VPL; ++j) xm[j] = usrc[j] + rsrc[j];
                    } else {
                        s_rot_w[p0]      = (p0 < A.nfreq) ? r0_0 : s_mrot0[p0];
                        s_rot_w[p1]      = (p1 < A.nfreq) ? r0_1 : s_mrot0[p1];
                        s_rot_w[64 + p0] = (p0 < A.nfreq) ? r1_0 : s_mrot0[64 + p0];
                        s_rot_w[64 + p1] = (p1 < A.nfreq) ? r1_1 : s_mrot0[64 + p1];
                        wave_lds_fence();
                        const float* msrc = (kl < 4) ? (s_rot_w + kl * 16)
                                          : (kl >= 16 && kl < 20) ? (s_rot_w + 64 + (kl - 16) * 16)
                                                                  : (s_muk + kl * 16);
#pragma unroll
                        for (int j = 0; j < VPL; ++j) xm[j] = msrc[j];
                    }
                } else {
                    s_rot_w[p0]      = (p0 < A.nfreq) ? r0_0 : s_mrot0[p0];
                    s_rot_w[p1]      = (p1 < A.nfreq) ? r0_1 : s_mrot0[p1];
                    s_rot_w[64 + p0] = (p0 < A.nfreq) ? r1_0 : s_mrot0[64 + p0];
                    s_rot_w[64 + p1] = (p1 < A.nfreq) ? r1_1 : s_mrot0[64 + p1];
                    wave_lds_fence();
                    const float* msrc = (kl < 4) ? (s_rot_w + kl * 16)
                                      : (kl >= 16 && kl < 20) ? (s_rot_w + 64 + (kl - 16) * 16)
                                                              : (s_muk + kl * 16);
#pragma unroll
                    for (int j = 0; j < VPL; ++j) xm[j] = msrc[j];
                }
            }

            if (ksc != 0.0f) {
                if constexpr (KV8 >= 3) {
                    uint32_t hi_w = 0u;
                    if constexpr (KVR_K_BITS == 6) hi_w = *(const uint32_t*)(row + HD + 4 * kl);
                    p_h2 h2[4];
                    p_wmma_decode8_h2<KVR_K_BITS>(*(const uint32_t*)(row + kl * 8), hi_w, 0, h2);
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        xm[2 * b + 0] = __builtin_fmaf(ksc, (float)h2[b][0], xm[2 * b + 0]);
                        xm[2 * b + 1] = __builtin_fmaf(ksc, (float)h2[b][1], xm[2 * b + 1]);
                    }
                    p_wmma_decode8_h2<KVR_K_BITS>(*(const uint32_t*)(row + kl * 8 + 4), hi_w, 1, h2);
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        xm[8 + 2 * b + 0] = __builtin_fmaf(ksc, (float)h2[b][0], xm[8 + 2 * b + 0]);
                        xm[8 + 2 * b + 1] = __builtin_fmaf(ksc, (float)h2[b][1], xm[8 + 2 * b + 1]);
                    }
                } else {
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        float kf[4];
                        i8x4(*(const uint32_t*)(row + kl * 16 + q4 * 4), kf);
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            xm[q4 * 4 + e] = __builtin_fmaf(ksc, kf[e], xm[q4 * 4 + e]);
                    }
                }
            }

            uint4* kdst4 = (uint4*)(kb + w * KS + kl * 32);
            kdst4[0] = make_uint4(pack2(xm[0], xm[1]), pack2(xm[2], xm[3]),
                                  pack2(xm[4], xm[5]), pack2(xm[6], xm[7]));
            kdst4[1] = make_uint4(pack2(xm[8], xm[9]), pack2(xm[10], xm[11]),
                                  pack2(xm[12], xm[13]), pack2(xm[14], xm[15]));
        } else {
            /* KV8 == 0 (bf16) */
            uint4* kdst4 = (uint4*)(kb + w * KS + kl * 32);
            if (!keep) {
                kdst4[0] = make_uint4(0u, 0u, 0u, 0u);
                kdst4[1] = make_uint4(0u, 0u, 0u, 0u);
            } else if (!mu_act && (!A.kdes || kds == 1.0f)) {
                const uint4* ks4 = (const uint4*)(row + kl * 32);
                kdst4[0] = ks4[0];
                kdst4[1] = ks4[1];
            } else if (!mu_act) {
                const uint16_t* ks16 = (const uint16_t*)(row + kl * 32);
                float xm[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j) xm[j] = bf16_to_f32(ks16[j]) * kds;
                kdst4[0] = make_uint4(pack2(xm[0], xm[1]), pack2(xm[2], xm[3]),
                                      pack2(xm[4], xm[5]), pack2(xm[6], xm[7]));
                kdst4[1] = make_uint4(pack2(xm[8], xm[9]), pack2(xm[10], xm[11]),
                                      pack2(xm[12], xm[13]), pack2(xm[14], xm[15]));
            } else {
                float* s_rot_w = (float*)s_x + w * 128;
                const int p0 = kl * 2, p1 = p0 + 1;
                if (p0 < A.nfreq) {
                    float sn, cs;
                    fast_sincos_rad(kpos * s_invf[p0], sn, cs);
                    const float m0 = s_mrot0[p0], m1 = s_mrot0[64 + p0];
                    s_rot_w[p0]      = __builtin_fmaf(m0, cs, -m1 * sn);
                    s_rot_w[64 + p0] = __builtin_fmaf(m0, sn,  m1 * cs);
                } else {
                    s_rot_w[p0] = s_mrot0[p0]; s_rot_w[64 + p0] = s_mrot0[64 + p0];
                }
                if (p1 < A.nfreq) {
                    float sn, cs;
                    fast_sincos_rad(kpos * s_invf[p1], sn, cs);
                    const float m0 = s_mrot0[p1], m1 = s_mrot0[64 + p1];
                    s_rot_w[p1]      = __builtin_fmaf(m0, cs, -m1 * sn);
                    s_rot_w[64 + p1] = __builtin_fmaf(m0, sn,  m1 * cs);
                } else {
                    s_rot_w[p1] = s_mrot0[p1]; s_rot_w[64 + p1] = s_mrot0[64 + p1];
                }
                wave_lds_fence();
                const float* msrc = (kl < 4) ? (s_rot_w + kl * 16)
                                  : (kl >= 16 && kl < 20) ? (s_rot_w + 64 + (kl - 16) * 16)
                                                          : (s_muk + kl * 16);
                const uint16_t* ks16 = (const uint16_t*)(row + kl * 32);
                float xm[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    xm[j] = __builtin_fmaf(bf16_to_f32(ks16[j]), kds, msrc[j]);
                kdst4[0] = make_uint4(pack2(xm[0], xm[1]), pack2(xm[2], xm[3]),
                                      pack2(xm[4], xm[5]), pack2(xm[6], xm[7]));
                kdst4[1] = make_uint4(pack2(xm[8], xm[9]), pack2(xm[10], xm[11]),
                                      pack2(xm[12], xm[13]), pack2(xm[14], xm[15]));
            }
        }

        /* ---- Phase B: Load, unpack & transpose V into vb with ZERO LDS bank conflicts! ---- */
        {
            const int kp = lane & 7, grp = lane >> 3;
            const int d0 = (w * 4 + grp) * 8;
            const int ka = k0 + 2 * kp, kb1 = ka + 1;
            const bool keep_a = tok && ka >= lo && ka < hi;
            const bool keep_b = tok && kb1 >= lo && kb1 < hi;
            const unsigned char* row_a = base + (2 * kp) * SLOT;
            const unsigned char* row_b = row_a + SLOT;
            uint32_t d[8];

            if constexpr (KV8 >= 3) {
                const uint32_t sca = keep_a ? *(const uint32_t*)(row_a + SOFF) : 0u;
                const uint32_t scb = keep_b ? *(const uint32_t*)(row_b + SOFF) : 0u;
                const float vsca = (float)__builtin_bit_cast(_Float16, (uint16_t)(sca >> 16));
                const float vscb = (float)__builtin_bit_cast(_Float16, (uint16_t)(scb >> 16));
                const bool v_nza = keep_a && (vsca != 0.0f) && isfinite(vsca);
                const bool v_nzb = keep_b && (vscb != 0.0f) && isfinite(vscb);
                p_h2 ha[4], hb[4];
                if (v_nza) {
                    uint32_t hi_a = 0u;
                    if constexpr (KVR_V_BITS == 6)
                        hi_a = *(const uint32_t*)(row_a + HD + HD / 4 + 4 * (d0 >> 4));
                    p_wmma_decode8_h2<KVR_V_BITS>(
                        *(const uint32_t*)(row_a + HD / 2 + d0 / 2), hi_a, grp & 1, ha);
                } else {
#pragma unroll
                    for (int b = 0; b < 4; ++b) ha[b] = { (_Float16)0.0f, (_Float16)0.0f };
                }
                if (v_nzb) {
                    uint32_t hi_b = 0u;
                    if constexpr (KVR_V_BITS == 6)
                        hi_b = *(const uint32_t*)(row_b + HD + HD / 4 + 4 * (d0 >> 4));
                    p_wmma_decode8_h2<KVR_V_BITS>(
                        *(const uint32_t*)(row_b + HD / 2 + d0 / 2), hi_b, grp & 1, hb);
                } else {
#pragma unroll
                    for (int b = 0; b < 4; ++b) hb[b] = { (_Float16)0.0f, (_Float16)0.0f };
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t ua = __builtin_bit_cast(uint32_t, ha[b]);
                    const uint32_t ub = __builtin_bit_cast(uint32_t, hb[b]);
                    d[2 * b + 0] = pack_f16_lo(ua, ub);
                    d[2 * b + 1] = pack_f16_hi(ua, ub);
                }
            } else if constexpr (KV8 == 2) {
                float fa[8] = {}, fb[8] = {};
                if (keep_a) {
                    float t0[4], t1[4];
                    i8x4(*(const uint32_t*)(row_a + HD + d0), t0);
                    i8x4(*(const uint32_t*)(row_a + HD + d0 + 4), t1);
#pragma unroll
                    for (int e = 0; e < 4; ++e) { fa[e] = t0[e]; fa[4 + e] = t1[e]; }
                }
                if (keep_b) {
                    float t0[4], t1[4];
                    i8x4(*(const uint32_t*)(row_b + HD + d0), t0);
                    i8x4(*(const uint32_t*)(row_b + HD + d0 + 4), t1);
#pragma unroll
                    for (int e = 0; e < 4; ++e) { fb[e] = t0[e]; fb[4 + e] = t1[e]; }
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) d[e] = f16x2_exact(fa[e], fb[e]);
            } else {
                const uint4 wa = keep_a ? *(const uint4*)(row_a + 2 * HD + d0 * 2) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 wb = keep_b ? *(const uint4*)(row_b + 2 * HD + d0 * 2) : make_uint4(0u, 0u, 0u, 0u);
                const unsigned ia[4] = { wa.x, wa.y, wa.z, wa.w };
                const unsigned ib[4] = { wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const unsigned ha0 = f16_bits(__uint_as_float(ia[q] << 16));
                    const unsigned ha1 = f16_bits(__uint_as_float(ia[q] & 0xffff0000u));
                    const unsigned hb0 = f16_bits(__uint_as_float(ib[q] << 16));
                    const unsigned hb1 = f16_bits(__uint_as_float(ib[q] & 0xffff0000u));
                    d[2 * q + 0] = ha0 | (hb0 << 16);
                    d[2 * q + 1] = ha1 | (hb1 << 16);
                }
            }

            const int rot = 2 * grp;
            unsigned* col = (unsigned*)(vb + d0 * VS) + kp;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const unsigned v0 = d[t], v2 = d[(t + 2) & 7], v4 = d[(t + 4) & 7], v6 = d[(t + 6) & 7];
                const unsigned val = (rot == 0) ? v0 : (rot == 2) ? v2 : (rot == 4) ? v4 : v6;
                col[((t + rot) & 7) * (VS / 4)] = val;
            }
        }

        /* ---- Cold override (1 tile out of 4096): overwrite lossless <bos> sink slots at k0==0.
         * Keep xk[VPL] and xv[VPL] in sequential scopes and fence kl_sink so LLVM never hoists
         * sign_bits or 64-bit sink pointers out of the cold branch (0 B scratch spills!). */
        if (__builtin_expect(is_sink_tile, 0)) {
            __syncthreads();
            const bool is_sink_w = (kk < A.n_sink) && ((flags & (1 << (4 + kk))) != 0) &&
                                   (kk >= lo && kk < hi);
            if (is_sink_w) {
                int kl_sink = kl;
#if defined(__AMDGCN__)
                asm volatile("" : "+v"(kl_sink));
#endif
                {
                    const uint16_t* sk_src = pk_sink_kc(hp, HD, kk) + kl_sink * VPL;
                    float xk[VPL];
#pragma unroll
                    for (int j = 0; j < VPL; ++j) xk[j] = bf16_to_f32(sk_src[j]);
                    if constexpr (KV8 >= 3) {
                        if (A.rot_mask & 1) {
                            flip_nohoist<VPL>(xk, kl_sink * VPL);
                            r4d_fwht_wave<HD>(xk, kl);
#pragma unroll
                            for (int j = 0; j < VPL; ++j) xk[j] *= A.wht_norm;
                        }
                    }
                    uint4* kdst4 = (uint4*)(kb + w * KS + kl_sink * 32);
                    kdst4[0] = make_uint4(pack2(xk[0], xk[1]), pack2(xk[2], xk[3]),
                                          pack2(xk[4], xk[5]), pack2(xk[6], xk[7]));
                    kdst4[1] = make_uint4(pack2(xk[8], xk[9]), pack2(xk[10], xk[11]),
                                          pack2(xk[12], xk[13]), pack2(xk[14], xk[15]));
                }
                {
                    const uint16_t* sv_src = pk_sink_vc(hp, HD, kk) + kl_sink * VPL;
                    float xv[VPL];
#pragma unroll
                    for (int j = 0; j < VPL; ++j) xv[j] = bf16_to_f32(sv_src[j]);
                    if constexpr (KV8 >= 3) {
                        if (A.rot_mask & 2) {
                            flip_nohoist<VPL>(xv, kl_sink * VPL);
                            r4d_fwht_wave<HD>(xv, kl);
#pragma unroll
                            for (int j = 0; j < VPL; ++j) xv[j] *= A.wht_norm;
                        }
                    }
                    float inv_vsc = 1.0f;
                    if constexpr (KV8 >= 2) {
                        float vmax = 0.0f;
#pragma unroll
                        for (int j = 0; j < VPL; ++j) vmax = fmaxf(vmax, fabsf(xv[j]));
                        vmax = wave_max(vmax);
                        const float vsc_c = isfinite(vmax)
                                                ? fminf(fmaxf(vmax / 64.0f, 1e-4f), 65504.0f)
                                                : 0.0f;
                        const _Float16 vsc_h = (_Float16)vsc_c;
                        const float vsc = (float)vsc_h;
                        inv_vsc = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;
                        if (kl == 0) s_vsc[w] = vsc;
                    }
#pragma unroll
                    for (int j = 0; j < VPL; ++j)
                        *(uint16_t*)(vb + (kl_sink * VPL + j) * VS + w * 2) =
                            (uint16_t)f16_bits(xv[j] * inv_vsc);
                }
            }
        }
        __syncthreads();

        /* ---- Phase C: S^T = K * Q^T (8 WMMAs/slice — identical to stock bf16!). ---- */
        p_v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        {
            const unsigned char* ka = kb + n * KS + (sl * DQ + 8 * h) * 2;
#pragma unroll
            for (int kc = 0; kc < DQ / 16; ++kc)
                sacc = p_wmma_bf16(__builtin_bit_cast(p_v8s, *(const uint4*)(ka + kc * 32)), qf[kc], sacc);
        }
        s_x[(wave * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
        s_x[(wave * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        __syncthreads();
        float tot[8];
#pragma unroll
        for (int j = 0; j < NS; ++j) {
            float v[8];
            if (j == sl) {
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = sacc[e];
            } else {
                const float4 a = s_x[((rg * NS + j) * 2 + 0) * 32 + lane];
                const float4 b = s_x[((rg * NS + j) * 2 + 1) * 32 + lane];
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
                v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = (j == 0) ? v[e] : (tot[e] + v[e]);
        }

        /* ---- Phase D: Online softmax (branchless interior fast path for 99% of tiles). ---- */
        float sv[8], mx = -__builtin_inff();
        const int tb = ctx - qlen;
        const bool tree_tile = TREE && A.tpar && (k0 + 16 > tb);
        const bool interior = window <= 0 && !is_sink_tile && !tree_tile &&
                              k0 >= lo && k0 + 16 <= hi && (!causal || k0 + 15 <= qbase);
        if (__builtin_expect(interior, 1)) {
            const bool vis = rval && tok;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sv[e] = vis ? (tot[e] * A.qscale) : -__builtin_inff();
                mx = __builtin_fmaxf(mx, sv[e]);
            }
        } else {
            uint64_t tm_local = 0ull;
            bool tr_local = false;
            int wq_local = pos;
            if constexpr (TREE) {
                const int rel = pfirst + p;
                if (A.tpar && rval && rel < 64) {
                    int pj = s_tpar[rel];
                    if (pj != -2) {
                        uint64_t mk = 1ull << rel;
                        for (int at = rel; pj >= 0 && pj < at; ) {
                            mk |= 1ull << pj;
                            at = pj;
                            pj = s_tpar[pj];
                        }
                        tr_local = true;
                        tm_local = mk;
                        wq_local = s_tdepth[rel];
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int ke = k0 + 8 * h + e;
                const bool sink_e = is_sink_tile && ke < A.n_sink && ((flags & (1 << (4 + ke))) != 0);
                bool vis = rval && (tok || sink_e) && ke >= lo && ke < hi;
                if (causal) vis = vis && ke <= pos;
                if constexpr (TREE)
                    if (tr_local && vis && ke >= tb)
                        vis = (ke - tb < 64) && (((tm_local >> (ke - tb)) & 1ull) != 0);
                const int wpq = TREE ? wq_local : pos;
                if (window > 0) vis = vis && (wpq - ke < window) && (causal || ke - wpq < window);
                sv[e] = vis ? (tot[e] * A.qscale) : -__builtin_inff();
                mx = __builtin_fmaxf(mx, sv[e]);
            }
        }
        mx = __builtin_fmaxf(mx, shfl_xor(mx, 16));
        const float mn = __builtin_fmaxf(m, mx);
        const float corr = (mn == -__builtin_inff()) ? 1.0f : ex2(m - mn);
        float ps = 0.0f, ps_cent = 0.0f;
        p_v8h pf;
        if (__builtin_expect(!is_sink_tile, 1)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pe = (sv[e] == -__builtin_inff()) ? 0.0f : ex2(sv[e] - mn);
                pf[e] = (_Float16)pe;
                ps += (float)pf[e];
            }
            ps_cent = ps;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int ke = k0 + 8 * h + e;
                const bool sink_e = ke < A.n_sink && ((flags & (1 << (4 + ke))) != 0);
                const float pe = (sv[e] == -__builtin_inff()) ? 0.0f : ex2(sv[e] - mn);
                pf[e] = (_Float16)pe;
                const float pef = (float)pf[e];
                ps += pef;
                if (!sink_e) ps_cent += pef;
            }
        }
        l = l * corr + ps;
        l_cent = l_cent * corr + ps_cent;
        m = mn;

        float tile_vmax = 0.0f;
        if constexpr (KV8 >= 2) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float vs = s_vsc[8 * h + e];
                if ((float)pf[e] != 0.0f) tile_vmax = __builtin_fmaxf(tile_vmax, fabsf(vs));
            }
            tile_vmax = __builtin_fmaxf(tile_vmax, shfl_xor(tile_vmax, 16));
            const float inv_vmax = (tile_vmax > 0.0f && isfinite(tile_vmax)) ? (1.0f / tile_vmax) : 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pe = (float)pf[e];
                const float vs = s_vsc[8 * h + e];
                pf[e] = (pe != 0.0f && inv_vmax != 0.0f)
                            ? (_Float16)(pe * (vs * inv_vmax))
                            : (_Float16)0.0f;
            }
        }

        /* ---- Phase E: O^T += V^T * P^T (8 WMMAs/slice — identical to stock bf16/i6-4r!). ---- */
        const unsigned char* va = vb + (sl * DQ + n) * VS + h * 16;
        if constexpr (KV8 >= 2) {
            if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
                for (int mc = 0; mc < DQ / 16; ++mc) oacc[mc] *= corr;
            }
            if (__builtin_amdgcn_ballot_w32(tile_vmax > 0.0f) != 0) {
#pragma unroll
                for (int mc = 0; mc < DQ / 16; ++mc) {
                    p_v8f ot;
#pragma unroll
                    for (int e = 0; e < 8; ++e) ot[e] = 0.0f;
                    ot = p_wmma_f16(__builtin_bit_cast(p_v8h, *(const uint4*)(va + mc * 16 * VS)), pf, ot);
                    oacc[mc] += ot * tile_vmax;
                }
            }
        } else {
#pragma unroll
            for (int mc = 0; mc < DQ / 16; ++mc) {
                oacc[mc] *= corr;
                oacc[mc] = p_wmma_f16(__builtin_bit_cast(p_v8h, *(const uint4*)(va + mc * 16 * VS)), pf, oacc[mc]);
            }
        }
    }

    const float lt2 = l + shfl_xor(l, 16);
    const float lct2 = l_cent + shfl_xor(l_cent, 16);

    if constexpr (SPLIT) {
        if (rval) {
            const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + r;
            float* pp = A.part + slot * (HD + 4);
            if (sl == 0 && h == 0) {
                pp[HD]     = m;
                pp[HD + 1] = lt2;
                pp[HD + 2] = lct2 * vds;
            }
            if (m != -__builtin_inff()) {
#pragma unroll
                for (int mc = 0; mc < DQ / 16; ++mc) {
                    const int dbase = sl * DQ + mc * 16 + 8 * h;
                    *(float4*)(pp + dbase + 0) = make_float4(
                        oacc[mc][0] * vds, oacc[mc][1] * vds,
                        oacc[mc][2] * vds, oacc[mc][3] * vds);
                    *(float4*)(pp + dbase + 4) = make_float4(
                        oacc[mc][4] * vds, oacc[mc][5] * vds,
                        oacc[mc][6] * vds, oacc[mc][7] * vds);
                }
            }
        }
        return;
    }

    const float inv = (rval && lt2 > 0.0f) ? (vds / lt2) : 0.0f;
    const float w_mu = (mu_act && rval && lt2 > 0.0f) ? (vds * lct2 / lt2) : 0.0f;

    if constexpr (KV8 >= 3) {
        if (A.rot_mask & 2) {
            for (int rp = 0; rp < RG; ++rp) {
                __syncthreads();
                if (rg == rp) {
                    float* orow = &u_kv.wht[n][sl * DQ + 8 * h];
#pragma unroll
                    for (int mc = 0; mc < DQ / 16; ++mc) {
                        float* om = orow + mc * 16;
#pragma unroll
                        for (int e = 0; e < 8; ++e) om[e] = (inv != 0.0f) ? (oacc[mc][e] * inv) : 0.0f;
                    }
                    if (sl == 0 && h == 0) ((float*)s_x)[n] = w_mu;
                }
                __syncthreads();
                const int rr = rp * 16 + wave;
                const int pr = rr / GQA, gr = rr - pr * GQA;
                if (pr < npos) {
                    float x[VPL];
#pragma unroll
                    for (int j = 0; j < VPL; ++j) x[j] = u_kv.wht[wave][lane * VPL + j];
                    r4d_fwht_wave<HD>(x, lane);
#pragma unroll
                    for (int j = 0; j < VPL; ++j) x[j] *= A.wht_norm;
                    flip_nohoist<VPL>(x, lane * VPL);
                    const float wm = ((float*)s_x)[wave];
                    if (mu_act && wm != 0.0f) {
#pragma unroll
                        for (int j = 0; j < VPL; ++j)
                            x[j] = __builtin_fmaf(wm, muv_g[lane * VPL + j], x[j]);
                    }
                    uint16_t* opr = A.out + (long long)(tok0 + pr) * A.o_rs +
                                    (long long)(kh * GQA + gr) * A.o_hs + lane * VPL;
                    *(uint4*)(opr)     = make_uint4(pack2(x[0], x[1]), pack2(x[2], x[3]),
                                                    pack2(x[4], x[5]), pack2(x[6], x[7]));
                    *(uint4*)(opr + 8) = make_uint4(pack2(x[8], x[9]), pack2(x[10], x[11]),
                                                    pack2(x[12], x[13]), pack2(x[14], x[15]));
                }
            }
            return;
        }
    }
    if (rval) {
        uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs +
                       (long long)(kh * GQA + g) * A.o_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc) {
            float y[8];
            const int dbase = sl * DQ + mc * 16 + 8 * h;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = oacc[mc][e] * inv;
                if (mu_act && w_mu != 0.0f) v = __builtin_fmaf(w_mu, muv_g[dbase + e], v);
                y[e] = v;
            }
            *(uint4*)(op + mc * 16) = make_uint4(pack2(y[0], y[1]), pack2(y[2], y[3]),
                                                 pack2(y[4], y[5]), pack2(y[6], y[7]));
        }
    }
}

template <int GQA, int KV8, bool TREE = false, bool SPLIT = false>
__global__ __launch_bounds__(kWThreads)
__attribute__((amdgpu_waves_per_eu(8)))
void prokv_attn_wmma_kernel(ProkvAttnArgs A) {
    prokv_attn_wmma_body<GQA, KV8, TREE, SPLIT>(A);
}

/* ---- Host launchers ---- */
static bool head_view_p(const RadTensor* t, int64_t heads, int64_t hd, int64_t* rows, int64_t* rs,
                        int64_t* hs) {
    if (t->rank >= 3) {
        const uint32_t k = t->rank;
        if (t->shape[k - 1] != hd || t->shape[k - 2] != heads || t->stride[k - 1] != 1) return false;
        int64_t n = 1;
        for (uint32_t i = 0; i + 2 < k; ++i) n *= t->shape[i];
        for (uint32_t i = 0; i + 3 < k; ++i)
            if (t->shape[i] > 1 && t->stride[i] != t->stride[i + 1] * t->shape[i + 1]) return false;
        *rows = n; *rs = t->stride[k - 3]; *hs = t->stride[k - 2];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * hd || t->stride[1] != 1) return false;
        *rows = t->shape[0]; *rs = t->stride[0]; *hs = hd;
        return true;
    }
    if (t->rank == 1) {
        if (t->shape[0] % (heads * hd)) return false;
        *rows = t->shape[0] / (heads * hd); *rs = heads * hd; *hs = hd;
        return true;
    }
    return false;
}

static constexpr int64_t prokv_part_bytes() {
    return (int64_t)kPartBudget * 16 * (512 + 4) * (int64_t)sizeof(float);
}
static constexpr int64_t prokv_scratch_need() {
    return prokv_part_bytes() + (int64_t)kTinfoMax * 3 * (int64_t)sizeof(int);
}

template <int GQA, int KV8, bool TREE>
static int launch_prokv_attn(const RadArgs* a, RadStream stream) {
    constexpr int HD = 512, R = 16, BK = 16, BQ = R / GQA, ESZ = KV8 ? 1 : 2;
    constexpr int SLOT_E = KV8 == 5 ? (HD * 5 / 4 + 4)
                         : KV8 == 4 ? (HD * 3 / 2 + 4)
                         : KV8 == 3 ? (HD + 4)
                                    : (2 * HD + (KV8 == 2 ? 4 : 0));
    constexpr uint32_t WANT_DT = KV8 == 5 ? (uint32_t)RAD_I6_4R
                               : KV8 == 4 ? (uint32_t)RAD_I6R
                               : KV8 == 3 ? (uint32_t)RAD_I4R
                               : KV8 == 2 ? (uint32_t)RAD_I8
                                          : (uint32_t)RAD_BF16;
    const int need = TREE ? 11 : 10;
    if (!a || a->n_t < need) return RAD_E_INVAL;
    const RadTensor* q    = rad_arg_in(a, 0);
    const RadTensor* kv   = rad_arg_in(a, 1);
    const RadTensor* bt   = rad_arg_in(a, 2);
    const RadTensor* su   = rad_arg_in(a, 3);
    const RadTensor* kd   = rad_arg_in(a, 4);
    const RadTensor* vd   = rad_arg_in(a, 5);
    const RadTensor* cu   = rad_arg_in(a, 6);
    const RadTensor* o    = rad_arg_in(a, 7);
    const RadTensor* tp   = TREE ? rad_arg_in(a, 8) : nullptr;
    const RadTensor* sidx = rad_arg_in(a, TREE ? 9 : 8);
    const RadTensor* st   = rad_arg_in(a, TREE ? 10 : 9);
    if (!q || !kv || !bt || !su || !o || !sidx || !st) return RAD_E_INVAL;
    if (TREE && (!tp || !tp->data || tp->dtype != RAD_I32)) return RAD_E_INVAL;
    if (rad_args_geti_or(a, "head_dim", HD) != HD || rad_args_geti_or(a, "gqa", GQA) != GQA ||
        rad_args_geti_or(a, "block_size", 16) != 16)
        return RAD_E_SHAPE;
    if (q->dtype != RAD_BF16 || o->dtype != RAD_BF16 || kv->dtype != WANT_DT) return RAD_E_DTYPE;
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32 || (cu && cu->dtype != RAD_I32) ||
        sidx->dtype != RAD_I32 || st->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const long long causal = rad_args_geti_or(a, "causal", 1);
    const long long window = rad_args_geti_or(a, "window", 0);
    const long long n_sink = rad_args_geti_or(a, "n_sink", 0);
    const long long prokv  = rad_args_geti_or(a, "prokv", 0);
    const long long rot    = rad_args_geti_or(a, "rotary_dim", 128);
    const char* lad        = rad_args_gets(a, "ladder");
    if (lad && std::strcmp(lad, "head") != 0) return RAD_E_UNSUPPORTED;
    const long long den    = HD;
    if (TREE && causal != 1) return RAD_E_UNSUPPORTED;
    if (n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK || rot <= 0 || rot > 128 || (rot & 1))
        return RAD_E_SHAPE;
    if (kd || vd) return RAD_E_UNSUPPORTED;

    if (kv->rank != 4 || kv->shape[2] != 16 || kv->shape[3] != SLOT_E ||
        kv->stride[3] != 1 || kv->stride[2] != SLOT_E)
        return RAD_E_SHAPE;
    const int64_t kvh = kv->shape[1];
    if (kvh <= 0 || kvh > 65535) return RAD_E_SHAPE;
    if (st->rank != 4 || st->shape[0] <= 0 || st->shape[1] != kvh ||
        st->shape[2] != RAD_PROKV_STATE_ROWS || st->shape[3] != HD ||
        st->stride[3] != 1 || st->stride[2] != HD ||
        st->stride[1] != RAD_PROKV_STATE_ROWS * HD ||
        st->stride[0] != kvh * RAD_PROKV_STATE_ROWS * HD)
        return RAD_E_SHAPE;
    if (!rad_ptr_aligned(st->data, 16)) return RAD_E_ALIGN;

    const int64_t qh = kvh * GQA;
    int64_t rows = 0, q_rs = 0, q_hs = 0, orows = 0, o_rs = 0, o_hs = 0;
    if (!head_view_p(q, qh, HD, &rows, &q_rs, &q_hs) || !head_view_p(o, qh, HD, &orows, &o_rs, &o_hs))
        return RAD_E_SHAPE;
    if (orows < rows) return RAD_E_SHAPE;
    if (rows == 0) return RAD_OK;
    if (TREE && rad_tensor_numel(tp) < rows) return RAD_E_SHAPE;
    const int64_t n_seq = rad_tensor_numel(su);
    if (n_seq <= 0 || n_seq > (1 << 24)) return RAD_E_SHAPE;

    int64_t max_blocks = 0, bt_rs = 0;
    if (bt->rank >= 2) {
        if (bt->stride[bt->rank - 1] != 1) return RAD_E_STRIDE;
        if (bt->shape[bt->rank - 2] < n_seq) return RAD_E_SHAPE;
        max_blocks = bt->shape[bt->rank - 1];
        bt_rs = bt->stride[bt->rank - 2];
    } else {
        if (rad_tensor_numel(bt) < n_seq) return RAD_E_SHAPE;
        max_blocks = rad_tensor_numel(bt) / n_seq;
        bt_rs = max_blocks;
    }
    if (max_blocks <= 0) return RAD_E_SHAPE;
    if ((sidx->rank >= 2 && sidx->shape[0] < n_seq) ||
        (sidx->rank < 2 && rad_tensor_numel(sidx) < n_seq))
        return RAD_E_SHAPE;
    const int64_t sidx_rs = sidx->rank >= 2 ? sidx->stride[0] : 1;

    if (!rad_ptr_aligned(q->data, 8) || !rad_ptr_aligned(o->data, 8) || (q_rs | q_hs | o_rs | o_hs) % 4)
        return RAD_E_ALIGN;
    if (!rad_ptr_aligned(kv->data, 16) || (kv->stride[0] * ESZ) % 16 || (kv->stride[1] * ESZ) % 16)
        return RAD_E_ALIGN;

    int64_t nt = 0, tps = 0, qlen_u = 0;
    if (!cu) {
        if (rows % n_seq) return RAD_E_SHAPE;
        qlen_u = rows / n_seq;
        if (TREE && qlen_u > 64) return RAD_E_SHAPE;
        tps = (qlen_u + BQ - 1) / BQ;
        nt = n_seq * tps;
    } else {
        if (rad_tensor_numel(cu) != n_seq + 1) return RAD_E_SHAPE;
        int64_t qmax = rad_args_geti_or(a, "q_len", rows);
        if (qmax <= 0 || qmax > rows) qmax = rows;
        if (TREE && qmax > 64) return RAD_E_SHAPE;
        const int64_t b1 = (rows + n_seq * (BQ - 1)) / BQ;
        const int64_t b2 = n_seq * ((qmax + BQ - 1) / BQ);
        nt = b1 < b2 ? b1 : b2;
    }
    if (nt <= 0) return RAD_OK;

    const double scale  = rad_args_getf_or(a, "scale", 1.0);
    const double theta  = rad_args_getf_or(a, "theta", 1000000.0);
    const double rscale = rad_args_getf_or(a, "rope_scale", 1.0);

    /* WMMA fast path:
     *   (1) Non-tree prefill steps (qmax >= 64, 16B aligned, n_split=1).
     *   (2) Long-context DFlash2 linear & tree verify for rotated KV (qmax >= BQW, span >= 1024,
     *       16B aligned) using R=64 Split-KV WMMA + R=64 merge (4x fewer tiles -> ~4x faster
     *       than bf16 scalar at 32K/64K!). */
    if constexpr ((!TREE && (64 % GQA == 0)) ||
                  (TREE && (KV8 >= 3) && (GQA == 2 || GQA == 4 || GQA == 8))) {
        constexpr int BQW = 64 / GQA;
        constexpr bool CAN_SPLIT_WMMA = (KV8 >= 3) && (GQA == 2 || GQA == 4 || GQA == 8);
        int64_t qmax_w = cu ? rad_args_geti_or(a, "q_len", rows) : qlen_u;
        if (qmax_w <= 0 || qmax_w > rows) qmax_w = rows;
        const int64_t mc_w = rad_args_geti_or(a, "max_ctx", max_blocks * 16);
        const int64_t span_w = (window > 0 && window + BQW < mc_w) ? (window + BQW) : mc_w;
        const bool is_prefill_w = !TREE && qmax_w >= kWmmaMinQ && rows >= n_seq * (kWmmaMinQ / 2);
        const bool is_verify_w  = CAN_SPLIT_WMMA && qmax_w >= BQW && rows >= n_seq * BQW &&
                                  span_w >= 1024;
        const bool shaped = is_prefill_w || is_verify_w;
        const bool aligned = rad_ptr_aligned(q->data, 16) && rad_ptr_aligned(o->data, 16) &&
                             (q_rs | q_hs | o_rs | o_hs) % 8 == 0;
        if (shaped && aligned) {
            int64_t ntw = 0, tpsw = 0;
            if (!cu) { tpsw = (qlen_u + BQW - 1) / BQW; ntw = n_seq * tpsw; }
            else {
                const int64_t b1 = (rows + n_seq * (BQW - 1)) / BQW;
                const int64_t b2 = n_seq * ((qmax_w + BQW - 1) / BQW);
                ntw = b1 < b2 ? b1 : b2;
            }
            int64_t nsw = 1;
            if constexpr (CAN_SPLIT_WMMA) {
                if (!is_prefill_w) {
                    constexpr int64_t kWPartBudget = kPartBudget / 4; /* 64 WGs x 64 rows = 4096 rows */
                    const int64_t pairsw = ntw * kvh;
                    if (ntw < kTinfoMax && pairsw <= kWPartBudget) {
                        nsw = kWPartBudget / pairsw;
                        if (nsw > kMaxSplit) nsw = kMaxSplit;
                        const int64_t nktw = (span_w + BK - 1) / BK + 1;
                        if (nsw > nktw / 2) nsw = nktw / 2;
                        if (nsw < 1) nsw = 1;
                        if (nsw > 1 && (!a->scratch || a->scratch_bytes < prokv_scratch_need() ||
                                        !rad_ptr_aligned(a->scratch, 16)))
                            nsw = 1;
                    }
                }
            }
            ProkvAttnArgs W{};
            W.q = (const uint16_t*)q->data;         W.q_rs = q_rs; W.q_hs = q_hs;
            W.kv = (const unsigned char*)kv->data;  W.kv_sb = kv->stride[0]; W.kv_sh = kv->stride[1];
            W.bt = (const int*)bt->data;            W.bt_rs = bt_rs;
            W.seqused = (const int*)su->data;
            W.cu = cu ? (const int*)cu->data : nullptr;
            W.kdes = kd ? (const float*)kd->data : nullptr;
            W.vdes = vd ? (const float*)vd->data : nullptr;
            W.out = (uint16_t*)o->data;             W.o_rs = o_rs; W.o_hs = o_hs;
            W.part = nsw > 1 ? (float*)a->scratch : nullptr;
            W.tinfo = nsw > 1 ? (int*)((char*)a->scratch + prokv_part_bytes()) : nullptr;
            W.tpar = TREE ? (const int*)tp->data : nullptr;
            W.sidx = (const int*)sidx->data;        W.sidx_rs = (int)sidx_rs;
            W.st = (const int32_t*)st->data;        W.n_states = (int)st->shape[0];
            W.qscale = (float)(scale * 1.4426950408889634);
            W.theta = (float)theta;                 W.rscale = (float)rscale;
            W.nfreq = (int)(rot / 2);               W.den = (int)den;
            W.n_sink = (int)n_sink;                 W.prokv = (int)prokv;
            W.max_blocks = (int)max_blocks;         W.n_seq = (int)n_seq;
            W.q_len = (int)qlen_u;                  W.tps = (int)tpsw;
            W.kv_heads = (int)kvh;                  W.causal = (int)causal;
            W.window = (int)window;                 W.n_split = (int)nsw;
            W.rot_mask = (KV8 >= 3) ? rad_kv_i4r_rot_mask() : 0;
            W.wht_norm = (KV8 >= 3) ? rad_kv_i4r_norm(HD) : 1.0f;
            hipStream_t strm = (hipStream_t)stream;
            if constexpr (CAN_SPLIT_WMMA) {
                if (nsw > 1) {
                    R4D_KLAUNCH(R4D_KNAME(prokv_attn_wmma_kernel<GQA, KV8, TREE, true>),
                                dim3((unsigned)ntw, (unsigned)kvh, (unsigned)nsw),
                                dim3(kWThreads), strm, W);
                    R4D_KLAUNCH(R4D_KNAME(prokv_merge_kernel<GQA, true, 64>),
                                dim3((unsigned)ntw, (unsigned)kvh), dim3(kThreads), strm, W);
                } else {
                    R4D_KLAUNCH(R4D_KNAME(prokv_attn_wmma_kernel<GQA, KV8, TREE, false>),
                                dim3((unsigned)ntw, (unsigned)kvh, 1u),
                                dim3(kWThreads), strm, W);
                }
            } else {
                R4D_KLAUNCH(R4D_KNAME(prokv_attn_wmma_kernel<GQA, KV8, false, false>),
                            dim3((unsigned)ntw, (unsigned)kvh, 1u), dim3(kWThreads), strm, W);
            }
            return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
        }
    }

    int64_t ns = 1;
    const int64_t pairs = nt * kvh;
    if (pairs < kTinfoMax) {
        const int64_t budget = (KV8 == 0) ? 192 : kPartBudget;
        ns = budget / pairs;
        if (ns > kMaxSplit) ns = kMaxSplit;
        const int64_t span = window > 0 ? window + BQ
                                        : rad_args_geti_or(a, "max_ctx", max_blocks * 16);
        const int64_t nkt = (span + BK - 1) / BK + 1;
        if (ns > nkt / 2) ns = nkt / 2;
        if (ns < 1) ns = 1;
        if (ns > 1 && (!a->scratch || a->scratch_bytes < prokv_scratch_need() ||
                       !rad_ptr_aligned(a->scratch, 16)))
            ns = 1;
    }

    ProkvAttnArgs A{};
    A.q = (const uint16_t*)q->data;         A.q_rs = q_rs; A.q_hs = q_hs;
    A.kv = (const unsigned char*)kv->data;  A.kv_sb = kv->stride[0]; A.kv_sh = kv->stride[1];
    A.bt = (const int*)bt->data;            A.bt_rs = bt_rs;
    A.seqused = (const int*)su->data;
    A.cu = cu ? (const int*)cu->data : nullptr;
    A.kdes = kd ? (const float*)kd->data : nullptr;
    A.vdes = vd ? (const float*)vd->data : nullptr;
    A.out = (uint16_t*)o->data;             A.o_rs = o_rs; A.o_hs = o_hs;
    A.part = ns > 1 ? (float*)a->scratch : nullptr;
    A.tinfo = ns > 1 ? (int*)((char*)a->scratch + prokv_part_bytes()) : nullptr;
    A.tpar = TREE ? (const int*)tp->data : nullptr;
    A.sidx = (const int*)sidx->data;        A.sidx_rs = (int)sidx_rs;
    A.st = (const int32_t*)st->data;        A.n_states = (int)st->shape[0];
    A.qscale = (float)(scale * 1.4426950408889634);
    A.theta = (float)theta;                 A.rscale = (float)rscale;
    A.nfreq = (int)(rot / 2);               A.den = (int)den;
    A.n_sink = (int)n_sink;                 A.prokv = (int)prokv;
    A.max_blocks = (int)max_blocks;         A.n_seq = (int)n_seq;
    A.q_len = (int)qlen_u;                  A.tps = (int)tps;
    A.kv_heads = (int)kvh;                  A.causal = (int)causal;
    A.window = (int)window;                 A.n_split = (int)ns;
    A.rot_mask = (KV8 >= 3) ? rad_kv_i4r_rot_mask() : 0;
    A.wht_norm = (KV8 >= 3) ? rad_kv_i4r_norm(HD) : 1.0f;

    hipStream_t strm = (hipStream_t)stream;
    const bool chain = (GQA == 2 || GQA == 4 || GQA == 8) &&
                       rad_args_geti_or(a, "chain", 0) != 0 && rows <= 64;
    if constexpr (GQA == 2 || GQA == 4 || GQA == 8) {
        if (chain)
            R4D_KLAUNCH(R4D_KNAME(r4dchain_attn_prokv<GQA, KV8, TREE>),
                        dim3((unsigned)nt, (unsigned)kvh, (unsigned)ns), dim3(kThreads), strm, A);
        else
            R4D_KLAUNCH(R4D_KNAME(prokv_attn_scalar_kernel<GQA, KV8, TREE>),
                        dim3((unsigned)nt, (unsigned)kvh, (unsigned)ns), dim3(kThreads), strm, A);
    } else {
        R4D_KLAUNCH(R4D_KNAME(prokv_attn_scalar_kernel<GQA, KV8, TREE>),
                    dim3((unsigned)nt, (unsigned)kvh, (unsigned)ns), dim3(kThreads), strm, A);
    }
    if (ns > 1) {
        constexpr bool ROT_OUT = (KV8 >= 3);
        if constexpr (GQA == 2 || GQA == 4 || GQA == 8) {
            if (chain)
                R4D_KLAUNCH(R4D_KNAME(r4dchain_merge_prokv<GQA, ROT_OUT>),
                            dim3((unsigned)nt, (unsigned)kvh), dim3(kThreads), strm, A);
            else
                R4D_KLAUNCH(R4D_KNAME(prokv_merge_kernel<GQA, ROT_OUT>),
                            dim3((unsigned)nt, (unsigned)kvh), dim3(kThreads), strm, A);
        } else {
            R4D_KLAUNCH(R4D_KNAME(prokv_merge_kernel<GQA, ROT_OUT>),
                        dim3((unsigned)nt, (unsigned)kvh), dim3(kThreads), strm, A);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  /* namespace r4d_prokv */

extern "C" {

int r4d_rad_gemma4_prokv_update(const RadArgs* a, RadStream stream) {
    const RadTensor* k    = r4d_opt(a, 0);
    const RadTensor* kw   = r4d_opt(a, 1);
    const RadTensor* pos  = r4d_opt(a, 2);
    const RadTensor* cus  = r4d_opt(a, 3);
    const RadTensor* sidx = r4d_opt(a, 4);
    const RadTensor* st   = r4d_opt(a, 5);
    if (!k || !kw || !pos || !cus || !sidx || !st) return R4D_NO(RAD_E_INVAL);
    const long long hd = r4d_geti_or(a, "head_dim", 0);
    const long long nkv = r4d_geti_or(a, "n_head_kv", 0);
    if (hd != 512 || nkv <= 0) return R4D_NO(RAD_E_SHAPE);
    if (k->dtype != RAD_BF16 || (kw->dtype != RAD_BF16 && kw->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);
    if (pos->dtype != RAD_I32 || cus->dtype != RAD_I32 || sidx->dtype != RAD_I32 || st->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    if (st->rank != 4 || st->shape[0] <= 0 || st->shape[1] != nkv ||
        st->shape[2] != RAD_PROKV_STATE_ROWS || st->shape[3] != hd ||
        st->stride[3] != 1 || st->stride[2] != hd ||
        st->stride[1] != RAD_PROKV_STATE_ROWS * hd ||
        st->stride[0] != nkv * RAD_PROKV_STATE_ROWS * hd)
        return R4D_NO(RAD_E_SHAPE);
    if (!rad_ptr_aligned(st->data, 16)) return R4D_NO(RAD_E_ALIGN);
    long long M = 0;
    const long long k_ld = r4d_rows_pitch(k, nkv * hd, &M);
    const long long n_seq = r4d_numel(cus) - 1;
    if (k_ld < 0 || M <= 0 || n_seq <= 0 || r4d_numel(pos) < M || r4d_numel(kw) != hd)
        return R4D_NO(RAD_E_SHAPE);
    if ((sidx->rank >= 2 && sidx->shape[0] < n_seq) || (sidx->rank < 2 && r4d_numel(sidx) < n_seq))
        return R4D_NO(RAD_E_SHAPE);
    if ((pos->rank >= 1 && pos->stride[pos->rank - 1] != 1) ||
        (cus->rank >= 1 && cus->stride[cus->rank - 1] != 1))
        return R4D_NO(RAD_E_STRIDE);
    const int sidx_rs = (int)(sidx->rank >= 2 ? sidx->stride[0] : 1);
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const int n_sink = (int)r4d_geti_or(a, "n_sink", 0);
    const int prokv = (int)r4d_geti_or(a, "prokv", 0);
    if (n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK) return R4D_NO(RAD_E_SHAPE);
    const int wf32 = (kw->dtype == RAD_F32) ? 1 : 0;
    R4D_KLAUNCH(R4D_KNAME(r4d_prokv::prokv_update_kernel<512>),
                dim3((unsigned)(n_seq * nkv)), dim3(512), (hipStream_t)stream,
                (const uint16_t*)r4d_p(k), r4d_p(kw), (const int32_t*)r4d_p(pos),
                (const int32_t*)r4d_p(cus), (const int32_t*)r4d_p(sidx), (int32_t*)r4d_wp(st),
                (int)n_seq, (int)nkv, (int)st->shape[0], sidx_rs, (uint32_t)k_ld, (int)M,
                eps, wadd, n_sink, prokv, wf32);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

int r4d_rad_gemma4_prokv_qnr_store(const RadArgs* a, RadStream stream) {
    const RadTensor* q    = r4d_opt(a, 0);
    const RadTensor* k    = r4d_opt(a, 1);
    const RadTensor* v    = r4d_opt(a, 2);
    const RadTensor* pos  = r4d_opt(a, 3);
    const RadTensor* qw   = r4d_opt(a, 4);
    const RadTensor* kw   = r4d_opt(a, 5);
    const RadTensor* sm   = r4d_opt(a, 6);
    const RadTensor* kv   = r4d_opt(a, 7);
    const RadTensor* cus  = r4d_opt(a, 8);
    const RadTensor* su   = r4d_opt(a, 9);
    const RadTensor* sidx = r4d_opt(a, 10);
    const RadTensor* st   = r4d_opt(a, 11);
    if (!q || !k || !v || !pos || !qw || !kw || !sm || !kv || !cus || !su || !sidx || !st)
        return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (qw->dtype != kw->dtype || (qw->dtype != RAD_BF16 && qw->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);
    if (pos->dtype != RAD_I32 || sm->dtype != RAD_I32 || cus->dtype != RAD_I32 ||
        su->dtype != RAD_I32 || sidx->dtype != RAD_I32 || st->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    const long long hd  = r4d_geti_or(a, "head_dim", 0);
    const long long nq  = r4d_geti_or(a, "n_head", 0);
    const long long nkv = r4d_geti_or(a, "n_head_kv", 0);
    const long long rot = r4d_geti_or(a, "rotary_dim", hd);
    const long long vk  = r4d_geti_or(a, "v_from_k", 1);
    const long long bs  = r4d_geti_or(a, "block_size", 0);
    const int n_sink    = (int)r4d_geti_or(a, "n_sink", 0);
    const int prokv     = (int)r4d_geti_or(a, "prokv", 0);
    const char* lad     = r4d_gets(a, "ladder");
    if (lad && std::strcmp(lad, "head") != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    if (hd != 512 || !vk || nq < 0 || nkv <= 0 || bs <= 0 || rot <= 0 || rot > 128 || (rot & 1) ||
        n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t row_e = rad_kv_row_elems(kv->dtype, hd);
    if (kv->rank != 4 || kv->shape[0] <= 0 || kv->shape[1] != nkv || kv->shape[2] != bs ||
        kv->shape[3] != row_e || kv->stride[3] != 1 || kv->stride[2] != row_e ||
        kv->stride[1] != bs * row_e || kv->stride[0] != nkv * bs * row_e)
        return R4D_NO(RAD_E_SHAPE);
    if (st->rank != 4 || st->shape[0] <= 0 || st->shape[1] != nkv ||
        st->shape[2] != RAD_PROKV_STATE_ROWS || st->shape[3] != hd ||
        st->stride[3] != 1 || st->stride[2] != hd ||
        st->stride[1] != RAD_PROKV_STATE_ROWS * hd ||
        st->stride[0] != nkv * RAD_PROKV_STATE_ROWS * hd)
        return R4D_NO(RAD_E_SHAPE);
    if (!rad_ptr_aligned(st->data, 16)) return R4D_NO(RAD_E_ALIGN);

    long long M = 0, Mk = 0, Mv = 0;
    const long long q_ld = nq ? r4d_rows_pitch(q, nq * hd, &M) : 0;
    const long long k_ld = r4d_rows_pitch(k, nkv * hd, &Mk);
    const long long v_ld = r4d_rows_pitch(v, nkv * hd, &Mv);
    if (!nq) M = Mk;
    const long long n_seq = r4d_numel(su);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0 || M <= 0 || Mk != M || Mv != M ||
        n_seq <= 0 || r4d_numel(cus) != n_seq + 1 || r4d_numel(pos) < M || r4d_numel(sm) < M ||
        r4d_numel(qw) != hd || r4d_numel(kw) != hd)
        return R4D_NO(RAD_E_SHAPE);
    if ((sidx->rank >= 2 && sidx->shape[0] < n_seq) || (sidx->rank < 2 && r4d_numel(sidx) < n_seq))
        return R4D_NO(RAD_E_SHAPE);
    if ((pos->rank >= 1 && pos->stride[pos->rank - 1] != 1) ||
        (sm->rank >= 1 && sm->stride[sm->rank - 1] != 1) ||
        (cus->rank >= 1 && cus->stride[cus->rank - 1] != 1) ||
        (su->rank >= 1 && su->stride[su->rank - 1] != 1))
        return R4D_NO(RAD_E_STRIDE);

    const long long den = hd;
    const long long nfreq = rot / 2;
    const long long rot_l = hd;
    const float eps   = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd  = (float)r4d_getf(a, "wadd", 0.0);
    const float theta = (float)r4d_getf(a, "theta", 1000000.0);
    const float rsc   = (float)r4d_getf(a, "scale", 1.0);
    const int wf32    = (qw->dtype == RAD_F32) ? 1 : 0;
    const int sidx_rs = (int)(sidx->rank >= 2 ? sidx->stride[0] : 1);
    const float wht_norm = rad_kv_i4r_norm(512);
    const int rot_mask   = rad_kv_i4r_rot_mask();
    const dim3 grid((unsigned)(M * (nq + nkv)));
    hipStream_t strm = (hipStream_t)stream;

#define R4D_PROKV_QNR_L(MODE_)                                                                    \
    R4D_KLAUNCH(R4D_KNAME(r4d_prokv::prokv_qnr_store_kernel<512, MODE_>),                         \
                grid, dim3(512), strm,                                                            \
                (uint16_t*)r4d_wp(q), (uint16_t*)r4d_wp(k), (uint16_t*)r4d_wp(v),                 \
                (const int32_t*)r4d_p(pos), r4d_p(qw), r4d_p(kw), (const int32_t*)r4d_p(sm),      \
                r4d_wp(kv), (const int32_t*)r4d_p(cus), (const int32_t*)r4d_p(su),                \
                (const int32_t*)r4d_p(sidx), (int32_t*)r4d_wp(st),                                \
                (int)nq, (int)nkv, (int)n_seq, (int)st->shape[0], sidx_rs,                        \
                (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, (int)M,                           \
                (uint32_t)bs, (uint32_t)kv->shape[0],                                             \
                eps, wadd, (uint32_t)rot_l, (uint32_t)nfreq, (int)den, theta, rsc, wf32,          \
                n_sink, prokv, wht_norm, rot_mask)

    if      (kv->dtype == RAD_BF16)  R4D_PROKV_QNR_L(0);
    else if (kv->dtype == RAD_I8)    R4D_PROKV_QNR_L(2);
    else if (kv->dtype == RAD_I4R)   R4D_PROKV_QNR_L(3);
    else if (kv->dtype == RAD_I6R)   R4D_PROKV_QNR_L(4);
    else if (kv->dtype == RAD_I6_4R) R4D_PROKV_QNR_L(5);
    else return R4D_NO(RAD_E_DTYPE);
#undef R4D_PROKV_QNR_L
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

#define R4D_PROKV_ATTN_DEF(G)                                                                     \
    int r4d_rad_attn_prokv_h512_gqa##G##_bf16(const RadArgs* a, RadStream s) {                    \
        return r4d_prokv::launch_prokv_attn<G, 0, false>(a, s);                                   \
    }                                                                                             \
    int r4d_rad_attn_prokv_h512_gqa##G##_i8(const RadArgs* a, RadStream s) {                      \
        return r4d_prokv::launch_prokv_attn<G, 2, false>(a, s);                                   \
    }                                                                                             \
    int r4d_rad_attn_prokv_h512_gqa##G##_i4r(const RadArgs* a, RadStream s) {                     \
        return r4d_prokv::launch_prokv_attn<G, 3, false>(a, s);                                   \
    }                                                                                             \
    int r4d_rad_attn_prokv_h512_gqa##G##_i6r(const RadArgs* a, RadStream s) {                     \
        return r4d_prokv::launch_prokv_attn<G, 4, false>(a, s);                                   \
    }                                                                                             \
    int r4d_rad_attn_prokv_h512_gqa##G##_i64r(const RadArgs* a, RadStream s) {                    \
        return r4d_prokv::launch_prokv_attn<G, 5, false>(a, s);                                   \
    }                                                                                             \
    int r4d_rad_attn_prokv_tree_h512_gqa##G##_bf16(const RadArgs* a, RadStream s) {               \
        return r4d_prokv::launch_prokv_attn<G, 0, true>(a, s);                                    \
    }                                                                                             \
    int r4d_rad_attn_prokv_tree_h512_gqa##G##_i8(const RadArgs* a, RadStream s) {                 \
        return r4d_prokv::launch_prokv_attn<G, 2, true>(a, s);                                    \
    }                                                                                             \
    int r4d_rad_attn_prokv_tree_h512_gqa##G##_i4r(const RadArgs* a, RadStream s) {                \
        return r4d_prokv::launch_prokv_attn<G, 3, true>(a, s);                                    \
    }                                                                                             \
    int r4d_rad_attn_prokv_tree_h512_gqa##G##_i6r(const RadArgs* a, RadStream s) {                \
        return r4d_prokv::launch_prokv_attn<G, 4, true>(a, s);                                    \
    }                                                                                             \
    int r4d_rad_attn_prokv_tree_h512_gqa##G##_i64r(const RadArgs* a, RadStream s) {               \
        return r4d_prokv::launch_prokv_attn<G, 5, true>(a, s);                                    \
    }
R4D_PROKV_ATTN_DEF(1) R4D_PROKV_ATTN_DEF(2) R4D_PROKV_ATTN_DEF(4)
R4D_PROKV_ATTN_DEF(8) R4D_PROKV_ATTN_DEF(16)
#undef R4D_PROKV_ATTN_DEF

int64_t r4d_rad_attn_prokv_h512_scratch(const RadArgs*) {
    return r4d_prokv::prokv_scratch_need();
}

}  /* extern "C" */

#endif /* RAD_OMNI_ONLY */
