/* bw_audio_gram.cu -- NVIDIA Ada (sm_89) & Blackwell (sm_120) CUDA kernels for:
 *   1. gram_accum     : GPTQ calibration Hessian H += X^T X in FP32 (bf16 via cuBLASLt BF16->FP32
 *                       GEMM or spill-free tiled SMEM fallback; fp8a8 & i8a8 via tiled SMEM kernel,
 *                       supporting upper-triangle skip).
 *   2. rel_sinusoid   : Gemma 4 audio sinusoidal relative-position table (bit-exact FP32 sin/cos).
 *   3. conv2d         : Segment-wise 2D convolution over (time, width) channels-innermost with
 *                       device-side cu_seqlens binary search (CUDA-Graph safe), optional valid mask,
 *                       t_last, stride_w, groups, optional bias, and optional exact GELU.
 *   4. attn_local_rel : Gemma 4 audio USM conformer local attention with relative-position term,
 *                       rounded softplus(pds), tanh softcap, and online softmax (0 B spills).
 */
#include "bw_common.cuh"

#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ================================================================== helpers */

static inline int64_t rows_of_tensor(const RadTensor* t, int64_t cols) {
    if (!t || cols <= 0) return 0;
    const int64_t n = rad_tensor_numel(t);
    if (n <= 0 || (n % cols) != 0) return 0;
    return n / cols;
}

struct Flat2D {
    uint32_t dt;
    uint32_t pad_;
    int64_t  rs; /* row stride */
    int64_t  ls; /* col/last stride */
};
static_assert(sizeof(Flat2D) == 2 * sizeof(uint32_t) + 2 * sizeof(int64_t),
              "Flat2D must have zero implicit padding for CUDA Graph tape_diff");

static inline bool try_flat_2d(const RadTensor* t, int64_t cols, Flat2D* out) {
    if (!t || cols <= 0 || t->rank == 0) return false;
    out->dt   = t->dtype;
    out->pad_ = 0u;
    if (t->rank == 1) {
        out->ls = t->stride[0];
        out->rs = cols * t->stride[0];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] == cols) {
            out->rs = t->stride[0];
            out->ls = t->stride[1];
            return true;
        }
        if (t->shape[0] * t->shape[1] == cols &&
            (t->shape[0] == 1 || t->stride[0] == t->shape[1] * t->stride[1])) {
            out->rs = 0;
            out->ls = t->stride[1];
            return true;
        }
        return false;
    }
    int64_t ld = 0;
    if (bw::is_uniform_2d(t, cols, &ld)) {
        out->rs = ld;
        out->ls = 1;
        return true;
    }
    return false;
}

static inline bool try_flat_1d(const RadTensor* t, int64_t* out_ls) {
    if (!t) { *out_ls = 1; return true; }
    if (t->rank == 1) { *out_ls = t->stride[0]; return true; }
    if (bw::is_contig_tensor(t)) { *out_ls = 1; return true; }
    return false;
}

__device__ __forceinline__ float ld_fdt(uint32_t dt, const void* p, int64_t idx) {
    if (dt == RAD_BF16) return bw::bf16_to_f32(static_cast<const uint16_t*>(p)[idx]);
    if (dt == RAD_F16)  return bw::f16_to_f32(static_cast<const uint16_t*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

__device__ __forceinline__ void st_fdt(uint32_t dt, void* p, int64_t idx, float v) {
    if (dt == RAD_BF16)     static_cast<uint16_t*>(p)[idx] = bw::f32_to_bf16(v);
    else if (dt == RAD_F16) static_cast<uint16_t*>(p)[idx] = bw::f32_to_f16(v);
    else                    static_cast<float*>(p)[idx]    = v;
}

__device__ __forceinline__ float round_fdt(uint32_t dt, float v) {
    if (dt == RAD_BF16) return bw::bf16_to_f32(bw::f32_to_bf16(v));
    if (dt == RAD_F16)  return bw::f16_to_f32(bw::f32_to_f16(v));
    return v;
}

__device__ __forceinline__ float bw_exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__device__ __forceinline__ float bw_softplus_20(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* Stack-free double-precision Cody-Waite range reduction + Taylor polynomial on [-pi/4, pi/4]:
 * < 0.001 ULP in FP32 across |ang| <= 1e12, avoiding libdevice sinf/cosf's 32 B Payne-Hanek
 * local stack array (0 B STACK, 0 B LOCAL on both sm_89 and sm_120). */
__device__ __forceinline__ void bw_sincosf_nostack(float ang, float* out_s, float* out_c) {
    constexpr double kTwoOverPi = 0.6366197723675813430755350534900574;
    constexpr double kPiOver2Hi = 1.570796326734125614166259765625;
    constexpr double kPiOver2Lo = 6.077100506506192249321276909255e-11;
    const double x  = static_cast<double>(ang);
    const double qd = rint(x * kTwoOverPi);
    const int64_t q = static_cast<int64_t>(qd);
    const double r  = fma(-qd, kPiOver2Lo, fma(-qd, kPiOver2Hi, x));
    const double r2 = r * r;
    const double s  = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 +
                        r2 * (1.0 / 362880.0 - r2 * (1.0 / 39916800.0))))));
    const double c  = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 +
                        r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0 + r2 * (1.0 / 479001600.0))))));
    const int quad = static_cast<int>(q & 3);
    double sv = s, cv = c;
    if (quad == 1)      { sv =  c; cv = -s; }
    else if (quad == 2) { sv = -s; cv = -c; }
    else if (quad == 3) { sv = -c; cv =  s; }
    *out_s = static_cast<float>(sv);
    *out_c = static_cast<float>(cv);
}

/* ================================================================== 1. gram_accum */

struct GramAccumCfg {
    int64_t        M;
    int64_t        N;
    int64_t        group;
    int64_t        ngrp;
    int            upper;
    int            mode;   /* 0 = bf16, 1 = fp8a8 (E4M3 + scale), 2 = i8a8 (I8 + scale) */
    bw::TensorView x_v;
    bw::TensorView s_v;
    bw::TensorView h_v;
};
static_assert(sizeof(GramAccumCfg) == 4 * sizeof(int64_t) + 2 * sizeof(int) + 3 * sizeof(bw::TensorView),
              "GramAccumCfg must have zero implicit padding for CUDA Graph tape_diff");

/* Spill-free 64x64 tiled SMEM Gram accumulator (16x16 = 256 threads/CTA, 4x4 FP32 regs/thread,
 * BM = 16 rows per strip -> 2 * 16 * 64 * 4 = 8 KiB SMEM, 0 B local stack).
 * Computes H[k1, k2] += sum_{m=0..M-1} dequant(X[m, k1]) * dequant(X[m, k2]). */
template <int MODE>
__global__ __launch_bounds__(256, 2) void bw_gram_accum_tiled_kernel(
    const void* __restrict__ x, const void* __restrict__ sc, float* __restrict__ h,
    GramAccumCfg cfg) {
    constexpr int kTile = 64;
    constexpr int kBM   = 16;

    const int64_t bx = static_cast<int64_t>(blockIdx.x); /* k1 tile */
    const int64_t by = static_cast<int64_t>(blockIdx.y); /* k2 tile */
    if (cfg.upper && by < bx) return;

    const int64_t k1_base = bx * kTile;
    const int64_t k2_base = by * kTile;
    const bool    diag    = (bx == by);

    __shared__ float sA[kBM][kTile + 1]; /* +1 pad eliminates 32-way bank conflicts */
    __shared__ float sB[kBM][kTile + 1];

    const int tx  = static_cast<int>(threadIdx.x); /* 0..15 -> 4 cols along k2 */
    const int ty  = static_cast<int>(threadIdx.y); /* 0..15 -> 4 rows along k1 */
    const int tid = ty * 16 + tx;                  /* 0..255 */

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int64_t x_ls = bw::laststride(cfg.x_v);
    const int64_t s_ls = (MODE != 0) ? bw::laststride(cfg.s_v) : 1;

    for (int64_t m0 = 0; m0 < cfg.M; m0 += kBM) {
        /* 256 threads cooperatively load kBM * kTile = 1024 floats (4 per thread) for A (and B). */
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 256;
            const int mi  = idx >> 6;     /* 0..15 */
            const int ci  = idx & 63;     /* 0..63 */
            const int64_t m  = m0 + mi;
            const int64_t k1 = k1_base + ci;
            float va = 0.0f;
            if (m < cfg.M && k1 < cfg.N) {
                const int64_t xb = bw::rowoff(cfg.x_v, m, cfg.N);
                if constexpr (MODE == 0) {
                    va = bw::ld_dt(cfg.x_v.dtype, x, xb + k1 * x_ls);
                } else {
                    const int64_t sb = bw::rowoff(cfg.s_v, m, cfg.ngrp);
                    const float   sv = bw::ld_dt(cfg.s_v.dtype, sc, sb + (k1 / cfg.group) * s_ls);
                    va = bw::ld_dt(cfg.x_v.dtype, x, xb + k1 * x_ls) * sv;
                }
            }
            sA[mi][ci] = va;

            if (!diag) {
                const int64_t k2 = k2_base + ci;
                float vb = 0.0f;
                if (m < cfg.M && k2 < cfg.N) {
                    const int64_t xb = bw::rowoff(cfg.x_v, m, cfg.N);
                    if constexpr (MODE == 0) {
                        vb = bw::ld_dt(cfg.x_v.dtype, x, xb + k2 * x_ls);
                    } else {
                        const int64_t sb = bw::rowoff(cfg.s_v, m, cfg.ngrp);
                        const float   sv = bw::ld_dt(cfg.s_v.dtype, sc, sb + (k2 / cfg.group) * s_ls);
                        vb = bw::ld_dt(cfg.x_v.dtype, x, xb + k2 * x_ls) * sv;
                    }
                }
                sB[mi][ci] = vb;
            }
        }
        __syncthreads();

#pragma unroll
        for (int mi = 0; mi < kBM; ++mi) {
            float a_reg[4], b_reg[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = sA[mi][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b_reg[j] = diag ? sA[mi][tx * 4 + j] : sB[mi][tx * 4 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
        }
        __syncthreads();
    }

    const int64_t h_ls = bw::laststride(cfg.h_v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t k1 = k1_base + ty * 4 + i;
        if (k1 >= cfg.N) continue;
        const int64_t hb = bw::rowoff(cfg.h_v, k1, cfg.N);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t k2 = k2_base + tx * 4 + j;
            if (k2 >= cfg.N) continue;
            if (cfg.upper && k2 < k1) continue;
            h[hb + k2 * h_ls] += acc[i][j];
        }
    }
}

static bool try_gram_accum_bf16_cublaslt(const RadArgs* a, const RadTensor* x, const RadTensor* h,
                                         int64_t M, int64_t N, cudaStream_t cs) {
    if (x->dtype != RAD_BF16 || h->dtype != RAD_F32) return false;
    /* Fall back to tiled SMEM kernel on sub-16B-aligned slices rather than risking misaligned
     * vectorized loads inside cuBLASLt. */
    if (!bw::is_aligned16(x->data) || !bw::is_aligned16(h->data)) return false;
    int64_t x_ld = 0, h_ld = 0;
    if (!bw::is_uniform_2d(x, N, &x_ld) || !bw::is_uniform_2d(h, N, &h_ld)) return false;
    if (x_ld < N || h_ld < N) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); dev = 0; }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess &&
                            cap_st != cudaStreamCaptureStatusNone);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(bw_shared_lt_handle(dev, !capturing));
    if (!lt) return false;

    /* Row-major H[N, N] += X[M, N]^T @ X[M, N]:
     * In column-major, X_col is [N, M] (ld = x_ld) and H_col is [N, N] (ld = h_ld).
     * H_col = 1.0 * OP_N(X_col) @ OP_T(X_col) + 1.0 * H_col
     * writes H_col[k2, k1] = H_row[k1, k2] += sum_m X_row[m, k1] * X_row[m, k2] exactly! */
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    const cublasOperation_t transA = CUBLAS_OP_N;
    const cublasOperation_t transB = CUBLAS_OP_T;
    void*  ws    = (a && a->scratch && a->scratch_bytes > 0) ? a->scratch : nullptr;
    size_t ws_sz = ws ? static_cast<size_t>(a->scratch_bytes) : 0u;

    const uint32_t align16 = 16u;
    bool ok = (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), x_ld) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), x_ld) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F,  static_cast<uint64_t>(N), static_cast<uint64_t>(N), h_ld) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align16, sizeof(align16)) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align16, sizeof(align16)) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align16, sizeof(align16)) == CUBLAS_STATUS_SUCCESS)
           && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align16, sizeof(align16)) == CUBLAS_STATUS_SUCCESS);

    bool ran = false;
    if (ok) {
        cublasLtMatmulHeuristicResult_t heur {};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, op, layA, layB, layC, layC, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS
            && returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            const float alpha = 1.0f;
            const float beta  = 1.0f;
            const cublasStatus_t st = cublasLtMatmul(
                lt, op, &alpha, x->data, layA, x->data, layB, &beta,
                h->data, layC, h->data, layC, &heur.algo, ws, ws_sz, cs);
            if (st == CUBLAS_STATUS_SUCCESS) {
                ran = true;
            } else {
                (void)cudaGetLastError();
            }
        }
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (op)   cublasLtMatmulDescDestroy(op);
    return ran;
}

/* ================================================================== 2. rel_sinusoid */

struct RelSinusoidCfg {
    int64_t rows;
    int64_t n;
    int64_t half;
    float   inc;
    int     pad_;
    Flat2D  y_f;
};
static_assert(sizeof(RelSinusoidCfg) == 3 * sizeof(int64_t) + sizeof(float) + sizeof(int) + sizeof(Flat2D),
              "RelSinusoidCfg must have zero implicit padding for CUDA Graph tape_diff");

__global__ __launch_bounds__(256) void bw_rel_sinusoid_kernel(void* __restrict__ y, RelSinusoidCfg cfg) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = cfg.rows * cfg.half;
    if (idx >= total) return;

    const int64_t d = idx / cfg.half;
    const int64_t i = idx % cfg.half;
    const float inv = expf(static_cast<float>(i) * -cfg.inc);
    const float ang = static_cast<float>(d) * inv;
    float sv = 0.0f, cv = 0.0f;
    bw_sincosf_nostack(ang, &sv, &cv);
    const int64_t yb = d * cfg.y_f.rs;
    st_fdt(cfg.y_f.dt, y, yb + i * cfg.y_f.ls, sv);
    st_fdt(cfg.y_f.dt, y, yb + (cfg.half + i) * cfg.y_f.ls, cv);
}

/* ================================================================== 3. conv2d */

struct Conv2dCfg {
    int64_t  W;
    int64_t  Wo;
    int64_t  cin;
    int64_t  cout;
    int64_t  cin_g;
    int64_t  cout_g;
    int64_t  groups;
    int64_t  kh;
    int64_t  kw;
    int64_t  st;
    int64_t  sw;
    int64_t  pad;
    int64_t  cdiv;
    int64_t  vst;
    int64_t  S;
    int64_t  Min;
    int64_t  Mout;
    int64_t  rout;
    int64_t  val_numel;
    int64_t  w_ls;
    int64_t  cu_ls;
    int64_t  val_ls;
    int64_t  b_ls;
    Flat2D   x_f;
    Flat2D   y_f;
    uint32_t w_dt;
    uint32_t cu_dt;
    uint32_t val_dt;
    uint32_t b_dt;
    int      tlast;
    int      gelu;
    int      has_valid;
    int      has_bias;
};
static_assert(sizeof(Conv2dCfg) == 23 * sizeof(int64_t) + 2 * sizeof(Flat2D) + 4 * sizeof(uint32_t) + 4 * sizeof(int),
              "Conv2dCfg must have zero implicit padding for CUDA Graph tape_diff");

__global__ __launch_bounds__(256, 1) void bw_conv2d_kernel(
    const void* __restrict__ x, const void* __restrict__ w,
    const void* __restrict__ cu, const void* __restrict__ valid,
    void* __restrict__ y, const void* __restrict__ bias,
    Conv2dCfg cfg) {
    const int64_t idx   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = cfg.Mout * cfg.rout;
    if (idx >= total) return;

    const int64_t oy = idx / cfg.rout;
    const int64_t rc = idx % cfg.rout;
    const int64_t wo = rc / cfg.cout;
    const int64_t co = rc % cfg.cout;

    /* Binary-search cu_seqlens for the segment whose output row range [o0, o0 + To) covers oy.
     * Segments are monotonic in cu[s], and o0 = (cu[s] / cdiv) / st. */
    int64_t lo = 0, hi = cfg.S;
    while (lo + 1 < hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t o_mid = (bw::ld_int(cfg.cu_dt, cu, mid * cfg.cu_ls) / cfg.cdiv) / cfg.st;
        if (o_mid <= oy) lo = mid;
        else             hi = mid;
    }
    int64_t c0 = bw::ld_int(cfg.cu_dt, cu, lo * cfg.cu_ls);
    int64_t c1 = bw::ld_int(cfg.cu_dt, cu, (lo + 1) * cfg.cu_ls);
    int64_t t0 = c0 / cfg.cdiv;
    int64_t T  = c1 / cfg.cdiv - t0;
    /* If oy landed on a trailing/adjacent empty segment (e.g. cu=[0,4,4] with To > T/st),
     * step back to the preceding non-empty segment to check whether its [o0, o0 + To) covers oy. */
    while (lo > 0 && (T <= 0 || T + 2 * cfg.pad < cfg.kh)) {
        --lo;
        c0 = bw::ld_int(cfg.cu_dt, cu, lo * cfg.cu_ls);
        c1 = bw::ld_int(cfg.cu_dt, cu, (lo + 1) * cfg.cu_ls);
        t0 = c0 / cfg.cdiv;
        T  = c1 / cfg.cdiv - t0;
    }
    if (T <= 0 || T + 2 * cfg.pad < cfg.kh) return;
    const int64_t To = (T + 2 * cfg.pad - cfg.kh) / cfg.st + 1;
    const int64_t o0 = t0 / cfg.st;
    const int64_t to = oy - o0;
    if (to < 0 || to >= To) return;

    const int64_t grp      = co / cfg.cout_g;
    const int64_t ci_start = grp * cfg.cin_g;

    float acc = 0.0f;
    for (int64_t i = 0; i < cfg.kh; ++i) {
        const int64_t ti = to * cfg.st - cfg.pad + i;
        if (ti < 0 || ti >= T) continue;
        const int64_t tg = t0 + ti;
        if (tg < 0 || tg >= cfg.Min) continue;
        if (cfg.has_valid) {
            const int64_t vi = tg * cfg.vst;
            if (vi < 0 || vi >= cfg.val_numel) continue;
            if (bw::ld_int(cfg.val_dt, valid, vi * cfg.val_ls) == 0) continue;
        }
        const int64_t xb = tg * cfg.x_f.rs;
        for (int64_t j = 0; j < cfg.kw; ++j) {
            const int64_t wi = wo * cfg.sw - cfg.pad + j;
            if (wi < 0 || wi >= cfg.W) continue;
            const int64_t x_col_base = wi * cfg.cin + ci_start;
            for (int64_t ci = 0; ci < cfg.cin_g; ++ci) {
                const int64_t w_lin = cfg.tlast
                    ? (((co * cfg.cin_g + ci) * cfg.kw + j) * cfg.kh + i)
                    : (((co * cfg.cin_g + ci) * cfg.kh + i) * cfg.kw + j);
                const float xv = ld_fdt(cfg.x_f.dt, x, xb + (x_col_base + ci) * cfg.x_f.ls);
                const float wv = ld_fdt(cfg.w_dt, w, w_lin * cfg.w_ls);
                acc = fmaf(xv, wv, acc);
            }
        }
    }
    if (cfg.has_bias) {
        acc += ld_fdt(cfg.b_dt, bias, co * cfg.b_ls);
    }
    const int64_t yo = oy * cfg.y_f.rs + rc * cfg.y_f.ls;
    if (cfg.gelu) {
        const float r1 = round_fdt(cfg.y_f.dt, acc);
        st_fdt(cfg.y_f.dt, y, yo, bw_exact_gelu(r1));
    } else {
        st_fdt(cfg.y_f.dt, y, yo, acc);
    }
}

/* ================================================================== 4. attn_local_rel */

struct AttnLocalRelCfg {
    int64_t  M;
    int64_t  Mk;
    int64_t  Mv;
    int64_t  H;
    int64_t  D;
    int64_t  L;
    int64_t  S;
    int64_t  cdiv;
    float    qs;
    float    ks;
    float    cap;
    uint32_t pds_dt;
    uint32_t cu_dt;
    uint32_t pad_;
    int64_t  pds_ls;
    int64_t  cu_ls;
    Flat2D   q_f;
    Flat2D   k_f;
    Flat2D   v_f;
    Flat2D   rk_f;
    Flat2D   o_f;
};
static_assert(sizeof(AttnLocalRelCfg) == 10 * sizeof(int64_t) + 3 * sizeof(float) + 3 * sizeof(uint32_t) + 5 * sizeof(Flat2D),
              "AttnLocalRelCfg must have zero implicit padding for CUDA Graph tape_diff");

/* Warp-per-(query_row, head) online softmax local attention with relative-position keys.
 * Holds qf[HD_ITERS] and acc[HD_ITERS] in registers (NO local lg[L] array -> 0 B spills for
 * arbitrary left window L!). */
template <int HD_ITERS>
__global__ __launch_bounds__(256, 1) void bw_attn_local_rel_kernel(
    const void* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
    const void* __restrict__ rk, const void* __restrict__ pds, const void* __restrict__ cu,
    void* __restrict__ out, AttnLocalRelCfg cfg) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= cfg.M * cfg.H) return;

    const int64_t h = warp_id % cfg.H;
    const int64_t i = warp_id / cfg.H;

    const int64_t cu_beg = bw::ld_int(cfg.cu_dt, cu, 0) / cfg.cdiv;
    const int64_t cu_end = bw::ld_int(cfg.cu_dt, cu, cfg.S * cfg.cu_ls) / cfg.cdiv;
    if (i < cu_beg || i >= cu_end) return;

    int64_t lo = 0, hi = cfg.S;
    while (lo + 1 < hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t cm  = bw::ld_int(cfg.cu_dt, cu, mid * cfg.cu_ls) / cfg.cdiv;
        if (cm <= i) lo = mid;
        else         hi = mid;
    }
    const int64_t t0 = bw::ld_int(cfg.cu_dt, cu, lo * cfg.cu_ls) / cfg.cdiv;
    const int64_t t1 = bw::ld_int(cfg.cu_dt, cu, (lo + 1) * cfg.cu_ls) / cfg.cdiv;
    if (t0 < 0 || i < t0 || i >= t1 || t1 > cfg.M || t1 > cfg.Mk || t1 > cfg.Mv) return;

    const int64_t qb = i * cfg.q_f.rs + h * cfg.D * cfg.q_f.ls;
    float qf[HD_ITERS];
    float acc[HD_ITERS];
#pragma unroll
    for (int e = 0; e < HD_ITERS; ++e) {
        const int64_t d = static_cast<int64_t>(e) * 32 + lane;
        if (d < cfg.D) {
            const float pd_raw = ld_fdt(cfg.pds_dt, pds, d * cfg.pds_ls);
            const float spd    = round_fdt(cfg.pds_dt, bw_softplus_20(pd_raw));
            qf[e] = ld_fdt(cfg.q_f.dt, q, qb + d * cfg.q_f.ls) * cfg.qs * spd;
        } else {
            qf[e] = 0.0f;
        }
        acc[e] = 0.0f;
    }

    const int64_t j0 = (i - cfg.L > t0) ? (i - cfg.L) : t0;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int64_t kh_off  = h * cfg.D * cfg.k_f.ls;
    const int64_t rkh_off = h * cfg.D * cfg.rk_f.ls;
    const int64_t vh_off  = h * cfg.D * cfg.v_f.ls;

    for (int64_t j = j0; j <= i; ++j) {
        const int64_t kb = j * cfg.k_f.rs + kh_off;
        const int64_t rb = (i - j) * cfg.rk_f.rs + rkh_off;
        float ac_part = 0.0f;
        float bd_part = 0.0f;
#pragma unroll
        for (int e = 0; e < HD_ITERS; ++e) {
            const int64_t d = static_cast<int64_t>(e) * 32 + lane;
            if (d < cfg.D) {
                ac_part = fmaf(qf[e], ld_fdt(cfg.k_f.dt, k, kb + d * cfg.k_f.ls) * cfg.ks, ac_part);
                bd_part = fmaf(qf[e], ld_fdt(cfg.rk_f.dt, rk, rb + d * cfg.rk_f.ls), bd_part);
            }
        }
        const float ac = bw::warp_sum_f32(ac_part);
        const float bd = bw::warp_sum_f32(bd_part);
        const float score = cfg.cap * tanhf((ac + bd) / cfg.cap);

        const float m_new = (isnan(m_max) || isnan(score)) ? NAN : fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p_val = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);
        l_sum = l_sum * alpha + p_val;
        m_max = m_new;

        const int64_t vb = j * cfg.v_f.rs + vh_off;
#pragma unroll
        for (int e = 0; e < HD_ITERS; ++e) {
            const int64_t d = static_cast<int64_t>(e) * 32 + lane;
            if (d < cfg.D) {
                acc[e] = fmaf(p_val, ld_fdt(cfg.v_f.dt, v, vb + d * cfg.v_f.ls), acc[e] * alpha);
            }
        }
    }

    const bool bad = isnan(m_max) || isnan(l_sum);
    const float inv_l = bad ? NAN : ((l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f);
    const int64_t ob = i * cfg.o_f.rs + h * cfg.D * cfg.o_f.ls;
#pragma unroll
    for (int e = 0; e < HD_ITERS; ++e) {
        const int64_t d = static_cast<int64_t>(e) * 32 + lane;
        if (d < cfg.D) {
            st_fdt(cfg.o_f.dt, out, ob + d * cfg.o_f.ls, bad ? NAN : (acc[e] * inv_l));
        }
    }
}

}  /* namespace */

/* ================================================================== ABI entry points */

extern "C" int bw_rad_gram_accum(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* sc = rad_arg_in(a, 1); /* optional: null for bf16, required for fp8a8/i8a8 */
    const RadTensor* h  = rad_arg_in(a, 2);
    if (!x || !h || !x->data || !h->data || (sc && !sc->data)) return RAD_E_INVAL;
    if (h->dtype != RAD_F32) return RAD_E_DTYPE;

    int mode = -1;
    if (x->dtype == RAD_BF16) {
        if (sc) return RAD_E_INVAL;
        mode = 0;
    } else if (x->dtype == RAD_F8E4M3) {
        if (!sc || !bw::is_float_dt(sc->dtype)) return RAD_E_DTYPE;
        mode = 1;
    } else if (x->dtype == RAD_I8) {
        if (!sc || !bw::is_float_dt(sc->dtype)) return RAD_E_DTYPE;
        mode = 2;
    } else {
        return RAD_E_DTYPE;
    }

    int64_t n = rad_args_geti_or(a, "n", 0);
    if (n <= 0 && h->rank == 2) n = h->shape[0];
    const int64_t g = rad_args_geti_or(a, "group", 0);
    if (n <= 0 || (mode != 0 && g <= 0)) return RAD_E_SHAPE;
    if (h->rank != 2 || h->shape[0] != n || h->shape[1] != n) return RAD_E_SHAPE;

    const int64_t M = rows_of_tensor(x, n);
    if (M <= 0) return RAD_E_SHAPE;
    const int64_t ngrp = (mode != 0) ? ((n + g - 1) / g) : 0;
    if (mode != 0 && rad_tensor_numel(sc) < M * ngrp) return RAD_E_SHAPE;

    const int upper = (rad_args_geti_or(a, "upper", 0) != 0) ? 1 : 0;
    bw::drain_stale_error("bw_gram_accum");
    cudaStream_t cs = bw::to_cuda_stream(s);

    /* Fast path: BF16 full Gram via cuBLASLt Tensor Cores (H += X^T X in FP32). */
    if (mode == 0 && !upper) {
        if (try_gram_accum_bf16_cublaslt(a, x, h, M, n, cs))
            return bw::check_cuda(cudaGetLastError());
    }

    GramAccumCfg cfg {};
    std::memset(&cfg, 0, sizeof cfg);
    cfg.M     = M;
    cfg.N     = n;
    cfg.group = g;
    cfg.ngrp  = ngrp;
    cfg.upper = upper;
    cfg.mode  = mode;
    cfg.x_v   = bw::make_view(x);
    cfg.s_v   = bw::make_view(sc);
    cfg.h_v   = bw::make_view(h);

    const int64_t nt = (n + 63) / 64;
    if (nt <= 0 || nt > 65535) return RAD_E_SHAPE;
    const dim3 grid(static_cast<unsigned>(nt), static_cast<unsigned>(nt), 1u);
    const dim3 blk(16u, 16u, 1u);
    if (mode == 0)
        bw_gram_accum_tiled_kernel<0><<<grid, blk, 0, cs>>>(x->data, nullptr, static_cast<float*>(h->data), cfg);
    else if (mode == 1)
        bw_gram_accum_tiled_kernel<1><<<grid, blk, 0, cs>>>(x->data, sc->data, static_cast<float*>(h->data), cfg);
    else
        bw_gram_accum_tiled_kernel<2><<<grid, blk, 0, cs>>>(x->data, sc->data, static_cast<float*>(h->data), cfg);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rel_sinusoid(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 1) return RAD_E_INVAL;
    const RadTensor* y = rad_arg_in(a, 0);
    if (!y || !y->data) return RAD_E_INVAL;
    if (!bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", y->rank >= 2 ? y->shape[y->rank - 1] : 0);
    if (n <= 0 || (n & 1) != 0) return RAD_E_SHAPE;
    const int64_t rows = rows_of_tensor(y, n);
    if (rows <= 0) return RAD_E_SHAPE;

    const double mt = rad_args_getf_or(a, "max_timescale", 10000.0);
    if (!std::isfinite(mt) || mt <= 0.0) return RAD_E_INVAL;
    const int64_t half = n / 2;
    const float inc = static_cast<float>(std::log(mt) / static_cast<double>(half - 1 > 1 ? half - 1 : 1));

    RelSinusoidCfg cfg {};
    std::memset(&cfg, 0, sizeof cfg);
    cfg.rows = rows;
    cfg.n    = n;
    cfg.half = half;
    cfg.inc  = inc;
    if (!try_flat_2d(y, n, &cfg.y_f)) return RAD_E_UNSUPPORTED;

    const int64_t total = rows * half;
    const int64_t g_i64 = (total + 255) / 256;
    if (!bw::grid_fits_1d(g_i64)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_rel_sinusoid");
    bw_rel_sinusoid_kernel<<<static_cast<unsigned>(g_i64), 256, 0, bw::to_cuda_stream(s)>>>(
        y->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_conv2d(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* wt  = rad_arg_in(a, 1);
    const RadTensor* cu  = rad_arg_in(a, 2);
    const RadTensor* val = rad_arg_in(a, 3); /* optional */
    const RadTensor* y   = rad_arg_in(a, 4);
    const RadTensor* b   = (a->n_t > 5) ? rad_arg_in(a, 5) : nullptr; /* optional */
    if (!x || !wt || !cu || !y || !x->data || !wt->data || !cu->data || !y->data)
        return RAD_E_INVAL;
    if (val && !val->data) val = nullptr;
    if (b && !b->data) b = nullptr;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(wt->dtype) || !bw::is_float_dt(y->dtype))
        return RAD_E_DTYPE;
    if (!bw::is_int_or_mask_dt(cu->dtype)) return RAD_E_DTYPE;
    if (val && !bw::is_int_or_mask_dt(val->dtype)) return RAD_E_DTYPE;
    if (b && !bw::is_float_dt(b->dtype)) return RAD_E_DTYPE;

    const int64_t W    = rad_args_geti_or(a, "width", 0);
    const int64_t cin  = rad_args_geti_or(a, "cin", 0);
    const int64_t cout = rad_args_geti_or(a, "cout", 0);
    const int64_t kh   = rad_args_geti_or(a, "kh", 0);
    const int64_t kw   = rad_args_geti_or(a, "kw", 0);
    const int64_t st   = rad_args_geti_or(a, "stride", 1);
    const int64_t pad  = rad_args_geti_or(a, "pad", 0);
    const int64_t sw   = rad_args_geti_or(a, "stride_w", st);
    const int64_t cdiv = rad_args_geti_or(a, "cu_div", 1);
    const int64_t vst  = rad_args_geti_or(a, "valid_stride", 1);
    const int64_t grp  = rad_args_geti_or(a, "groups", 1);
    const int tlast    = (rad_args_geti_or(a, "t_last", 0) != 0) ? 1 : 0;
    const char* act    = rad_args_gets_or(a, "act", "none");
    const bool gelu    = (act && std::strcmp(act, "gelu") == 0);
    if (!gelu && (!act || std::strcmp(act, "none") != 0)) return RAD_E_UNSUPPORTED;

    if (W <= 0 || cin <= 0 || cout <= 0 || kh <= 0 || kw <= 0 || st <= 0 || sw <= 0 ||
        pad < 0 || cdiv <= 0 || vst <= 0 || grp <= 0 || (cin % grp) != 0 || (cout % grp) != 0)
        return RAD_E_SHAPE;

    if (W + 2 * pad < kw) return RAD_E_SHAPE;
    const int64_t Wo = (W + 2 * pad - kw) / sw + 1;
    const int64_t cin_g = cin / grp;
    const int64_t cout_g = cout / grp;
    if (Wo <= 0 || rad_tensor_numel(wt) < cout * cin_g * kh * kw) return RAD_E_SHAPE;
    if (b && rad_tensor_numel(b) < cout) return RAD_E_SHAPE;
    const int64_t S = rad_tensor_numel(cu) - 1;
    if (S <= 0) return RAD_E_SHAPE;

    const int64_t rin  = W * cin;
    const int64_t rout = Wo * cout;
    const int64_t Min  = rows_of_tensor(x, rin);
    const int64_t Mout = rows_of_tensor(y, rout);
    if (Min <= 0 || Mout <= 0) return RAD_E_SHAPE;
    if (val && rad_tensor_numel(val) < (Min - 1) * vst + 1) return RAD_E_SHAPE;

    Conv2dCfg cfg {};
    std::memset(&cfg, 0, sizeof cfg);
    cfg.W         = W;
    cfg.Wo        = Wo;
    cfg.cin       = cin;
    cfg.cout      = cout;
    cfg.cin_g     = cin_g;
    cfg.cout_g    = cout_g;
    cfg.groups    = grp;
    cfg.kh        = kh;
    cfg.kw        = kw;
    cfg.st        = st;
    cfg.sw        = sw;
    cfg.pad       = pad;
    cfg.cdiv      = cdiv;
    cfg.vst       = vst;
    cfg.S         = S;
    cfg.Min       = Min;
    cfg.Mout      = Mout;
    cfg.rout      = rout;
    cfg.val_numel = val ? rad_tensor_numel(val) : 0;
    cfg.w_dt      = wt->dtype;
    cfg.cu_dt     = cu->dtype;
    cfg.val_dt    = val ? val->dtype : 0u;
    cfg.b_dt      = b ? b->dtype : 0u;
    cfg.tlast     = tlast;
    cfg.gelu      = gelu ? 1 : 0;
    cfg.has_valid = val ? 1 : 0;
    cfg.has_bias  = b ? 1 : 0;
    if (!try_flat_2d(x, rin, &cfg.x_f) || !try_flat_2d(y, rout, &cfg.y_f) ||
        !try_flat_1d(wt, &cfg.w_ls) || !try_flat_1d(cu, &cfg.cu_ls) ||
        !try_flat_1d(val, &cfg.val_ls) || !try_flat_1d(b, &cfg.b_ls))
        return RAD_E_UNSUPPORTED;

    const int64_t total = Mout * rout;
    const int64_t g_i64 = (total + 255) / 256;
    if (!bw::grid_fits_1d(g_i64)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_conv2d");
    bw_conv2d_kernel<<<static_cast<unsigned>(g_i64), 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, wt->data, cu->data, val ? val->data : nullptr, y->data, b ? b->data : nullptr, cfg);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_attn_local_rel(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* q   = rad_arg_in(a, 0);
    const RadTensor* k   = rad_arg_in(a, 1);
    const RadTensor* v   = rad_arg_in(a, 2);
    const RadTensor* rk  = rad_arg_in(a, 3);
    const RadTensor* pds = rad_arg_in(a, 4);
    const RadTensor* cu  = rad_arg_in(a, 5);
    const RadTensor* out = rad_arg_in(a, 6);
    if (!q || !k || !v || !rk || !pds || !cu || !out ||
        !q->data || !k->data || !v->data || !rk->data || !pds->data || !cu->data || !out->data)
        return RAD_E_INVAL;
    if (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(k->dtype) || !bw::is_float_dt(v->dtype) ||
        !bw::is_float_dt(rk->dtype) || !bw::is_float_dt(pds->dtype) || !bw::is_float_dt(out->dtype) ||
        !bw::is_int_or_mask_dt(cu->dtype))
        return RAD_E_DTYPE;

    const int64_t D    = rad_args_geti_or(a, "head_dim", 0);
    const int64_t H    = rad_args_geti_or(a, "n_head", 0);
    const int64_t L    = rad_args_geti_or(a, "left", 0);
    const int64_t R    = rad_args_geti_or(a, "right", 0);
    const int64_t cdiv = rad_args_geti_or(a, "cu_div", 1);
    const float   cap  = static_cast<float>(rad_args_getf_or(a, "softcap", 0.0));
    if (D <= 0 || H <= 0 || L < 0 || cdiv <= 0 || !(cap > 0.0f) || !std::isfinite(cap))
        return RAD_E_SHAPE;
    if (R != 0 || D > 512) return RAD_E_UNSUPPORTED;

    const int64_t W = H * D;
    if (rad_tensor_numel(pds) < D || rad_tensor_numel(rk) < (L + 1) * W) return RAD_E_SHAPE;
    const int64_t S = rad_tensor_numel(cu) - 1;
    if (S <= 0) return RAD_E_SHAPE;
    const int64_t Mq = rows_of_tensor(q, W);
    const int64_t Mk = rows_of_tensor(k, W);
    const int64_t Mv = rows_of_tensor(v, W);
    const int64_t Mo = rows_of_tensor(out, W);
    if (Mq <= 0 || Mk <= 0 || Mv <= 0 || Mo <= 0) return RAD_E_SHAPE;
    const int64_t M = std::min(Mq, Mo);

    AttnLocalRelCfg cfg {};
    std::memset(&cfg, 0, sizeof cfg);
    cfg.M      = M;
    cfg.Mk     = Mk;
    cfg.Mv     = Mv;
    cfg.H      = H;
    cfg.D      = D;
    cfg.L      = L;
    cfg.S      = S;
    cfg.cdiv   = cdiv;
    cfg.qs     = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)) / std::log(2.0));
    cfg.ks     = static_cast<float>(std::log(1.0 + std::exp(1.0)) / std::log(2.0));
    cfg.cap    = cap;
    cfg.pds_dt = pds->dtype;
    cfg.cu_dt  = cu->dtype;
    if (!try_flat_2d(q, W, &cfg.q_f) || !try_flat_2d(k, W, &cfg.k_f) ||
        !try_flat_2d(v, W, &cfg.v_f) || !try_flat_2d(rk, W, &cfg.rk_f) ||
        !try_flat_2d(out, W, &cfg.o_f) || !try_flat_1d(pds, &cfg.pds_ls) ||
        !try_flat_1d(cu, &cfg.cu_ls))
        return RAD_E_UNSUPPORTED;

    const int64_t n_warps = M * H;
    const int64_t g_i64   = (n_warps * 32 + 255) / 256;
    if (!bw::grid_fits_1d(g_i64)) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>(g_i64);
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_attn_local_rel");
    if (D <= 64)
        bw_attn_local_rel_kernel<2><<<grid, 256, 0, cs>>>(q->data, k->data, v->data, rk->data, pds->data, cu->data, out->data, cfg);
    else if (D <= 128)
        bw_attn_local_rel_kernel<4><<<grid, 256, 0, cs>>>(q->data, k->data, v->data, rk->data, pds->data, cu->data, out->data, cfg);
    else if (D <= 256)
        bw_attn_local_rel_kernel<8><<<grid, 256, 0, cs>>>(q->data, k->data, v->data, rk->data, pds->data, cu->data, out->data, cfg);
    else
        bw_attn_local_rel_kernel<16><<<grid, 256, 0, cs>>>(q->data, k->data, v->data, rk->data, pds->data, cu->data, out->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}
