/* ref_prokv.cpp -- OMNI-ONLY exact FP32 CPU reference implementations for Gemma-4 global-layer
 * lossless <bos> sink tokens and PRO-KV (arXiv:2612.19709, mu_K = mu_V * w_kn + V-centering).
 *
 * Implements:
 *   - gemma4_prokv_update
 *   - gemma4_prokv_qnr_store
 *   - attn_paged_prokv
 *   - attn_paged_prokv_tree
 *
 * Serves both as CPU fallback and as the exact FP32 mathematical oracle for libref + libr4d tests.
 */
#include "ref_common.h"
#include "ref_ops.h"
#include "rad_builder.h"
#include "rad_kv_i4r.h"

#ifdef RAD_OMNI_ONLY

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace ref;

namespace {

enum { PROKV_HD_MAX = 1024 };

struct HeadStridesP {
    int64_t rs, hs, ds;
};

static inline HeadStridesP head_strides_p(const RadTensor* t, int64_t n_heads, int64_t head_dim) {
    const int64_t ds = t->rank >= 2 ? t->stride[t->rank - 1] : 1;
    const int64_t hs = t->rank >= 3 ? t->stride[t->rank - 2] : head_dim * ds;
    return { row_stride(t, n_heads * head_dim), hs, ds };
}

static inline int32_t idx_at(const RadTensor* t, int64_t i) {
    return (t->dtype == RAD_I64) ? (int32_t)((const int64_t*)t->data)[i]
                                 : ((const int32_t*)t->data)[i];
}

static inline int32_t sidx_at(const RadTensor* si, int64_t s) {
    if (!si || !si->data) return -1;
    const int64_t rs = si->rank >= 2 ? si->stride[0] : 1;
    return ((const int32_t*)si->data)[s * rs];
}

static inline bool check_prokv_state(const RadTensor* st, int64_t n_head_kv, int64_t head_dim) {
    if (!st || !st->data || st->dtype != RAD_I32 || st->rank != 4) return false;
    if (st->shape[0] <= 0 || st->shape[1] != n_head_kv ||
        st->shape[2] != RAD_PROKV_STATE_ROWS || st->shape[3] != head_dim)
        return false;
    if (st->stride[3] != 1 || st->stride[2] != head_dim ||
        st->stride[1] != RAD_PROKV_STATE_ROWS * head_dim ||
        st->stride[0] != n_head_kv * RAD_PROKV_STATE_ROWS * head_dim)
        return false;
    return true;
}

static inline uint8_t* prokv_head_ptr(const RadTensor* st, int64_t slot, int64_t kh,
                                      int64_t n_head_kv, int64_t head_dim) {
    const size_t off = ((size_t)slot * (size_t)n_head_kv + (size_t)kh) *
                       (size_t)RAD_PROKV_STATE_ROWS * (size_t)head_dim * sizeof(int32_t);
    return (uint8_t*)st->data + off;
}

static inline float*    prokv_mu_k(uint8_t* h, int64_t hd)          { (void)hd; return (float*)h; }
static inline float*    prokv_mu_v(uint8_t* h, int64_t hd)          { return (float*)(h + 4 * hd); }
static inline uint16_t* prokv_sink_k(uint8_t* h, int64_t hd, int j) { return (uint16_t*)(h + (8 + 2 * j) * hd); }
static inline uint16_t* prokv_sink_v(uint8_t* h, int64_t hd, int j) { return (uint16_t*)(h + (16 + 2 * j) * hd); }
static inline int32_t*  prokv_flags(uint8_t* h, int64_t hd)         { return (int32_t*)(h + 24 * hd); }

static inline void rope_freq_geom(int64_t hd, int64_t rot, const char* ladder,
                                  int64_t* out_half, int64_t* out_nfreq, int64_t* out_den) {
    const bool head_lad = ladder && std::strcmp(ladder, "head") == 0;
    const int64_t den = head_lad ? hd : rot;
    const int64_t rot_l = (head_lad && rot < hd) ? hd : rot;
    *out_half  = rot_l / 2;
    *out_nfreq = rot / 2;
    *out_den   = den;
}

static inline void rope_apply_f32(const float* in, float* out, int64_t hd, int64_t half,
                                  int64_t nfreq, int64_t den, float theta, float p0) {
    for (int64_t d = 0; d < hd; ++d) out[d] = in[d];
    for (int64_t i = 0; i < half; ++i) {
        const float inv = (i < nfreq) ? (1.0f / std::pow(theta, (float)(2 * i) / (float)den)) : 0.0f;
        const float ang = p0 * inv;
        const float c = std::cos(ang), s = std::sin(ang);
        const float x0 = in[i], x1 = in[i + half];
        out[i]        = x0 * c - x1 * s;
        out[i + half] = x0 * s + x1 * c;
    }
}

static inline void kv_i8_put_f32(void* cache, int64_t row_bytes, int64_t hd, int half,
                                 const float* x) {
    float am = 0.0f;
    for (int64_t d = 0; d < hd; ++d) am = std::fmax(am, std::fabs(x[d]));
    const uint16_t h = f32_to_f16(std::fmin(am / 127.0f, 515.0f));
    const float sc = f16_to_f32(h);
    int8_t* const c = (int8_t*)cache + row_bytes + half * hd;
    for (int64_t d = 0; d < hd; ++d) {
        const float r = sc > 0.0f ? std::nearbyint(x[d] / sc) : 0.0f;
        c[d] = (int8_t)std::fmin(std::fmax(r, -127.0f), 127.0f);
    }
    std::memcpy((uint8_t*)cache + row_bytes + 2 * hd + 2 * half, &h, sizeof h);
}

static inline float kv_i8_scale_at(const void* cache, int64_t row_bytes, int64_t hd, int half) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*)cache + row_bytes + 2 * hd + 2 * half, sizeof h);
    return f16_to_f32(h);
}

static inline void kv_store_f32_head(const RadTensor* kv, int64_t blk, int64_t kh, int64_t off,
                                     int64_t hd, const float* kf, const float* vf) {
    const int64_t base = blk * kv->stride[0] + kh * kv->stride[1] + off * kv->stride[2];
    if (rad_kvr_is_rot_kv(kv->dtype)) {
        rad_kvr_put_dt((uint8_t*)kv->data + base, (int)hd, kv->dtype, 0, kf);
        rad_kvr_put_dt((uint8_t*)kv->data + base, (int)hd, kv->dtype, 1, vf);
    } else if (kv->dtype == RAD_I8) {
        kv_i8_put_f32(kv->data, base, hd, 0, kf);
        kv_i8_put_f32(kv->data, base, hd, 1, vf);
    } else {
        for (int64_t d = 0; d < hd; ++d) {
            stt(kv, base + d * kv->stride[3], kf[d]);
            stt(kv, base + (hd + d) * kv->stride[3], vf[d]);
        }
    }
}

static inline void kv_load_f32_head(const RadTensor* kv, int64_t blk, int64_t kh, int64_t off,
                                    int64_t hd, int half, float* out) {
    const int64_t base = blk * kv->stride[0] + kh * kv->stride[1] + off * kv->stride[2];
    if (rad_kvr_is_rot_kv(kv->dtype)) {
        rad_kvr_get_dt((const uint8_t*)kv->data + base, (int)hd, kv->dtype, half, out);
    } else if (kv->dtype == RAD_I8) {
        const float sc = kv_i8_scale_at(kv->data, base, hd, half);
        const int8_t* c = (const int8_t*)kv->data + base + half * hd;
        for (int64_t d = 0; d < hd; ++d) out[d] = (float)c[d] * sc;
    } else {
        const int64_t hbase = base + (half ? hd : 0) * kv->stride[3];
        for (int64_t d = 0; d < hd; ++d) out[d] = ldt(kv, hbase + d * kv->stride[3]);
    }
}

}  /* namespace */

/* ------------------------------------------------------------------ gemma4_prokv_update */
int ref_gemma4_prokv_update(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* k    = &a->t[0];
    const RadTensor* kw   = &a->t[1];
    const RadTensor* pos  = &a->t[2];
    const RadTensor* cus  = &a->t[3];
    const RadTensor* sidx = &a->t[4];
    const RadTensor* st   = &a->t[5];
    if (!k->data || !kw->data || !pos->data || !cus->data || !sidx->data || !st->data)
        return RAD_E_INVAL;

    const int64_t hd     = p_int(a, "head_dim", 0);
    const int64_t nkv    = p_int(a, "n_head_kv", 0);
    const float   eps    = p_f32(a, "eps", 1e-6f);
    const float   wadd   = p_f32(a, "wadd", 0.0f);
    const int64_t n_sink = p_int(a, "n_sink", 0);
    const int     prokv  = (int)p_int(a, "prokv", 0);
    if (hd <= 0 || hd > PROKV_HD_MAX || nkv <= 0) return RAD_E_SHAPE;
    if (n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK) return RAD_E_SHAPE;
    if (numel(kw) != hd) return RAD_E_SHAPE;
    if (pos->dtype != RAD_I32 || cus->dtype != RAD_I32 || sidx->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (!check_prokv_state(st, nkv, hd)) return RAD_E_SHAPE;

    const int64_t M = numel(pos);
    const int64_t n_seq = numel(cus) - 1;
    if (M <= 0 || n_seq <= 0) return RAD_E_SHAPE;
    if (sidx->rank >= 2 ? sidx->shape[0] < n_seq : numel(sidx) < n_seq) return RAD_E_SHAPE;
    const HeadStridesP ks = head_strides_p(k, nkv, hd);
    const int64_t n_states = st->shape[0];

    float w_kn[PROKV_HD_MAX];
    for (int64_t d = 0; d < hd; ++d) w_kn[d] = ldt(kw, d) + wadd;

    for (int64_t s = 0; s < n_seq; ++s) {
        const int32_t slot = sidx_at(sidx, s);
        if (slot < 0 || slot >= n_states) continue;
        const int64_t r0 = cu_at(cus, s);
        const int64_t r1 = cu_at(cus, s + 1);
        if (r0 < 0 || r1 < r0 || r1 > M) return RAD_E_SHAPE;
        if (r0 == r1) continue;
        /* Fail closed: only compute/reset PRO-KV state on a fresh chunk starting at pos 0.
         * Subsequent chunks and prefix-resumed suffixes keep frozen state (or remain inactive). */
        if (idx_at(pos, r0) != 0) continue;

        for (int64_t kh = 0; kh < nkv; ++kh) {
            uint8_t* hp = prokv_head_ptr(st, slot, kh, nkv, hd);
            int32_t* fl = prokv_flags(hp, hd);
            if (!prokv) {
                *fl = RAD_PROKV_F_FROZEN;
                continue;
            }
            double acc_v[PROKV_HD_MAX] = {};
            int64_t cnt = 0;
            for (int64_t r = r0; r < r1; ++r) {
                const int32_t p = idx_at(pos, r);
                if (p < n_sink) continue;
                const int64_t kb = r * ks.rs + kh * ks.hs;
                float ss = 0.0f;
                for (int64_t d = 0; d < hd; ++d) {
                    const float x = ldt(k, kb + d * ks.ds);
                    ss += x * x;
                }
                const float sv = 1.0f / std::sqrt(ss / (float)hd + eps);
                for (int64_t d = 0; d < hd; ++d) {
                    const float x = ldt(k, kb + d * ks.ds);
                    const float vn = bf16_to_f32(f32_to_bf16(x * sv));
                    acc_v[d] += (double)vn;
                }
                ++cnt;
            }
            float* muk = prokv_mu_k(hp, hd);
            float* muv = prokv_mu_v(hp, hd);
            if (cnt > 0) {
                const double inv = 1.0 / (double)cnt;
                for (int64_t d = 0; d < hd; ++d) {
                    const float mv = (float)(acc_v[d] * inv);
                    muv[d] = mv;
                    muk[d] = mv * w_kn[d];
                }
                *fl = (RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE);
            } else {
                std::memset(muk, 0, (size_t)hd * sizeof(float));
                std::memset(muv, 0, (size_t)hd * sizeof(float));
                *fl = RAD_PROKV_F_FROZEN;
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gemma4_prokv_qnr_store */
int ref_gemma4_prokv_qnr_store(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 12) return RAD_E_INVAL;
    const RadTensor* q    = &a->t[0];
    const RadTensor* k    = &a->t[1];
    const RadTensor* v    = &a->t[2];
    const RadTensor* pos  = &a->t[3];
    const RadTensor* qw   = &a->t[4];
    const RadTensor* kw   = &a->t[5];
    const RadTensor* sm   = &a->t[6];
    const RadTensor* kv   = &a->t[7];
    const RadTensor* cus  = &a->t[8];
    const RadTensor* su   = &a->t[9];
    const RadTensor* sidx = &a->t[10];
    const RadTensor* st   = &a->t[11];
    if (!q->data || !k->data || !v->data || !pos->data || !qw->data || !kw->data ||
        !sm->data || !kv->data || !cus->data || !su->data || !sidx->data || !st->data)
        return RAD_E_INVAL;

    const int64_t hd     = p_int(a, "head_dim", 0);
    const int64_t nq     = p_int(a, "n_head", 0);
    const int64_t nkv    = p_int(a, "n_head_kv", 0);
    const float   theta  = p_f32(a, "theta", 1000000.0f);
    const float   eps    = p_f32(a, "eps", 1e-6f);
    const float   rscale = p_f32(a, "scale", 1.0f);
    const float   q_mult = p_f32(a, "q_mult", 1.0f);
    const int64_t v_norm = p_int(a, "v_norm", 0);
    const char*   mode   = p_str(a, "mode", "neox");
    const int64_t rot    = p_int(a, "rotary_dim", hd);
    const char*   ladder = p_str(a, "ladder", "head");
    const float   wadd   = p_f32(a, "wadd", 0.0f);
    const int     vk     = (int)p_int(a, "v_from_k", 1);
    const int64_t bs     = p_int(a, "block_size", 0);
    const int64_t n_sink = p_int(a, "n_sink", 0);
    const int     prokv  = (int)p_int(a, "prokv", 0);
    if (hd <= 0 || hd > PROKV_HD_MAX || nq < 0 || nkv <= 0 || bs <= 0) return RAD_E_SHAPE;
    if (!vk || v_norm != 0 || q_mult != 1.0f || (mode && std::strcmp(mode, "neox") != 0))
        return RAD_E_UNSUPPORTED;
    if (rot <= 0 || rot > hd || (rot & 1)) return RAD_E_SHAPE;
    if (n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK) return RAD_E_SHAPE;
    if (numel(qw) != hd || numel(kw) != hd) return RAD_E_SHAPE;
    if (pos->dtype != RAD_I32 || sm->dtype != RAD_I32 || cus->dtype != RAD_I32 ||
        su->dtype != RAD_I32 || sidx->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (!check_prokv_state(st, nkv, hd)) return RAD_E_SHAPE;

    const uint32_t kv_named = rad_dtype_parse(p_str(a, "kv_dtype", nullptr));
    if (kv_named != (uint32_t)RAD_DT_INVALID && kv->dtype != kv_named) return RAD_E_DTYPE;
    if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs) return RAD_E_SHAPE;
    const int64_t want_row = rad_kv_row_elems(kv->dtype, hd);
    if (kv->shape[3] != want_row || kv->stride[3] != 1) return RAD_E_SHAPE;

    const int64_t M = numel(pos);
    const int64_t n_seq = numel(su);
    if (M <= 0 || n_seq <= 0 || numel(cus) != n_seq + 1 || numel(sm) < M) return RAD_E_SHAPE;
    if (sidx->rank >= 2 ? sidx->shape[0] < n_seq : numel(sidx) < n_seq) return RAD_E_SHAPE;

    const HeadStridesP qs = nq > 0 ? head_strides_p(q, nq, hd) : HeadStridesP{};
    const HeadStridesP ks = head_strides_p(k, nkv, hd);
    const HeadStridesP vs = head_strides_p(v, nkv, hd);
    const int64_t n_blocks = kv->shape[0];
    const int64_t n_states = st->shape[0];
    const float div = rscale != 0.0f ? rscale : 1.0f;

    int64_t half = 0, nfreq = 0, den = 0;
    rope_freq_geom(hd, rot, ladder, &half, &nfreq, &den);

    float wq_f[PROKV_HD_MAX], wk_f[PROKV_HD_MAX];
    for (int64_t d = 0; d < hd; ++d) {
        wq_f[d] = ldt(qw, d) + wadd;
        wk_f[d] = ldt(kw, d) + wadd;
    }

    for (int64_t m = 0; m < M; ++m) {
        const int64_t s = seq_of(cus, n_seq, m);
        const int64_t qlen = cu_at(cus, s + 1) - cu_at(cus, s);
        const int64_t rel = m - cu_at(cus, s);
        const int64_t ctx = idx_at(su, s);
        const int64_t kv_pos = ctx - qlen + rel;
        const float p0 = (float)idx_at(pos, m) / div;
        const int32_t sl = idx_at(sm, m);
        const bool put = (sl >= 0 && (int64_t)sl / bs < n_blocks);
        const int64_t blk = put ? ((int64_t)sl / bs) : 0;
        const int64_t off = put ? ((int64_t)sl % bs) : 0;
        const int32_t st_slot = sidx_at(sidx, s);

        /* Q heads: RMSNorm + proportional RoPE */
        for (int64_t h = 0; h < nq; ++h) {
            const int64_t qb = m * qs.rs + h * qs.hs;
            float ss = 0.0f;
            for (int64_t d = 0; d < hd; ++d) {
                const float x = ldt(q, qb + d * qs.ds);
                ss += x * x;
            }
            const float sc = 1.0f / std::sqrt(ss / (float)hd + eps);
            float nb[PROKV_HD_MAX], out_q[PROKV_HD_MAX];
            for (int64_t d = 0; d < hd; ++d) {
                const float x = ldt(q, qb + d * qs.ds);
                nb[d] = bf16_to_f32(f32_to_bf16(x * sc * wq_f[d]));
            }
            rope_apply_f32(nb, out_q, hd, half, nfreq, den, theta, p0);
            for (int64_t d = 0; d < hd; ++d) stt(q, qb + d * qs.ds, out_q[d]);
        }

        /* K / V heads: V_norm + K_norm + sink capture + PRO-KV centering + RoPE + KV store */
        for (int64_t h = 0; h < nkv; ++h) {
            const int64_t kb = m * ks.rs + h * ks.hs;
            const int64_t vb = m * vs.rs + h * vs.hs;
            float k_raw[PROKV_HD_MAX], v_raw[PROKV_HD_MAX];
            float ss_k = 0.0f, ss_v = 0.0f;
            for (int64_t d = 0; d < hd; ++d) {
                k_raw[d] = ldt(k, kb + d * ks.ds);
                ss_k += k_raw[d] * k_raw[d];
                if (!vk) {
                    v_raw[d] = ldt(v, vb + d * vs.ds);
                    ss_v += v_raw[d] * v_raw[d];
                }
            }
            const float sk = 1.0f / std::sqrt(ss_k / (float)hd + eps);
            const float sv = vk ? sk : (1.0f / std::sqrt(ss_v / (float)hd + eps));
            float k_norm[PROKV_HD_MAX], v_norm[PROKV_HD_MAX];
            uint16_t v_bf16[PROKV_HD_MAX];
            for (int64_t d = 0; d < hd; ++d) {
                const float vx = vk ? k_raw[d] : v_raw[d];
                v_bf16[d] = f32_to_bf16(vx * sv);
                v_norm[d] = bf16_to_f32(v_bf16[d]);
                stt(v, vb + d * vs.ds, v_norm[d]);
                k_norm[d] = bf16_to_f32(f32_to_bf16(k_raw[d] * sk * wk_f[d]));
            }

            float k_uncent[PROKV_HD_MAX];
            rope_apply_f32(k_norm, k_uncent, hd, half, nfreq, den, theta, p0);
            uint16_t k_bf16[PROKV_HD_MAX];
            for (int64_t d = 0; d < hd; ++d) {
                k_bf16[d] = f32_to_bf16(k_uncent[d]);
                stt(k, kb + d * ks.ds, bf16_to_f32(k_bf16[d]));
            }

            uint8_t* hp = (st_slot >= 0 && st_slot < n_states)
                              ? prokv_head_ptr(st, st_slot, h, nkv, hd)
                              : nullptr;
            const int32_t flags = hp ? *prokv_flags(hp, hd) : 0;
            /* Never capture unaccepted speculative draft branches (tbase > 0 && rel > 0) or
             * masked-out tokens (slot_mapping < 0) into the lossless <bos> sink slots. */
            const bool sink_safe = put && ((kv_pos - rel == 0) || (rel == 0));
            const bool do_sink = (hp && sink_safe && n_sink > 0 && kv_pos >= 0 && kv_pos < n_sink);
            const bool do_center = (hp && prokv != 0 && !do_sink && (flags & RAD_PROKV_F_ACTIVE) != 0);

            if (do_sink) {
                std::memcpy(prokv_sink_k(hp, hd, (int)kv_pos), k_bf16, (size_t)hd * sizeof(uint16_t));
                std::memcpy(prokv_sink_v(hp, hd, (int)kv_pos), v_bf16, (size_t)hd * sizeof(uint16_t));
                *prokv_flags(hp, hd) |= (1 << (4 + (int)kv_pos));
                if (put) {
                    float kf[PROKV_HD_MAX], vf[PROKV_HD_MAX];
                    for (int64_t d = 0; d < hd; ++d) {
                        kf[d] = bf16_to_f32(k_bf16[d]);
                        vf[d] = bf16_to_f32(v_bf16[d]);
                    }
                    kv_store_f32_head(kv, blk, h, off, hd, kf, vf);
                }
            } else if (do_center) {
                const float* muk = prokv_mu_k(hp, hd);
                const float* muv = prokv_mu_v(hp, hd);
                float k_pre[PROKV_HD_MAX], k_rot[PROKV_HD_MAX], v_cent[PROKV_HD_MAX];
                for (int64_t d = 0; d < hd; ++d) {
                    k_pre[d]  = k_norm[d] - muk[d];
                    v_cent[d] = v_norm[d] - muv[d];
                }
                rope_apply_f32(k_pre, k_rot, hd, half, nfreq, den, theta, p0);
                if (put) kv_store_f32_head(kv, blk, h, off, hd, k_rot, v_cent);
            } else if (put) {
                float kf[PROKV_HD_MAX], vf[PROKV_HD_MAX];
                for (int64_t d = 0; d < hd; ++d) {
                    kf[d] = bf16_to_f32(k_bf16[d]);
                    vf[d] = bf16_to_f32(v_bf16[d]);
                }
                kv_store_f32_head(kv, blk, h, off, hd, kf, vf);
            }
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ attn_paged_prokv[_tree] */
static int ref_attn_paged_prokv_impl(const RadArgs* a, bool is_tree) {
    const int need = is_tree ? 11 : 10;
    if (!a || a->n_t < need) return RAD_E_INVAL;
    const RadTensor* q    = &a->t[0];
    const RadTensor* kv   = &a->t[1];
    const RadTensor* bt   = &a->t[2];
    const RadTensor* su   = &a->t[3];
    const RadTensor* kdes = t_in(a, 4);
    const RadTensor* vdes = t_in(a, 5);
    const RadTensor* cus  = t_in(a, 6);
    const RadTensor* o    = &a->t[7];
    const RadTensor* tpar = is_tree ? t_in(a, 8) : nullptr;
    const RadTensor* sidx = &a->t[is_tree ? 9 : 8];
    const RadTensor* st   = &a->t[is_tree ? 10 : 9];
    if (!q->data || !kv->data || !bt->data || !su->data || !o->data || !sidx->data || !st->data)
        return RAD_E_INVAL;
    if (is_tree && (!tpar || !tpar->data)) return RAD_E_INVAL;

    const int64_t hd     = p_int(a, "head_dim", q->rank >= 3 ? q->shape[q->rank - 1] : 0);
    const int64_t gqa    = p_int(a, "gqa", 1);
    const int64_t bs     = p_int(a, "block_size", kv->rank == 4 ? kv->shape[2] : 0);
    const int     causal = (int)p_int(a, "causal", 1);
    const int64_t window = p_int(a, "window", 0);
    const float   scale  = p_f32(a, "scale", 1.0f / std::sqrt((float)hd));
    const int64_t n_sink = p_int(a, "n_sink", 0);
    const int     prokv  = (int)p_int(a, "prokv", 0);
    const float   theta  = p_f32(a, "theta", 1000000.0f);
    const float   rscale = p_f32(a, "rope_scale", 1.0f);
    const int64_t rot    = p_int(a, "rotary_dim", hd);
    const char*   ladder = p_str(a, "ladder", "head");
    if (hd <= 0 || hd > PROKV_HD_MAX || gqa <= 0 || bs <= 0) return RAD_E_SHAPE;
    if (n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK) return RAD_E_SHAPE;
    if (rot <= 0 || rot > hd || (rot & 1)) return RAD_E_SHAPE;

    const uint32_t kv_named = rad_dtype_parse(p_str(a, "kv_dtype", nullptr));
    if (kv_named != (uint32_t)RAD_DT_INVALID && kv->dtype != kv_named) return RAD_E_DTYPE;
    if (kv->rank != 4 || kv->shape[2] != bs || kv->shape[3] != rad_kv_row_elems(kv->dtype, hd) ||
        kv->stride[3] != 1)
        return RAD_E_SHAPE;

    const int64_t kvh = kv->shape[1];
    if (kvh <= 0 || !check_prokv_state(st, kvh, hd)) return RAD_E_SHAPE;
    const int64_t qh = kvh * gqa;
    const int64_t n_seq = numel(su);
    const int64_t rows = numel(q) / (qh * hd);
    if (n_seq <= 0 || rows <= 0) return RAD_E_SHAPE;
    if (!cus && rows % n_seq != 0) return RAD_E_SHAPE;
    if (cus && numel(cus) != n_seq + 1) return RAD_E_SHAPE;
    const int64_t q_len_u = cus ? 0 : rows / n_seq;
    if (sidx->rank >= 2 ? sidx->shape[0] < n_seq : numel(sidx) < n_seq) return RAD_E_SHAPE;

    const int64_t max_blocks = bt->rank >= 2 ? bt->shape[bt->rank - 1] : numel(bt) / n_seq;
    const int64_t bt_rs = bt->rank >= 2 ? bt->stride[bt->rank - 2] : max_blocks;
    const int64_t bt_cs = bt->rank >= 2 ? bt->stride[bt->rank - 1] : 1;
    const HeadStridesP qs = head_strides_p(q, qh, hd);
    const HeadStridesP os = head_strides_p(o, qh, hd);
    const int64_t n_states = st->shape[0];
    const int64_t jcap = max_blocks * bs;
    const float div = rscale != 0.0f ? rscale : 1.0f;

    int64_t half = 0, nfreq = 0, den = 0;
    rope_freq_geom(hd, rot, ladder, &half, &nfreq, &den);
    float inv_freq[PROKV_HD_MAX / 2];
    for (int64_t i = 0; i < nfreq; ++i)
        inv_freq[i] = (1.0f / std::pow(theta, (float)(2 * i) / (float)den)) / div;

    for (int64_t tok = 0; tok < rows; ++tok) {
        int64_t s = 0, qlen = 0, irel = 0;
        if (cus) {
            if (tok < cu_at(cus, 0) || tok >= cu_at(cus, n_seq)) continue;
            s = seq_of(cus, n_seq, tok);
            qlen = cu_at(cus, s + 1) - cu_at(cus, s);
            irel = tok - cu_at(cus, s);
        } else {
            s = tok / q_len_u;
            qlen = q_len_u;
            irel = tok - s * q_len_u;
        }
        if (tpar && (!causal || qlen > 64)) return RAD_E_UNSUPPORTED;
        const int64_t ctx = idx_at(su, s);
        const int64_t tbase = ctx - qlen;
        const int64_t pos = tbase + irel;
        const int64_t tokb = tok - irel;
        const int32_t st_slot = sidx_at(sidx, s);

        /* Tree ancestor mask + per-node RoPE depth if spec_parent is present. */
        bool is_tree_row = false;
        uint64_t tmask = 0;
        int64_t wpos = pos;
        if (tpar && irel < 64) {
            int32_t pj = idx_at(tpar, tok);
            if (pj != -2) {
                is_tree_row = true;
                tmask = 1ull << irel;
                int64_t dep = 0;
                for (int64_t at = irel; pj >= 0 && pj < at; ) {
                    tmask |= 1ull << pj;
                    ++dep;
                    at = pj;
                    pj = idx_at(tpar, tokb + pj);
                }
                wpos = tbase + dep;
            }
        }
        auto tree_key_pos = [&](int64_t j) -> float {
            if (!tpar || j < tbase || j - tbase >= 64) return (float)j;
            const int64_t rj = j - tbase;
            int32_t pj = idx_at(tpar, tokb + rj);
            if (pj == -2) return (float)j;
            int64_t dep = 0;
            for (int64_t at = rj; pj >= 0 && pj < at; ) {
                ++dep;
                at = pj;
                pj = idx_at(tpar, tokb + pj);
            }
            return (float)(tbase + dep);
        };

        const int64_t jend = std::min(ctx, jcap);
        for (int64_t h = 0; h < qh; ++h) {
            const int64_t kh = h / gqa;
            const int64_t qb = tok * qs.rs + h * qs.hs;
            const int64_t ob = tok * os.rs + h * os.hs;
            const float kds = kdes ? ldt(kdes, s * kvh + kh) : 1.0f;
            const float vds = vdes ? ldt(vdes, s * kvh + kh) : 1.0f;

            float qf[PROKV_HD_MAX];
            for (int64_t d = 0; d < hd; ++d) qf[d] = ldt(q, qb + d * qs.ds);

            uint8_t* hp = (st_slot >= 0 && st_slot < n_states)
                              ? prokv_head_ptr(st, st_slot, kh, kvh, hd)
                              : nullptr;
            const int32_t flags = hp ? *prokv_flags(hp, hd) : 0;
            const bool mu_act = (hp && prokv != 0 && (flags & RAD_PROKV_F_ACTIVE) != 0);
            const bool has_sink = (hp && n_sink > 0);
            const float* muk = mu_act ? prokv_mu_k(hp, hd) : nullptr;
            const float* muv = mu_act ? prokv_mu_v(hp, hd) : nullptr;

            float A_rot[PROKV_HD_MAX / 2], B_rot[PROKV_HD_MAX / 2];
            float C_unrot = 0.0f;
            if (mu_act) {
                for (int64_t i = 0; i < nfreq; ++i) {
                    const float q0 = qf[i], q1 = qf[i + half];
                    const float m0 = muk[i], m1 = muk[i + half];
                    A_rot[i] = q0 * m0 + q1 * m1;
                    B_rot[i] = -q0 * m1 + q1 * m0;
                }
                for (int64_t d = 0; d < hd; ++d) {
                    const bool is_rot = (d < nfreq) || (d >= half && d < half + nfreq);
                    if (!is_rot) C_unrot += qf[d] * muk[d];
                }
            }

            std::vector<float> scores((size_t)std::max<int64_t>(jend, 1), -INFINITY);
            std::vector<uint8_t> vis((size_t)std::max<int64_t>(jend, 1), 0);
            float mx = -INFINITY;

            for (int64_t j = 0; j < jend; ++j) {
                if (causal && j > pos) continue;
                if (is_tree_row && j >= tbase && (j - tbase >= 64 || ((tmask >> (j - tbase)) & 1ull) == 0))
                    continue;
                if (window > 0) {
                    if (wpos - j >= window) continue;
                    if (!causal && j - wpos >= window) continue;
                }
                const int64_t lb = j / bs;
                const int32_t blk = idx_at(bt, s * bt_rs + lb * bt_cs);
                const bool use_sink = has_sink && j < n_sink &&
                                      ((flags & (1 << (4 + (int)j))) != 0);
                if (!use_sink && (blk < 0 || blk >= kv->shape[0])) continue;

                float dot = 0.0f;
                if (use_sink) {
                    /* Lossless bf16 sink K is unquantized (never scaled by FP8 k_descale). */
                    const uint16_t* sk = prokv_sink_k(hp, hd, (int)j);
                    for (int64_t d = 0; d < hd; ++d) dot += qf[d] * bf16_to_f32(sk[d]);
                } else {
                    float kf[PROKV_HD_MAX];
                    kv_load_f32_head(kv, blk, kh, j % bs, hd, 0, kf);
                    for (int64_t d = 0; d < hd; ++d) dot += qf[d] * kf[d];
                    dot *= kds;
                    if (mu_act) {
                        const float pj = tree_key_pos(j);
                        float ds = C_unrot;
                        for (int64_t i = 0; i < nfreq; ++i) {
                            const float ang = pj * inv_freq[i];
                            ds += A_rot[i] * std::cos(ang) + B_rot[i] * std::sin(ang);
                        }
                        dot += ds;
                    }
                }
                const float sc = scale * dot;
                scores[(size_t)j] = sc;
                vis[(size_t)j] = use_sink ? 2u : 1u;
                if (sc > mx) mx = sc;
            }

            if (mx == -INFINITY) {
                for (int64_t d = 0; d < hd; ++d) stt(o, ob + d * os.ds, 0.0f);
                continue;
            }

            float acc[PROKV_HD_MAX] = {};
            float sum = 0.0f, sum_cent = 0.0f;
            for (int64_t j = 0; j < jend; ++j) {
                if (!vis[(size_t)j]) continue;
                const float w = ref_exp(scores[(size_t)j] - mx);
                sum += w;
                if (vis[(size_t)j] == 2u) {
                    /* Lossless bf16 sink V is unquantized (never scaled by v_descale). */
                    const uint16_t* sv = prokv_sink_v(hp, hd, (int)j);
                    for (int64_t d = 0; d < hd; ++d) acc[d] += w * bf16_to_f32(sv[d]);
                } else {
                    sum_cent += w;
                    const int64_t lb = j / bs;
                    const int32_t blk = idx_at(bt, s * bt_rs + lb * bt_cs);
                    float vf[PROKV_HD_MAX];
                    kv_load_f32_head(kv, blk, kh, j % bs, hd, 1, vf);
                    const float wv = w * vds;
                    for (int64_t d = 0; d < hd; ++d) acc[d] += wv * vf[d];
                }
            }
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            const float w_mu = (mu_act && sum > 0.0f) ? (sum_cent / sum) : 0.0f;
            for (int64_t d = 0; d < hd; ++d)
                stt(o, ob + d * os.ds, acc[d] * inv + (mu_act ? w_mu * muv[d] : 0.0f));
        }
    }
    return RAD_OK;
}

int ref_attn_paged_prokv(const RadArgs* a, RadStream) {
    return ref_attn_paged_prokv_impl(a, false);
}

int ref_attn_paged_prokv_tree(const RadArgs* a, RadStream) {
    return ref_attn_paged_prokv_impl(a, true);
}

#endif /* RAD_OMNI_ONLY */
