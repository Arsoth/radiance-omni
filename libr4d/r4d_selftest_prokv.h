/* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * r4d_selftest_prokv.h -- Live GPU-vs-libref numeric parity & smoke cases for ALL 52 Gemma-4
 * global-layer lossless <bos> sink + PRO-KV (arXiv:2612.19709) rows in libr4d:
 *   - gemma4_prokv_update_h512          (1 row)
 *   - gemma4_prokv_qnr_store_h512       (1 row, all 5 KV dtypes: bf16/i8/i4r/i6r/i6-4r)
 *   - attn_prokv_h512_gqa{1,2,4,8,16}_{bf16kv,i8kv,i4rkv,i6rkv,i64rkv}      (25 rows)
 *   - attn_prokv_tree_h512_gqa{1,2,4,8,16}_{bf16kv,i8kv,i4rkv,i6rkv,i64rkv} (25 rows)
 *
 * Included inside libr4d/r4d_selftest.cpp right beside r4d_selftest_npack.h.
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include "rad_kv_i4r.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace prokvst {

static inline RadTensor pk_t(void* data, uint32_t dt, std::initializer_list<int64_t> dims) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)dims.size();
    int64_t st = 1;
    int i = (int)t.rank - 1;
    for (auto it = dims.end(); it != dims.begin(); ) {
        --it;
        t.shape[i] = *it;
        t.stride[i] = st;
        st *= *it;
        --i;
    }
    return t;
}

static inline RadParam pk_pi(const char* k, int64_t v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

static inline RadParam pk_pf(const char* k, double v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}

static inline RadParam pk_ps(const char* k, const char* v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

/* Deterministic realistic Gemma-4 global-layer synthetic tensors:
 * strong static channel DC offset (~53% energy in mu), extreme <bos> sink outlier at pos=0,
 * and well-conditioned Q magnitude so scale=1.0 HD=512 logits span ~[-6, +6] without Inf. */
static void fill_gemma4_inputs(uint64_t seed, int64_t T, int64_t nq, int64_t nkv, int64_t hd,
                               std::vector<uint16_t>& q_raw, std::vector<uint16_t>& k_raw,
                               std::vector<uint16_t>& wq, std::vector<uint16_t>& wk) {
    StSplitMix64 rng(seed);
    auto randn = [&]() -> float {
        /* Box-Muller via StSplitMix64 */
        double u1 = ((double)(rng() >> 11) + 1.0) * (1.0 / 9007199254740993.0);
        double u2 = ((double)(rng() >> 11)) * (1.0 / 9007199254740992.0);
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2));
    };

    q_raw.resize((size_t)(T * nq * hd));
    k_raw.resize((size_t)(T * nkv * hd));
    wq.resize((size_t)hd);
    wk.resize((size_t)hd);

    std::vector<float> mu_raw((size_t)(nkv * hd));
    for (size_t i = 0; i < mu_raw.size(); ++i) mu_raw[i] = 1.25f * randn();

    for (int64_t d = 0; d < hd; ++d) {
        wq[(size_t)d] = rad_f32_to_bf16(0.16f + 0.06f * randn());
        wk[(size_t)d] = rad_f32_to_bf16(0.85f + 0.35f * randn());
    }
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < nq; ++h)
            for (int64_t d = 0; d < hd; ++d)
                q_raw[(size_t)((t * nq + h) * hd + d)] = rad_f32_to_bf16(0.8f * randn());
        for (int64_t h = 0; h < nkv; ++h) {
            for (int64_t d = 0; d < hd; ++d) {
                float val = mu_raw[(size_t)(h * hd + d)] + 0.7f * randn();
                if (t == 0 && d < 32) val *= 12.0f;
                k_raw[(size_t)((t * nkv + h) * hd + d)] = rad_f32_to_bf16(val);
            }
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rmse = 0.0;
    int64_t nonfinite = 0;
};

static ErrStats diff_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    ErrStats e{};
    const size_t n = std::min(a.size(), b.size());
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float fa = rad_bf16_to_f32(a[i]);
        const float fb = rad_bf16_to_f32(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++e.nonfinite; continue; }
        const double d = std::fabs((double)fa - (double)fb);
        if (d > e.max_abs) e.max_abs = d;
        sq += d * d;
    }
    e.rmse = n ? std::sqrt(sq / (double)n) : 0.0;
    return e;
}

static ErrStats diff_f32(const float* a, const float* b, size_t n) {
    ErrStats e{};
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++e.nonfinite; continue; }
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > e.max_abs) e.max_abs = d;
        sq += d * d;
    }
    e.rmse = n ? std::sqrt(sq / (double)n) : 0.0;
    return e;
}

static std::string fmt_err(const ErrStats& e) {
    char buf[128];
    std::snprintf(buf, sizeof buf, "max=%.4e rmse=%.4e nan=%lld",
                  e.max_abs, e.rmse, (long long)e.nonfinite);
    return std::string(buf);
}

static void unpack_kv_slot_f32(const uint8_t* kv_base, uint32_t kv_dt, int64_t nkv, int64_t bs,
                               int64_t hd, int64_t row_bytes, int32_t slot, int64_t kh,
                               int half, float* out) {
    const int64_t blk = slot / bs, off = slot % bs;
    const uint8_t* row = kv_base + ((blk * nkv + kh) * bs + off) * row_bytes;
    if (kv_dt == RAD_BF16) {
        const uint16_t* p = (const uint16_t*)row + half * hd;
        for (int64_t d = 0; d < hd; ++d) out[d] = rad_bf16_to_f32(p[d]);
    } else if (kv_dt == RAD_I8) {
        const int8_t* p = (const int8_t*)row + half * hd;
        uint16_t h16 = 0;
        std::memcpy(&h16, row + 2 * hd + 2 * half, 2);
        const float sc = rad_f16_to_f32(h16);
        for (int64_t d = 0; d < hd; ++d) out[d] = (float)p[d] * sc;
    } else {
        rad_kvr_get_dt(row, (int)hd, kv_dt, half, out);
    }
}

/* ================================================================== 1. gemma4_prokv_update_h512 */
static void update_case(const Plugin& pl) {
    FIND_ROW_OR_RETURN(rg, pl, "gemma4_prokv_update_h512");
    const RadKernelInfo* rr = find_libref_row("gemma4_prokv_update");
    if (!rr) { ok("gemma4_prokv_update_h512", false, "libref row absent"); return; }

    constexpr int64_t HD = 512, NKV = 2, N_STATES = 4;
    /* 3 ragged sequences in one launch:
     *   seq 0: L=12, pos=0..11 (fresh, cnt=8 -> FROZEN|ACTIVE, stale sink bits wiped!)
     *   seq 1: L=3,  pos=0..2  (fresh, L<=4 -> FROZEN only, ACTIVE=0, mu=0!)
     *   seq 2: L=8,  pos=16..23 (non-fresh, already frozen -> bit-exact preserved!) */
    const int64_t M = 12 + 3 + 8;
    std::vector<uint16_t> q_raw, k_raw, wq, wk;
    fill_gemma4_inputs(0x11223344ULL, M, 2, NKV, HD, q_raw, k_raw, wq, wk);
    std::vector<int32_t> pos = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
        0, 1, 2,
        16, 17, 18, 19, 20, 21, 22, 23
    };
    std::vector<int32_t> cu = { 0, 12, 15, 23 };
    std::vector<int32_t> sidx = { 0, 1, 2 };

    const size_t st_words = (size_t)(N_STATES * NKV * RAD_PROKV_STATE_ROWS * HD);
    /* Seed slots 0 & 1 with recycled-slot garbage (stale FROZEN|ACTIVE|0xF0 + junk mu).
     * Seed slot 2 with known frozen pattern that MUST survive untouched. */
    std::vector<int32_t> st_init(st_words, 0x3f800000);
    auto head_off = [&](int64_t slot, int64_t kh) -> size_t {
        return (size_t)((slot * NKV + kh) * RAD_PROKV_STATE_ROWS * HD);
    };
    for (int64_t kh = 0; kh < NKV; ++kh) {
        st_init[head_off(0, kh) + 6 * HD] = RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE | (0xF << 4);
        st_init[head_off(1, kh) + 6 * HD] = RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE | (0xF << 4);
        st_init[head_off(2, kh) + 6 * HD] = RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE | (0xF << 4);
        for (int64_t d = 0; d < 2 * HD; ++d)
            st_init[head_off(2, kh) + (size_t)d] = (int32_t)(0x40000000 + kh * 1024 + d);
        /* Slot 3: unfrozen (0) for fail-closed test below. */
        std::memset(&st_init[head_off(3, kh)], 0, (size_t)(RAD_PROKV_STATE_ROWS * HD) * 4);
    }

    std::vector<int32_t> st_ref = st_init;
    std::vector<RadParam> ps = {
        pk_pi("M", M), pk_pi("head_dim", HD), pk_pi("n_head_kv", NKV),
        pk_pf("eps", 1e-6), pk_pf("wadd", 0.0), pk_pi("n_sink", 4),
        pk_pi("prokv", 1), pk_ps("dtype", "bf16"),
    };
    {
        std::vector<RadTensor> rt = {
            pk_t(k_raw.data(), RAD_BF16, { M, NKV * HD }),
            pk_t(wk.data(), RAD_BF16, { HD }),
            pk_t(pos.data(), RAD_I32, { M }),
            pk_t(cu.data(), RAD_I32, { 4 }),
            pk_t(sidx.data(), RAD_I32, { 3, 1 }),
            pk_t(st_ref.data(), RAD_I32, { N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD }),
        };
        RadArgs ra = make_args(rt, ps);
        const int rc = rr->launch(&ra, nullptr);
        if (rc != RAD_OK) { ok("gemma4_prokv_update_h512 libref", false, rad_strerror(rc)); return; }
    }

    void* d_k = dput(k_raw);
    void* d_kw = dput(wk);
    void* d_pos = dput(pos);
    void* d_cu = dput(cu);
    void* d_sidx = dput(sidx);
    void* d_st = dput(st_init);
    std::vector<RadTensor> gt = {
        pk_t(d_k, RAD_BF16, { M, NKV * HD }),
        pk_t(d_kw, RAD_BF16, { HD }),
        pk_t(d_pos, RAD_I32, { M }),
        pk_t(d_cu, RAD_I32, { 4 }),
        pk_t(d_sidx, RAD_I32, { 3, 1 }),
        pk_t(d_st, RAD_I32, { N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD }),
    };
    RadArgs ga = make_args(gt, ps, rg);
    const int rc = rg->launch(&ga, nullptr);
    st_stream_sync(nullptr);
    std::vector<int32_t> st_gpu = dget<int32_t>(d_st, st_words);

    bool flags_ok = (rc == RAD_OK);
    ErrStats mu_err{};
    for (int64_t kh = 0; kh < NKV; ++kh) {
        const size_t o0 = head_off(0, kh);
        const size_t o1 = head_off(1, kh);
        const size_t o2 = head_off(2, kh);
        if (st_gpu[o0 + 6 * HD] != (RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE)) flags_ok = false;
        if (st_gpu[o1 + 6 * HD] != RAD_PROKV_F_FROZEN) flags_ok = false;
        if (std::memcmp(&st_gpu[o2], &st_init[o2], (size_t)(RAD_PROKV_STATE_ROWS * HD) * 4) != 0)
            flags_ok = false;
        ErrStats e0 = diff_f32((const float*)&st_gpu[o0], (const float*)&st_ref[o0], (size_t)(2 * HD));
        ErrStats e1 = diff_f32((const float*)&st_gpu[o1], (const float*)&st_ref[o1], (size_t)(2 * HD));
        mu_err.max_abs = std::max({ mu_err.max_abs, e0.max_abs, e1.max_abs });
        mu_err.rmse = std::max({ mu_err.rmse, e0.rmse, e1.rmse });
        mu_err.nonfinite += e0.nonfinite + e1.nonfinite;
    }
    ok("gemma4_prokv_update_h512 fresh+short+frozen parity vs libref",
       flags_ok && mu_err.nonfinite == 0 && mu_err.max_abs < 1e-4,
       fmt_err(mu_err) + (flags_ok ? "" : " FLAGS/PRESERVE_MISMATCH"));

    /* Fail-closed subcase: non-fresh chunk (pos[0]=16) on unfrozen slot 3 MUST stay 0! */
    std::vector<int32_t> pos_nf = { 16, 17, 18, 19 };
    std::vector<int32_t> cu_nf = { 0, 4 };
    std::vector<int32_t> sidx_nf = { 3 };
    std::vector<RadParam> ps_nf = {
        pk_pi("M", 4), pk_pi("head_dim", HD), pk_pi("n_head_kv", NKV),
        pk_pf("eps", 1e-6), pk_pf("wadd", 0.0), pk_pi("n_sink", 4),
        pk_pi("prokv", 1), pk_ps("dtype", "bf16"),
    };
    std::vector<RadTensor> gt_nf = {
        pk_t(d_k, RAD_BF16, { 4, NKV * HD }),
        pk_t(d_kw, RAD_BF16, { HD }),
        pk_t(dput(pos_nf), RAD_I32, { 4 }),
        pk_t(dput(cu_nf), RAD_I32, { 2 }),
        pk_t(dput(sidx_nf), RAD_I32, { 1, 1 }),
        pk_t(d_st, RAD_I32, { N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD }),
    };
    RadArgs ga_nf = make_args(gt_nf, ps_nf, rg);
    const int rc_nf = rg->launch(&ga_nf, nullptr);
    st_stream_sync(nullptr);
    st_gpu = dget<int32_t>(d_st, st_words);
    bool fc_ok = (rc_nf == RAD_OK);
    for (int64_t kh = 0; kh < NKV; ++kh) {
        const size_t o3 = head_off(3, kh);
        if (std::memcmp(&st_gpu[o3], &st_init[o3], (size_t)(RAD_PROKV_STATE_ROWS * HD) * 4) != 0)
            fc_ok = false;
    }
    ok("gemma4_prokv_update_h512 fail-closed on non-fresh unfrozen slot", fc_ok);
    dfree_all();
}

/* ================================================================== 2. gemma4_prokv_qnr_store_h512 */
static void qnr_store_case(const Plugin& pl) {
    FIND_ROW_OR_RETURN(rg, pl, "gemma4_prokv_qnr_store_h512");
    const RadKernelInfo* rr_upd = find_libref_row("gemma4_prokv_update");
    const RadKernelInfo* rr_qnr = find_libref_row("gemma4_prokv_qnr_store");
    if (!rr_upd || !rr_qnr) {
        ok("gemma4_prokv_qnr_store_h512", false, "libref row absent");
        return;
    }

    constexpr int64_t HD = 512, NQ = 8, NKV = 2, ROT = 128, BS = 16;
    /* Ragged 2-seq batch:
     *   seq 0: L=12, pos=0..11, seqused=12 (captures sinks 0..2; m=3 has slot_mapping=-1 at
     *          kv_pos=3 < n_sink -> verifies put&& guard skips sink capture & leaves slot 3 0xA5;
     *          m=5 has slot_mapping=-1 at interior non-sink kv_pos=5 -> leaves slot 5 0xA5!)
     *   seq 1: L=4,  pos=2,3,3,4, seqused=6 (tbase=2 tree verify: rel=0 captures sink 2,
     *          rel=1 at kv_pos=3 MUST NOT capture sink 3; rel=3 masked via slot_mapping=-1!) */
    const int64_t M = 16, N_BLOCKS = 3, N_STATES = 2;
    std::vector<uint16_t> q_in, k_in, wq, wk;
    fill_gemma4_inputs(0x55667788ULL, M, NQ, NKV, HD, q_in, k_in, wq, wk);
    std::vector<int32_t> pos = { 0,1,2,3,4,5,6,7,8,9,10,11,  2,3,3,4 };
    std::vector<int32_t> cu  = { 0, 12, 16 };
    std::vector<int32_t> su  = { 12, 6 };
    std::vector<int32_t> sm  = { 0,1,2,-1,4,-1,6,7,8,9,10,11,  16,17,18,-1 };
    std::vector<int32_t> sidx = { 0, 1 };

    /* Seed identical initial prokv_state via libref gemma4_prokv_update:
     * seq 0 becomes FROZEN|ACTIVE; seq 1 gets FROZEN + bits 4,5 (pre-existing sinks 0,1). */
    const size_t st_words = (size_t)(N_STATES * NKV * RAD_PROKV_STATE_ROWS * HD);
    std::vector<int32_t> st_seed(st_words, 0);
    {
        std::vector<RadParam> up = {
            pk_pi("M", M), pk_pi("head_dim", HD), pk_pi("n_head_kv", NKV),
            pk_pf("eps", 1e-6), pk_pf("wadd", 0.0), pk_pi("n_sink", 4),
            pk_pi("prokv", 1), pk_ps("dtype", "bf16"),
        };
        std::vector<RadTensor> ut = {
            pk_t(k_in.data(), RAD_BF16, { M, NKV * HD }),
            pk_t(wk.data(), RAD_BF16, { HD }),
            pk_t(pos.data(), RAD_I32, { M }),
            pk_t(cu.data(), RAD_I32, { 3 }),
            pk_t(sidx.data(), RAD_I32, { 2, 1 }),
            pk_t(st_seed.data(), RAD_I32, { N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD }),
        };
        RadArgs ua = make_args(ut, up);
        if (rr_upd->launch(&ua, nullptr) != RAD_OK) {
            ok("gemma4_prokv_qnr_store_h512 seed", false, "libref update failed");
            return;
        }
        for (int64_t kh = 0; kh < NKV; ++kh) {
            const size_t o1 = (size_t)((1 * NKV + kh) * RAD_PROKV_STATE_ROWS * HD);
            st_seed[o1 + 6 * HD] = RAD_PROKV_F_FROZEN | (1 << 4) | (1 << 5);
        }
    }

    const uint32_t dts[] = { RAD_BF16, RAD_I8, RAD_I4R, RAD_I6R, RAD_I6_4R };
    for (uint32_t kvdt : dts) {
        const char* dt_name = rad_dtype_name(kvdt);
        const int64_t row_e = rad_kv_row_elems(kvdt, HD);
        const int64_t elem_sz = rad_dtype_bytes(kvdt, 1);
        const int64_t row_bytes = row_e * elem_sz;
        const size_t kv_bytes = (size_t)(N_BLOCKS * NKV * BS * row_bytes);

        std::vector<uint16_t> q_ref = q_in, k_ref = k_in, v_ref((size_t)(M * NKV * HD), 0);
        std::vector<uint8_t>  kv_ref(kv_bytes, 0xA5);
        std::vector<int32_t>  st_ref = st_seed;

        std::vector<RadParam> qp = {
            pk_pi("M", M), pk_pi("head_dim", HD), pk_pi("n_head", NQ), pk_pi("n_head_kv", NKV),
            pk_pf("theta", 1000000.0), pk_pf("eps", 1e-6), pk_pf("scale", 1.0),
            pk_ps("mode", "neox"), pk_pi("rotary_dim", ROT), pk_ps("ladder", "head"),
            pk_pf("wadd", 0.0), pk_pi("v_from_k", 1), pk_ps("dtype", "bf16"),
            pk_pi("block_size", BS), pk_ps("kv_dtype", dt_name),
            pk_pi("n_sink", 4), pk_pi("prokv", 1),
        };
        {
            std::vector<RadTensor> rt = {
                pk_t(q_ref.data(), RAD_BF16, { M, NQ * HD }),
                pk_t(k_ref.data(), RAD_BF16, { M, NKV * HD }),
                pk_t(v_ref.data(), RAD_BF16, { M, NKV * HD }),
                pk_t(pos.data(), RAD_I32, { M }),
                pk_t(wq.data(), RAD_BF16, { HD }),
                pk_t(wk.data(), RAD_BF16, { HD }),
                pk_t(sm.data(), RAD_I32, { M }),
                pk_t(kv_ref.data(), kvdt, { N_BLOCKS, NKV, BS, row_e }),
                pk_t(cu.data(), RAD_I32, { 3 }),
                pk_t(su.data(), RAD_I32, { 2 }),
                pk_t(sidx.data(), RAD_I32, { 2, 1 }),
                pk_t(st_ref.data(), RAD_I32, { N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD }),
            };
            RadArgs ra = make_args(rt, qp);
            const int rc = rr_qnr->launch(&ra, nullptr);
            if (rc != RAD_OK) {
                ok((std::string("gemma4_prokv_qnr_store_h512 ") + dt_name + " libref").c_str(),
                   false, rad_strerror(rc));
                continue;
            }
        }

        void* d_q = dput(q_in);
        void* d_k = dput(k_in);
        std::vector<uint16_t> v_init((size_t)(M * NKV * HD), 0);
        void* d_v = dput(v_init);
        void* d_pos = dput(pos);
        void* d_qw = dput(wq);
        void* d_kw = dput(wk);
        void* d_sm = dput(sm);
        std::vector<uint8_t> kv_init(kv_bytes, 0xA5);
        void* d_kv = dput(kv_init);
        void* d_cu = dput(cu);
        void* d_su = dput(su);
        void* d_si = dput(sidx);
        void* d_st = dput(st_seed);
        std::vector<RadTensor> gt = {
            pk_t(d_q, RAD_BF16, { M, NQ * HD }),
            pk_t(d_k, RAD_BF16, { M, NKV * HD }),
            pk_t(d_v, RAD_BF16, { M, NKV * HD }),
            pk_t(d_pos, RAD_I32, { M }),
            pk_t(d_qw, RAD_BF16, { HD }),
            pk_t(d_kw, RAD_BF16, { HD }),
            pk_t(d_sm, RAD_I32, { M }),
            pk_t(d_kv, kvdt, { N_BLOCKS, NKV, BS, row_e }),
            pk_t(d_cu, RAD_I32, { 3 }),
            pk_t(d_su, RAD_I32, { 2 }),
            pk_t(d_si, RAD_I32, { 2, 1 }),
            pk_t(d_st, RAD_I32, { N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD }),
        };
        RadArgs ga = make_args(gt, qp, rg);
        const int rc = rg->launch(&ga, nullptr);
        st_stream_sync(nullptr);

        auto q_gpu  = dget<uint16_t>(d_q, (size_t)(M * NQ * HD));
        auto k_gpu  = dget<uint16_t>(d_k, (size_t)(M * NKV * HD));
        auto v_gpu  = dget<uint16_t>(d_v, (size_t)(M * NKV * HD));
        auto kv_gpu = dget<uint8_t>(d_kv, kv_bytes);
        auto st_gpu = dget<int32_t>(d_st, st_words);

        ErrStats eq = diff_bf16(q_gpu, q_ref);
        ErrStats ek = diff_bf16(k_gpu, k_ref);
        ErrStats ev = diff_bf16(v_gpu, v_ref);

        bool flags_ok = (rc == RAD_OK);
        ErrStats esink{};
        for (int64_t slot = 0; slot < N_STATES; ++slot) {
            for (int64_t kh = 0; kh < NKV; ++kh) {
                const size_t ho = (size_t)((slot * NKV + kh) * RAD_PROKV_STATE_ROWS * HD);
                if (st_gpu[ho + 6 * HD] != st_ref[ho + 6 * HD]) flags_ok = false;
                /* Seq 0 bit 7 (sm[3]==-1 at kv_pos=3) and Seq 1 bit 7 (rel=1 draft at kv_pos=3) MUST stay 0! */
                if ((st_gpu[ho + 6 * HD] & (1 << 7)) != 0) flags_ok = false;
                const int32_t fl = st_ref[ho + 6 * HD];
                for (int sj = 0; sj < 4; ++sj) {
                    if ((fl & (1 << (4 + sj))) == 0) continue;
                    const uint16_t* gk = (const uint16_t*)((const uint8_t*)&st_gpu[ho] + (8 + 2 * sj) * HD);
                    const uint16_t* rk = (const uint16_t*)((const uint8_t*)&st_ref[ho] + (8 + 2 * sj) * HD);
                    const uint16_t* gv = (const uint16_t*)((const uint8_t*)&st_gpu[ho] + (16 + 2 * sj) * HD);
                    const uint16_t* rv = (const uint16_t*)((const uint8_t*)&st_ref[ho] + (16 + 2 * sj) * HD);
                    std::vector<uint16_t> vg_k(gk, gk + HD), vr_k(rk, rk + HD);
                    std::vector<uint16_t> vg_v(gv, gv + HD), vr_v(rv, rv + HD);
                    ErrStats e1 = diff_bf16(vg_k, vr_k), e2 = diff_bf16(vg_v, vr_v);
                    esink.max_abs = std::max({ esink.max_abs, e1.max_abs, e2.max_abs });
                    esink.rmse = std::max({ esink.rmse, e1.rmse, e2.rmse });
                    esink.nonfinite += e1.nonfinite + e2.nonfinite;
                }
            }
        }

        /* Compare unpacked K & V across every valid stored slot (plus verify untouched block 2!). */
        ErrStats ekv{};
        std::vector<float> hg(HD), hr(HD);
        for (int64_t m = 0; m < M; ++m) {
            if (sm[(size_t)m] < 0) continue;
            for (int64_t kh = 0; kh < NKV; ++kh) {
                for (int half = 0; half < 2; ++half) {
                    unpack_kv_slot_f32(kv_gpu.data(), kvdt, NKV, BS, HD, row_bytes, sm[(size_t)m], kh, half, hg.data());
                    unpack_kv_slot_f32(kv_ref.data(), kvdt, NKV, BS, HD, row_bytes, sm[(size_t)m], kh, half, hr.data());
                    ErrStats e = diff_f32(hg.data(), hr.data(), HD);
                    ekv.max_abs = std::max(ekv.max_abs, e.max_abs);
                    ekv.rmse = std::max(ekv.rmse, e.rmse);
                    ekv.nonfinite += e.nonfinite;
                }
            }
        }
        /* Every untouched slot across ALL blocks (including slot 3 masked at kv_pos=3 and
         * unused slots in blocks 0/1/2) must remain exact 0xA5 sentinel bytes. */
        std::vector<uint8_t> written_slot((size_t)(N_BLOCKS * BS), 0);
        for (int32_t sl : sm) if (sl >= 0 && sl < N_BLOCKS * BS) written_slot[(size_t)sl] = 1;
        bool sentinel_ok = true;
        for (int64_t sl = 0; sl < N_BLOCKS * BS && sentinel_ok; ++sl) {
            if (written_slot[(size_t)sl]) continue;
            const int64_t blk = sl / BS, off = sl % BS;
            for (int64_t kh = 0; kh < NKV && sentinel_ok; ++kh) {
                const size_t base = (size_t)(((blk * NKV + kh) * BS + off) * row_bytes);
                for (int64_t b = 0; b < row_bytes; ++b)
                    if (kv_gpu[base + (size_t)b] != 0xA5) { sentinel_ok = false; break; }
            }
        }

        const double kv_rmse_tol = (kvdt == RAD_BF16) ? 2e-3 : (kvdt == RAD_I8 ? 6e-3 : 4e-2);
        const double kv_max_tol  = (kvdt == RAD_BF16) ? 0.15 : (kvdt == RAD_I8 ? 0.25 : 2.0);
        const bool pass = flags_ok && sentinel_ok &&
                          eq.nonfinite == 0 && ek.nonfinite == 0 && ev.nonfinite == 0 &&
                          esink.nonfinite == 0 && ekv.nonfinite == 0 &&
                          eq.rmse < 2e-3 && eq.max_abs < 0.15 &&
                          ek.rmse < 2e-3 && ek.max_abs < 0.15 &&
                          ev.rmse < 2e-3 && ev.max_abs < 0.15 &&
                          esink.rmse < 2e-3 && esink.max_abs < 0.15 &&
                          ekv.rmse < kv_rmse_tol && ekv.max_abs < kv_max_tol;
        ok((std::string("gemma4_prokv_qnr_store_h512 [") + dt_name + "] vs libref").c_str(),
           pass,
           "q=" + fmt_err(eq) + " k=" + fmt_err(ek) + " v=" + fmt_err(ev) +
               " sink=" + fmt_err(esink) + " kv=" + fmt_err(ekv) +
               (flags_ok ? "" : " FLAGS_BAD") + (sentinel_ok ? "" : " SENTINEL_BAD"));
        dfree_all();
    }
}

/* Shared helper: populate realistic KV cache + PRO-KV state via libref for attention tests. */
struct ProkvFixture {
    int64_t ctx = 0, nq = 0, nkv = 1, hd = 512, bs = 16, n_blocks = 0, row_e = 0;
    uint32_t kvdt = RAD_BF16;
    std::vector<uint16_t> q_all;
    std::vector<uint8_t>  kv_buf;
    std::vector<int32_t>  st_buf;
    std::vector<int32_t>  bt;
};

static bool build_prokv_fixture(uint64_t seed, int64_t ctx, int64_t gqa, uint32_t kvdt,
                                int n_sink, int prokv, ProkvFixture* fx,
                                const std::vector<int32_t>* tree_positions = nullptr) {
    const RadKernelInfo* rr_upd = find_libref_row("gemma4_prokv_update");
    const RadKernelInfo* rr_qnr = find_libref_row("gemma4_prokv_qnr_store");
    if (!rr_upd || !rr_qnr) return false;

    constexpr int64_t HD = 512, NKV = 1, ROT = 128, BS = 16;
    fx->ctx = ctx; fx->nq = gqa; fx->nkv = NKV; fx->hd = HD; fx->bs = BS;
    fx->kvdt = kvdt;
    fx->n_blocks = (ctx + BS - 1) / BS;
    fx->row_e = rad_kv_row_elems(kvdt, HD);
    const int64_t elem_sz = rad_dtype_bytes(kvdt, 1);

    std::vector<uint16_t> k_raw, wq, wk;
    fill_gemma4_inputs(seed, ctx, gqa, NKV, HD, fx->q_all, k_raw, wq, wk);
    std::vector<uint16_t> v_work((size_t)(ctx * NKV * HD), 0);
    fx->kv_buf.assign((size_t)(fx->n_blocks * NKV * BS * fx->row_e * elem_sz), 0);
    fx->st_buf.assign((size_t)(1 * NKV * RAD_PROKV_STATE_ROWS * HD), 0);
    fx->bt.resize((size_t)fx->n_blocks);
    for (int64_t b = 0; b < fx->n_blocks; ++b) fx->bt[(size_t)b] = (int32_t)b;

    std::vector<int32_t> pos((size_t)ctx);
    if (tree_positions && (int64_t)tree_positions->size() == ctx) pos = *tree_positions;
    else for (int64_t i = 0; i < ctx; ++i) pos[(size_t)i] = (int32_t)i;
    std::vector<int32_t> cu = { 0, (int32_t)ctx }, su = { (int32_t)ctx }, sidx = { 0 };
    std::vector<int32_t> sm((size_t)ctx);
    for (int64_t i = 0; i < ctx; ++i) sm[(size_t)i] = (int32_t)i;

    std::vector<RadParam> up = {
        pk_pi("M", ctx), pk_pi("head_dim", HD), pk_pi("n_head_kv", NKV),
        pk_pf("eps", 1e-6), pk_pf("wadd", 0.0), pk_pi("n_sink", n_sink),
        pk_pi("prokv", prokv), pk_ps("dtype", "bf16"),
    };
    std::vector<RadTensor> ut = {
        pk_t(k_raw.data(), RAD_BF16, { ctx, NKV * HD }),
        pk_t(wk.data(), RAD_BF16, { HD }),
        pk_t(pos.data(), RAD_I32, { ctx }),
        pk_t(cu.data(), RAD_I32, { 2 }),
        pk_t(sidx.data(), RAD_I32, { 1, 1 }),
        pk_t(fx->st_buf.data(), RAD_I32, { 1, NKV, RAD_PROKV_STATE_ROWS, HD }),
    };
    RadArgs ua = make_args(ut, up);
    if (rr_upd->launch(&ua, nullptr) != RAD_OK) return false;

    std::vector<RadParam> qp = {
        pk_pi("M", ctx), pk_pi("head_dim", HD), pk_pi("n_head", gqa), pk_pi("n_head_kv", NKV),
        pk_pf("theta", 1000000.0), pk_pf("eps", 1e-6), pk_pf("scale", 1.0),
        pk_ps("mode", "neox"), pk_pi("rotary_dim", ROT), pk_ps("ladder", "head"),
        pk_pf("wadd", 0.0), pk_pi("v_from_k", 1), pk_ps("dtype", "bf16"),
        pk_pi("block_size", BS), pk_ps("kv_dtype", rad_dtype_name(kvdt)),
        pk_pi("n_sink", n_sink), pk_pi("prokv", prokv),
    };
    std::vector<RadTensor> qt = {
        pk_t(fx->q_all.data(), RAD_BF16, { ctx, gqa * HD }),
        pk_t(k_raw.data(), RAD_BF16, { ctx, NKV * HD }),
        pk_t(v_work.data(), RAD_BF16, { ctx, NKV * HD }),
        pk_t(pos.data(), RAD_I32, { ctx }),
        pk_t(wq.data(), RAD_BF16, { HD }),
        pk_t(wk.data(), RAD_BF16, { HD }),
        pk_t(sm.data(), RAD_I32, { ctx }),
        pk_t(fx->kv_buf.data(), kvdt, { fx->n_blocks, NKV, BS, fx->row_e }),
        pk_t(cu.data(), RAD_I32, { 2 }),
        pk_t(su.data(), RAD_I32, { 1 }),
        pk_t(sidx.data(), RAD_I32, { 1, 1 }),
        pk_t(fx->st_buf.data(), RAD_I32, { 1, NKV, RAD_PROKV_STATE_ROWS, HD }),
    };
    RadArgs qa = make_args(qt, qp);
    return rr_qnr->launch(&qa, nullptr) == RAD_OK;
}

/* ================================================================== 3. attn_prokv_h512_* (25 rows) */
static void attn_prokv_case(const Plugin& pl, const char* row_name, int64_t gqa, uint32_t kvdt) {
    FIND_ROW_OR_RETURN(rg, pl, row_name);
    const RadKernelInfo* rr = find_libref_row("attn_paged_prokv");
    if (!rr) { ok(row_name, false, "libref row absent"); return; }

    const char* dt_name = rad_dtype_name(kvdt);
    const uint64_t base_seed = 0x70726f6bULL ^ ((uint64_t)gqa << 16) ^ ((uint64_t)kvdt << 24);

    auto run_one = [&](const char* tag, int64_t ctx, int64_t qlen, int n_sink, int prokv,
                       bool with_scratch, double max_tol, double rmse_tol,
                       std::vector<uint16_t>* gpu_out_save = nullptr) {
        ProkvFixture fx;
        if (!build_prokv_fixture(base_seed + (uint64_t)ctx * 17 + (uint64_t)prokv,
                                 ctx, gqa, kvdt, n_sink, prokv, &fx)) {
            ok((std::string(row_name) + " " + tag).c_str(), false, "fixture build failed");
            return;
        }
        const int64_t q_off = (ctx - qlen) * gqa * fx.hd;
        std::vector<uint16_t> q_slice(fx.q_all.begin() + q_off, fx.q_all.end());
        std::vector<int32_t> cu = { 0, (int32_t)qlen }, su = { (int32_t)ctx }, sidx = { 0 };
        std::vector<uint16_t> o_ref((size_t)(qlen * gqa * fx.hd), 0);
        RadTensor t_nil{};

        std::vector<RadParam> ap = {
            pk_pi("q_len", qlen), pk_pi("head_dim", fx.hd), pk_pi("gqa", gqa),
            pk_pi("block_size", fx.bs), pk_pi("causal", 1), pk_pi("window", 0),
            pk_ps("q_dtype", "bf16"), pk_ps("kv_dtype", dt_name), pk_pf("scale", 1.0),
            pk_pi("n_head", gqa), pk_pi("n_sink", n_sink), pk_pi("prokv", prokv),
            pk_pf("theta", 1000000.0), pk_pf("rope_scale", 1.0), pk_pi("rotary_dim", 128),
            pk_ps("ladder", "head"), pk_pi("max_ctx", ctx),
        };
        {
            std::vector<RadTensor> rt = {
                pk_t(q_slice.data(), RAD_BF16, { qlen, gqa * fx.hd }),
                pk_t(fx.kv_buf.data(), kvdt, { fx.n_blocks, fx.nkv, fx.bs, fx.row_e }),
                pk_t(fx.bt.data(), RAD_I32, { 1, fx.n_blocks }),
                pk_t(su.data(), RAD_I32, { 1 }),
                t_nil, t_nil,
                pk_t(cu.data(), RAD_I32, { 2 }),
                pk_t(o_ref.data(), RAD_BF16, { qlen, gqa * fx.hd }),
                pk_t(sidx.data(), RAD_I32, { 1, 1 }),
                pk_t(fx.st_buf.data(), RAD_I32, { 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd }),
            };
            RadArgs ra = make_args(rt, ap);
            const int rc = rr->launch(&ra, nullptr);
            if (rc != RAD_OK) {
                ok((std::string(row_name) + " " + tag + " libref").c_str(), false, rad_strerror(rc));
                return;
            }
        }

        void* d_q  = dput(q_slice);
        void* d_kv = dput(fx.kv_buf);
        void* d_bt = dput(fx.bt);
        void* d_su = dput(su);
        void* d_cu = dput(cu);
        void* d_o  = dalloc((size_t)(qlen * gqa * fx.hd) * 2);
        void* d_si = dput(sidx);
        void* d_st = dput(fx.st_buf);
        std::vector<RadTensor> gt = {
            pk_t(d_q, RAD_BF16, { qlen, gqa * fx.hd }),
            pk_t(d_kv, kvdt, { fx.n_blocks, fx.nkv, fx.bs, fx.row_e }),
            pk_t(d_bt, RAD_I32, { 1, fx.n_blocks }),
            pk_t(d_su, RAD_I32, { 1 }),
            t_nil, t_nil,
            pk_t(d_cu, RAD_I32, { 2 }),
            pk_t(d_o, RAD_BF16, { qlen, gqa * fx.hd }),
            pk_t(d_si, RAD_I32, { 1, 1 }),
            pk_t(d_st, RAD_I32, { 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd }),
        };
        RadArgs ga = make_args(gt, ap, with_scratch ? rg : nullptr);
        if (!with_scratch) { ga.scratch = nullptr; ga.scratch_bytes = 0; }
        const bool scratch_ok = !with_scratch || (ga.scratch != nullptr && ga.scratch_bytes > 0);
        const int rc = rg->launch(&ga, nullptr);
        st_stream_sync(nullptr);
        auto o_gpu = dget<uint16_t>(d_o, (size_t)(qlen * gqa * fx.hd));
        if (gpu_out_save) *gpu_out_save = o_gpu;

        ErrStats e = diff_bf16(o_gpu, o_ref);
        ok((std::string(row_name) + " " + tag + " vs libref").c_str(),
           scratch_ok && rc == RAD_OK && e.nonfinite == 0 && e.max_abs < max_tol && e.rmse < rmse_tol,
           fmt_err(e) + (scratch_ok ? "" : " NO_SCRATCH") +
               (rc == RAD_OK ? "" : std::string(" rc=") + rad_strerror(rc)));
        dfree_all();
    };

    /* (a) Scalar decode (unsplit, n_split==1) with 4-tok sink + PRO-KV active. */
    std::vector<uint16_t> out_arm_c;
    run_one("scalar_decode_armC", 40, 1, 4, 1, false, 0.035, 4e-3, &out_arm_c);
    /* (b) Scalar decode with split-KV + prokv_merge_kernel (ctx=256, scratch enabled). */
    run_one("scalar_splitkv_merge", 256, 1, 4, 1, true, 0.035, 4e-3);
    /* (c) WMMA prefill path (q_len=72 >= 64, 16B aligned -> prokv_attn_wmma_kernel). */
    run_one("wmma_prefill_armC", 72, 72, 4, 1, false, 0.10, 1e-2);
    /* (c2) Long-context Split-KV WMMA linear verify path (DFlash2 q_len=16/32, ctx>=1024). */
    if ((kvdt == RAD_I4R || kvdt == RAD_I6R || kvdt == RAD_I6_4R) &&
        (gqa == 2 || gqa == 4 || gqa == 8)) {
        run_one("wmma_verify_splitkv", 1040, (gqa == 2) ? 32 : 16, 4, 1, true, 0.10, 1e-2);
    }
    /* (d) Arm B (sink-only, prokv=0) parity check. */
    run_one("scalar_decode_armB", 40, 1, 4, 0, false, 0.035, 4e-3);
    /* (e) Negative control: run Arm C's centered KV with prokv=0 (no mu restoration) and prove
     *     Arm C's PRO-KV restoration measurably changed the GPU output! */
    {
        ProkvFixture fx;
        if (build_prokv_fixture(base_seed + 40 * 17 + 1, 40, gqa, kvdt, 4, 1, &fx)) {
            const int64_t q_off = 39 * gqa * fx.hd;
            std::vector<uint16_t> q_slice(fx.q_all.begin() + q_off, fx.q_all.end());
            std::vector<int32_t> cu = { 0, 1 }, su = { 40 }, sidx = { 0 };
            RadTensor t_nil{};
            std::vector<RadParam> ap = {
                pk_pi("q_len", 1), pk_pi("head_dim", fx.hd), pk_pi("gqa", gqa),
                pk_pi("block_size", fx.bs), pk_pi("causal", 1), pk_pi("window", 0),
                pk_ps("q_dtype", "bf16"), pk_ps("kv_dtype", dt_name), pk_pf("scale", 1.0),
                pk_pi("n_head", gqa), pk_pi("n_sink", 4), pk_pi("prokv", 0),
                pk_pf("theta", 1000000.0), pk_pf("rope_scale", 1.0), pk_pi("rotary_dim", 128),
                pk_ps("ladder", "head"), pk_pi("max_ctx", 40),
            };
            void* d_o = dalloc((size_t)(gqa * fx.hd) * 2);
            std::vector<RadTensor> gt = {
                pk_t(dput(q_slice), RAD_BF16, { 1, gqa * fx.hd }),
                pk_t(dput(fx.kv_buf), kvdt, { fx.n_blocks, fx.nkv, fx.bs, fx.row_e }),
                pk_t(dput(fx.bt), RAD_I32, { 1, fx.n_blocks }),
                pk_t(dput(su), RAD_I32, { 1 }),
                t_nil, t_nil,
                pk_t(dput(cu), RAD_I32, { 2 }),
                pk_t(d_o, RAD_BF16, { 1, gqa * fx.hd }),
                pk_t(dput(sidx), RAD_I32, { 1, 1 }),
                pk_t(dput(fx.st_buf), RAD_I32, { 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd }),
            };
            RadArgs ga = make_args(gt, ap);
            const int rc = rg->launch(&ga, nullptr);
            st_stream_sync(nullptr);
            auto o_nomu = dget<uint16_t>(d_o, (size_t)(gqa * fx.hd));
            ErrStats neg = diff_bf16(out_arm_c, o_nomu);
            ok((std::string(row_name) + " prokv_active_vs_unrestored_differs").c_str(),
               rc == RAD_OK && neg.nonfinite == 0 && neg.max_abs > 0.05,
               fmt_err(neg));
            dfree_all();
        } else {
            ok((std::string(row_name) + " prokv_active_vs_unrestored_differs").c_str(),
               false, "fixture build failed");
        }
    }
}

/* ================================================================== 4. attn_prokv_tree_h512_* (25 rows) */
static void attn_prokv_tree_case(const Plugin& pl, const char* row_name, int64_t gqa, uint32_t kvdt) {
    FIND_ROW_OR_RETURN(rg, pl, row_name);
    const RadKernelInfo* rr = find_libref_row("attn_paged_prokv_tree");
    if (!rr) { ok(row_name, false, "libref row absent"); return; }

    const char* dt_name = rad_dtype_name(kvdt);
    constexpr int64_t TBASE = 96, NTREE = 6, CTX = TBASE + NTREE;
    /* Branching DFlash2 tree: 0(dep0)->1(dep1)->2(dep2); 0->3(dep1)->4(dep2)->5(dep3). */
    std::vector<int32_t> spec_parent = { -1, 0, 1, 0, 3, 4 };
    const int32_t deps[NTREE] = { 0, 1, 2, 1, 2, 3 };
    std::vector<int32_t> positions((size_t)CTX);
    for (int64_t i = 0; i < TBASE; ++i) positions[(size_t)i] = (int32_t)i;
    for (int64_t i = 0; i < NTREE; ++i) positions[(size_t)(TBASE + i)] = (int32_t)(TBASE + deps[i]);

    const uint64_t seed = 0x74726565ULL ^ ((uint64_t)gqa << 16) ^ ((uint64_t)kvdt << 24);
    ProkvFixture fx;
    if (!build_prokv_fixture(seed, CTX, gqa, kvdt, 4, 1, &fx, &positions)) {
        ok(row_name, false, "tree fixture build failed");
        return;
    }

    const int64_t q_off = TBASE * gqa * fx.hd;
    std::vector<uint16_t> q_tree(fx.q_all.begin() + q_off, fx.q_all.end());
    std::vector<int32_t> cu = { 0, (int32_t)NTREE }, su = { (int32_t)CTX }, sidx = { 0 };
    std::vector<uint16_t> o_ref((size_t)(NTREE * gqa * fx.hd), 0);
    RadTensor t_nil{};

    std::vector<RadParam> ap = {
        pk_pi("q_len", NTREE), pk_pi("head_dim", fx.hd), pk_pi("gqa", gqa),
        pk_pi("block_size", fx.bs), pk_pi("causal", 1), pk_pi("window", 0),
        pk_ps("q_dtype", "bf16"), pk_ps("kv_dtype", dt_name), pk_pf("scale", 1.0),
        pk_pi("n_head", gqa), pk_pi("n_sink", 4), pk_pi("prokv", 1),
        pk_pf("theta", 1000000.0), pk_pf("rope_scale", 1.0), pk_pi("rotary_dim", 128),
        pk_ps("ladder", "head"), pk_pi("max_ctx", CTX),
    };
    {
        std::vector<RadTensor> rt = {
            pk_t(q_tree.data(), RAD_BF16, { NTREE, gqa * fx.hd }),
            pk_t(fx.kv_buf.data(), kvdt, { fx.n_blocks, fx.nkv, fx.bs, fx.row_e }),
            pk_t(fx.bt.data(), RAD_I32, { 1, fx.n_blocks }),
            pk_t(su.data(), RAD_I32, { 1 }),
            t_nil, t_nil,
            pk_t(cu.data(), RAD_I32, { 2 }),
            pk_t(o_ref.data(), RAD_BF16, { NTREE, gqa * fx.hd }),
            pk_t(spec_parent.data(), RAD_I32, { NTREE }),
            pk_t(sidx.data(), RAD_I32, { 1, 1 }),
            pk_t(fx.st_buf.data(), RAD_I32, { 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd }),
        };
        RadArgs ra = make_args(rt, ap);
        const int rc = rr->launch(&ra, nullptr);
        if (rc != RAD_OK) { ok(row_name, false, rad_strerror(rc)); return; }
    }

    for (bool with_scratch : { false, true }) {
        void* d_o = dalloc((size_t)(NTREE * gqa * fx.hd) * 2);
        std::vector<RadTensor> gt = {
            pk_t(dput(q_tree), RAD_BF16, { NTREE, gqa * fx.hd }),
            pk_t(dput(fx.kv_buf), kvdt, { fx.n_blocks, fx.nkv, fx.bs, fx.row_e }),
            pk_t(dput(fx.bt), RAD_I32, { 1, fx.n_blocks }),
            pk_t(dput(su), RAD_I32, { 1 }),
            t_nil, t_nil,
            pk_t(dput(cu), RAD_I32, { 2 }),
            pk_t(d_o, RAD_BF16, { NTREE, gqa * fx.hd }),
            pk_t(dput(spec_parent), RAD_I32, { NTREE }),
            pk_t(dput(sidx), RAD_I32, { 1, 1 }),
            pk_t(dput(fx.st_buf), RAD_I32, { 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd }),
        };
        RadArgs ga = make_args(gt, ap, with_scratch ? rg : nullptr);
        if (!with_scratch) { ga.scratch = nullptr; ga.scratch_bytes = 0; }
        const bool scratch_ok = !with_scratch || (ga.scratch != nullptr && ga.scratch_bytes > 0);
        const int rc = rg->launch(&ga, nullptr);
        st_stream_sync(nullptr);
        auto o_gpu = dget<uint16_t>(d_o, (size_t)(NTREE * gqa * fx.hd));
        ErrStats e = diff_bf16(o_gpu, o_ref);
        ok((std::string(row_name) + (with_scratch ? " splitkv" : " unsplit") + " vs libref").c_str(),
           scratch_ok && rc == RAD_OK && e.nonfinite == 0 && e.max_abs < 0.035 && e.rmse < 4e-3,
           fmt_err(e) + (scratch_ok ? "" : " NO_SCRATCH") +
               (rc == RAD_OK ? "" : std::string(" rc=") + rad_strerror(rc)));
        dfree_all();
    }

    /* Long-context Split-KV WMMA tree-verify parity check (gqa in {2,4,8}, rotated KV, span >= 1024). */
    const bool is_rot = (kvdt == RAD_I4R || kvdt == RAD_I6R || kvdt == RAD_I6_4R);
    if (is_rot && (gqa == 2 || gqa == 4 || gqa == 8)) {
        const int64_t TB2 = 1024;
        const int64_t NT2 = (gqa == 2) ? 32 : 16;
        const int64_t CTX2 = TB2 + NT2;
        std::vector<int32_t> sp2((size_t)NT2, -1);
        std::vector<int32_t> pos2((size_t)CTX2);
        for (int64_t i = 0; i < TB2; ++i) pos2[(size_t)i] = (int32_t)i;
        /* Multi-branch tree: root 0, branches off 0 and 1 with depths 0..4. */
        std::vector<int32_t> dep2((size_t)NT2, 0);
        for (int64_t i = 1; i < NT2; ++i) {
            sp2[(size_t)i] = (i % 4 == 1) ? 0 : (int32_t)(i - 1);
            dep2[(size_t)i] = dep2[(size_t)sp2[(size_t)i]] + 1;
        }
        for (int64_t i = 0; i < NT2; ++i) pos2[(size_t)(TB2 + i)] = (int32_t)(TB2 + dep2[(size_t)i]);

        ProkvFixture fx2;
        if (!build_prokv_fixture(seed ^ 0x574d4d41ULL, CTX2, gqa, kvdt, 4, 1, &fx2, &pos2)) {
            ok((std::string(row_name) + " wmma_tree_splitkv vs libref").c_str(), false,
               "wmma tree fixture build failed");
            return;
        }
        const int64_t q_off2 = TB2 * gqa * fx2.hd;
        std::vector<uint16_t> q_t2(fx2.q_all.begin() + q_off2, fx2.q_all.end());
        std::vector<int32_t> cu2 = { 0, (int32_t)NT2 }, su2 = { (int32_t)CTX2 }, sidx2 = { 0 };
        std::vector<uint16_t> o_ref2((size_t)(NT2 * gqa * fx2.hd), 0);
        std::vector<RadParam> ap2 = {
            pk_pi("q_len", NT2), pk_pi("head_dim", fx2.hd), pk_pi("gqa", gqa),
            pk_pi("block_size", fx2.bs), pk_pi("causal", 1), pk_pi("window", 0),
            pk_ps("q_dtype", "bf16"), pk_ps("kv_dtype", dt_name), pk_pf("scale", 1.0),
            pk_pi("n_head", gqa), pk_pi("n_sink", 4), pk_pi("prokv", 1),
            pk_pf("theta", 1000000.0), pk_pf("rope_scale", 1.0), pk_pi("rotary_dim", 128),
            pk_ps("ladder", "head"), pk_pi("max_ctx", CTX2),
        };
        {
            std::vector<RadTensor> rt2 = {
                pk_t(q_t2.data(), RAD_BF16, { NT2, gqa * fx2.hd }),
                pk_t(fx2.kv_buf.data(), kvdt, { fx2.n_blocks, fx2.nkv, fx2.bs, fx2.row_e }),
                pk_t(fx2.bt.data(), RAD_I32, { 1, fx2.n_blocks }),
                pk_t(su2.data(), RAD_I32, { 1 }),
                t_nil, t_nil,
                pk_t(cu2.data(), RAD_I32, { 2 }),
                pk_t(o_ref2.data(), RAD_BF16, { NT2, gqa * fx2.hd }),
                pk_t(sp2.data(), RAD_I32, { NT2 }),
                pk_t(sidx2.data(), RAD_I32, { 1, 1 }),
                pk_t(fx2.st_buf.data(), RAD_I32, { 1, fx2.nkv, RAD_PROKV_STATE_ROWS, fx2.hd }),
            };
            RadArgs ra2 = make_args(rt2, ap2);
            const int rc = rr->launch(&ra2, nullptr);
            if (rc != RAD_OK) {
                ok((std::string(row_name) + " wmma_tree_splitkv vs libref").c_str(), false,
                   rad_strerror(rc));
                return;
            }
        }
        for (bool with_scratch : { false, true }) {
            void* d_o2 = dalloc((size_t)(NT2 * gqa * fx2.hd) * 2);
            std::vector<RadTensor> gt2 = {
                pk_t(dput(q_t2), RAD_BF16, { NT2, gqa * fx2.hd }),
                pk_t(dput(fx2.kv_buf), kvdt, { fx2.n_blocks, fx2.nkv, fx2.bs, fx2.row_e }),
                pk_t(dput(fx2.bt), RAD_I32, { 1, fx2.n_blocks }),
                pk_t(dput(su2), RAD_I32, { 1 }),
                t_nil, t_nil,
                pk_t(dput(cu2), RAD_I32, { 2 }),
                pk_t(d_o2, RAD_BF16, { NT2, gqa * fx2.hd }),
                pk_t(dput(sp2), RAD_I32, { NT2 }),
                pk_t(dput(sidx2), RAD_I32, { 1, 1 }),
                pk_t(dput(fx2.st_buf), RAD_I32, { 1, fx2.nkv, RAD_PROKV_STATE_ROWS, fx2.hd }),
            };
            RadArgs ga2 = make_args(gt2, ap2, with_scratch ? rg : nullptr);
            if (!with_scratch) { ga2.scratch = nullptr; ga2.scratch_bytes = 0; }
            const bool scratch_ok = !with_scratch || (ga2.scratch != nullptr && ga2.scratch_bytes > 0);
            const int rc = rg->launch(&ga2, nullptr);
            st_stream_sync(nullptr);
            auto o_gpu2 = dget<uint16_t>(d_o2, (size_t)(NT2 * gqa * fx2.hd));
            ErrStats e2 = diff_bf16(o_gpu2, o_ref2);
            ok((std::string(row_name) + (with_scratch ? " wmma_tree_splitkv" : " wmma_tree_unsplit") +
                " vs libref").c_str(),
               scratch_ok && rc == RAD_OK && e2.nonfinite == 0 && e2.max_abs < 0.10 && e2.rmse < 1e-2,
               fmt_err(e2) + (scratch_ok ? "" : " NO_SCRATCH") +
                   (rc == RAD_OK ? "" : std::string(" rc=") + rad_strerror(rc)));
            dfree_all();
        }
    }
}

/* Dispatch entry covering ALL 52 PRO-KV rows in libr4d.so. */
static void dispatch_all(const Plugin& pl) {
    if (g_halo && !g_case) return;
    if (sel("gemma4_prokv_update_h512")) update_case(pl);
    if (sel("gemma4_prokv_qnr_store_h512")) qnr_store_case(pl);

    struct Fmt { const char* suf; uint32_t dt; };
    const Fmt fmts[5] = {
        { "bf16kv", RAD_BF16 },
        { "i8kv",   RAD_I8 },
        { "i4rkv",  RAD_I4R },
        { "i6rkv",  RAD_I6R },
        { "i64rkv", RAD_I6_4R },
    };
    const int64_t gqas[5] = { 1, 2, 4, 8, 16 };
    for (int64_t g : gqas) {
        for (const Fmt& f : fmts) {
            char name[96];
            std::snprintf(name, sizeof name, "attn_prokv_h512_gqa%lld_%s", (long long)g, f.suf);
            if (sel(name)) attn_prokv_case(pl, name, g, f.dt);

            std::snprintf(name, sizeof name, "attn_prokv_tree_h512_gqa%lld_%s", (long long)g, f.suf);
            if (sel(name)) attn_prokv_tree_case(pl, name, g, f.dt);
        }
    }
}

}  /* namespace prokvst */

#endif /* RAD_OMNI_ONLY */
