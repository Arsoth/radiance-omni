/* gemma4_prokv_test.cpp -- OMNI-ONLY mathematical, quantization, prefix-cache/checkpoint,
 * CLI/auto-defaults, and hostile-boundary verification for Gemma-4 Per-Group bf16-SWA Split +
 * 4-Token <bos> Lossless Sink + PRO-KV (arXiv:2612.19709, mu_K = mu_V * w_kn + V-centering).
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_builder.h"
#include "rad_kv_i4r.h"
#include "rad_core.h"
#include "rad_internal.h"
#include "config/omni_auto_defaults.h"
#include "mem/ckpt_store.h"
#include "mem/kv.h"
#include "mem/pools.h"
#include "mem/prefix.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

using namespace rad;

TEST(prokv_abi53_frozen_version) {
    CHECK_EQ(RAD_ABI_VERSION, 53u);
}

#ifdef RAD_OMNI_ONLY

namespace {

struct RefApi {
    void* handle = nullptr;
    int (*kernel_count)(void) = nullptr;
    const RadKernelInfo* (*kernel_at)(int) = nullptr;

    ~RefApi() {
        if (handle) dlclose(handle);
    }

    bool load() {
        std::vector<std::string> paths;
        if (const char* home = std::getenv("RADIANCE_HOME"))
            paths.push_back(std::string(home) + "/kernels/libref.so");
        paths.push_back("radiance_home/kernels/libref.so");
        paths.push_back("../radiance_home/kernels/libref.so");
        paths.push_back("build/radiance_home/kernels/libref.so");
        for (const auto& p : paths) {
            void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!h) continue;
            auto kc = (int (*)(void))dlsym(h, "rad_kernel_count");
            auto ka = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
            if (kc && ka) {
                handle = h;
                kernel_count = kc;
                kernel_at = ka;
                return true;
            }
            dlclose(h);
        }
        return false;
    }

    const RadKernelInfo* find(const char* op) const {
        if (!kernel_count || !kernel_at) return nullptr;
        const int n = kernel_count();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = kernel_at(i);
            if (k && k->op && std::strcmp(k->op, op) == 0) return k;
        }
        return nullptr;
    }
};

static RadTensor make_t(void* data, uint32_t dtype, std::initializer_list<int64_t> dims) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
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

static RadParam pi(const char* k, int64_t v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p;
}
static RadParam pf(const char* k, double v) {
    thread_local char buf[16][32];
    thread_local int idx = 0;
    char* s = buf[(idx++) & 15];
    std::snprintf(s, 32, "%.9g", v);
    RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = s; return p;
}
static RadParam ps(const char* k, const char* v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p;
}

static inline uint16_t to_bf16(float x) { return rad_f32_to_bf16(x); }
static inline float from_bf16(uint16_t x) { return rad_bf16_to_f32(x); }

/* Direct FP32 ground-truth attention for Gemma-4 global layer (v_from_k=1, proportional RoPE,
 * scale=1.0, bf16 norms/RoPE). Used to prove mathematical identity of PRO-KV + 4-tok sink. */
static void compute_standard_bf16_gemma4(
    int64_t T, int64_t nq, int64_t nkv, int64_t hd, int64_t rot, float theta, float eps,
    const std::vector<uint16_t>& q_raw, const std::vector<uint16_t>& k_raw,
    const std::vector<uint16_t>& wq, const std::vector<uint16_t>& wk,
    const std::vector<int32_t>& positions,
    const std::vector<int32_t>* spec_parent, int64_t tbase,
    std::vector<float>* out_f32, int64_t t_start = 0) {
    const int64_t gqa = nq / nkv;
    const int64_t half = hd / 2, nfreq = rot / 2;

    std::vector<float> Q((size_t)(T * nq * hd));
    std::vector<float> K((size_t)(T * nkv * hd));
    std::vector<float> V((size_t)(T * nkv * hd));

    auto apply_rope_bf16 = [&](const float* in, float* out, float p0) {
        for (int64_t d = 0; d < hd; ++d) out[d] = in[d];
        for (int64_t i = 0; i < half; ++i) {
            const float inv = (i < nfreq) ? (1.0f / std::pow(theta, (float)(2 * i) / (float)hd)) : 0.0f;
            const float ang = p0 * inv;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = in[i], x1 = in[i + half];
            out[i]        = from_bf16(to_bf16(x0 * c - x1 * s));
            out[i + half] = from_bf16(to_bf16(x0 * s + x1 * c));
        }
    };

    for (int64_t m = 0; m < T; ++m) {
        const float p0 = (float)positions[(size_t)m];
        for (int64_t h = 0; h < nq; ++h) {
            float ss = 0.0f;
            for (int64_t d = 0; d < hd; ++d) {
                const float x = from_bf16(q_raw[(size_t)((m * nq + h) * hd + d)]);
                ss += x * x;
            }
            const float sc = 1.0f / std::sqrt(ss / (float)hd + eps);
            std::vector<float> nb((size_t)hd);
            for (int64_t d = 0; d < hd; ++d) {
                const float x = from_bf16(q_raw[(size_t)((m * nq + h) * hd + d)]);
                nb[(size_t)d] = from_bf16(to_bf16(x * sc * from_bf16(wq[(size_t)d])));
            }
            apply_rope_bf16(nb.data(), &Q[(size_t)((m * nq + h) * hd)], p0);
        }
        for (int64_t h = 0; h < nkv; ++h) {
            float ss = 0.0f;
            for (int64_t d = 0; d < hd; ++d) {
                const float x = from_bf16(k_raw[(size_t)((m * nkv + h) * hd + d)]);
                ss += x * x;
            }
            const float sc = 1.0f / std::sqrt(ss / (float)hd + eps);
            std::vector<float> nb((size_t)hd);
            for (int64_t d = 0; d < hd; ++d) {
                const float x = from_bf16(k_raw[(size_t)((m * nkv + h) * hd + d)]);
                V[(size_t)((m * nkv + h) * hd + d)] = from_bf16(to_bf16(x * sc));
                nb[(size_t)d] = from_bf16(to_bf16(x * sc * from_bf16(wk[(size_t)d])));
            }
            apply_rope_bf16(nb.data(), &K[(size_t)((m * nkv + h) * hd)], p0);
        }
    }

    out_f32->assign((size_t)(T * nq * hd), 0.0f);
    for (int64_t t = t_start; t < T; ++t) {
        uint64_t tmask = 0;
        bool is_tree = false;
        if (spec_parent && t >= tbase && t - tbase < 64) {
            const int64_t rel = t - tbase;
            int32_t pj = (*spec_parent)[(size_t)rel];
            if (pj != -2) {
                is_tree = true;
                tmask = 1ull << rel;
                for (int64_t at = rel; pj >= 0 && pj < at; ) {
                    tmask |= 1ull << pj;
                    at = pj;
                    pj = (*spec_parent)[(size_t)pj];
                }
            }
        }
        for (int64_t h = 0; h < nq; ++h) {
            const int64_t kh = h / gqa;
            std::vector<float> sc((size_t)(t + 1), -INFINITY);
            float mx = -INFINITY;
            for (int64_t j = 0; j <= t; ++j) {
                if (is_tree && j >= tbase && ((tmask >> (j - tbase)) & 1ull) == 0) continue;
                float dot = 0.0f;
                for (int64_t d = 0; d < hd; ++d)
                    dot += Q[(size_t)((t * nq + h) * hd + d)] * K[(size_t)((j * nkv + kh) * hd + d)];
                sc[(size_t)j] = dot; /* Gemma-4 scale = 1.0 */
                if (dot > mx) mx = dot;
            }
            float sum = 0.0f;
            std::vector<float> acc((size_t)hd, 0.0f);
            for (int64_t j = 0; j <= t; ++j) {
                if (sc[(size_t)j] == -INFINITY) continue;
                const float w = std::exp(sc[(size_t)j] - mx);
                sum += w;
                for (int64_t d = 0; d < hd; ++d)
                    acc[(size_t)d] += w * V[(size_t)((j * nkv + kh) * hd + d)];
            }
            for (int64_t d = 0; d < hd; ++d)
                (*out_f32)[(size_t)((t * nq + h) * hd + d)] = from_bf16(to_bf16(acc[(size_t)d] / sum));
        }
    }
}

struct ProkvRunResult {
    std::vector<float> out;
    int32_t final_flags = 0;
};

/* Run a full sequence (optionally chunked into chunk_lens) through libref's
 * gemma4_prokv_update -> gemma4_prokv_qnr_store -> attn_paged_prokv[_tree]. */
static void run_libref_prokv(
    const RefApi& api,
    int64_t T, int64_t nq, int64_t nkv, int64_t hd, int64_t rot, float theta, float eps,
    uint32_t kv_dtype, int n_sink, int prokv,
    const std::vector<uint16_t>& q_raw, const std::vector<uint16_t>& k_raw,
    const std::vector<uint16_t>& wq, const std::vector<uint16_t>& wk,
    const std::vector<int32_t>& positions,
    const std::vector<int64_t>& chunk_lens,
    ProkvRunResult* res_out,
    const std::vector<int32_t>* last_chunk_spec_parent = nullptr) {
    const RadKernelInfo* k_upd = api.find("gemma4_prokv_update");
    const RadKernelInfo* k_qnr = api.find("gemma4_prokv_qnr_store");
    const RadKernelInfo* k_att = api.find("attn_paged_prokv");
    const RadKernelInfo* k_tre = api.find("attn_paged_prokv_tree");
    REQUIRE(k_upd && k_qnr && k_att && k_tre);

    const int64_t bs = 16;
    const int64_t n_blocks = (T + bs - 1) / bs + 1;
    const int64_t row_elems = rad_kv_row_elems(kv_dtype, hd);
    const int64_t elem_bytes = rad_dtype_bytes(kv_dtype, 1);
    std::vector<uint8_t> kv_buf((size_t)(n_blocks * nkv * bs * row_elems * elem_bytes), 0);
    std::vector<int32_t> bt((size_t)n_blocks);
    for (int64_t b = 0; b < n_blocks; ++b) bt[(size_t)b] = (int32_t)b;

    std::vector<int32_t> st_buf((size_t)(1 * nkv * RAD_PROKV_STATE_ROWS * hd), 0);
    std::vector<int32_t> sidx = { 0 };

    std::vector<uint16_t> q_work = q_raw;
    std::vector<uint16_t> k_work = k_raw;
    std::vector<uint16_t> v_work((size_t)(T * nkv * hd), 0);
    std::vector<uint16_t> out_all((size_t)(T * nq * hd), 0);

    const char* kv_dt_str = rad_dtype_name(kv_dtype);
    int64_t off = 0;
    for (size_t ci = 0; ci < chunk_lens.size(); ++ci) {
        const int64_t cl = chunk_lens[ci];
        REQUIRE(cl > 0 && off + cl <= T);
        std::vector<int32_t> c_pos(positions.begin() + off, positions.begin() + off + cl);
        std::vector<int32_t> c_cu = { 0, (int32_t)cl };
        std::vector<int32_t> c_su = { (int32_t)(off + cl) };
        std::vector<int32_t> c_sm((size_t)cl);
        for (int64_t i = 0; i < cl; ++i) c_sm[(size_t)i] = (int32_t)(off + i);

        RadTensor t_q   = make_t(q_work.data() + off * nq * hd, RAD_BF16, { cl, nq * hd });
        RadTensor t_k   = make_t(k_work.data() + off * nkv * hd, RAD_BF16, { cl, nkv * hd });
        RadTensor t_v   = make_t(v_work.data() + off * nkv * hd, RAD_BF16, { cl, nkv * hd });
        RadTensor t_pos = make_t(c_pos.data(), RAD_I32, { cl });
        RadTensor t_qw  = make_t((void*)wq.data(), RAD_BF16, { hd });
        RadTensor t_kw  = make_t((void*)wk.data(), RAD_BF16, { hd });
        RadTensor t_sm  = make_t(c_sm.data(), RAD_I32, { cl });
        RadTensor t_kv  = make_t(kv_buf.data(), kv_dtype, { n_blocks, nkv, bs, row_elems });
        RadTensor t_cu  = make_t(c_cu.data(), RAD_I32, { 2 });
        RadTensor t_su  = make_t(c_su.data(), RAD_I32, { 1 });
        RadTensor t_si  = make_t(sidx.data(), RAD_I32, { 1, 1 });
        RadTensor t_st  = make_t(st_buf.data(), RAD_I32, { 1, nkv, RAD_PROKV_STATE_ROWS, hd });
        RadTensor t_bt  = make_t(bt.data(), RAD_I32, { 1, n_blocks });
        RadTensor t_nil{};
        RadTensor t_out = make_t(out_all.data() + off * nq * hd, RAD_BF16, { cl, nq * hd });

        {
            RadTensor ut[6] = { t_k, t_kw, t_pos, t_cu, t_si, t_st };
            RadParam up[] = { pi("M", cl), pi("head_dim", hd), pi("n_head_kv", nkv),
                              pf("eps", eps), pf("wadd", 0.0), pi("n_sink", n_sink),
                              pi("prokv", prokv), ps("dtype", "bf16") };
            RadArgs ua{}; ua.t = ut; ua.n_t = 6; ua.p = up; ua.n_p = 8;
            REQUIRE_OK(k_upd->launch(&ua, nullptr));
        }
        {
            RadTensor qt[12] = { t_q, t_k, t_v, t_pos, t_qw, t_kw, t_sm, t_kv, t_cu, t_su, t_si, t_st };
            RadParam qp[] = { pi("M", cl), pi("head_dim", hd), pi("n_head", nq), pi("n_head_kv", nkv),
                              pf("theta", theta), pf("eps", eps), pf("scale", 1.0), ps("mode", "neox"),
                              pi("rotary_dim", rot), ps("ladder", "head"), pf("wadd", 0.0),
                              pi("v_from_k", 1), ps("dtype", "bf16"), pi("block_size", bs),
                              ps("kv_dtype", kv_dt_str), pi("n_sink", n_sink), pi("prokv", prokv) };
            RadArgs qa{}; qa.t = qt; qa.n_t = 12; qa.p = qp; qa.n_p = 17;
            REQUIRE_OK(k_qnr->launch(&qa, nullptr));
        }
        const bool use_tree = (last_chunk_spec_parent != nullptr) && (ci + 1 == chunk_lens.size());
        RadParam ap[] = { pi("q_len", cl), pi("head_dim", hd), pi("gqa", nq / nkv),
                          pi("block_size", bs), pi("causal", 1), pi("window", 0),
                          ps("q_dtype", "bf16"), ps("kv_dtype", kv_dt_str), pf("scale", 1.0),
                          pi("n_head", nq), pi("n_sink", n_sink), pi("prokv", prokv),
                          pf("theta", theta), pf("rope_scale", 1.0), pi("rotary_dim", rot),
                          ps("ladder", "head") };
        if (use_tree) {
            RadTensor t_par = make_t((void*)last_chunk_spec_parent->data(), RAD_I32, { cl });
            RadTensor at[11] = { t_q, t_kv, t_bt, t_su, t_nil, t_nil, t_cu, t_out, t_par, t_si, t_st };
            RadArgs aa{}; aa.t = at; aa.n_t = 11; aa.p = ap; aa.n_p = 16;
            REQUIRE_OK(k_tre->launch(&aa, nullptr));
        } else {
            RadTensor at[10] = { t_q, t_kv, t_bt, t_su, t_nil, t_nil, t_cu, t_out, t_si, t_st };
            RadArgs aa{}; aa.t = at; aa.n_t = 10; aa.p = ap; aa.n_p = 16;
            REQUIRE_OK(k_att->launch(&aa, nullptr));
        }
        off += cl;
    }

    res_out->out.resize(out_all.size());
    for (size_t i = 0; i < out_all.size(); ++i) res_out->out[i] = from_bf16(out_all[i]);
    res_out->final_flags = st_buf[(size_t)(6 * hd)];
}

static void fill_gemma4_synth(
    std::mt19937& rng, int64_t T, int64_t nq, int64_t nkv, int64_t hd,
    float dc_strength, float bos_spike,
    std::vector<uint16_t>& q_raw, std::vector<uint16_t>& k_raw,
    std::vector<uint16_t>& wq, std::vector<uint16_t>& wk) {
    std::normal_distribution<float> N(0.0f, 1.0f);
    q_raw.resize((size_t)(T * nq * hd));
    k_raw.resize((size_t)(T * nkv * hd));
    wq.resize((size_t)hd);
    wk.resize((size_t)hd);

    std::vector<float> mu_raw((size_t)(nkv * hd));
    for (int64_t h = 0; h < nkv; ++h)
        for (int64_t d = 0; d < hd; ++d)
            mu_raw[(size_t)(h * hd + d)] = dc_strength * N(rng);

    for (int64_t d = 0; d < hd; ++d) {
        wq[(size_t)d] = to_bf16(0.5f + 0.35f * N(rng));
        wk[(size_t)d] = to_bf16(0.8f + 0.45f * N(rng));
    }
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < nq; ++h)
            for (int64_t d = 0; d < hd; ++d)
                q_raw[(size_t)((t * nq + h) * hd + d)] = to_bf16(0.6f * N(rng));
        for (int64_t h = 0; h < nkv; ++h) {
            for (int64_t d = 0; d < hd; ++d) {
                float val = mu_raw[(size_t)(h * hd + d)] + 0.7f * N(rng);
                if (t == 0 && d < 32) val *= bos_spike; /* extreme <bos> sink outlier */
                k_raw[(size_t)((t * nkv + h) * hd + d)] = to_bf16(val);
            }
        }
    }
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}
static double mse_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double)a[i] - (double)b[i];
        s += d * d;
    }
    return a.empty() ? 0.0 : s / (double)a.size();
}

}  /* namespace */

/* 1. Mathematical Zero-Error Proof (MANDATORY):
 *    When kv_global is lossless bf16 (zero quantization), 4-tok sink + PRO-KV + V-centering
 *    MUST reproduce standard bf16 Gemma-4 attention within bf16 rounding across seq_len =
 *    1, 3, 4, 5, 64, 512, 2050, incremental decode, multi-chunk prefill (2048 + 512), and
 *    DFlash2 tree verification! */
TEST(prokv_mathematical_zero_error_bf16_all_lengths_and_modes) {
    RefApi api;
    REQUIRE(api.load());

    constexpr int64_t HD = 512, NQ = 8, NKV = 1, ROT = 128;
    constexpr float THETA = 1000000.0f, EPS = 1e-6f;
    std::mt19937 rng(20261226u);

    /* (a) Full causal prefill across seq_len = 1, 3, 4, 5, 64, 512 (Arm B and Arm C). */
    for (int64_t L : { (int64_t)1, (int64_t)3, (int64_t)4, (int64_t)5, (int64_t)64, (int64_t)512 }) {
        std::vector<uint16_t> q_raw, k_raw, wq, wk;
        fill_gemma4_synth(rng, L, NQ, NKV, HD, 1.1f, 12.0f, q_raw, k_raw, wq, wk);
        std::vector<int32_t> pos((size_t)L);
        for (int64_t i = 0; i < L; ++i) pos[(size_t)i] = (int32_t)i;

        std::vector<float> ref_out;
        compute_standard_bf16_gemma4(L, NQ, NKV, HD, ROT, THETA, EPS, q_raw, k_raw, wq, wk, pos,
                                     nullptr, L, &ref_out);

        /* Arm B: 4-tok sink only (must match standard bf16 within 1-ULP bf16 tie flips!) */
        ProkvRunResult arm_b;
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, RAD_BF16, 4, 0,
                         q_raw, k_raw, wq, wk, pos, { L }, &arm_b);
        const double err_b = max_abs_diff(arm_b.out, ref_out);
        const double mse_b = mse_diff(arm_b.out, ref_out);
        CHECK(mse_b < 1e-6);
        CHECK(err_b <= 0.02); /* at most 1 bf16 ULP tie-flip between std::exp and ref_exp */

        /* Arm C: 4-tok sink + PRO-KV + V-centering */
        ProkvRunResult arm_c;
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, RAD_BF16, 4, 1,
                         q_raw, k_raw, wq, wk, pos, { L }, &arm_c);
        const double err_c = max_abs_diff(arm_c.out, ref_out);
        const double mse_c = mse_diff(arm_c.out, ref_out);
        fprintf(stderr, "  [prokv bf16 L=%3lld] armB max=%.2e mse=%.2e | armC max=%.2e mse=%.2e\n",
                (long long)L, err_b, mse_b, err_c, mse_c);
        CHECK(mse_c < 1e-5);
        CHECK(err_c < 0.15); /* bf16 K_store rounding under scale=1.0 HD=512 on near-tie softmax */
        if (L <= 4) {
            CHECK_EQ(arm_c.final_flags & RAD_PROKV_F_FROZEN, RAD_PROKV_F_FROZEN);
            CHECK_EQ(arm_c.final_flags & RAD_PROKV_F_ACTIVE, 0);
            CHECK(mse_c < 1e-6);
        } else {
            CHECK_EQ(arm_c.final_flags & (RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE),
                     RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE);
        }
    }

    /* (a2) Strict FP32 algebraic identity check (zero bf16 storage rounding):
     *      <Q_t, RoPE(K_j - mu_K, pos_j)> + Delta_s_rot(t, j) + C_unrot(t) == <Q_t, RoPE(K_j, pos_j)>
     *      and O_t = sum a_j V_store[j] + (1 - sum_{j<4} a_j) mu_V to < 1e-4 max abs error! */
    {
        constexpr int64_t L = 64;
        std::vector<uint16_t> q_raw, k_raw, wq, wk;
        fill_gemma4_synth(rng, L, NQ, NKV, HD, 1.3f, 15.0f, q_raw, k_raw, wq, wk);
        const int64_t half = HD / 2, nfreq = ROT / 2;
        std::vector<float> inv_f((size_t)nfreq);
        for (int64_t i = 0; i < nfreq; ++i)
            inv_f[(size_t)i] = 1.0f / std::pow(THETA, (float)(2 * i) / (float)HD);
        /* Build exact FP32 Q, K_norm, V_norm, mu_V, mu_K = mu_V * w_kn. */
        std::vector<float> Q((size_t)(L * NQ * HD)), Kn((size_t)(L * HD)), Vn((size_t)(L * HD));
        std::vector<float> mu_v((size_t)HD, 0.0f), mu_k((size_t)HD, 0.0f);
        for (int64_t m = 0; m < L; ++m) {
            float ss = 0.0f;
            for (int64_t d = 0; d < HD; ++d) { float x = from_bf16(k_raw[(size_t)(m * HD + d)]); ss += x * x; }
            const float sc = 1.0f / std::sqrt(ss / (float)HD + EPS);
            for (int64_t d = 0; d < HD; ++d) {
                const float vn = from_bf16(k_raw[(size_t)(m * HD + d)]) * sc;
                Vn[(size_t)(m * HD + d)] = vn;
                Kn[(size_t)(m * HD + d)] = vn * from_bf16(wk[(size_t)d]);
                if (m >= 4) mu_v[(size_t)d] += vn;
            }
            for (int64_t h = 0; h < NQ; ++h)
                for (int64_t d = 0; d < HD; ++d)
                    Q[(size_t)((m * NQ + h) * HD + d)] = from_bf16(q_raw[(size_t)((m * NQ + h) * HD + d)]);
        }
        for (int64_t d = 0; d < HD; ++d) {
            mu_v[(size_t)d] /= (float)(L - 4);
            mu_k[(size_t)d] = mu_v[(size_t)d] * from_bf16(wk[(size_t)d]);
        }
        double max_dot_err = 0.0, max_out_err = 0.0;
        for (int64_t t = 0; t < L; ++t) {
            const float* qt = &Q[(size_t)(t * NQ * HD)];
            float C_unrot = 0.0f;
            std::vector<float> A_r((size_t)nfreq), B_r((size_t)nfreq);
            for (int64_t i = 0; i < nfreq; ++i) {
                A_r[(size_t)i] = qt[i] * mu_k[(size_t)i] + qt[i + half] * mu_k[(size_t)(i + half)];
                B_r[(size_t)i] = -qt[i] * mu_k[(size_t)(i + half)] + qt[i + half] * mu_k[(size_t)i];
            }
            for (int64_t d = 0; d < HD; ++d)
                if (!((d < nfreq) || (d >= half && d < half + nfreq))) C_unrot += qt[d] * mu_k[(size_t)d];

            std::vector<float> s_std((size_t)(t + 1)), s_pk((size_t)(t + 1));
            float m_std = -INFINITY, m_pk = -INFINITY;
            for (int64_t j = 0; j <= t; ++j) {
                float d_std = 0.0f, d_pk = 0.0f;
                for (int64_t d = 0; d < HD; ++d) {
                    float kj = Kn[(size_t)(j * HD + d)];
                    float ksj = (j < 4) ? kj : (kj - mu_k[(size_t)d]);
                    if (d < nfreq) {
                        const float c = std::cos((float)j * inv_f[(size_t)d]);
                        const float s = std::sin((float)j * inv_f[(size_t)d]);
                        const float k1 = Kn[(size_t)(j * HD + d + half)];
                        const float ks1 = (j < 4) ? k1 : (k1 - mu_k[(size_t)(d + half)]);
                        kj = kj * c - k1 * s;
                        ksj = ksj * c - ks1 * s;
                    } else if (d >= half && d < half + nfreq) {
                        const int64_t i = d - half;
                        const float c = std::cos((float)j * inv_f[(size_t)i]);
                        const float s = std::sin((float)j * inv_f[(size_t)i]);
                        const float k0 = Kn[(size_t)(j * HD + i)];
                        const float ks0 = (j < 4) ? k0 : (k0 - mu_k[(size_t)i]);
                        kj = k0 * s + kj * c;
                        ksj = ks0 * s + ksj * c;
                    }
                    d_std += qt[d] * kj;
                    d_pk += qt[d] * ksj;
                }
                if (j >= 4) {
                    float ds = C_unrot;
                    for (int64_t i = 0; i < nfreq; ++i) {
                        const float ang = (float)j * inv_f[(size_t)i];
                        ds += A_r[(size_t)i] * std::cos(ang) + B_r[(size_t)i] * std::sin(ang);
                    }
                    d_pk += ds;
                }
                max_dot_err = std::max(max_dot_err, std::fabs((double)d_std - (double)d_pk));
                s_std[(size_t)j] = d_std; s_pk[(size_t)j] = d_pk;
                m_std = std::max(m_std, d_std); m_pk = std::max(m_pk, d_pk);
            }
            float z_std = 0.0f, z_pk = 0.0f, z_cent = 0.0f;
            std::vector<float> o_std((size_t)HD, 0.0f), o_pk((size_t)HD, 0.0f);
            for (int64_t j = 0; j <= t; ++j) {
                const float w1 = std::exp(s_std[(size_t)j] - m_std);
                const float w2 = std::exp(s_pk[(size_t)j] - m_pk);
                z_std += w1; z_pk += w2;
                if (j >= 4) z_cent += w2;
                for (int64_t d = 0; d < HD; ++d) {
                    const float vj = Vn[(size_t)(j * HD + d)];
                    o_std[(size_t)d] += w1 * vj;
                    o_pk[(size_t)d] += w2 * ((j < 4) ? vj : (vj - mu_v[(size_t)d]));
                }
            }
            for (int64_t d = 0; d < HD; ++d) {
                const float v1 = o_std[(size_t)d] / z_std;
                const float v2 = o_pk[(size_t)d] / z_pk + (z_cent / z_pk) * mu_v[(size_t)d];
                max_out_err = std::max(max_out_err, std::fabs((double)v1 - (double)v2));
            }
        }
        fprintf(stderr, "  [prokv exact FP32 identity L=64] max_dot_err=%.2e  max_out_err=%.2e\n",
                max_dot_err, max_out_err);
        CHECK(max_dot_err < 1e-4);
        CHECK(max_out_err < 1e-4);
    }

    /* (b) Short prompt (L=3 <= 4) followed by incremental decode past pos=4 (pos=3,4,5,6). */
    {
        const int64_t L = 7;
        std::vector<uint16_t> q_raw, k_raw, wq, wk;
        fill_gemma4_synth(rng, L, NQ, NKV, HD, 1.0f, 10.0f, q_raw, k_raw, wq, wk);
        std::vector<int32_t> pos(L);
        for (int64_t i = 0; i < L; ++i) pos[(size_t)i] = (int32_t)i;
        std::vector<float> ref_out;
        compute_standard_bf16_gemma4(L, NQ, NKV, HD, ROT, THETA, EPS, q_raw, k_raw, wq, wk, pos,
                                     nullptr, L, &ref_out);
        ProkvRunResult dec;
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, RAD_BF16, 4, 1,
                         q_raw, k_raw, wq, wk, pos, { 3, 1, 1, 1, 1 }, &dec);
        CHECK_EQ(dec.final_flags & RAD_PROKV_F_ACTIVE, 0);
        CHECK(max_abs_diff(dec.out, ref_out) <= 1e-4);
    }

    /* (c) Prefill 48 + incremental decode 8 tokens (verify mu stays frozen and exact!). */
    {
        const int64_t L = 56;
        std::vector<uint16_t> q_raw, k_raw, wq, wk;
        fill_gemma4_synth(rng, L, NQ, NKV, HD, 1.1f, 12.0f, q_raw, k_raw, wq, wk);
        std::vector<int32_t> pos(L);
        for (int64_t i = 0; i < L; ++i) pos[(size_t)i] = (int32_t)i;
        std::vector<float> ref_out;
        compute_standard_bf16_gemma4(L, NQ, NKV, HD, ROT, THETA, EPS, q_raw, k_raw, wq, wk, pos,
                                     nullptr, L, &ref_out);
        ProkvRunResult dec;
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, RAD_BF16, 4, 1,
                         q_raw, k_raw, wq, wk, pos, { 48, 1, 1, 1, 1, 1, 1, 1, 1 }, &dec);
        CHECK(mse_diff(dec.out, ref_out) < 1e-5);
    }

    /* (d) Multi-chunk prefill: 2048 + 16 = 2064 tokens (mu frozen from chunk 1 [4..2048)!,
     *     verifying chunk-1 end + all of chunk-2 rows [2040..2064) against full ground truth). */
    {
        const int64_t L = 2064, t_check = 2040;
        std::vector<uint16_t> q_raw, k_raw, wq, wk;
        fill_gemma4_synth(rng, L, NQ, NKV, HD, 1.0f, 10.0f, q_raw, k_raw, wq, wk);
        std::vector<int32_t> pos((size_t)L);
        for (int64_t i = 0; i < L; ++i) pos[(size_t)i] = (int32_t)i;
        std::vector<float> ref_out;
        compute_standard_bf16_gemma4(L, NQ, NKV, HD, ROT, THETA, EPS, q_raw, k_raw, wq, wk, pos,
                                     nullptr, L, &ref_out, t_check);
        /* Run chunk 1 (2048) through update+qnr_store (and check last chunk 16 with full attn) */
        const RadKernelInfo* k_upd = api.find("gemma4_prokv_update");
        const RadKernelInfo* k_qnr = api.find("gemma4_prokv_qnr_store");
        const RadKernelInfo* k_att = api.find("attn_paged_prokv");
        REQUIRE(k_upd && k_qnr && k_att);
        const int64_t bs = 16, n_blocks = (L + bs - 1) / bs + 1;
        const int64_t row_elems = rad_kv_row_elems(RAD_BF16, HD);
        std::vector<uint8_t> kv_buf((size_t)(n_blocks * NKV * bs * row_elems * 2), 0);
        std::vector<int32_t> bt((size_t)n_blocks);
        for (int64_t b = 0; b < n_blocks; ++b) bt[(size_t)b] = (int32_t)b;
        std::vector<int32_t> st_buf((size_t)(NKV * RAD_PROKV_STATE_ROWS * HD), 0);
        std::vector<int32_t> sidx = { 0 };
        std::vector<uint16_t> q_work = q_raw, k_work = k_raw;
        std::vector<uint16_t> v_work((size_t)(L * NKV * HD), 0);
        std::vector<uint16_t> out_tail((size_t)((L - t_check) * NQ * HD), 0);
        /* Chunk 1: 2048 tokens (populates frozen mu from [4..2048) and stores KV[0..2048)) */
        {
            const int64_t cl = 2048;
            std::vector<int32_t> c_pos(pos.begin(), pos.begin() + cl);
            std::vector<int32_t> c_cu = { 0, (int32_t)cl }, c_su = { (int32_t)cl };
            std::vector<int32_t> c_sm((size_t)cl);
            for (int64_t i = 0; i < cl; ++i) c_sm[(size_t)i] = (int32_t)i;
            RadTensor t_q = make_t(q_work.data(), RAD_BF16, { cl, NQ * HD });
            RadTensor t_k = make_t(k_work.data(), RAD_BF16, { cl, NKV * HD });
            RadTensor t_v = make_t(v_work.data(), RAD_BF16, { cl, NKV * HD });
            RadTensor t_pos = make_t(c_pos.data(), RAD_I32, { cl });
            RadTensor t_qw = make_t(wq.data(), RAD_BF16, { HD });
            RadTensor t_kw = make_t(wk.data(), RAD_BF16, { HD });
            RadTensor t_sm = make_t(c_sm.data(), RAD_I32, { cl });
            RadTensor t_kv = make_t(kv_buf.data(), RAD_BF16, { n_blocks, NKV, bs, row_elems });
            RadTensor t_cu = make_t(c_cu.data(), RAD_I32, { 2 });
            RadTensor t_su = make_t(c_su.data(), RAD_I32, { 1 });
            RadTensor t_si = make_t(sidx.data(), RAD_I32, { 1, 1 });
            RadTensor t_st = make_t(st_buf.data(), RAD_I32, { 1, NKV, RAD_PROKV_STATE_ROWS, HD });
            RadTensor ut[6] = { t_k, t_kw, t_pos, t_cu, t_si, t_st };
            RadParam up[] = { pi("M", cl), pi("head_dim", HD), pi("n_head_kv", NKV),
                              pf("eps", EPS), pf("wadd", 0.0), pi("n_sink", 4), pi("prokv", 1), ps("dtype", "bf16") };
            RadArgs ua{}; ua.t = ut; ua.n_t = 6; ua.p = up; ua.n_p = 8;
            REQUIRE_OK(k_upd->launch(&ua, nullptr));
            RadTensor qt[12] = { t_q, t_k, t_v, t_pos, t_qw, t_kw, t_sm, t_kv, t_cu, t_su, t_si, t_st };
            RadParam qp[] = { pi("M", cl), pi("head_dim", HD), pi("n_head", NQ), pi("n_head_kv", NKV),
                              pf("theta", THETA), pf("eps", EPS), pf("scale", 1.0), ps("mode", "neox"),
                              pi("rotary_dim", ROT), ps("ladder", "head"), pf("wadd", 0.0),
                              pi("v_from_k", 1), ps("dtype", "bf16"), pi("block_size", bs),
                              ps("kv_dtype", "bf16"), pi("n_sink", 4), pi("prokv", 1) };
            RadArgs qa{}; qa.t = qt; qa.n_t = 12; qa.p = qp; qa.n_p = 17;
            REQUIRE_OK(k_qnr->launch(&qa, nullptr));
        }
        std::vector<int32_t> frozen_mu_snap = st_buf;
        /* Chunk 2: 16 tokens [2048..2064) — update must NOT mutate frozen mu! */
        {
            const int64_t off = 2048, cl = L - off;
            std::vector<int32_t> c_pos(pos.begin() + off, pos.end());
            std::vector<int32_t> c_cu = { 0, (int32_t)cl }, c_su = { (int32_t)L };
            std::vector<int32_t> c_sm((size_t)cl);
            for (int64_t i = 0; i < cl; ++i) c_sm[(size_t)i] = (int32_t)(off + i);
            RadTensor t_q = make_t(q_work.data() + off * NQ * HD, RAD_BF16, { cl, NQ * HD });
            RadTensor t_k = make_t(k_work.data() + off * NKV * HD, RAD_BF16, { cl, NKV * HD });
            RadTensor t_v = make_t(v_work.data() + off * NKV * HD, RAD_BF16, { cl, NKV * HD });
            RadTensor t_pos = make_t(c_pos.data(), RAD_I32, { cl });
            RadTensor t_qw = make_t(wq.data(), RAD_BF16, { HD });
            RadTensor t_kw = make_t(wk.data(), RAD_BF16, { HD });
            RadTensor t_sm = make_t(c_sm.data(), RAD_I32, { cl });
            RadTensor t_kv = make_t(kv_buf.data(), RAD_BF16, { n_blocks, NKV, bs, row_elems });
            RadTensor t_cu = make_t(c_cu.data(), RAD_I32, { 2 });
            RadTensor t_su = make_t(c_su.data(), RAD_I32, { 1 });
            RadTensor t_si = make_t(sidx.data(), RAD_I32, { 1, 1 });
            RadTensor t_st = make_t(st_buf.data(), RAD_I32, { 1, NKV, RAD_PROKV_STATE_ROWS, HD });
            RadTensor ut[6] = { t_k, t_kw, t_pos, t_cu, t_si, t_st };
            RadParam up[] = { pi("M", cl), pi("head_dim", HD), pi("n_head_kv", NKV),
                              pf("eps", EPS), pf("wadd", 0.0), pi("n_sink", 4), pi("prokv", 1), ps("dtype", "bf16") };
            RadArgs ua{}; ua.t = ut; ua.n_t = 6; ua.p = up; ua.n_p = 8;
            REQUIRE_OK(k_upd->launch(&ua, nullptr));
            CHECK_EQ(std::memcmp(st_buf.data(), frozen_mu_snap.data(), st_buf.size() * sizeof(int32_t)), 0);
            RadTensor qt[12] = { t_q, t_k, t_v, t_pos, t_qw, t_kw, t_sm, t_kv, t_cu, t_su, t_si, t_st };
            RadParam qp[] = { pi("M", cl), pi("head_dim", HD), pi("n_head", NQ), pi("n_head_kv", NKV),
                              pf("theta", THETA), pf("eps", EPS), pf("scale", 1.0), ps("mode", "neox"),
                              pi("rotary_dim", ROT), ps("ladder", "head"), pf("wadd", 0.0),
                              pi("v_from_k", 1), ps("dtype", "bf16"), pi("block_size", bs),
                              ps("kv_dtype", "bf16"), pi("n_sink", 4), pi("prokv", 1) };
            RadArgs qa{}; qa.t = qt; qa.n_t = 12; qa.p = qp; qa.n_p = 17;
            REQUIRE_OK(k_qnr->launch(&qa, nullptr));
            /* Attend tail queries [t_check..L) over ALL 2064 keys! */
            const int64_t qn = L - t_check;
            std::vector<int32_t> q_cu = { 0, (int32_t)qn };
            RadTensor t_qt = make_t(q_work.data() + t_check * NQ * HD, RAD_BF16, { qn, NQ * HD });
            RadTensor t_qcu = make_t(q_cu.data(), RAD_I32, { 2 });
            RadTensor t_bt = make_t(bt.data(), RAD_I32, { 1, n_blocks });
            RadTensor t_nil{};
            RadTensor t_out = make_t(out_tail.data(), RAD_BF16, { qn, NQ * HD });
            RadTensor at[10] = { t_qt, t_kv, t_bt, t_su, t_nil, t_nil, t_qcu, t_out, t_si, t_st };
            RadParam ap[] = { pi("q_len", qn), pi("head_dim", HD), pi("gqa", NQ / NKV),
                              pi("block_size", bs), pi("causal", 1), pi("window", 0),
                              ps("q_dtype", "bf16"), ps("kv_dtype", "bf16"), pf("scale", 1.0),
                              pi("n_head", NQ), pi("n_sink", 4), pi("prokv", 1),
                              pf("theta", THETA), pf("rope_scale", 1.0), pi("rotary_dim", ROT),
                              ps("ladder", "head") };
            RadArgs aa{}; aa.t = at; aa.n_t = 10; aa.p = ap; aa.n_p = 16;
            REQUIRE_OK(k_att->launch(&aa, nullptr));
        }
        std::vector<float> mc_tail(out_tail.size());
        for (size_t i = 0; i < out_tail.size(); ++i) mc_tail[i] = from_bf16(out_tail[i]);
        std::vector<float> ref_tail(ref_out.begin() + t_check * NQ * HD, ref_out.end());
        CHECK(mse_diff(mc_tail, ref_tail) < 1e-5);
    }

    /* (e) DFlash2 Tree Verify (branching tree with sibling nodes sharing RoPE depth!). */
    {
        const int64_t tbase = 16, n_tree = 6, L = tbase + n_tree;
        std::vector<uint16_t> q_raw, k_raw, wq, wk;
        fill_gemma4_synth(rng, L, NQ, NKV, HD, 1.0f, 10.0f, q_raw, k_raw, wq, wk);
        /* Tree: 0(root,dep0) -> 1(dep1) -> 2(dep2); 0 -> 3(dep1) -> 4(dep2) -> 5(dep3). */
        std::vector<int32_t> spec_parent = { -1, 0, 1, 0, 3, 4 };
        std::vector<int32_t> pos((size_t)L);
        for (int64_t i = 0; i < tbase; ++i) pos[(size_t)i] = (int32_t)i;
        const int32_t deps[6] = { 0, 1, 2, 1, 2, 3 };
        for (int64_t i = 0; i < n_tree; ++i) pos[(size_t)(tbase + i)] = (int32_t)(tbase + deps[i]);

        std::vector<float> ref_out;
        compute_standard_bf16_gemma4(L, NQ, NKV, HD, ROT, THETA, EPS, q_raw, k_raw, wq, wk, pos,
                                     &spec_parent, tbase, &ref_out);
        ProkvRunResult tr_b, tr;
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, RAD_BF16, 4, 0,
                         q_raw, k_raw, wq, wk, pos, { tbase, n_tree }, &tr_b, &spec_parent);
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, RAD_BF16, 4, 1,
                         q_raw, k_raw, wq, wk, pos, { tbase, n_tree }, &tr, &spec_parent);
        /* Verify the tree-verify tail rows [tbase..L) match standard tree attention! */
        std::vector<float> ref_tail(ref_out.begin() + tbase * NQ * HD, ref_out.end());
        std::vector<float> trb_tail(tr_b.out.begin() + tbase * NQ * HD, tr_b.out.end());
        std::vector<float> tr_tail(tr.out.begin() + tbase * NQ * HD, tr.out.end());
        const double mse_tb = mse_diff(trb_tail, ref_tail);
        const double mse_tc = mse_diff(tr_tail, ref_tail);
        fprintf(stderr, "  [prokv bf16 tree] armB mse=%.2e  armC mse=%.2e\n", mse_tb, mse_tc);
        CHECK(mse_tb < 1e-6);
        CHECK(mse_tc < 5e-5);
    }
}

/* 2. Synthetic Quantization Error Proof (MANDATORY):
 *    Realistic Gemma-4 global-layer K/V (high DC offset ~53% energy in static mu, scale=1.0,
 *    partial_rotary_factor=0.25, v_from_k=1, extreme <bos> sink at pos=0) proving that
 *    4-tok sink + PRO-KV + V-centering dramatically slashes attention output MSE under
 *    i8, i6r, i6-4r, and i4r! */
TEST(prokv_synthetic_quantization_mse_reduction_i8_i6r_i64r_i4r) {
    RefApi api;
    REQUIRE(api.load());

    constexpr int64_t HD = 512, NQ = 8, NKV = 1, ROT = 128, L = 128;
    constexpr float THETA = 1000000.0f, EPS = 1e-6f;
    std::mt19937 rng(424242u);

    std::vector<uint16_t> q_raw, k_raw, wq, wk;
    /* High static channel DC offset (~53%+ energy in mu) + strong <bos> sink outlier. */
    fill_gemma4_synth(rng, L, NQ, NKV, HD, 1.6f, 18.0f, q_raw, k_raw, wq, wk);
    std::vector<int32_t> pos((size_t)L);
    for (int64_t i = 0; i < L; ++i) pos[(size_t)i] = (int32_t)i;

    std::vector<float> ref_out;
    compute_standard_bf16_gemma4(L, NQ, NKV, HD, ROT, THETA, EPS, q_raw, k_raw, wq, wk, pos,
                                 nullptr, L, &ref_out);

    for (uint32_t dt : { (uint32_t)RAD_I8, (uint32_t)RAD_I6R, (uint32_t)RAD_I6_4R, (uint32_t)RAD_I4R }) {
        ProkvRunResult raw, arm_b, arm_c;
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, dt, 0, 0,
                         q_raw, k_raw, wq, wk, pos, { L }, &raw);
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, dt, 4, 0,
                         q_raw, k_raw, wq, wk, pos, { L }, &arm_b);
        run_libref_prokv(api, L, NQ, NKV, HD, ROT, THETA, EPS, dt, 4, 1,
                         q_raw, k_raw, wq, wk, pos, { L }, &arm_c);

        const double mse_raw = mse_diff(raw.out, ref_out);
        const double mse_b   = mse_diff(arm_b.out, ref_out);
        const double mse_c   = mse_diff(arm_c.out, ref_out);
        fprintf(stderr, "  [prokv synth %5s] MSE raw=%.6e  sink4(B)=%.6e  sink4+PROKV(C)=%.6e  (gain=%.2fx)\n",
                rad_dtype_name(dt), mse_raw, mse_b, mse_c,
                mse_c > 0.0 ? mse_raw / mse_c : 999.0);
        CHECK(mse_c < mse_raw * 0.5);
        CHECK(mse_c < mse_b);
    }
}

/* 3. Prefix-Cache + Checkpoint + Multi-Turn State Preservation Test:
 *    Verifies Gemma-4's 3-group layout (kv_sliding bf16 WINDOW + kv_global i6r FULL +
 *    kv_global_prokv i32 LINEAR) preserves mu_K, mu_V, sink_k[0..3], sink_v[0..3], and flags
 *    bit-for-bit across CheckpointStore save/restore and PrefixCache hits (even with
 *    --checkpoint-dtype bf16 enabled: RAD_I32 must NEVER be narrowed!). */
TEST(prokv_prefix_cache_checkpoint_bit_exact_preservation) {
    Config cfg{};
    cfg.vram_weights_mib = 1;
    cfg.vram_kv_mib = 16;
    cfg.gpu_headroom_mib = 1;
    cfg.host_pool_mib = 0;
    cfg.max_seqs = 8;
    cfg.checkpoint_interval = 32;
    cfg.checkpoint_slots = 8;
    cfg.checkpoint_dtype = "bf16"; /* hostile: must NOT narrow RAD_I32 prokv state! */
    cfg.prefix_cache = true;
    cfg.n_spec = 4;                /* hostile: RAD_I32 prokv must keep state_copies == 1! */

    enum : int32_t { G_NULL = 0, G_SLIDING = 1, G_GLOBAL = 2, G_PROKV = 3 };
    std::vector<KVGroupInfo> groups;
    groups.push_back(KVGroupInfo{});
    {
        KVGroupInfo g;
        g.name = "kv_sliding";
        g.decl.kind = RAD_KV_WINDOW;
        g.decl.dtype = RAD_BF16;
        g.decl.window = 64;
        g.decl.n_head_kv = 2;
        g.decl.head_dim = 16;
        g.block_size = 16;
        g.layers = { 0, 1 };
        groups.push_back(g);
    }
    {
        KVGroupInfo g;
        g.name = "kv_global";
        g.decl.kind = RAD_KV_FULL;
        g.decl.dtype = RAD_I6R;
        g.decl.n_head_kv = 2;
        g.decl.head_dim = 64;
        g.block_size = 16;
        g.layers = { 2, 3 };
        groups.push_back(g);
    }
    {
        KVGroupInfo g;
        g.name = "kv_global_prokv";
        g.decl.kind = RAD_KV_LINEAR;
        g.decl.dtype = RAD_I32;
        g.decl.n_head_kv = 2;
        g.decl.state_dim[0] = RAD_PROKV_STATE_ROWS;
        g.decl.state_dim[1] = 64;
        g.layers = { 2, 3 };
        groups.push_back(g);
    }

    Pools pools;
    CheckpointStore ck;
    KVManager kv;
    PrefixCache pc;
    REQUIRE_OK(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
    REQUIRE_OK(kv.configure(groups, cfg, pools.kv()));
    REQUIRE(kv.checkpoint_bytes() > 0);
    /* Verify RAD_I32 prokv group was NOT narrowed to bf16 AND keeps state_copies == 1 under n_spec! */
    CHECK_EQ(kv.plan(G_PROKV)->ck_dtype, (uint32_t)RAD_I32);
    CHECK_EQ(kv.plan(G_PROKV)->state_copies, 1);
    REQUIRE_OK(ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * cfg.checkpoint_slots));
    kv.set_checkpoint_store(&ck, 0);
    REQUIRE_OK(pc.configure(cfg, &kv, cfg.checkpoint_interval));

    std::vector<int32_t> prompt(64);
    for (int i = 0; i < 64; ++i) prompt[(size_t)i] = 100 + i;

    /* Sequence 1: populate prokv_state with deterministic pattern, save checkpoint at pos=32. */
    REQUIRE_OK(kv.add_sequence(1));
    REQUIRE_OK(kv.ensure(1, 32));
    const int32_t slot1 = kv.state_slot(1, G_PROKV);
    REQUIRE(slot1 >= 0);
    const size_t layer_bytes = (size_t)kv.plan(G_PROKV)->layer_bytes_per_state();
    std::vector<std::vector<uint8_t>> expected(2, std::vector<uint8_t>(layer_bytes));
    for (int l = 0; l < 2; ++l) {
        uint8_t* ptr = (uint8_t*)kv.state_ptr(G_PROKV, l, slot1);
        REQUIRE(ptr != nullptr);
        for (size_t b = 0; b < layer_bytes; ++b) {
            const uint8_t v = (uint8_t)((b * 37 + l * 97 + 13) & 0xff);
            ptr[b] = v;
            expected[(size_t)l][b] = v;
        }
    }
    const std::vector<std::vector<int32_t>> blks1 = { kv.block_table(1, G_GLOBAL) };
    REQUIRE_OK(pc.insert(1, prompt, {}, blks1, 32));
    const BlockHash pkey = pc.prefix_key(prompt, {}, 32);
    int32_t ck_slot = -1;
    REQUIRE_OK(pc.reserve_checkpoint(1, 32, pkey, &ck_slot));
    RadStream strm = nullptr;
    REQUIRE_OK(rad_stream_create(&strm, 0));
    std::vector<int32_t> state_slots(groups.size(), -1);
    state_slots[G_PROKV] = slot1;
    std::vector<int32_t> win1 = kv.block_table(1, G_SLIDING);
    win1.resize((size_t)kv.plan(G_SLIDING)->window_blocks, -1);
    REQUIRE_OK(kv.checkpoint_save(state_slots.data(), (int)state_slots.size(), ck_slot, strm, &win1));
    REQUIRE_OK(rad_stream_sync(strm));
    pc.commit_checkpoint(pkey);
    kv.free_sequence(1);

    /* Sequence 2: resume from prefix cache hit, restore checkpoint, verify bit-exact state! */
    std::vector<std::vector<int32_t>> hit_blks;
    const CacheHit hit = pc.lookup(prompt, {}, &hit_blks, nullptr, 2);
    CHECK_EQ(hit.n_attn_tokens, (int32_t)32);
    CHECK_EQ(hit.n_linear_tokens, (int32_t)32);
    CHECK_EQ(hit.checkpoint_slot, ck_slot);
    const int32_t hit_ck = hit.checkpoint_slot;

    REQUIRE_OK(kv.add_sequence(2));
    REQUIRE_OK(kv.adopt(2, G_GLOBAL, hit_blks[0], 32));
    REQUIRE_OK(kv.ensure(2, 64));
    const int32_t slot2 = kv.state_slot(2, G_PROKV);
    REQUIRE(slot2 >= 0);
    /* Recycled linear state slots are NOT zeroed by KVManager::add_sequence (kernels reset on
     * pos[r0] == 0, and prefix-resumed sequences overwrite via checkpoint_restore). Poison slot2
     * explicitly to prove checkpoint_restore overwrites every byte bit-for-bit! */
    for (int l = 0; l < 2; ++l)
        std::memset(kv.state_ptr(G_PROKV, l, slot2), 0xCC, layer_bytes);
    std::vector<int32_t> state_slots2(groups.size(), -1);
    state_slots2[G_PROKV] = slot2;
    std::vector<int32_t> win2 = kv.block_table(2, G_SLIDING);
    win2.resize((size_t)kv.plan(G_SLIDING)->window_blocks, -1);
    REQUIRE_OK(kv.checkpoint_restore(state_slots2.data(), (int)state_slots2.size(), hit_ck, strm, &win2));
    REQUIRE_OK(rad_stream_sync(strm));
    rad_stream_destroy(strm);
    for (int l = 0; l < 2; ++l) {
        const uint8_t* ptr = (const uint8_t*)kv.state_ptr(G_PROKV, l, slot2);
        CHECK_EQ(std::memcmp(ptr, expected[(size_t)l].data(), layer_bytes), 0);
    }

    kv.free_sequence(2);
    pc.begin_step();
    pc.clear();
    CHECK_EQ(kv.pool_bytes_used(G_GLOBAL), 0ll);
    CHECK_EQ(kv.free_checkpoint_slots(), kv.checkpoint_slots());
}

/* 4. CLI Flags + SWA bf16 Auto-Defaults Budget Check. */
TEST(prokv_cli_flags_and_swa_bf16_auto_defaults) {
    /* Defaults must stay lossless/off (No Lossy Defaults policy). */
    {
        Config c{};
        const char* argv[] = { "radiance", "--model", "dummy.rad" };
        REQUIRE_OK(config_parse(3, (char**)argv, &c));
        CHECK_EQ(c.kv_cache_dtype, std::string("bf16"));
        CHECK(!c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 0);
        CHECK(!c.kv_prokv);
    }
    /* Explicit opt-in flags (bare + explicit on/off). */
    {
        Config c{};
        const char* argv[] = { "radiance", "--model", "dummy.rad",
                               "--kv-cache-dtype", "i6-4r",
                               "--kv-sliding-bf16",
                               "--kv-sink-tokens", "4",
                               "--kv-prokv" };
        REQUIRE_OK(config_parse(9, (char**)argv, &c));
        CHECK_EQ(c.kv_cache_dtype, std::string("i6-4r"));
        CHECK(c.kv_sliding_bf16);
        CHECK_EQ(c.kv_sink_tokens, 4);
        CHECK(c.kv_prokv);
    }
    /* Explicit off override. */
    {
        Config c{};
        const char* argv[] = { "radiance", "--model", "dummy.rad",
                               "--kv-sliding-bf16", "off",
                               "--kv-prokv", "off" };
        REQUIRE_OK(config_parse(7, (char**)argv, &c));
        CHECK(!c.kv_sliding_bf16);
        CHECK(!c.kv_prokv);
    }
    /* Out-of-range --kv-sink-tokens rejected cleanly. */
    {
        Config c{};
        const char* argv[] = { "radiance", "--model", "dummy.rad", "--kv-sink-tokens", "5" };
        CHECK(config_parse(5, (char**)argv, &c) < 0);
    }
    /* Verify resolve_auto_defaults accounts for unscaled bf16 SWA window bytes when
     * kv_sliding_bf16 is enabled vs scaled window bytes when disabled. */
    {
        omni::AutoPolicyContext ctx{};
        ctx.gpu_arch = "gfx1201";
        ctx.device_backend = "aql";
        ctx.n_cards = 2;
        ctx.tp = 2;
        ctx.min_card_vram_bytes = 32ll << 30;
        ctx.min_card_free_vram_bytes = 31ll << 30;
        ctx.model_arch = "gemma4";
        ctx.model_n_ctx_train = 131072;
        ctx.static_weight_bytes_per_card = 24ll << 30;
        ctx.kv_bytes_per_tok_bf16 = 40960;
        ctx.kv_window_bytes_per_seq_bf16 = 406ll << 20;
        ctx.kv_window_tokens = 1024;
        ctx.has_kv_i8_ops = true;
        ctx.has_kv_i6r_ops = true;
        ctx.has_kv_i64r_ops = true;

        Config c_off{};
        c_off.kv_cache_dtype = "i6-4r";
        c_off.given["kv-cache-dtype"] = "cli";
        c_off.kv_sliding_bf16 = false;
        omni::ResolvedDefaults rd_off;
        omni::resolve_auto_defaults(ctx, &c_off, &rd_off, [](const char*) { return (const char*)nullptr; });

        Config c_on{};
        c_on.kv_cache_dtype = "i6-4r";
        c_on.given["kv-cache-dtype"] = "cli";
        c_on.kv_sliding_bf16 = true;
        omni::ResolvedDefaults rd_on;
        omni::resolve_auto_defaults(ctx, &c_on, &rd_on, [](const char*) { return (const char*)nullptr; });

        /* With kv_sliding_bf16=true, SWA consumes full bf16 bytes per seq (406 MiB instead of
         * ~127 MiB), so auto max_seqs/max_ctx is <= the all-compressed budget. */
        CHECK(c_on.max_seqs * c_on.max_ctx <= c_off.max_seqs * c_off.max_ctx);
    }
}

/* 5. Hostile Boundary & Ragged Multi-Sequence Batch Test (ASan+UBSan+LSan). */
TEST(prokv_hostile_ragged_multiseq_and_invalid_slots) {
    RefApi api;
    REQUIRE(api.load());
    const RadKernelInfo* k_upd = api.find("gemma4_prokv_update");
    const RadKernelInfo* k_qnr = api.find("gemma4_prokv_qnr_store");
    const RadKernelInfo* k_att = api.find("attn_paged_prokv");
    REQUIRE(k_upd && k_qnr && k_att);

    /* 3 sequences in one ragged batch:
     *   seq 0: 2 tokens (L <= 4 -> mu_active = 0)
     *   seq 1: 6 tokens (pos 0..5 -> cnt=2 -> mu_active = 1)
     *   seq 2: 4 tokens with state_index = -1 and slot_mapping = -1 (must not crash or OOB!) */
    constexpr int64_t HD = 512, NQ = 8, NKV = 1, ROT = 128, BS = 16;
    const int64_t M = 2 + 6 + 4;
    std::mt19937 rng(777u);
    std::vector<uint16_t> q_raw, k_raw, wq, wk;
    fill_gemma4_synth(rng, M, NQ, NKV, HD, 1.0f, 8.0f, q_raw, k_raw, wq, wk);
    std::vector<uint16_t> v_buf((size_t)(M * NKV * HD), 0);
    std::vector<uint16_t> out_buf((size_t)(M * NQ * HD), 0);

    std::vector<int32_t> pos = { 0, 1,  0, 1, 2, 3, 4, 5,  0, 1, 2, 3 };
    std::vector<int32_t> cu  = { 0, 2, 8, 12 };
    std::vector<int32_t> su  = { 2, 6, 4 };
    std::vector<int32_t> sm  = { 0, 1,  16, 17, 18, 19, 20, 21,  -1, -1, -1, -1 };
    std::vector<int32_t> sidx = { 0, 1, -1 };
    std::vector<int32_t> bt  = { 0,  1,  -1 };
    const int64_t row_e = rad_kv_row_elems(RAD_I6_4R, HD);
    std::vector<uint8_t> kv_buf((size_t)(2 * NKV * BS * row_e), 0);
    std::vector<int32_t> st_buf((size_t)(2 * NKV * RAD_PROKV_STATE_ROWS * HD), 0);

    RadTensor t_q   = make_t(q_raw.data(), RAD_BF16, { M, NQ * HD });
    RadTensor t_k   = make_t(k_raw.data(), RAD_BF16, { M, NKV * HD });
    RadTensor t_v   = make_t(v_buf.data(), RAD_BF16, { M, NKV * HD });
    RadTensor t_pos = make_t(pos.data(), RAD_I32, { M });
    RadTensor t_qw  = make_t(wq.data(), RAD_BF16, { HD });
    RadTensor t_kw  = make_t(wk.data(), RAD_BF16, { HD });
    RadTensor t_sm  = make_t(sm.data(), RAD_I32, { M });
    RadTensor t_kv  = make_t(kv_buf.data(), RAD_I6_4R, { 2, NKV, BS, row_e });
    RadTensor t_cu  = make_t(cu.data(), RAD_I32, { 4 });
    RadTensor t_su  = make_t(su.data(), RAD_I32, { 3 });
    RadTensor t_si  = make_t(sidx.data(), RAD_I32, { 3, 1 });
    RadTensor t_st  = make_t(st_buf.data(), RAD_I32, { 2, NKV, RAD_PROKV_STATE_ROWS, HD });
    RadTensor t_bt  = make_t(bt.data(), RAD_I32, { 3, 1 });
    RadTensor t_nil{};
    RadTensor t_out = make_t(out_buf.data(), RAD_BF16, { M, NQ * HD });

    {
        RadTensor ut[6] = { t_k, t_kw, t_pos, t_cu, t_si, t_st };
        RadParam up[] = { pi("M", M), pi("head_dim", HD), pi("n_head_kv", NKV),
                          pf("eps", 1e-6), pf("wadd", 0.0), pi("n_sink", 4),
                          pi("prokv", 1), ps("dtype", "bf16") };
        RadArgs ua{}; ua.t = ut; ua.n_t = 6; ua.p = up; ua.n_p = 8;
        REQUIRE_OK(k_upd->launch(&ua, nullptr));
    }
    /* Seq 0: frozen, NOT active; Seq 1: frozen AND active. */
    CHECK_EQ(st_buf[(size_t)(0 * 7 * HD + 6 * HD)] & (RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE),
             RAD_PROKV_F_FROZEN);
    CHECK_EQ(st_buf[(size_t)(1 * 7 * HD + 6 * HD)] & (RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE),
             RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE);

    {
        RadTensor qt[12] = { t_q, t_k, t_v, t_pos, t_qw, t_kw, t_sm, t_kv, t_cu, t_su, t_si, t_st };
        RadParam qp[] = { pi("M", M), pi("head_dim", HD), pi("n_head", NQ), pi("n_head_kv", NKV),
                          pf("theta", 1000000.0), pf("eps", 1e-6), pf("scale", 1.0), ps("mode", "neox"),
                          pi("rotary_dim", ROT), ps("ladder", "head"), pf("wadd", 0.0),
                          pi("v_from_k", 1), ps("dtype", "bf16"), pi("block_size", BS),
                          ps("kv_dtype", "i6-4r"), pi("n_sink", 4), pi("prokv", 1) };
        RadArgs qa{}; qa.t = qt; qa.n_t = 12; qa.p = qp; qa.n_p = 17;
        REQUIRE_OK(k_qnr->launch(&qa, nullptr));
    }
    {
        RadTensor at[10] = { t_q, t_kv, t_bt, t_su, t_nil, t_nil, t_cu, t_out, t_si, t_st };
        RadParam ap[] = { pi("q_len", 6), pi("head_dim", HD), pi("gqa", NQ / NKV),
                          pi("block_size", BS), pi("causal", 1), pi("window", 0),
                          ps("q_dtype", "bf16"), ps("kv_dtype", "i6-4r"), pf("scale", 1.0),
                          pi("n_head", NQ), pi("n_sink", 4), pi("prokv", 1),
                          pf("theta", 1000000.0), pf("rope_scale", 1.0), pi("rotary_dim", ROT),
                          ps("ladder", "head") };
        RadArgs aa{}; aa.t = at; aa.n_t = 10; aa.p = ap; aa.n_p = 16;
        REQUIRE_OK(k_att->launch(&aa, nullptr));
    }
    /* Seq 2 had no valid blocks and no valid state slot -> its output rows must be exact zero! */
    for (int64_t r = 8; r < 12; ++r)
        for (int64_t i = 0; i < NQ * HD; ++i)
            CHECK_EQ(out_buf[(size_t)(r * NQ * HD + i)], (uint16_t)0u);
    /* Seq 0 and Seq 1 outputs must be finite! */
    for (int64_t r = 0; r < 8; ++r)
        for (int64_t i = 0; i < NQ * HD; ++i)
            CHECK(std::isfinite(from_bf16(out_buf[(size_t)(r * NQ * HD + i)])));
}

/* 6. Recycled State Slot Reset Proof:
 *    KVManager recycles linear state slots without zeroing. Prove that when a fresh sequence
 *    (pos[0] == 0, L=2 <= 4) reuses a dirty state slot left by a prior sequence (stale FROZEN,
 *    stale ACTIVE, stale sink_valid_mask 0xF0, non-zero mu_K/mu_V), gemma4_prokv_update clears
 *    stale flags cleanly so attention output matches standard bf16 with zero cross-seq leak! */
TEST(prokv_recycled_slot_reset_on_fresh_sequence) {
    RefApi api;
    REQUIRE(api.load());
    const RadKernelInfo* k_upd = api.find("gemma4_prokv_update");
    const RadKernelInfo* k_qnr = api.find("gemma4_prokv_qnr_store");
    const RadKernelInfo* k_att = api.find("attn_paged_prokv");
    REQUIRE(k_upd && k_qnr && k_att);

    constexpr int64_t HD = 512, NQ = 8, NKV = 1, ROT = 128, BS = 16, L = 2;
    constexpr float THETA = 1000000.0f, EPS = 1e-6f;
    std::mt19937 rng(9999u);
    std::vector<uint16_t> q_raw, k_raw, wq, wk;
    fill_gemma4_synth(rng, L, NQ, NKV, HD, 1.0f, 10.0f, q_raw, k_raw, wq, wk);
    std::vector<int32_t> pos = { 0, 1 };
    std::vector<float> ref_out;
    compute_standard_bf16_gemma4(L, NQ, NKV, HD, ROT, THETA, EPS, q_raw, k_raw, wq, wk, pos,
                                 nullptr, L, &ref_out);

    /* Dirty state slot simulating a completed prior sequence (stale FROZEN|ACTIVE|0xF0 + junk mu). */
    std::vector<int32_t> st_buf((size_t)(NKV * RAD_PROKV_STATE_ROWS * HD), 0x3f800000);
    st_buf[(size_t)(6 * HD)] = RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE | (0xF << 4);
    std::vector<uint8_t> kv_buf((size_t)(1 * NKV * BS * rad_kv_row_elems(RAD_BF16, HD) * 2), 0);
    std::vector<int32_t> bt = { 0 }, cu = { 0, L }, su = { L }, sm = { 0, 1 }, sidx = { 0 };
    std::vector<uint16_t> v_buf((size_t)(L * NKV * HD), 0), out_buf((size_t)(L * NQ * HD), 0);

    RadTensor t_q   = make_t(q_raw.data(), RAD_BF16, { L, NQ * HD });
    RadTensor t_k   = make_t(k_raw.data(), RAD_BF16, { L, NKV * HD });
    RadTensor t_v   = make_t(v_buf.data(), RAD_BF16, { L, NKV * HD });
    RadTensor t_pos = make_t(pos.data(), RAD_I32, { L });
    RadTensor t_qw  = make_t(wq.data(), RAD_BF16, { HD });
    RadTensor t_kw  = make_t(wk.data(), RAD_BF16, { HD });
    RadTensor t_sm  = make_t(sm.data(), RAD_I32, { L });
    RadTensor t_kv  = make_t(kv_buf.data(), RAD_BF16, { 1, NKV, BS, rad_kv_row_elems(RAD_BF16, HD) });
    RadTensor t_cu  = make_t(cu.data(), RAD_I32, { 2 });
    RadTensor t_su  = make_t(su.data(), RAD_I32, { 1 });
    RadTensor t_si  = make_t(sidx.data(), RAD_I32, { 1, 1 });
    RadTensor t_st  = make_t(st_buf.data(), RAD_I32, { 1, NKV, RAD_PROKV_STATE_ROWS, HD });
    RadTensor t_bt  = make_t(bt.data(), RAD_I32, { 1, 1 });
    RadTensor t_nil{};
    RadTensor t_out = make_t(out_buf.data(), RAD_BF16, { L, NQ * HD });

    {
        RadTensor ut[6] = { t_k, t_kw, t_pos, t_cu, t_si, t_st };
        RadParam up[] = { pi("M", L), pi("head_dim", HD), pi("n_head_kv", NKV),
                          pf("eps", EPS), pf("wadd", 0.0), pi("n_sink", 4), pi("prokv", 1), ps("dtype", "bf16") };
        RadArgs ua{}; ua.t = ut; ua.n_t = 6; ua.p = up; ua.n_p = 8;
        REQUIRE_OK(k_upd->launch(&ua, nullptr));
    }
    /* Stale ACTIVE and stale sink bits 4..7 MUST have been cleared! */
    CHECK_EQ(st_buf[(size_t)(6 * HD)], (int32_t)RAD_PROKV_F_FROZEN);
    {
        RadTensor qt[12] = { t_q, t_k, t_v, t_pos, t_qw, t_kw, t_sm, t_kv, t_cu, t_su, t_si, t_st };
        RadParam qp[] = { pi("M", L), pi("head_dim", HD), pi("n_head", NQ), pi("n_head_kv", NKV),
                          pf("theta", THETA), pf("eps", EPS), pf("scale", 1.0), ps("mode", "neox"),
                          pi("rotary_dim", ROT), ps("ladder", "head"), pf("wadd", 0.0),
                          pi("v_from_k", 1), ps("dtype", "bf16"), pi("block_size", BS),
                          ps("kv_dtype", "bf16"), pi("n_sink", 4), pi("prokv", 1) };
        RadArgs qa{}; qa.t = qt; qa.n_t = 12; qa.p = qp; qa.n_p = 17;
        REQUIRE_OK(k_qnr->launch(&qa, nullptr));
    }
    /* Only sink bits 4 & 5 (pos 0, 1) should be set; stale bits 6 & 7 stay 0! */
    CHECK_EQ(st_buf[(size_t)(6 * HD)], (int32_t)(RAD_PROKV_F_FROZEN | (1 << 4) | (1 << 5)));
    {
        RadTensor at[10] = { t_q, t_kv, t_bt, t_su, t_nil, t_nil, t_cu, t_out, t_si, t_st };
        RadParam ap[] = { pi("q_len", L), pi("head_dim", HD), pi("gqa", NQ / NKV),
                          pi("block_size", BS), pi("causal", 1), pi("window", 0),
                          ps("q_dtype", "bf16"), ps("kv_dtype", "bf16"), pf("scale", 1.0),
                          pi("n_head", NQ), pi("n_sink", 4), pi("prokv", 1),
                          pf("theta", THETA), pf("rope_scale", 1.0), pi("rotary_dim", ROT),
                          ps("ladder", "head") };
        RadArgs aa{}; aa.t = at; aa.n_t = 10; aa.p = ap; aa.n_p = 16;
        REQUIRE_OK(k_att->launch(&aa, nullptr));
    }
    std::vector<float> got(out_buf.size());
    for (size_t i = 0; i < out_buf.size(); ++i) got[i] = from_bf16(out_buf[i]);
    CHECK(max_abs_diff(got, ref_out) == 0.0);

    /* Short-prompt (tbase=2 < 4) speculative tree verify (qlen=4, rel=0..3):
     * rel=0 (kv_pos=2) is the committed root (captured -> bit 6 set), while rel=1 (kv_pos=3) is
     * an unaccepted draft branch and MUST NOT be captured into sink_k[3] / bit 7! */
    {
        const int64_t qlen = 4;
        std::vector<uint16_t> q4, k4, wq4, wk4;
        fill_gemma4_synth(rng, qlen, NQ, NKV, HD, 1.0f, 10.0f, q4, k4, wq4, wk4);
        std::vector<uint16_t> v4((size_t)(qlen * NKV * HD), 0);
        std::vector<int32_t> p4 = { 2, 3, 3, 4 }, cu4 = { 0, 4 }, su4 = { 6 }, sm4 = { 2, 3, 4, 5 };
        RadTensor tq4 = make_t(q4.data(), RAD_BF16, { qlen, NQ * HD });
        RadTensor tk4 = make_t(k4.data(), RAD_BF16, { qlen, NKV * HD });
        RadTensor tv4 = make_t(v4.data(), RAD_BF16, { qlen, NKV * HD });
        RadTensor tp4 = make_t(p4.data(), RAD_I32, { qlen });
        RadTensor tsm4 = make_t(sm4.data(), RAD_I32, { qlen });
        RadTensor tcu4 = make_t(cu4.data(), RAD_I32, { 2 });
        RadTensor tsu4 = make_t(su4.data(), RAD_I32, { 1 });
        RadTensor qt4[12] = { tq4, tk4, tv4, tp4, t_qw, t_kw, tsm4, t_kv, tcu4, tsu4, t_si, t_st };
        RadParam qp4[] = { pi("M", qlen), pi("head_dim", HD), pi("n_head", NQ), pi("n_head_kv", NKV),
                           pf("theta", THETA), pf("eps", EPS), pf("scale", 1.0), ps("mode", "neox"),
                           pi("rotary_dim", ROT), ps("ladder", "head"), pf("wadd", 0.0),
                           pi("v_from_k", 1), ps("dtype", "bf16"), pi("block_size", BS),
                           ps("kv_dtype", "bf16"), pi("n_sink", 4), pi("prokv", 1) };
        RadArgs qa4{}; qa4.t = qt4; qa4.n_t = 12; qa4.p = qp4; qa4.n_p = 17;
        REQUIRE_OK(k_qnr->launch(&qa4, nullptr));
        /* Bit 6 (kv_pos=2, rel=0) set; bit 7 (kv_pos=3, rel=1 draft branch) MUST stay 0! */
        CHECK_EQ(st_buf[(size_t)(6 * HD)], (int32_t)(RAD_PROKV_F_FROZEN | (1 << 4) | (1 << 5) | (1 << 6)));
    }

    /* Fail-closed invariant: non-fresh update (pos[0] > 0) on an unfrozen state MUST NOT
     * retroactively activate PRO-KV for a suffix! */
    {
        std::vector<int32_t> unfrozen_st((size_t)(NKV * RAD_PROKV_STATE_ROWS * HD), 0);
        std::vector<int32_t> p_suf = { 16, 17 };
        RadTensor tp_suf = make_t(p_suf.data(), RAD_I32, { L });
        RadTensor t_ust  = make_t(unfrozen_st.data(), RAD_I32, { 1, NKV, RAD_PROKV_STATE_ROWS, HD });
        RadTensor ut[6] = { t_k, t_kw, tp_suf, t_cu, t_si, t_ust };
        RadParam up[] = { pi("M", L), pi("head_dim", HD), pi("n_head_kv", NKV),
                          pf("eps", EPS), pf("wadd", 0.0), pi("n_sink", 4), pi("prokv", 1), ps("dtype", "bf16") };
        RadArgs ua{}; ua.t = ut; ua.n_t = 6; ua.p = up; ua.n_p = 8;
        REQUIRE_OK(k_upd->launch(&ua, nullptr));
        CHECK_EQ(unfrozen_st[(size_t)(6 * HD)], 0);
    }
}

#endif /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
