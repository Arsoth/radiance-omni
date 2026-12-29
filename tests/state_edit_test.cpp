/* state_edit_test.cpp -- OMNI-ONLY — DO NOT UPSTREAM:
 * Comprehensive CPU unit, FP64 oracle parity, TP-sharding, safetensors hostile-input,
 * prefix-cache / private-slot / preemption, CAST route-gating, and CLI config tests for
 * Arm C One-Shot Post-Prefill Recurrent-State Editing (`LPTune`-style GDN & GDP State Edit).
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_core.h"
#include "rad_internal.h"
#ifdef RAD_OMNI_ONLY
#include "state_edit.h"
#include "cvec.h"
#include "server/metrics.h"
#include "server/server.h"
#include "util/json.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using namespace rad;

TEST(state_edit_abi53_frozen_version) {
    CHECK_EQ(RAD_ABI_VERSION, 53u);
}

#ifdef RAD_OMNI_ONLY

namespace {

struct KernelLibApi {
    void* handle = nullptr;
    int (*kernel_count)(void) = nullptr;
    const RadKernelInfo* (*kernel_at)(int) = nullptr;

    ~KernelLibApi() {
        if (handle) dlclose(handle);
    }

    bool load(const char* lib_name) {
        std::vector<std::string> paths;
        if (const char* home = std::getenv("RADIANCE_HOME"))
            paths.push_back(std::string(home) + "/kernels/" + lib_name);
        paths.push_back(std::string("radiance_home/kernels/") + lib_name);
        paths.push_back(std::string("../radiance_home/kernels/") + lib_name);
        paths.push_back(std::string("build/radiance_home/kernels/") + lib_name);
        for (const auto& p : paths) {
            void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!h) continue;
            auto kc = (int (*)(void))dlsym(h, "rad_kernel_count");
            auto ka = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
            if (kc && ka) {
                handle       = h;
                kernel_count = kc;
                kernel_at    = ka;
                return true;
            }
            dlclose(h);
        }
        return false;
    }

    const RadKernelInfo* find_op(const char* op) const {
        if (!kernel_count || !kernel_at) return nullptr;
        const int n = kernel_count();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = kernel_at(i);
            if (k && k->op && std::strcmp(k->op, op) == 0) return k;
        }
        return nullptr;
    }
};

/* Independent FP64 mathematical oracle for latentport.lptune.v1:
 *   S_new[l, h, v, k] = S[l, h, v, k] + scale * (B_vk[l, h, v, k] + G[l, h, k] * (S[l, h, v, k] / rms_v))
 * where rms_v = sqrt(mean_v(S[l, h, :, k]^2) + eps) reduces along the value axis V. */
void oracle_fp64(std::vector<double>* state_strided,
                 const std::vector<float>& bias_vk,
                 const std::vector<float>& gain,
                 int64_t L, int64_t H, int64_t V, int64_t K,
                 int64_t layer_stride,
                 double scale, double eps) {
    if (scale == 0.0) return;
    const double eps_eff = eps > 0.0 ? eps : 1e-30;
    const int64_t head_elems = V * K;
    for (int64_t l = 0; l < L; ++l) {
        for (int64_t h = 0; h < H; ++h) {
            const int64_t sb = l * layer_stride + h * head_elems;
            const int64_t bb = (l * H + h) * head_elems;
            const int64_t gb = (l * H + h) * K;
            for (int64_t k = 0; k < K; ++k) {
                double sum = 0.0;
                for (int64_t v = 0; v < V; ++v) {
                    const double x = (*state_strided)[(size_t)(sb + v * K + k)];
                    sum += x * x;
                }
                const double rms = std::sqrt(sum / (double)V + eps_eff);
                const double gv  = (double)gain[(size_t)(gb + k)];
                for (int64_t v = 0; v < V; ++v) {
                    const size_t idx = (size_t)(sb + v * K + k);
                    const double s0  = (*state_strided)[idx];
                    const double bv  = (double)bias_vk[(size_t)(bb + v * K + k)];
                    (*state_strided)[idx] = s0 + scale * (bv + gv * (s0 / rms));
                }
            }
        }
    }
}

RadTensor make_4d(void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                  int64_t str0) {
    RadTensor t{};
    t.data = ptr; t.dtype = dt; t.rank = 4;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2; t.shape[3] = d3;
    t.stride[3] = 1; t.stride[2] = d3;
    if (__builtin_mul_overflow(d2, d3, &t.stride[1])) t.stride[1] = 0;
    t.stride[0] = str0;
    return t;
}

RadTensor make_3d(void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2) {
    RadTensor t{};
    t.data = ptr; t.dtype = dt; t.rank = 3;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2;
    t.stride[2] = 1; t.stride[1] = d2; t.stride[0] = d1 * d2;
    return t;
}

uint16_t se_f32_to_bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float se_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f; std::memcpy(&f, &u, 4);
    return f;
}

uint16_t se_f32_to_f16(float f) {
    return static_cast<uint16_t>(rad_f32_to_f16(f));
}
float se_f16_to_f32(uint16_t h) {
    return rad_f16_to_f32(h);
}

/* Write a minimal valid (or deliberately malformed) safetensors file for loader tests. */
struct TempDir {
    std::filesystem::path dir;
    TempDir(const char* tag) {
        dir = std::filesystem::temp_directory_path() /
              ("rad_state_edit_test_" + std::string(tag) + "_" + std::to_string(::getpid()));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void write_safetensors(const std::filesystem::path& path,
                       const std::string& header_json,
                       const std::vector<uint8_t>& payload) {
    std::ofstream ofs(path, std::ios::binary);
    const uint64_t hlen = (uint64_t)header_json.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(header_json.data(), (std::streamsize)header_json.size());
    if (!payload.empty())
        ofs.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
}

void write_lptune_bundle(const std::filesystem::path& dir,
                         int64_t L, int64_t H, int64_t K, int64_t V,
                         const std::vector<float>& b_kv,
                         const std::vector<float>& g_k,
                         const std::string& json_override = "") {
    const uint64_t b_bytes = (uint64_t)(b_kv.size() * sizeof(float));
    const uint64_t g_bytes = (uint64_t)(g_k.size() * sizeof(float));
    const std::string hdr =
        "{\"__metadata__\":{\"operator\":\"latentport.lptune.v1\"},"
        "\"B\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(L) + "," + std::to_string(H) +
        "," + std::to_string(K) + "," + std::to_string(V) + "],\"data_offsets\":[0," +
        std::to_string(b_bytes) + "]},"
        "\"G\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(L) + "," + std::to_string(H) +
        "," + std::to_string(K) + ",1],\"data_offsets\":[" + std::to_string(b_bytes) + "," +
        std::to_string(b_bytes + g_bytes) + "]}}";
    std::vector<uint8_t> payload(b_bytes + g_bytes);
    if (b_bytes) std::memcpy(payload.data(), b_kv.data(), b_bytes);
    if (g_bytes) std::memcpy(payload.data() + b_bytes, g_k.data(), g_bytes);
    write_safetensors(dir / "lptune.safetensors", hdr, payload);

    if (!json_override.empty()) {
        std::ofstream jf(dir / "lptune.json", std::ios::binary);
        jf << json_override;
    }
}

}  /* namespace */

/* 1. Exact FP64 oracle parity on libref and libavx (F32, BF16, F16, strided multi-slot, zero-state). */
TEST(state_edit_fp64_oracle_and_backends) {
    KernelLibApi ref, avx;
    CHECK(ref.load("libref.so"));
    CHECK(avx.load("libavx.so"));
    const RadKernelInfo* kref = ref.find_op("recurrent_state_edit");
    const RadKernelInfo* kavx = avx.find_op("recurrent_state_edit");
    CHECK(kref != nullptr);
    CHECK(kavx != nullptr);

    constexpr int64_t L = 3, H = 6, V = 64, K = 40;  /* includes non-power-of-two K tail for SIMD */
    constexpr int64_t head_elems = V * K;
    constexpr int64_t layer_elems = H * head_elems;
    constexpr int64_t layer_stride = layer_elems + 512;  /* simulated multi-slot KV pool stride */
    const int64_t total_state = (L - 1) * layer_stride + layer_elems;

    std::vector<float> s0((size_t)total_state, -999.0f);
    std::vector<float> bias((size_t)(L * layer_elems));
    std::vector<float> gain((size_t)(L * H * K));

    for (int64_t l = 0; l < L; ++l) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t k = 0; k < K; ++k) {
                const size_t gi = (size_t)((l * H + h) * K + k);
                gain[gi] = ((float)((int)((gi * 41 + 13) % 2001) - 1000)) * 0.003f;
                for (int64_t v = 0; v < V; ++v) {
                    const size_t bi = (size_t)((l * H + h) * head_elems + v * K + k);
                    bias[bi] = ((float)((int)((bi * 19 + l * 7 + 5) % 4001) - 2000)) * 0.0007f;
                    /* k == 0 is identically 0 to verify RMS_v = sqrt(0 + eps) safety. */
                    const float sv = (k == 0)
                        ? 0.0f
                        : ((float)((int)((bi * 23 + h * 17) % 3001) - 1500)) * 0.0012f;
                    s0[(size_t)(l * layer_stride + h * head_elems + v * K + k)] = sv;
                }
            }
        }
    }

    std::vector<double> s_oracle(s0.begin(), s0.end());
    oracle_fp64(&s_oracle, bias, gain, L, H, V, K, layer_stride, 0.07, 1e-12);

    RadParam ps[6] = {
        RadParam{ "n_layers", RAD_P_INT, (long long)L, 0, nullptr, 0.0 },
        RadParam{ "n_head",   RAD_P_INT, (long long)H, 0, nullptr, 0.0 },
        RadParam{ "head_v",   RAD_P_INT, (long long)V, 0, nullptr, 0.0 },
        RadParam{ "head_k",   RAD_P_INT, (long long)K, 0, nullptr, 0.0 },
        RadParam{ "scale",    RAD_P_F64, 0, 0, nullptr, 0.07 },
        RadParam{ "eps",      RAD_P_F64, 0, 0, nullptr, 1e-12 },
    };

    for (const RadKernelInfo* kn : { kref, kavx }) {
        /* (a) F32 exact parity vs FP64 oracle (< 1e-5) + padding untouched + zero-state finite. */
        std::vector<float> s = s0;
        RadTensor ts[3] = {
            make_4d(s.data(), RAD_F32, L, H, V, K, layer_stride),
            make_4d(bias.data(), RAD_F32, L, H, V, K, layer_elems),
            make_3d(gain.data(), RAD_F32, L, H, K),
        };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 6;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);

        double max_err = 0.0;
        bool changed = false;
        for (size_t i = 0; i < s.size(); ++i) {
            CHECK(std::isfinite(s[i]));
            if (s0[i] == -999.0f) {
                CHECK_EQ(s[i], -999.0f);
            } else {
                max_err = std::max(max_err, std::fabs((double)s[i] - s_oracle[i]));
                if (s[i] != s0[i]) changed = true;
            }
        }
        CHECK(changed);
        CHECK(max_err < 1e-5);

        /* (b) Verify zero-state column k==0 equals exact 0.07 * bias[l, h, v, 0]. */
        for (int64_t l = 0; l < L; ++l) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t v = 0; v < V; ++v) {
                    const float got = s[(size_t)(l * layer_stride + h * head_elems + v * K)];
                    const float exp = 0.07f * bias[(size_t)((l * H + h) * head_elems + v * K)];
                    CHECK(std::fabs(got - exp) < 1e-6f);
                }
            }
        }

        /* (c) scale == 0 bit-exact identity (preserving -0.0f sign bit). */
        std::vector<float> sz = s0;
        sz[0] = -0.0f;
        std::vector<float> sz_ref = sz;
        RadParam pz[6];
        std::memcpy(pz, ps, sizeof(ps));
        pz[4].dval = 0.0;
        ts[0] = make_4d(sz.data(), RAD_F32, L, H, V, K, layer_stride);
        a.p = pz;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);
        CHECK_EQ(std::memcmp(sz.data(), sz_ref.data(), sz.size() * 4), 0);

        /* (d) BF16 state buffer parity against FP64 oracle on quantized inputs. */
        std::vector<uint16_t> sbf(s0.size());
        std::vector<double> sbf_oracle(s0.size());
        for (size_t i = 0; i < s0.size(); ++i) {
            sbf[i] = se_f32_to_bf16(s0[i]);
            sbf_oracle[i] = (double)se_bf16_to_f32(sbf[i]);
        }
        oracle_fp64(&sbf_oracle, bias, gain, L, H, V, K, layer_stride, 0.07, 1e-12);
        ts[0] = make_4d(sbf.data(), RAD_BF16, L, H, V, K, layer_stride);
        a.p = ps;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);
        double bf_err = 0.0;
        for (size_t i = 0; i < sbf.size(); ++i) {
            const float got = se_bf16_to_f32(sbf[i]);
            CHECK(std::isfinite(got));
            bf_err = std::max(bf_err, std::fabs((double)got - (double)se_bf16_to_f32(
                                                     se_f32_to_bf16((float)sbf_oracle[i]))));
        }
        CHECK(bf_err < 1e-3);

        /* (e) F16 state buffer parity against FP64 oracle on quantized inputs. */
        std::vector<uint16_t> sf16(s0.size());
        std::vector<double> sf16_oracle(s0.size());
        for (size_t i = 0; i < s0.size(); ++i) {
            sf16[i] = se_f32_to_f16(s0[i]);
            sf16_oracle[i] = (double)se_f16_to_f32(sf16[i]);
        }
        oracle_fp64(&sf16_oracle, bias, gain, L, H, V, K, layer_stride, 0.07, 1e-12);
        ts[0] = make_4d(sf16.data(), RAD_F16, L, H, V, K, layer_stride);
        a.p = ps;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);
        double f16_err = 0.0;
        for (size_t i = 0; i < sf16.size(); ++i) {
            const float got = se_f16_to_f32(sf16[i]);
            CHECK(std::isfinite(got));
            f16_err = std::max(f16_err, std::fabs((double)got - (double)se_f16_to_f32(
                                                      se_f32_to_f16((float)sf16_oracle[i]))));
        }
        CHECK(f16_err < 2e-3);

        /* (f) Subnormal positive eps (1e-42) on zero state stays strictly finite (FTZ safe). */
        std::vector<float> s_sub((size_t)total_state, 0.0f);
        RadParam psub[6];
        std::memcpy(psub, ps, sizeof(ps));
        psub[5].dval = 1e-42;
        ts[0] = make_4d(s_sub.data(), RAD_F32, L, H, V, K, layer_stride);
        a.p = psub;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);
        for (float v : s_sub) CHECK(std::isfinite(v));

        /* (g) Hostile inputs: NaN scale, negative eps, aliased bias==state, int64 shape overflow. */
        RadParam pbad[6];
        std::memcpy(pbad, ps, sizeof(ps));
        pbad[4].dval = std::numeric_limits<double>::quiet_NaN();
        ts[0] = make_4d(s.data(), RAD_F32, L, H, V, K, layer_stride);
        a.p = pbad;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_E_INVAL);

        std::memcpy(pbad, ps, sizeof(ps));
        pbad[5].dval = -1e-6;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_E_INVAL);

        /* Signed 64-bit V*K overflow must return RAD_E_SHAPE without UB. */
        std::memcpy(pbad, ps, sizeof(ps));
        pbad[2].ival = (1LL << 32);
        pbad[3].ival = (1LL << 32);
        RadTensor tovf[3] = {
            make_4d(s.data(), RAD_F32, L, H, (1LL << 32), (1LL << 32), layer_stride),
            make_4d(bias.data(), RAD_F32, L, H, (1LL << 32), (1LL << 32), layer_elems),
            make_3d(gain.data(), RAD_F32, L, H, (1LL << 32)),
        };
        RadArgs aovf{}; aovf.t = tovf; aovf.n_t = 3; aovf.p = pbad; aovf.n_p = 6;
        CHECK_EQ(kn->launch(&aovf, nullptr), RAD_E_SHAPE);

        a.p = ps;
        ts[1] = make_4d(s.data(), RAD_F32, L, H, V, K, layer_elems);
        CHECK_EQ(kn->launch(&a, nullptr), RAD_E_INVAL);
    }
}

/* 2. Safetensors loader round-trip (including HF [L,H,K,V] -> Radiance [L,H,V,K] transpose),
 *    TP=2 + uneven TP=3 equivalence vs TP=1, and non-contiguous layer subset launch. */
TEST(state_edit_loader_and_tp_equivalence) {
    KernelLibApi avx;
    CHECK(avx.load("libavx.so"));
    const RadKernelInfo* kavx = avx.find_op("recurrent_state_edit");
    CHECK(kavx != nullptr);

    constexpr int64_t L = 3, H = 16, K = 32, V = 24;  /* rectangular K != V proves transpose exactness! */
    std::vector<float> b_kv((size_t)(L * H * K * V));
    std::vector<float> g_k((size_t)(L * H * K));
    for (size_t i = 0; i < b_kv.size(); ++i)
        b_kv[i] = ((float)((int)((i * 37 + 11) % 2001) - 1000)) * 0.001f;
    for (size_t i = 0; i < g_k.size(); ++i)
        g_k[i] = ((float)((int)((i * 19 + 5) % 1001) - 500)) * 0.002f;

    TempDir td("tp_equiv");
    const std::string meta_json =
        "{\"adapter\":\"test/LPTune-Rect\",\"operator\":\"latentport.lptune.v1\","
        "\"axes\":[\"layer\",\"v_head_grouped\",\"key\",\"value\"],"
        "\"layers\":[0,2,5],\"scale\":0.07,\"scaled\":false,\"epsilon\":1e-12}";
    write_lptune_bundle(td.dir, L, H, K, V, b_kv, g_k, meta_json);

    StateEditAdapter ad;
    std::string err;
    CHECK_EQ(ad.load(td.dir.string(), &err), RAD_OK);
    CHECK_EQ(ad.n_layers, L);
    CHECK_EQ(ad.n_head_all, H);
    CHECK_EQ(ad.head_k, K);
    CHECK_EQ(ad.head_v, V);
    CHECK(std::fabs(ad.base_scale - 0.07f) < 1e-7f);
    CHECK_EQ(ad.layers.size(), (size_t)3);
    CHECK_EQ(ad.layers[0], 0);
    CHECK_EQ(ad.layers[1], 2);
    CHECK_EQ(ad.layers[2], 5);

    /* Verify exact transpose B_vk[l, h, v, k] == b_kv[l, h, k, v]. */
    for (int64_t l = 0; l < L; ++l)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t k = 0; k < K; ++k)
                for (int64_t v = 0; v < V; ++v)
                    CHECK_EQ(ad.bias_vk[(size_t)(((l * H + h) * V + v) * K + k)],
                             b_kv[(size_t)(((l * H + h) * K + k) * V + v)]);

    /* Build a 6-layer state pool where adapter targets non-contiguous pool layers {0, 2, 5}. */
    constexpr int64_t P_LAYERS = 6;
    constexpr int64_t head_elems = V * K;
    constexpr int64_t layer_elems = H * head_elems;
    std::vector<float> pool_tp1((size_t)(P_LAYERS * layer_elems));
    for (size_t i = 0; i < pool_tp1.size(); ++i)
        pool_tp1[i] = ((float)((int)((i * 29 + 3) % 3001) - 1500)) * 0.001f;
    const std::vector<float> pool_orig = pool_tp1;

    const std::vector<int32_t> pool_slots = { 0, 2, 5 };
    /* TP=1 launch (non-contiguous fallback). */
    StateEditRankDev rk1{};
    rk1.bias_dev     = ad.bias_vk.data();
    rk1.gain_dev     = ad.gain.data();
    rk1.head_off     = 0;
    rk1.n_head_local = H;
    rk1.kernel       = kavx;
    CHECK_EQ(state_edit_launch_rank(rk1, pool_tp1.data(), RAD_F32,
                                    layer_elems * (int64_t)sizeof(float), V, K,
                                    pool_slots, /*contiguous=*/false, 0,
                                    ad.base_scale, ad.epsilon, nullptr),
             RAD_OK);

    /* Untouched layers {1, 3, 4} MUST remain bit-exact! */
    for (int32_t ul : { 1, 3, 4 }) {
        CHECK_EQ(std::memcmp(pool_tp1.data() + ul * layer_elems,
                             pool_orig.data() + ul * layer_elems,
                             (size_t)layer_elems * 4), 0);
    }

    /* TP=2 (8 + 8) and uneven TP=3 (6 + 5 + 5) equivalence against TP=1! */
    const std::vector<std::vector<int64_t>> tp_splits = { { 8, 8 }, { 6, 5, 5 } };
    for (const auto& split : tp_splits) {
        std::vector<float> pool_reconstructed = pool_orig;
        int64_t off = 0;
        for (int64_t h_loc : split) {
            std::vector<float> sb, sg;
            CHECK_EQ(ad.slice_for_rank(off, h_loc, &sb, &sg), RAD_OK);
            std::vector<float> rank_pool((size_t)(P_LAYERS * h_loc * head_elems));
            for (int64_t pl = 0; pl < P_LAYERS; ++pl) {
                std::memcpy(rank_pool.data() + pl * h_loc * head_elems,
                            pool_orig.data() + pl * layer_elems + off * head_elems,
                            (size_t)(h_loc * head_elems) * 4);
            }
            StateEditRankDev rkr{};
            rkr.bias_dev     = sb.data();
            rkr.gain_dev     = sg.data();
            rkr.head_off     = off;
            rkr.n_head_local = h_loc;
            rkr.kernel       = kavx;
            CHECK_EQ(state_edit_launch_rank(rkr, rank_pool.data(), RAD_F32,
                                            h_loc * head_elems * (int64_t)sizeof(float), V, K,
                                            pool_slots, /*contiguous=*/false, 0,
                                            ad.base_scale, ad.epsilon, nullptr),
                     RAD_OK);
            for (int64_t pl = 0; pl < P_LAYERS; ++pl) {
                std::memcpy(pool_reconstructed.data() + pl * layer_elems + off * head_elems,
                            rank_pool.data() + pl * h_loc * head_elems,
                            (size_t)(h_loc * head_elems) * 4);
            }
            off += h_loc;
        }
        CHECK_EQ(off, H);
        CHECK_EQ(std::memcmp(pool_reconstructed.data(), pool_tp1.data(), pool_tp1.size() * 4), 0);
    }
}

/* 3. Malformed / NaN / wrong-shape / wrong-dtype safetensors rejection. */
TEST(state_edit_rejects_hostile_adapters) {
    constexpr int64_t L = 2, H = 4, K = 8, V = 8;
    std::vector<float> b((size_t)(L * H * K * V), 0.1f);
    std::vector<float> g((size_t)(L * H * K), 0.2f);
    StateEditAdapter ad;
    std::string err;

    /* (a) NaN in B */
    {
        TempDir td("nan_b");
        auto bn = b;
        bn[17] = std::numeric_limits<float>::quiet_NaN();
        write_lptune_bundle(td.dir, L, H, K, V, bn, g);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
        CHECK(!ad.loaded());
    }
    /* (b) Inf in G */
    {
        TempDir td("inf_g");
        auto gi = g;
        gi[5] = std::numeric_limits<float>::infinity();
        write_lptune_bundle(td.dir, L, H, K, V, b, gi);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (c) Wrong G shape */
    {
        TempDir td("bad_g_shape");
        const uint64_t bb = b.size() * 4, gb = g.size() * 4;
        const std::string hdr =
            "{\"B\":{\"dtype\":\"F32\",\"shape\":[2,4,8,8],\"data_offsets\":[0," +
            std::to_string(bb) + "]},"
            "\"G\":{\"dtype\":\"F32\",\"shape\":[2,4,4,2],\"data_offsets\":[" +
            std::to_string(bb) + "," + std::to_string(bb + gb) + "]}}";
        std::vector<uint8_t> pay(bb + gb, 0);
        write_safetensors(td.dir / "lptune.safetensors", hdr, pay);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (d) Wrong dtype (BF16) */
    {
        TempDir td("bad_dtype");
        const std::string hdr =
            "{\"B\":{\"dtype\":\"BF16\",\"shape\":[2,4,8,8],\"data_offsets\":[0,1024]},"
            "\"G\":{\"dtype\":\"F32\",\"shape\":[2,4,8,1],\"data_offsets\":[1024,1280]}}";
        std::vector<uint8_t> pay(1280, 0);
        write_safetensors(td.dir / "lptune.safetensors", hdr, pay);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (e) Duplicate layer indices in JSON */
    {
        TempDir td("dup_layers");
        write_lptune_bundle(td.dir, L, H, K, V, b, g,
                            "{\"layers\":[0,0],\"scale\":0.07,\"scaled\":false}");
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (f) Unsupported axes */
    {
        TempDir td("bad_axes");
        write_lptune_bundle(td.dir, L, H, K, V, b, g,
                            "{\"axes\":[\"layer\",\"v_head_tiled\",\"key\",\"value\"]}");
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (g) Missing G tensor */
    {
        TempDir td("missing_g");
        const uint64_t bb = b.size() * 4;
        const std::string hdr =
            "{\"B\":{\"dtype\":\"F32\",\"shape\":[2,4,8,8],\"data_offsets\":[0," +
            std::to_string(bb) + "]}}";
        std::vector<uint8_t> pay(bb, 0);
        write_safetensors(td.dir / "lptune.safetensors", hdr, pay);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (h) scaled: true => base_scale == 1.0f */
    {
        TempDir td("scaled_true");
        write_lptune_bundle(td.dir, L, H, K, V, b, g,
                            "{\"scale\":0.07,\"scaled\":true,\"epsilon\":1e-10}");
        CHECK_EQ(ad.load(td.dir.string(), &err), RAD_OK);
        CHECK(std::fabs(ad.base_scale - 1.0f) < 1e-7f);
        CHECK(std::fabs(ad.epsilon - 1e-10f) < 1e-15f);
    }
}

/* 4. Private-slot / no-double-edit prefix-cache, speculative rollback, preemption & CAST route-gating. */
TEST(state_edit_tracker_prefix_preempt_and_cast_route_gate) {
    const std::vector<std::string> route_names = {
        "coding_math_reason", "prose_writing", "neutral_qa", "tool_agent", "reason", "agentic"
    };

    /* (A) Route-gated mode (`--state-edit-route-gate on`) with default routes:
     * matches shipped `.omni` CAST coding/math/reasoning/agentic names across all Tier-1 recurrent
     * schemas (Qwen4: `reason`, `agentic`; NemoChonk/Muse: `coding_math_reason`, `agentic_tools`;
     * Qwen3.8-27B/QFN: `code_tech`, `math_general`, `code_review`; Gemma-4 is pure attention and
     * N/A), leaving all prose/neutral/IF/critical_review/abstained/unsteered routes bit-identical. */
    StateEditSeqTracker tr;
    tr.configure(/*route_gated=*/true, /*skip_nothink=*/true, Config{}.state_edit_routes);

    /* Seq 101: chunked prefill on coding_math_reason -> fires ONCE at final prefill chunk. */
    tr.on_prefill_chunk(101, /*ctx_len=*/0, /*restored_ckpt=*/false);
    CHECK(!tr.should_apply(101, /*is_prefill=*/true, /*produces_token=*/false, true, false, route_names));
    tr.on_prefill_chunk(101, /*ctx_len=*/2048, /*restored_ckpt=*/false);
    tr.on_cast_route(101, 0);  /* coding_math_reason */
    CHECK(tr.should_apply(101, true, true, true, false, route_names));
    tr.mark_applied(101);
    CHECK(tr.has_applied(101));

    /* Decode steps, speculative verify & rollback MUST NEVER re-trigger! */
    CHECK(!tr.should_apply(101, /*is_prefill=*/false, true, true, false, route_names));
    CHECK(!tr.should_apply(101, /*is_prefill=*/true, true, true, false, route_names));

    /* Preemption resets latch -> re-prefill cleanly fires ONCE again! */
    tr.on_preempt(101);
    CHECK(!tr.has_applied(101));
    tr.on_prefill_chunk(101, 0, false);
    tr.on_cast_route(101, 0);
    CHECK(tr.should_apply(101, true, true, true, false, route_names));
    tr.mark_applied(101);
    CHECK(!tr.should_apply(101, true, true, true, false, route_names));

    /* Seq 102: prose_writing -> SKIPPED (bit-identical, 0.00 ms)! */
    tr.on_prefill_chunk(102, 0, false);
    tr.on_cast_route(102, 1);  /* prose_writing */
    CHECK(!tr.should_apply(102, true, true, true, false, route_names));

    /* Seq 103: neutral_qa -> SKIPPED! */
    tr.on_prefill_chunk(103, 0, false);
    tr.on_cast_route(103, 2);  /* neutral_qa */
    CHECK(!tr.should_apply(103, true, true, true, false, route_names));

    /* Seq 104: abstained (-1) -> SKIPPED! */
    tr.on_prefill_chunk(104, 0, false);
    tr.on_cast_route(104, -1);
    CHECK(!tr.should_apply(104, true, true, true, false, route_names));

    /* Seq 105: unsteered (no CAST route latched) -> SKIPPED (fail-closed)! */
    tr.on_prefill_chunk(105, 0, false);
    CHECK(!tr.should_apply(105, true, true, true, false, route_names));

    /* Seq 106: thinking_disabled with skip_nothink=true -> SKIPPED! */
    tr.on_prefill_chunk(106, 0, false);
    tr.on_cast_route(106, 0);
    CHECK(!tr.should_apply(106, true, true, true, /*thinking_disabled=*/true, route_names));

    /* Seq 107: finished on token 0 (EOS / max_tokens=1 -> is_running=false) -> SKIPPED! */
    tr.on_prefill_chunk(107, 0, false);
    tr.on_cast_route(107, 0);
    CHECK(!tr.should_apply(107, true, true, /*is_running=*/false, false, route_names));

    /* Seq 108 & 109: shipped `.omni` CAST route names (`reason` & `agentic`) match default routes! */
    tr.on_prefill_chunk(108, 0, false);
    tr.on_cast_route(108, 4);  /* reason */
    CHECK(tr.should_apply(108, true, true, true, false, route_names));
    tr.mark_applied(108);
    CHECK(!tr.should_apply(108, false, true, true, false, route_names));

    tr.on_prefill_chunk(109, 0, false);
    tr.on_cast_route(109, 5);  /* agentic */
    CHECK(tr.should_apply(109, true, true, true, false, route_names));
    tr.mark_applied(109);
    CHECK(!tr.should_apply(109, false, true, true, false, route_names));

    /* Seq 110: unrelated route `tool_agent` -> SKIPPED! */
    tr.on_prefill_chunk(110, 0, false);
    tr.on_cast_route(110, 3);  /* tool_agent */
    CHECK(!tr.should_apply(110, true, true, true, false, route_names));

    /* Shipped Qwen3.8-27B & Qwen3.8-Next-Flash 9-route `.omni` CAST schema:
     * ONLY `code_tech`, `math_general`, `code_review` fire; all other 6 routes
     * (including `neutral_strict` and `prose_creative`) stay strictly bit-identical. */
    const std::vector<std::string> qwen38_routes = {
        "code_tech", "math_general", "prose_creative", "critical_review", "code_review",
        "structured_extraction", "professional_writing", "source_grounded", "neutral_strict"
    };
    const bool qwen38_want[9] = { true, true, false, false, true, false, false, false, false };
    for (int32_t r = 0; r < 9; ++r) {
        const uint64_t sid = 120 + (uint64_t)r;
        tr.on_prefill_chunk(sid, 0, false);
        tr.on_cast_route(sid, r);
        CHECK_EQ(tr.should_apply(sid, true, true, true, false, qwen38_routes), qwen38_want[r]);
        if (qwen38_want[r]) {
            tr.mark_applied(sid);
            CHECK(!tr.should_apply(sid, false, true, true, false, qwen38_routes));
        }
    }

    /* Shipped NemoChonk-Nano-95B & Muse 1.5 4-route `.omni` CAST schema:
     * `coding_math_reason` and `agentic_tools` fire; `prose_writing` and `neutral_qa` stay skipped. */
    const std::vector<std::string> nemochonk_routes = {
        "coding_math_reason", "agentic_tools", "prose_writing", "neutral_qa"
    };
    const bool nemochonk_want[4] = { true, true, false, false };
    for (int32_t r = 0; r < 4; ++r) {
        const uint64_t sid = 140 + (uint64_t)r;
        tr.on_prefill_chunk(sid, 0, false);
        tr.on_cast_route(sid, r);
        CHECK_EQ(tr.should_apply(sid, true, true, true, false, nemochonk_routes), nemochonk_want[r]);
    }

    /* Shipped Qwen4-35B-A3B 7-route `.omni` CAST schema:
     * `reason` and `agentic` fire; `explain`, `neutral`, `prose_de`, `prose_en`, `eval_verify` stay skipped. */
    const std::vector<std::string> qwen4_routes = {
        "reason", "agentic", "explain", "neutral", "prose_de", "prose_en", "eval_verify"
    };
    const bool qwen4_want[7] = { true, true, false, false, false, false, false };
    for (int32_t r = 0; r < 7; ++r) {
        const uint64_t sid = 150 + (uint64_t)r;
        tr.on_prefill_chunk(sid, 0, false);
        tr.on_cast_route(sid, r);
        CHECK_EQ(tr.should_apply(sid, true, true, true, false, qwen4_routes), qwen4_want[r]);
    }

    /* (B) LPTune As-Is mode (`--state-edit-route-gate off`): fires on every live sequence once. */
    StateEditSeqTracker tr_asis;
    tr_asis.configure(/*route_gated=*/false, /*skip_nothink=*/false, "");
    tr_asis.on_prefill_chunk(201, 0, false);
    CHECK(tr_asis.should_apply(201, true, true, true, /*thinking_disabled=*/true, route_names));
    tr_asis.mark_applied(201);
    CHECK(!tr_asis.should_apply(201, false, true, true, false, route_names));

    /* Turn 2 resumes from clean unedited prefix checkpoint on a fresh seq id (or restored ckpt):
     * checkpoint buffer stays untouched while private slot gets edited once. */
    tr_asis.on_prefill_chunk(202, 512, /*restored_ckpt=*/true);
    CHECK(tr_asis.should_apply(202, true, true, true, false, route_names));
    tr_asis.mark_applied(202);
    tr_asis.on_finish(201);
    tr_asis.on_finish(202);
    CHECK_EQ(tr_asis.tracked_count(), (size_t)0);
}

/* 5. CLI flag parsing defaults and validation. */
TEST(state_edit_cli_flags_and_defaults) {
    Config c;
    CHECK(c.state_edit_path.empty());
    CHECK(std::fabs(c.state_edit_scale - 1.0f) < 1e-6f);
    CHECK(!c.state_edit_route_gate);
    CHECK_EQ(c.state_edit_routes,
             std::string("reason,agentic,coding_math_reason,agentic_tools,code_tech,math_general,code_review"));
    CHECK(std::fabs(c.state_edit_min_margin - 0.0f) < 1e-6f);
    CHECK(c.state_edit_skip_nothink);

    const char* argv_ok[] = {
        "radiance", "--model", "dummy.rad",
        "--state-edit", "/tmp/my_lptune",
        "--state-edit-scale", "0.5",
        "--state-edit-route-gate", "on",
        "--state-edit-routes", "coding_math_reason,tool_agent",
        "--state-edit-min-margin", "0.85",
        "--state-edit-skip-nothink", "off",
    };
    Config c2;
    CHECK_EQ(config_parse((int)(sizeof(argv_ok) / sizeof(argv_ok[0])),
                          const_cast<char**>(argv_ok), &c2), RAD_OK);
    CHECK_EQ(c2.state_edit_path, std::string("/tmp/my_lptune"));
    CHECK(std::fabs(c2.state_edit_scale - 0.5f) < 1e-6f);
    CHECK(c2.state_edit_route_gate);
    CHECK_EQ(c2.state_edit_routes, std::string("coding_math_reason,tool_agent"));
    CHECK(std::fabs(c2.state_edit_min_margin - 0.85f) < 1e-6f);
    CHECK(!c2.state_edit_skip_nothink);

    const char* argv_on[] = { "radiance", "--model", "dummy.rad", "--state-edit-skip-nothink", "on" };
    Config c2_on;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_on), &c2_on), RAD_OK);
    CHECK(c2_on.state_edit_skip_nothink);

    /* Zero --state-edit-min-margin is valid (explicitly disables margin gate). */
    const char* argv_zero_mm[] = { "radiance", "--model", "dummy.rad", "--state-edit-min-margin", "0.0" };
    Config c2b;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_zero_mm), &c2b), RAD_OK);
    CHECK(std::fabs(c2b.state_edit_min_margin - 0.0f) < 1e-6f);

    /* Reject negative, NaN, Inf, float-overflow, positive-underflow-to-zero, and non-numeric --state-edit-min-margin. */
    for (const char* bad_mm : { "-0.01", "-1", "nan", "NaN", "inf", "-inf", "1e300", "1e-50", "abc" }) {
        const char* argv_bad_mm[] = { "radiance", "--model", "dummy.rad", "--state-edit-min-margin", bad_mm };
        Config cb;
        CHECK_EQ(config_parse(5, const_cast<char**>(argv_bad_mm), &cb), RAD_E_INVAL);
    }

    /* Reject negative scale, double->float overflow scale, and bogus route-gate mode. */
    const char* argv_neg[] = { "radiance", "--model", "dummy.rad", "--state-edit-scale", "-0.1" };
    Config c3;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_neg), &c3), RAD_E_INVAL);

    const char* argv_ovf[] = { "radiance", "--model", "dummy.rad", "--state-edit-scale", "1e300" };
    Config c3b;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_ovf), &c3b), RAD_E_INVAL);

    const char* argv_bad_gate[] = { "radiance", "--model", "dummy.rad", "--state-edit-route-gate", "maybe" };
    Config c4;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_bad_gate), &c4), RAD_E_INVAL);

    /* Reject empty or comma/whitespace-only --state-edit-routes (fail closed). */
    const char* argv_empty_routes[] = { "radiance", "--model", "dummy.rad", "--state-edit-routes", " , , " };
    Config c5;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_empty_routes), &c5), RAD_E_INVAL);

    StateEditSeqTracker tr_closed;
    tr_closed.configure(/*route_gated=*/true, /*skip_nothink=*/false, " , ");
    tr_closed.on_prefill_chunk(301, 0, false);
    tr_closed.on_cast_route(301, 0);
    CHECK(!tr_closed.should_apply(301, true, true, true, false, {"coding_math_reason"}));
}

/* 6. CAST router min-margin gating boundaries, route-gate interaction, and kernel margin trailer. */
TEST(state_edit_min_margin_boundaries_and_kernel_trailer) {
    const std::vector<std::string> qwen4_routes = {
        "reason", "agentic", "explain", "neutral", "prose_de", "prose_en", "eval_verify"
    };

    /* (A) min_margin == 0.0 (disabled): passes even without a latched margin or with margin == 0. */
    StateEditSeqTracker tr0;
    tr0.configure(/*route_gated=*/true, /*skip_nothink=*/false, "reason,agentic", 0.0f);
    CHECK(std::fabs(tr0.min_margin() - 0.0f) < 1e-7f);
    tr0.on_prefill_chunk(401, 0, false);
    tr0.on_cast_route(401, 0);  /* no margin supplied */
    CHECK_EQ(tr0.evaluate(401, true, true, true, false, qwen4_routes), StateEditDecision::Apply);
    tr0.on_prefill_chunk(402, 0, false);
    tr0.on_cast_route(402, 0, 0.0f, /*has_margin=*/true);
    CHECK_EQ(tr0.evaluate(402, true, true, true, false, qwen4_routes), StateEditDecision::Apply);

    /* (B) Negative or NaN min_margin passed directly to configure() sanitizes safely to 0.0f. */
    StateEditSeqTracker tr_san;
    tr_san.configure(true, false, "reason", -0.5f);
    CHECK_EQ(tr_san.min_margin(), 0.0f);
    tr_san.configure(true, false, "reason", std::numeric_limits<float>::quiet_NaN());
    CHECK_EQ(tr_san.min_margin(), 0.0f);

    /* (C) Route-gated with min_margin = 0.85f: exact threshold passes, below skips, missing/NaN fails closed. */
    StateEditSeqTracker tr;
    tr.configure(/*route_gated=*/true, /*skip_nothink=*/true, "reason,agentic", 0.85f);
    CHECK(std::fabs(tr.min_margin() - 0.85f) < 1e-6f);

    /* Exact boundary: margin == 0.85f -> Apply! */
    tr.on_prefill_chunk(501, 0, false);
    tr.on_cast_route(501, 0, 0.85f, true);
    int32_t rid = -2; float mgn = -1.0f; bool has_m = false;
    CHECK(tr.latched_route(501, &rid, &mgn, &has_m));
    CHECK_EQ(rid, 0);
    CHECK(has_m);
    CHECK(std::fabs(mgn - 0.85f) < 1e-6f);
    CHECK_EQ(tr.evaluate(501, true, true, true, false, qwen4_routes), StateEditDecision::Apply);

    /* Above threshold: margin == 1.25f -> Apply! */
    tr.on_prefill_chunk(502, 0, false);
    tr.on_cast_route(502, 1, 1.25f, true);
    CHECK_EQ(tr.evaluate(502, true, true, true, false, qwen4_routes), StateEditDecision::Apply);

    /* Just below threshold: margin == 0.8499f -> SkippedRoute! */
    tr.on_prefill_chunk(503, 0, false);
    tr.on_cast_route(503, 0, 0.8499f, true);
    CHECK_EQ(tr.evaluate(503, true, true, true, false, qwen4_routes), StateEditDecision::SkippedRoute);
    CHECK(!tr.should_apply(503, true, true, true, false, qwen4_routes));

    /* Missing margin (has_margin=false) under min_margin > 0 -> fail-closed SkippedRoute! */
    tr.on_prefill_chunk(504, 0, false);
    tr.on_cast_route(504, 0, 2.0f, /*has_margin=*/false);
    CHECK_EQ(tr.evaluate(504, true, true, true, false, qwen4_routes), StateEditDecision::SkippedRoute);

    /* Non-finite (NaN) margin under min_margin > 0 -> fail-closed SkippedRoute! */
    tr.on_prefill_chunk(505, 0, false);
    tr.on_cast_route(505, 0, std::numeric_limits<float>::quiet_NaN(), true);
    CHECK_EQ(tr.evaluate(505, true, true, true, false, qwen4_routes), StateEditDecision::SkippedRoute);

    /* Non-matching route even with huge margin -> SkippedRoute! */
    tr.on_prefill_chunk(506, 0, false);
    tr.on_cast_route(506, 2 /* explain */, 5.0f, true);
    CHECK_EQ(tr.evaluate(506, true, true, true, false, qwen4_routes), StateEditDecision::SkippedRoute);

    /* Preemption resets latched margin so a re-prefill with low margin skips cleanly. */
    tr.mark_applied(501);
    tr.on_preempt(501);
    CHECK(!tr.latched_route(501, &rid, &mgn, &has_m));
    CHECK(!has_m);
    tr.on_prefill_chunk(501, 0, false);
    tr.on_cast_route(501, 0, 0.50f, true);
    CHECK_EQ(tr.evaluate(501, true, true, true, false, qwen4_routes), StateEditDecision::SkippedRoute);

    /* (D) Interaction with --state-edit-route-gate off: min_margin does NOT gate edits! */
    StateEditSeqTracker tr_off;
    tr_off.configure(/*route_gated=*/false, /*skip_nothink=*/false, "reason", 2.0f);
    tr_off.on_prefill_chunk(601, 0, false);
    tr_off.on_cast_route(601, 2 /* explain */, 0.05f, true);
    CHECK_EQ(tr_off.evaluate(601, true, true, true, false, qwen4_routes), StateEditDecision::Apply);

    /* (E) Verify hc_cast_route writes exact FP32 margin trailer on both libref and libavx
     *     in BOTH margin-only ("HAT3") and factorized ("HAT2") trailer layouts, including OOD
     *     abstention, empty-eligible-route abstention, compact per_tok clamping, and hc_cast_add
     *     non_trailer bounds safety. */
    KernelLibApi ref, avx;
    REQUIRE(ref.load("libref.so"));
    REQUIRE(avx.load("libavx.so"));
    const RadKernelInfo* kr_ref = ref.find_op("hc_cast_route");
    const RadKernelInfo* kr_avx = avx.find_op("hc_cast_route");
    const RadKernelInfo* ka_ref = ref.find_op("hc_cast_add");
    const RadKernelInfo* ka_avx = avx.find_op("hc_cast_add");
    REQUIRE(kr_ref != nullptr);
    REQUIRE(kr_avx != nullptr);
    REQUIRE(ka_ref != nullptr);
    REQUIRE(ka_avx != nullptr);

    auto mk1 = [](void* p, uint32_t dt, int64_t n) {
        RadTensor t{};
        t.data = p; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
        return t;
    };
    auto mk2 = [](void* p, uint32_t dt, int64_t a, int64_t b) {
        RadTensor t{};
        t.data = p; t.dtype = dt; t.rank = 2;
        t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1;
        return t;
    };
    auto bits_to_f32 = [](int32_t b) -> float {
        float f = 0.0f; std::memcpy(&f, &b, sizeof(f)); return f;
    };

    const int64_t n = 8, hc = 2, R = 3;
    std::vector<float> rtbl((size_t)((1 + R) * n + 2 * R), 0.0f);
    for (int64_t c = 0; c < R; ++c) rtbl[(size_t)((1 + c) * n + c)] = 1.0f;

    /* Row 0 (slot 1): h=[0.8, 0.6, 0, ...] -> s0=0.8, s1=0.6, margin=0.2 (< min_margin 0.3 => route -1, margin 0.2!)
     * Row 1 (slot 2): h=[0.96, 0.28, 0, ...] -> s0=0.96, s1=0.28, margin=0.68 (>= 0.3 => route 0, margin 0.68!)
     * Row 2 (slot 3): h=[0, 1.0, 0, ...] -> s1=1.0, s0=0.0, margin=1.0 (>= 0.3 => route 1, margin 1.0!) */
    const int64_t M = 3;
    std::vector<float> h((size_t)(M * hc * n), 0.0f);
    for (int64_t s = 0; s < hc; ++s) {
        h[(size_t)((0 * hc + s) * n + 0)] = 0.80f;
        h[(size_t)((0 * hc + s) * n + 1)] = 0.60f;
        h[(size_t)((1 * hc + s) * n + 0)] = 0.96f;
        h[(size_t)((1 * hc + s) * n + 1)] = 0.28f;
        h[(size_t)((2 * hc + s) * n + 1)] = 1.00f;
    }

    const std::pair<const RadKernelInfo*, const RadKernelInfo*> backends[] = {
        { kr_ref, ka_ref },
        { kr_avx, ka_avx },
    };
    for (const auto& [kr, ka] : backends) {
        /* Case 1: Margin-only "HAT3" trailer (non-factorized: [seq[16], margin[16], meta[16]]). */
        const int64_t S_hat3 = 16 + 16 + 16;
        std::vector<int32_t> sr((size_t)S_hat3, -1);
        sr[(size_t)(S_hat3 - 16 + 0)] = kCastMarginOnlyMagic;
        sr[(size_t)(S_hat3 - 16 + 5)] = kCastMarginMetaMagic;
        sr[(size_t)(S_hat3 - 16 + 6)] = 16;
        std::vector<int32_t> on = { (1 << 8) | 1, (2 << 8) | 1, (3 << 8) | 1 };
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S_hat3),
            RAD_F64("min_margin", 0.30), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[4] = {
            mk2(h.data(), RAD_F32, M, hc * n),
            mk1(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk1(on.data(), RAD_I32, M),
            mk1(sr.data(), RAD_I32, S_hat3),
        };
        RadArgs a{ ts, 4, ps, 7, nullptr, 0 };
        CHECK_EQ(kr->launch(&a, nullptr), RAD_OK);
        CHECK_EQ(sr[1], -1);
        CHECK_EQ(sr[2], 0);
        CHECK_EQ(sr[3], 1);
        const int64_t moff = S_hat3 - 16 - 16;
        CHECK(std::fabs(bits_to_f32(sr[(size_t)(moff + 1)]) - 0.20f) < 1e-4f);
        CHECK(std::fabs(bits_to_f32(sr[(size_t)(moff + 2)]) - 0.68f) < 1e-4f);
        CHECK(std::fabs(bits_to_f32(sr[(size_t)(moff + 3)]) - 1.00f) < 1e-4f);

        /* Verify hc_cast_add respects HAT3 non_trailer bound: slot=moff+2 (inside margin trailer)
         * MUST NOT interpret positive FP32 margin bits as a valid route! */
        {
            std::vector<float> dir((size_t)(2 * n), 5.0f);
            std::vector<int32_t> rmap = { 0, 0, 0,  1, 1, 1,  0, 0, 0 };
            std::vector<float> ha((size_t)(2 * hc * n), 0.0f);
            /* Row 0: valid slot 2 (route 0 -> +5.0). Row 1: out-of-bounds slot moff+2 (must stay 0.0!). */
            std::vector<int32_t> ona = { (2 << 8) | 2, ((int32_t)(moff + 2) << 8) | 2 };
            const RadParam psa[] = {
                RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", 2),
                RAD_INT("max_slots", S_hat3), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor tsa[5] = {
                mk2(ha.data(), RAD_F32, 2, hc * n),
                mk1(dir.data(), RAD_F32, (int64_t)dir.size()),
                mk1(rmap.data(), RAD_I32, (int64_t)rmap.size()),
                mk1(sr.data(), RAD_I32, S_hat3),
                mk1(ona.data(), RAD_I32, 2),
            };
            RadArgs aa{ tsa, 5, psa, 8, nullptr, 0 };
            CHECK_EQ(ka->launch(&aa, nullptr), RAD_OK);
            CHECK(std::fabs(ha[0] - 5.0f) < 1e-4f);
            for (int64_t j = 0; j < hc * n; ++j) CHECK_EQ(ha[(size_t)(hc * n + j)], 0.0f);
        }

        /* Case 2: Factorized "HAT2" trailer ([seq[16], margin[16], out_route[16], meta[16]]). */
        const int64_t S_hat2 = 16 + 16 + 16 + 16;
        std::vector<int32_t> srf((size_t)S_hat2, -1);
        srf[(size_t)(S_hat2 - 16 + 0)] = kCastFactMetaMagic;
        srf[(size_t)(S_hat2 - 16 + 1)] = 0xFFFF;
        srf[(size_t)(S_hat2 - 16 + 2)] = 0xFFFF;
        srf[(size_t)(S_hat2 - 16 + 3)] = -1;
        srf[(size_t)(S_hat2 - 16 + 4)] = 16;
        srf[(size_t)(S_hat2 - 16 + 5)] = kCastMarginMetaMagic;
        srf[(size_t)(S_hat2 - 16 + 6)] = 16;
        std::vector<int32_t> onf = { (1 << 8) | 0xC0 | 1, (2 << 8) | 0xC0 | 1, (3 << 8) | 0xC0 | 1 };
        const RadParam psf[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S_hat2),
            RAD_F64("min_margin", 0.30), RAD_STR("dtype", "f32"),
        };
        RadTensor tsf[4] = {
            mk2(h.data(), RAD_F32, M, hc * n),
            mk1(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk1(onf.data(), RAD_I32, M),
            mk1(srf.data(), RAD_I32, S_hat2),
        };
        RadArgs af{ tsf, 4, psf, 7, nullptr, 0 };
        CHECK_EQ(kr->launch(&af, nullptr), RAD_OK);
        CHECK_EQ(srf[1], -1);
        CHECK_EQ(srf[2], 0);
        CHECK_EQ(srf[3], 1);
        const int64_t out_off = S_hat2 - 16 - 16;
        const int64_t m_off2  = S_hat2 - 16 - 16 - 16;
        CHECK_EQ(srf[(size_t)(out_off + 2)], 0);
        CHECK_EQ(srf[(size_t)(out_off + 3)], 1);
        CHECK(std::fabs(bits_to_f32(srf[(size_t)(m_off2 + 1)]) - 0.20f) < 1e-4f);
        CHECK(std::fabs(bits_to_f32(srf[(size_t)(m_off2 + 2)]) - 0.68f) < 1e-4f);
        CHECK(std::fabs(bits_to_f32(srf[(size_t)(m_off2 + 3)]) - 1.00f) < 1e-4f);

        /* Case 3: OOD abstention AND empty-eligible-route abstention both write -1.0f into sr_margin[slot]. */
        {
            /* OOD rank=1 with U_ood = e_0, tau_ood = 0.5: h_ood = e_5 has d_ood = 1.0 > 0.5 => abstains. */
            std::vector<float> rtbl_ood((size_t)((1 + R) * n + 2 * R + 1 + n), 0.0f);
            for (int64_t c = 0; c < R; ++c) rtbl_ood[(size_t)((1 + c) * n + c)] = 1.0f;
            /* Require ctx bit 0 for all routes so ctx=0 produces n_elig == 0 on the in-dist row! */
            const size_t meta_off = (size_t)((1 + R) * n + R);
            for (int64_t c = 0; c < R; ++c) rtbl_ood[meta_off + (size_t)c] = (float)(1u << 16);
            const size_t ood_off = (size_t)((1 + R) * n + 2 * R);
            rtbl_ood[ood_off + 0] = 0.50f;
            rtbl_ood[ood_off + 1 + 0] = 1.0f; /* U_ood[0] = e_0 */

            std::vector<float> h_abs((size_t)(2 * hc * n), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                h_abs[(size_t)((0 * hc + s) * n + 5)] = 1.0f; /* OOD (d_ood = 1.0 > 0.5) */
                h_abs[(size_t)((1 * hc + s) * n + 0)] = 1.0f; /* in-dist (d_ood = 0.0), but ctx=0 => n_elig=0 */
            }
            std::vector<int32_t> on_abs = { (1 << 8) | 1, (2 << 8) | 1 };
            std::vector<int32_t> sr_abs((size_t)S_hat3, -1);
            sr_abs[(size_t)(S_hat3 - 16 + 0)] = kCastMarginOnlyMagic;
            sr_abs[(size_t)(S_hat3 - 16 + 5)] = kCastMarginMetaMagic;
            sr_abs[(size_t)(S_hat3 - 16 + 6)] = 16;
            /* Pre-fill margin slots with +7.0f to verify kernel overwrites them with -1.0f. */
            int32_t seven_bits = 0;
            const float seven = 7.0f;
            std::memcpy(&seven_bits, &seven, sizeof(seven_bits));
            sr_abs[(size_t)(moff + 1)] = seven_bits;
            sr_abs[(size_t)(moff + 2)] = seven_bits;

            const RadParam ps_abs[] = {
                RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S_hat3),
                RAD_F64("min_margin", 0.0), RAD_INT("ood_rank", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor ts_abs[4] = {
                mk2(h_abs.data(), RAD_F32, 2, hc * n),
                mk1(rtbl_ood.data(), RAD_F32, (int64_t)rtbl_ood.size()),
                mk1(on_abs.data(), RAD_I32, 2),
                mk1(sr_abs.data(), RAD_I32, S_hat3),
            };
            RadArgs a_abs{ ts_abs, 4, ps_abs, 8, nullptr, 0 };
            CHECK_EQ(kr->launch(&a_abs, nullptr), RAD_OK);
            CHECK_EQ(sr_abs[1], -1);
            CHECK_EQ(sr_abs[2], -1);
            CHECK(std::fabs(bits_to_f32(sr_abs[(size_t)(moff + 1)]) - (-1.0f)) < 1e-6f);
            CHECK(std::fabs(bits_to_f32(sr_abs[(size_t)(moff + 2)]) - (-1.0f)) < 1e-6f);
        }

        /* Case 4: Compact buffer (>256) with omitted tok operand clamps fallback tok_cap against
         * non_trailer - 256 so per_tok rows never overwrite sr_margin or meta[16]. */
        {
            const int64_t S_comp = 512; /* non_trailer = 512 - 16 - 256 = 240 (< 256 => avail_tok = 0) */
            std::vector<int32_t> src((size_t)S_comp, -1);
            src[(size_t)(S_comp - 16 + 0)] = kCastMarginOnlyMagic;
            src[(size_t)(S_comp - 16 + 5)] = kCastMarginMetaMagic;
            src[(size_t)(S_comp - 16 + 6)] = 256;
            const int64_t cm_off = S_comp - 16 - 256; /* 240 */
            src[(size_t)(cm_off + 16)] = 0x12345678;  /* index 256 (sr + 256) sits inside margin! */
            std::vector<int32_t> on_pt = { (1 << 8) | 0x10 | 4 };
            const RadParam ps_pt[] = {
                RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S_comp),
                RAD_F64("min_margin", 0.0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts_pt[4] = {
                mk2(h.data(), RAD_F32, 1, hc * n),
                mk1(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
                mk1(on_pt.data(), RAD_I32, 1),
                mk1(src.data(), RAD_I32, S_comp),
            };
            RadArgs a_pt{ ts_pt, 4, ps_pt, 7, nullptr, 0 };
            CHECK_EQ(kr->launch(&a_pt, nullptr), RAD_OK);
            /* sr[256] inside margin MUST stay untouched (0x12345678) and meta magic intact! */
            CHECK_EQ(src[256], 0x12345678);
            CHECK_EQ(src[(size_t)(S_comp - 16 + 0)], kCastMarginOnlyMagic);
            CHECK_EQ(src[(size_t)(S_comp - 16 + 5)], kCastMarginMetaMagic);
        }
    }
}

/* 7. All 4 state_edit_* telemetry counters: decision accounting, Prometheus /metrics, & /server_info. */
TEST(state_edit_telemetry_counters_metrics_and_server_info) {
    const std::vector<std::string> routes = { "reason", "agentic", "explain", "neutral" };
    StateEditSeqTracker tr;
    tr.configure(/*route_gated=*/true, /*skip_nothink=*/true, "reason,agentic", 0.80f);

    int64_t applied = 0, skipped_route = 0, skipped_nothink = 0, skipped_other = 0;
    auto step_seq = [&](uint64_t seq, bool is_prefill, bool produces_tok, bool is_running,
                        bool think_off, bool eff_scale_zero, bool skipped_other_req) {
        const StateEditDecision d = tr.evaluate(
            seq, is_prefill, produces_tok, is_running, think_off, routes,
            eff_scale_zero, skipped_other_req);
        if (d == StateEditDecision::Apply) {
            tr.mark_applied(seq);
            ++applied;
        } else if (d == StateEditDecision::SkippedRoute) {
            ++skipped_route;
        } else if (d == StateEditDecision::SkippedNothink) {
            ++skipped_nothink;
        } else if (d == StateEditDecision::SkippedOther) {
            ++skipped_other;
        }
    };

    /* 1. Chunked prefill + apply on matching route with sufficient margin -> +1 applied, 0 on decode. */
    tr.on_prefill_chunk(1, 0, false);
    step_seq(1, true, false, true, false, false, false);  /* intermediate chunk: ignored */
    tr.on_cast_route(1, 0, 1.10f, true);
    step_seq(1, true, true, true, false, false, false);   /* applied (1) */
    step_seq(1, false, true, true, false, false, false);  /* decode: ignored */
    step_seq(1, true, true, true, false, false, false);   /* already applied: ignored */

    /* 2. Second applied sequence on exact margin threshold. */
    tr.on_prefill_chunk(2, 0, false);
    tr.on_cast_route(2, 1, 0.80f, true);
    step_seq(2, true, true, true, false, false, false);   /* applied (2) */

    /* 3. Route mismatch -> +1 skipped_route. */
    tr.on_prefill_chunk(3, 0, false);
    tr.on_cast_route(3, 2 /* explain */, 1.50f, true);
    step_seq(3, true, true, true, false, false, false);   /* skipped_route (1) */

    /* 4. Margin below threshold -> +1 skipped_route. */
    tr.on_prefill_chunk(4, 0, false);
    tr.on_cast_route(4, 0 /* reason */, 0.65f, true);
    step_seq(4, true, true, true, false, false, false);   /* skipped_route (2) */

    /* 5. Thinking disabled -> +1 skipped_nothink. */
    tr.on_prefill_chunk(5, 0, false);
    tr.on_cast_route(5, 0, 1.50f, true);
    step_seq(5, true, true, true, /*think_off=*/true, false, false);  /* skipped_nothink (1) */

    /* 6. scale == 0 -> +1 skipped_other. */
    tr.on_prefill_chunk(6, 0, false);
    tr.on_cast_route(6, 0, 1.50f, true);
    step_seq(6, true, true, true, false, /*eff_scale_zero=*/true, false);  /* skipped_other (1) */

    /* 7. parcel_out / embed -> +1 skipped_other. */
    tr.on_prefill_chunk(7, 0, false);
    tr.on_cast_route(7, 0, 1.50f, true);
    step_seq(7, true, true, true, false, false, /*skipped_other_req=*/true);  /* skipped_other (2) */

    /* 8. Finished on token 0 (!is_running) -> +1 skipped_other. */
    tr.on_prefill_chunk(8, 0, false);
    tr.on_cast_route(8, 0, 1.50f, true);
    step_seq(8, true, true, /*is_running=*/false, false, false, false);  /* skipped_other (3) */

    CHECK_EQ(applied, (int64_t)2);
    CHECK_EQ(skipped_route, (int64_t)2);
    CHECK_EQ(skipped_nothink, (int64_t)1);
    CHECK_EQ(skipped_other, (int64_t)3);

    /* Prometheus /metrics exposition: omitted when OFF (0 overhead/series), exported when active. */
    {
        server::Metrics m("test-qwen4", 32768);
        server::StateEditCounters off{};
        m.sample_state_edit(off);
        const std::string out_off = m.render();
        CHECK(out_off.find("radiance:state_edit_") == std::string::npos);

        server::StateEditCounters active{};
        active.active          = true;
        active.adapter         = "latentport/LPTune-Qwen4-35b-Efficient";
        active.eff_scale       = 0.07f;
        active.route_gate      = true;
        active.routes          = "reason,agentic";
        active.min_margin      = 0.80f;
        active.skip_nothink    = true;
        active.applied         = applied;
        active.skipped_route   = skipped_route;
        active.skipped_nothink = skipped_nothink;
        active.skipped_other   = skipped_other;
        m.sample_state_edit(active);
        const std::string out_on = m.render();
        CHECK(out_on.find("radiance:state_edit_applied_total{model_name=\"test-qwen4\",engine=\"0\"} 2\n") != std::string::npos);
        CHECK(out_on.find("radiance:state_edit_skipped_route_total{model_name=\"test-qwen4\",engine=\"0\"} 2\n") != std::string::npos);
        CHECK(out_on.find("radiance:state_edit_skipped_nothink_total{model_name=\"test-qwen4\",engine=\"0\"} 1\n") != std::string::npos);
        CHECK(out_on.find("radiance:state_edit_skipped_other_total{model_name=\"test-qwen4\",engine=\"0\"} 3\n") != std::string::npos);
    }

    /* Live HTTP /metrics and /server_info rendering via Server dispatch. */
    {
        server::Deps deps{};
        server::StateEditCounters live{};
        live.active          = true;
        live.adapter         = "latentport/LPTune-Qwen4-35b-Efficient";
        live.eff_scale       = 0.07f;
        live.route_gate      = true;
        live.routes          = "reason,agentic";
        live.min_margin      = 0.80f;
        live.skip_nothink    = true;
        live.applied         = applied;
        live.skipped_route   = skipped_route;
        live.skipped_nothink = skipped_nothink;
        live.skipped_other   = skipped_other;
        deps.state_edit_stats = [&live]() { return live; };

        server::ServerOptions opt{};
        opt.model_id    = "test-qwen4";
        opt.engine_info = R"({"arch":"qwen4_ktq","state_edit":{"enabled":true}})";
        server::Server srv(deps, opt);

        const server::HttpResponse mres = srv.router().call("GET", "/metrics");
        CHECK_EQ(mres.status, 200);
        CHECK(mres.body.find("radiance:state_edit_applied_total{model_name=\"test-qwen4\",engine=\"0\"} 2\n") != std::string::npos);
        CHECK(mres.body.find("radiance:state_edit_skipped_route_total{model_name=\"test-qwen4\",engine=\"0\"} 2\n") != std::string::npos);
        CHECK(mres.body.find("radiance:state_edit_skipped_nothink_total{model_name=\"test-qwen4\",engine=\"0\"} 1\n") != std::string::npos);
        CHECK(mres.body.find("radiance:state_edit_skipped_other_total{model_name=\"test-qwen4\",engine=\"0\"} 3\n") != std::string::npos);

        const server::HttpResponse ires = srv.router().call("GET", "/server_info");
        CHECK_EQ(ires.status, 200);
        const Json info = Json::parse(ires.body);
        CHECK(info.contains("state_edit"));
        CHECK(info["state_edit"]["enabled"].get<bool>());
        CHECK_EQ(info["state_edit"]["adapter"].get<std::string>(),
                 std::string("latentport/LPTune-Qwen4-35b-Efficient"));
        CHECK(std::fabs(info["state_edit"]["min_margin"].get<double>() - 0.80) < 1e-5);
        CHECK_EQ(info["state_edit"]["applied_total"].get<int64_t>(), (int64_t)2);
        CHECK_EQ(info["state_edit"]["skipped_route_total"].get<int64_t>(), (int64_t)2);
        CHECK_EQ(info["state_edit"]["skipped_nothink_total"].get<int64_t>(), (int64_t)1);
        CHECK_EQ(info["state_edit"]["skipped_other_total"].get<int64_t>(), (int64_t)3);
        CHECK(info.contains("engine") && info["engine"].contains("state_edit"));
        CHECK_EQ(info["engine"]["state_edit"]["applied_total"].get<int64_t>(), (int64_t)2);
    }
}

#endif /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
