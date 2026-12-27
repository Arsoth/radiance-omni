/* lora_ops_test.cpp -- lora_shrink and lora_expand in libref and libavx, over one case matrix.
 *
 * The matrix and the checks are tests/lora_cases.h's: M in {1, 3, 17, 64, 130}, R in {16, 32, 48},
 * S = 4, K and N in {64, 256, 1000}, `a` bf16 or E4M3 with a 128-column scale stream (and f16, f32,
 * `y` bf16, f32 (and f16), `a`/`y` as column slices, slots mixing -1, -5, 0..3 and S. Each library
 * is held separately to the same double-precision sums -- so libref and libavx agree with each
 * other to twice the bound -- and to the base-row contract by bytes: shrink leaves a sentinel NaN
 * in a base row of `t`, expand leaves a base row of `y` exactly as it was, -0 included.
 *
 * avx_check already compares libavx with libref at every ISA level on drawn geometries; what this
 * adds is the hand-built part a draw cannot reach: the -1 and -5 spellings of a base row (a draw
 * never produces a negative slot), the sentinel and -0 bytes, and wide row strides on `a`, its
 * scale and `y`. libavx is run at every level this machine executes.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "plugin_loader.h"
#include "lora_cases.h"
#include "format/safetensors.h"
#include "lora/lora.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace rad;

namespace {

struct Lib {
    KernelPlugin plug;
    lora_cases::LaunchFn shrink = nullptr, expand = nullptr;
    int (*isa_force)(int) = nullptr;
    const char* (*isa_name)(int) = nullptr;

    void open(const char* so) {
        std::vector<std::string> paths;
        if (const char* home = std::getenv("RADIANCE_HOME"))
            paths.push_back(std::string(home) + "/kernels/" + so);
        paths.push_back(std::string("radiance_home/kernels/") + so);
        paths.push_back(std::string("build/radiance_home/kernels/") + so);
        for (auto& p : paths)
            if (plug.open(p.c_str(), false)) break;
        if (!plug.handle) return;
        /* As the loader does: libavx builds its fp8 decode table here, and a launch before it reads
         * every scalar-path fp8 code as 0. */
        auto open_fn = plug.sym<int (*)(void)>("rad_plugin_open");
        if (open_fn && open_fn() < 0) return;
        isa_force = plug.sym<int (*)(int)>("avx_isa_force");
        isa_name = plug.sym<const char* (*)(int)>("avx_isa_name");
        if (const auto* k = plug.find_if([](const RadKernelInfo* r) {
                return r->op && !std::strcmp(r->op, "lora_shrink");
            }))
            shrink = k->launch;
        if (const auto* k = plug.find_if([](const RadKernelInfo* r) {
                return r->op && !std::strcmp(r->op, "lora_expand");
            }))
            expand = k->launch;
    }
};

}  /* namespace */

TEST(lora_libref_and_libavx_over_the_matrix) {
    Lib ref, avx;
    ref.open("libref.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(ref.expand != nullptr);
    avx.open("libavx.so");
    REQUIRE(avx.shrink != nullptr);
    REQUIRE(avx.expand != nullptr);
    /* Every ISA level the machine executes; a level the CPU lacks is clamped by avx_isa_force and
     * then not counted, as avx_check does. Without the symbol, the level libavx picked itself. */
    const int levels = avx.isa_force ? 4 : 1;
    for (int lvl = 0; lvl < levels; ++lvl) {
        if (avx.isa_force && avx.isa_force(lvl) != lvl) continue;
        std::vector<lora_cases::Impl> impls = {
            { "libref", ref.shrink, ref.expand, false },
            { "libavx", avx.shrink, avx.expand, false },
        };
        lora_cases::Tally T;
        lora_cases::run_matrix(T, impls, 11 + (unsigned)lvl);
        std::fprintf(stderr, "    libavx at %s: %d implementation-cases, %d failure(s); worst "
                     "|err|/tol shrink %.3f, expand %.3f\n",
                     avx.isa_name ? avx.isa_name(lvl) : "its own level", T.cases, T.fails,
                     T.worst_shrink, T.worst_expand);
        CHECK(T.cases > 0);
        CHECK_EQ(T.fails, 0);
    }
    if (avx.isa_force) avx.isa_force(3);           /* back to the highest the machine allows */
}

TEST(lora_shrink_r_scale_optional_and_per_rank) {
    Lib ref, avx;
    ref.open("libref.so");
    avx.open("libavx.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(avx.shrink != nullptr);

    constexpr int64_t M = 10, K = 32, R = 8, S = 2;
    std::vector<uint16_t> x((size_t)(M * K));
    std::vector<uint16_t> la((size_t)(S * R * K));
    std::vector<int32_t> sl = { 0, -1, 1, 0, 1, -5, 0, 1, 0, 1 };
    std::vector<float> rs = {
        0.5f, 0.0f, -1.25f, 2.0f, 1.0f, 0.25f, 0.0f, -0.5f,   /* slot 0 */
        -0.75f, 1.5f, 0.0f, 0.0f, 0.3f, 0.9f, -1.0f, 0.0f     /* slot 1 */
    };
    for (size_t i = 0; i < x.size(); ++i)  x[i]  = rad_f32_to_bf16(0.1f * (float)((int)(i % 13) - 6));
    for (size_t i = 0; i < la.size(); ++i) la[i] = rad_f32_to_bf16(0.08f * (float)((int)(i % 11) - 5));

    auto run_one = [&](lora_cases::LaunchFn fn, bool pass_6, bool valid_rs, std::vector<float>* out) {
        out->assign((size_t)(M * R), -999.0f);
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S), RAD_STR("dtype", "bf16")
        };
        RadTensor ts[6]{};
        ts[0].data = x.data(); ts[0].dtype = RAD_BF16; ts[0].rank = 2;
        ts[0].shape[0] = M; ts[0].shape[1] = K; ts[0].stride[0] = K; ts[0].stride[1] = 1;
        ts[1].dtype = RAD_DT_INVALID;   /* absent a_scale */
        ts[2].data = sl.data(); ts[2].dtype = RAD_I32; ts[2].rank = 1;
        ts[2].shape[0] = M; ts[2].stride[0] = 1;
        ts[3].data = la.data(); ts[3].dtype = RAD_BF16; ts[3].rank = 3;
        ts[3].shape[0] = S; ts[3].shape[1] = R; ts[3].shape[2] = K;
        ts[3].stride[0] = R * K; ts[3].stride[1] = K; ts[3].stride[2] = 1;
        ts[4].data = out->data(); ts[4].dtype = RAD_F32; ts[4].rank = 2;
        ts[4].shape[0] = M; ts[4].shape[1] = R; ts[4].stride[0] = R; ts[4].stride[1] = 1;
        if (valid_rs) {
            ts[5].data = rs.data(); ts[5].dtype = RAD_F32; ts[5].rank = 2;
            ts[5].shape[0] = S; ts[5].shape[1] = R; ts[5].stride[0] = R; ts[5].stride[1] = 1;
        } else {
            ts[5].dtype = RAD_DT_INVALID;
        }
        RadArgs a{};
        a.p = ps; a.n_p = 5; a.t = ts; a.n_t = pass_6 ? 6 : 5;
        REQUIRE_EQ(fn(&a, nullptr), RAD_OK);
    };

    for (auto fn : { ref.shrink, avx.shrink }) {
        std::vector<float> t5, t6_null, t6_scaled;
        run_one(fn, false, false, &t5);
        run_one(fn, true,  false, &t6_null);
        run_one(fn, true,  true,  &t6_scaled);
        /* 5-operand call and 6-operand call with absent r_scale must be bit-identical. */
        CHECK(t5 == t6_null);
        for (int64_t m = 0; m < M; ++m) {
            const int32_t s = sl[(size_t)m];
            for (int64_t j = 0; j < R; ++j) {
                const size_t idx = (size_t)(m * R + j);
                if (s < 0 || s >= S) {
                    CHECK_EQ(t6_scaled[idx], -999.0f);  /* base row untouched */
                } else if (rs[(size_t)(s * R + j)] == 0.0f) {
                    CHECK_EQ(t6_scaled[idx], 0.0f);     /* exact zero */
                } else {
                    const float expected = t5[idx] * rs[(size_t)(s * R + j)];
                    CHECK_NEAR(t6_scaled[idx], expected, 1e-5f);
                }
            }
        }
    }
}

/* A text model's rotated linear (gemm_nt_q at i8a8h) is fed had_quant_act_i8g's codes of H128(x),
 * not x; its LoRA site packs A rotated into that basis (lora::pack_modules on an fwht128_input
 * site) and lora_shrink reads the GEMM's own codes and scales. The pair must give A.x: here
 * libref's own quantiser writes the codes, at a scale group of 128 and of 256 (two rotations under
 * one scale, IQ8R's form), libref and libavx shrink them, and both are held to the
 * double-precision A.x within what the int8 codes cost (a code is off by at most half a step, so
 * |t - A.x| <= sum over k of |A_rot[k]| * (s_g / 2), plus A's own bf16 rounding). The rows mix two
 * adapter slots and base rows: each adapter row gets its own slot's A, and a base row of `t` is
 * left as it was. A packed without the rotation is far off. */
TEST(lora_shrink_over_rotated_int8_codes_gives_the_plain_product) {
    Lib ref, avx;
    ref.open("libref.so");
    avx.open("libavx.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(avx.shrink != nullptr);
    lora_cases::LaunchFn quant = nullptr;
    if (const auto* k = ref.plug.find_if([](const RadKernelInfo* r) {
            return r->op && !std::strcmp(r->op, "had_quant_act_i8g");
        }))
        quant = k->launch;
    REQUIRE(quant != nullptr);

    constexpr int64_t M = 5, K = 512, R = 16, S = 2, rank = 12;
    const int32_t kSlots[M] = { 0, -1, 1, 0, -1 };   /* -1: a base row */
    std::vector<float> x((size_t)(M * K));
    std::vector<std::vector<float>> a(S, std::vector<float>((size_t)(rank * K)));
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin(0.37f * (float)i) * (i % 97 == 5 ? 9.0f : 1.0f);   /* a few outliers */
    for (int64_t sl = 0; sl < S; ++sl)
        for (size_t i = 0; i < a[(size_t)sl].size(); ++i)
            a[(size_t)sl][i] = std::cos(0.051f * (float)(i * 7 + 3) + 1.3f * (float)sl) * 0.2f;

    /* One adapter's A packed as a site over an fwht128 weight packs it (or, for contrast, as a
     * plain one); the slots' pool is the two packed one after the other. */
    auto pack = [&](bool fwht, std::vector<float>& av, std::vector<uint16_t>* out) {
        const std::string mod = "model.layers.0.self_attn.q_proj";
        lora::Site site;
        site.pool = 0; site.weight = "blk.0.attn_q.weight"; site.max_rank = (int)R; site.R = R;
        site.K_r = K; site.K_full = K; site.N_r = 16; site.fwht128_input = fwht;
        site.parts_resolved = true; site.part_total = { 16 };
        lora::SiteSource src;
        src.module = mod; src.slot = 0; src.targeted = true; src.part_lo = 0; src.part_hi = 1;
        site.sources.push_back(src);
        lora::SitePart sp;
        sp.module = mod; sp.src_lo = 0; sp.src_hi = 16;
        site.parts.push_back(sp);
        std::vector<float> b((size_t)(16 * rank), 0.5f);
        StTensor ta, tb;
        ta.name = mod + ".lora_A.weight"; ta.dtype = RAD_F32; ta.dtype_str = "F32";
        ta.shape = { rank, K }; ta.bytes = av.size() * 4;
        ta.data = reinterpret_cast<const uint8_t*>(av.data());
        tb.name = mod + ".lora_B.weight"; tb.dtype = RAD_F32; tb.dtype_str = "F32";
        tb.shape = { 16, rank }; tb.bytes = b.size() * 4;
        tb.data = reinterpret_cast<const uint8_t*>(b.data());
        std::map<std::string, lora::AdModule> mods;
        mods[mod] = { mod, &ta, &tb, rank, 16.0, 16.0f / (float)rank };
        lora::AdapterInfo info;
        std::vector<lora::PackedSite> packed;
        std::string err;
        REQUIRE_EQ(lora::pack_modules({ site }, (int)R, mods, &info, &packed, &err), RAD_OK);
        REQUIRE_EQ(packed.size(), (size_t)1);
        out->insert(out->end(), packed[0].a.begin(), packed[0].a.end());
    };
    std::vector<uint16_t> a_rot, a_plain;
    for (int64_t sl = 0; sl < S; ++sl) {
        pack(true, a[(size_t)sl], &a_rot);
        pack(false, a[(size_t)sl], &a_plain);
    }
    REQUIRE_EQ(a_rot.size(), (size_t)(S * R * K));

    for (const int64_t G : { (int64_t)128, (int64_t)256 }) {
        /* The GEMM's activation: [M, K] int8 codes of H128(x), one f32 scale a group. */
        std::vector<int8_t> q((size_t)(M * K));
        std::vector<float>  s((size_t)(M * (K / G)));
        {
            RadParam ps[2] = { RAD_INT("n", K), RAD_INT("group", G) };
            RadTensor ts[3]{};
            ts[0].data = x.data(); ts[0].dtype = RAD_F32; ts[0].rank = 2;
            ts[0].shape[0] = M; ts[0].shape[1] = K; ts[0].stride[0] = K; ts[0].stride[1] = 1;
            ts[1].data = q.data(); ts[1].dtype = RAD_I8; ts[1].rank = 2;
            ts[1].shape[0] = M; ts[1].shape[1] = K; ts[1].stride[0] = K; ts[1].stride[1] = 1;
            ts[2].data = s.data(); ts[2].dtype = RAD_F32; ts[2].rank = 2;
            ts[2].shape[0] = M; ts[2].shape[1] = K / G; ts[2].stride[0] = K / G;
            ts[2].stride[1] = 1;
            RadArgs args{};
            args.p = ps; args.n_p = 2; args.t = ts; args.n_t = 3;
            REQUIRE_EQ(quant(&args, nullptr), RAD_OK);
        }

        auto shrink = [&](lora_cases::LaunchFn fn, std::vector<uint16_t>& la,
                          std::vector<float>* t) {
            std::vector<int32_t> slot(kSlots, kSlots + M);
            t->assign((size_t)(M * R), std::nanf(""));
            RadParam ps[6] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("R", R),
                               RAD_INT("S", S), RAD_INT("group", G), RAD_STR("dtype", "i8") };
            RadTensor ts[5]{};
            ts[0].data = q.data(); ts[0].dtype = RAD_I8; ts[0].rank = 2;
            ts[0].shape[0] = M; ts[0].shape[1] = K; ts[0].stride[0] = K; ts[0].stride[1] = 1;
            ts[1].data = s.data(); ts[1].dtype = RAD_F32; ts[1].rank = 2;
            ts[1].shape[0] = M; ts[1].shape[1] = K / G; ts[1].stride[0] = K / G;
            ts[1].stride[1] = 1;
            ts[2].data = slot.data(); ts[2].dtype = RAD_I32; ts[2].rank = 1;
            ts[2].shape[0] = M; ts[2].stride[0] = 1;
            ts[3].data = la.data(); ts[3].dtype = RAD_BF16; ts[3].rank = 3;
            ts[3].shape[0] = S; ts[3].shape[1] = R; ts[3].shape[2] = K;
            ts[3].stride[0] = R * K; ts[3].stride[1] = K; ts[3].stride[2] = 1;
            ts[4].data = t->data(); ts[4].dtype = RAD_F32; ts[4].rank = 2;
            ts[4].shape[0] = M; ts[4].shape[1] = R; ts[4].stride[0] = R; ts[4].stride[1] = 1;
            RadArgs args{};
            args.p = ps; args.n_p = 6; args.t = ts; args.n_t = 5;
            REQUIRE_EQ(fn(&args, nullptr), RAD_OK);
        };

        for (auto fn : { ref.shrink, avx.shrink }) {
            std::vector<float> t_rot, t_plain;
            shrink(fn, a_rot, &t_rot);
            shrink(fn, a_plain, &t_plain);
            double worst = 0.0, plain_err = 0.0, norm = 0.0;
            for (int64_t m = 0; m < M; ++m) {
                const int32_t sl = kSlots[m];
                for (int64_t j = 0; j < R; ++j) {
                    const float got = t_rot[(size_t)(m * R + j)];
                    if (sl < 0) {   /* a base row: left as it was */
                        CHECK(std::isnan(got));
                        continue;
                    }
                    const std::vector<float>& av = a[(size_t)sl];
                    const uint16_t* ar = a_rot.data() + (size_t)sl * R * K;
                    double want = 0.0, tol = 1e-4;
                    if (j < rank) {
                        for (int64_t k = 0; k < K; ++k)
                            want += (double)av[(size_t)(j * K + k)] *
                                    (double)x[(size_t)(m * K + k)];
                        for (int64_t g = 0; g < K / G; ++g) {
                            const double sg = s[(size_t)(m * (K / G) + g)];
                            for (int64_t k = g * G; k < (g + 1) * G; ++k) {
                                const double r = std::fabs(rad_bf16_to_f32(ar[j * K + k]));
                                const double hx = std::fabs((double)q[(size_t)(m * K + k)] * sg);
                                tol += r * (0.5 * sg + hx / 256.0);   /* half a code; bf16 A */
                            }
                        }
                    }
                    worst = std::max(worst, std::fabs(got - want) / tol);
                    plain_err = std::max(plain_err,
                                         std::fabs((double)t_plain[(size_t)(m * R + j)] - want));
                    norm = std::max(norm, std::fabs(want));
                    CHECK(std::fabs(got - want) <= tol);
                }
            }
            std::fprintf(stderr, "    group %lld: rotated A over rotated codes: worst |err|/tol "
                         "%.3f; unrotated A: max |err| %.3g against max |A.x| %.3g\n",
                         (long long)G, worst, plain_err, norm);
            CHECK(plain_err > 0.1 * norm);   /* the rotation is what makes it right */
        }
    }
}

/* W4A8 / W8A8 (`quant_act_i8` WMMA step order): packing A with `i8_step_input` permutes each
 * 16-column block via `i8_step_pos`, so `lora_shrink` + `lora_expand` over `quant_act_i8`'s
 * step-order INT8 codes and per-row f32 scale matches exact fp64 `base(x) + scale * B * (A * x)`
 * across multi-slot batches, base rows (preserved bit-for-bit including -0.0), and TP=2 column
 * splits on both libref and libavx. Unpermuted A is far off. */
TEST(lora_w4a8_step_order_parity_multislot_and_tp2) {
    Lib ref, avx;
    ref.open("libref.so");
    avx.open("libavx.so");
    REQUIRE(ref.shrink != nullptr && ref.expand != nullptr);
    REQUIRE(avx.shrink != nullptr && avx.expand != nullptr);
    lora_cases::LaunchFn quant = nullptr;
    if (const auto* k = ref.plug.find_if([](const RadKernelInfo* r) {
            return r->op && !std::strcmp(r->op, "quant_act_i8");
        }))
        quant = k->launch;
    REQUIRE(quant != nullptr);

    constexpr int64_t M = 6, K_full = 512, N = 64, R = 16, S = 2, rank = 12;
    const int32_t kSlots[M] = { 0, -1, 1, 0, -5, 1 };
    std::vector<float> x_full((size_t)(M * K_full));
    for (size_t i = 0; i < x_full.size(); ++i)
        x_full[i] = std::sin(0.29f * (float)i) * (i % 73 == 3 ? 4.0f : 1.0f);

    std::vector<std::vector<float>> a_full(S, std::vector<float>((size_t)(rank * K_full)));
    std::vector<std::vector<float>> b_full(S, std::vector<float>((size_t)(N * rank)));
    const float kScales[S] = { 16.0f / (float)rank, 8.0f / (float)rank };
    for (int64_t sl = 0; sl < S; ++sl) {
        for (size_t i = 0; i < a_full[(size_t)sl].size(); ++i)
            a_full[(size_t)sl][i] = std::cos(0.063f * (float)(i * 5 + 1) + 0.9f * (float)sl) * 0.25f;
        for (size_t i = 0; i < b_full[(size_t)sl].size(); ++i)
            b_full[(size_t)sl][i] = std::sin(0.041f * (float)(i * 3 + 7) - 0.7f * (float)sl) * 0.15f;
    }

    auto pack_rank = [&](bool i8_step, int tp_rank, int tp_world, int64_t sl,
                         std::vector<uint16_t>* out_a, std::vector<uint16_t>* out_b,
                         std::vector<float>* out_sc) {
        const int64_t K_r = K_full / tp_world;
        const std::string mod = "model.layers.0.self_attn.o_proj";
        lora::Site site;
        site.pool = 0; site.weight = "blk.0.attn_o.weight"; site.max_rank = (int)R; site.R = R;
        site.shard = tp_world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE;
        site.K_r = K_r; site.k_lo = (int64_t)tp_rank * K_r; site.K_full = K_full; site.N_r = N;
        site.i8_step_input = i8_step;
        site.parts_resolved = true; site.part_total = { N };
        lora::SiteSource src;
        src.module = mod; src.slot = 0; src.targeted = true; src.part_lo = 0; src.part_hi = 1;
        site.sources.push_back(src);
        lora::SitePart sp;
        sp.module = mod; sp.src_lo = 0; sp.src_hi = N;
        site.parts.push_back(sp);
        StTensor ta, tb;
        ta.name = mod + ".lora_A.weight"; ta.dtype = RAD_F32; ta.dtype_str = "F32";
        ta.shape = { rank, K_full }; ta.bytes = a_full[(size_t)sl].size() * 4;
        ta.data = reinterpret_cast<const uint8_t*>(a_full[(size_t)sl].data());
        tb.name = mod + ".lora_B.weight"; tb.dtype = RAD_F32; tb.dtype_str = "F32";
        tb.shape = { N, rank }; tb.bytes = b_full[(size_t)sl].size() * 4;
        tb.data = reinterpret_cast<const uint8_t*>(b_full[(size_t)sl].data());
        std::map<std::string, lora::AdModule> mods;
        mods[mod] = { mod, &ta, &tb, rank, (double)(kScales[sl] * (float)rank), kScales[sl] };
        lora::AdapterInfo info;
        std::vector<lora::PackedSite> packed;
        std::string err;
        REQUIRE_EQ(lora::pack_modules({ site }, (int)R, mods, &info, &packed, &err), RAD_OK);
        REQUIRE_EQ(packed.size(), (size_t)1);
        out_a->insert(out_a->end(), packed[0].a.begin(), packed[0].a.end());
        out_b->insert(out_b->end(), packed[0].b.begin(), packed[0].b.end());
        out_sc->insert(out_sc->end(), packed[0].scale.begin(), packed[0].scale.end());
    };

    for (const int world : { 1, 2 }) {
        const int64_t K_r = K_full / world;
        /* Quantize each TP rank's [M, K_r] slice via libref quant_act_i8. */
        std::vector<std::vector<int8_t>> q_rank((size_t)world, std::vector<int8_t>((size_t)(M * K_r)));
        std::vector<std::vector<float>>  s_rank((size_t)world, std::vector<float>((size_t)M));
        for (int r = 0; r < world; ++r) {
            std::vector<float> xr((size_t)(M * K_r));
            for (int64_t m = 0; m < M; ++m)
                for (int64_t k = 0; k < K_r; ++k)
                    xr[(size_t)(m * K_r + k)] = x_full[(size_t)(m * K_full + r * K_r + k)];
            RadParam ps[1] = { RAD_INT("n", K_r) };
            RadTensor ts[3]{};
            ts[0].data = xr.data(); ts[0].dtype = RAD_F32; ts[0].rank = 2;
            ts[0].shape[0] = M; ts[0].shape[1] = K_r; ts[0].stride[0] = K_r; ts[0].stride[1] = 1;
            ts[1].data = q_rank[(size_t)r].data(); ts[1].dtype = RAD_I8; ts[1].rank = 2;
            ts[1].shape[0] = M; ts[1].shape[1] = K_r; ts[1].stride[0] = K_r; ts[1].stride[1] = 1;
            ts[2].data = s_rank[(size_t)r].data(); ts[2].dtype = RAD_F32; ts[2].rank = 2;
            ts[2].shape[0] = M; ts[2].shape[1] = 1; ts[2].stride[0] = 1; ts[2].stride[1] = 1;
            RadArgs args{};
            args.p = ps; args.n_p = 1; args.t = ts; args.n_t = 3;
            REQUIRE_EQ(quant(&args, nullptr), RAD_OK);
        }

        std::vector<std::vector<uint16_t>> a_step((size_t)world), a_unperm((size_t)world);
        std::vector<std::vector<uint16_t>> b_pool((size_t)world);
        std::vector<std::vector<float>>    sc_pool((size_t)world);
        for (int r = 0; r < world; ++r) {
            for (int64_t sl = 0; sl < S; ++sl) {
                pack_rank(true, r, world, sl, &a_step[(size_t)r], &b_pool[(size_t)r], &sc_pool[(size_t)r]);
                std::vector<uint16_t> dummy_b; std::vector<float> dummy_s;
                pack_rank(false, r, world, sl, &a_unperm[(size_t)r], &dummy_b, &dummy_s);
            }
        }

        for (const auto& impl : { std::make_pair(ref.shrink, ref.expand),
                                  std::make_pair(avx.shrink, avx.expand) }) {
            std::vector<int32_t> slot(kSlots, kSlots + M);
            /* Initialize base y with distinct values including -0.0f on base rows. */
            std::vector<float> y_base((size_t)(M * N));
            for (int64_t m = 0; m < M; ++m)
                for (int64_t n = 0; n < N; ++n)
                    y_base[(size_t)(m * N + n)] =
                        (kSlots[m] < 0 && n % 2 == 0) ? -0.0f : 0.125f * (float)((m * 17 + n) % 19 - 9);

            std::vector<float> y_sum(y_base);
            std::vector<float> y_unperm(y_base);
            for (int r = 0; r < world; ++r) {
                std::vector<float> t((size_t)(M * R), std::nanf(""));
                std::vector<float> t_bad((size_t)(M * R), std::nanf(""));
                auto run_shrink = [&](std::vector<uint16_t>& la, std::vector<float>& tout) {
                    RadParam ps[6] = { RAD_INT("M", M), RAD_INT("K", K_r), RAD_INT("R", R),
                                       RAD_INT("S", S), RAD_INT("group", K_r), RAD_STR("dtype", "i8") };
                    RadTensor ts[5]{};
                    ts[0].data = q_rank[(size_t)r].data(); ts[0].dtype = RAD_I8; ts[0].rank = 2;
                    ts[0].shape[0] = M; ts[0].shape[1] = K_r; ts[0].stride[0] = K_r; ts[0].stride[1] = 1;
                    ts[1].data = s_rank[(size_t)r].data(); ts[1].dtype = RAD_F32; ts[1].rank = 2;
                    ts[1].shape[0] = M; ts[1].shape[1] = 1; ts[1].stride[0] = 1; ts[1].stride[1] = 1;
                    ts[2].data = slot.data(); ts[2].dtype = RAD_I32; ts[2].rank = 1;
                    ts[2].shape[0] = M; ts[2].stride[0] = 1;
                    ts[3].data = la.data(); ts[3].dtype = RAD_BF16; ts[3].rank = 3;
                    ts[3].shape[0] = S; ts[3].shape[1] = R; ts[3].shape[2] = K_r;
                    ts[3].stride[0] = R * K_r; ts[3].stride[1] = K_r; ts[3].stride[2] = 1;
                    ts[4].data = tout.data(); ts[4].dtype = RAD_F32; ts[4].rank = 2;
                    ts[4].shape[0] = M; ts[4].shape[1] = R; ts[4].stride[0] = R; ts[4].stride[1] = 1;
                    RadArgs args{};
                    args.p = ps; args.n_p = 6; args.t = ts; args.n_t = 5;
                    REQUIRE_EQ(impl.first(&args, nullptr), RAD_OK);
                };
                auto run_expand = [&](std::vector<float>& tin, std::vector<float>& yio) {
                    RadParam ps[5] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("R", R),
                                       RAD_INT("S", S), RAD_STR("dtype", "f32") };
                    RadTensor ts[5]{};
                    ts[0].data = tin.data(); ts[0].dtype = RAD_F32; ts[0].rank = 2;
                    ts[0].shape[0] = M; ts[0].shape[1] = R; ts[0].stride[0] = R; ts[0].stride[1] = 1;
                    ts[1].data = slot.data(); ts[1].dtype = RAD_I32; ts[1].rank = 1;
                    ts[1].shape[0] = M; ts[1].stride[0] = 1;
                    ts[2].data = b_pool[(size_t)r].data(); ts[2].dtype = RAD_BF16; ts[2].rank = 3;
                    ts[2].shape[0] = S; ts[2].shape[1] = N; ts[2].shape[2] = R;
                    ts[2].stride[0] = N * R; ts[2].stride[1] = R; ts[2].stride[2] = 1;
                    ts[3].data = sc_pool[(size_t)r].data(); ts[3].dtype = RAD_F32; ts[3].rank = 2;
                    ts[3].shape[0] = S; ts[3].shape[1] = N; ts[3].stride[0] = N; ts[3].stride[1] = 1;
                    ts[4].data = yio.data(); ts[4].dtype = RAD_F32; ts[4].rank = 2;
                    ts[4].shape[0] = M; ts[4].shape[1] = N; ts[4].stride[0] = N; ts[4].stride[1] = 1;
                    RadArgs args{};
                    args.p = ps; args.n_p = 5; args.t = ts; args.n_t = 5;
                    REQUIRE_EQ(impl.second(&args, nullptr), RAD_OK);
                };
                run_shrink(a_step[(size_t)r], t);
                run_shrink(a_unperm[(size_t)r], t_bad);
                /* Base rows in t must remain untouched NaN. */
                for (int64_t m = 0; m < M; ++m)
                    if (kSlots[m] < 0)
                        for (int64_t j = 0; j < R; ++j) CHECK(std::isnan(t[(size_t)(m * R + j)]));
                /* Simulate row-parallel partial sum + all-reduce: rank 0 adds onto y_base, rank 1 adds onto 0 then sums. */
                if (r == 0) {
                    run_expand(t, y_sum);
                    run_expand(t_bad, y_unperm);
                } else {
                    std::vector<float> y_p((size_t)(M * N), 0.0f), y_pb((size_t)(M * N), 0.0f);
                    run_expand(t, y_p);
                    run_expand(t_bad, y_pb);
                    for (int64_t m = 0; m < M; ++m) {
                        if (kSlots[m] < 0) continue;   /* base row stays bit-exact */
                        for (int64_t n = 0; n < N; ++n) {
                            y_sum[(size_t)(m * N + n)] += y_p[(size_t)(m * N + n)];
                            y_unperm[(size_t)(m * N + n)] += y_pb[(size_t)(m * N + n)];
                        }
                    }
                }
            }

            /* Compare against exact fp64 reference base(x) + scale * B * (A * x). */
            double max_err = 0.0, max_bad = 0.0, max_delta = 0.0;
            for (int64_t m = 0; m < M; ++m) {
                const int32_t sl = kSlots[m];
                for (int64_t n = 0; n < N; ++n) {
                    const size_t idx = (size_t)(m * N + n);
                    if (sl < 0) {
                        uint32_t b0 = 0, b1 = 0;
                        std::memcpy(&b0, &y_base[idx], 4);
                        std::memcpy(&b1, &y_sum[idx], 4);
                        CHECK_EQ(b0, b1);   /* -0.0 preserved bit-for-bit */
                        continue;
                    }
                    double delta = 0.0;
                    for (int64_t j = 0; j < rank; ++j) {
                        double ax = 0.0;
                        for (int64_t k = 0; k < K_full; ++k)
                            ax += (double)a_full[(size_t)sl][(size_t)(j * K_full + k)] *
                                  (double)x_full[(size_t)(m * K_full + k)];
                        delta += (double)b_full[(size_t)sl][(size_t)(n * rank + j)] * ax;
                    }
                    delta *= (double)kScales[sl];
                    const double want = (double)y_base[idx] + delta;
                    max_err = std::max(max_err, std::fabs((double)y_sum[idx] - want));
                    max_bad = std::max(max_bad, std::fabs((double)y_unperm[idx] - want));
                    max_delta = std::max(max_delta, std::fabs(delta));
                }
            }
            CHECK(max_err < 0.05 * max_delta + 1e-3);
            CHECK(max_bad > 0.20 * max_delta);   /* proves i8_step_pos permutation is essential */
        }
    }
}

/* Plain-BF16 runtime LoRA parity (used by KTQ / EXL3 ktqi_dense & exl3i_dense and dense BF16):
 * verifies libref and libavx against exact fp64 base(x) + scale * B * (A * x) across multi-slot
 * batches (2 adapters + base slot -1 with -0.0f bit-exact preservation), both TP=1 and TP=2
 * (column-parallel output split and row-parallel input split). */
TEST(lora_plain_bf16_ktq_parity_multislot_and_tp2) {
    Lib ref, avx;
    ref.open("libref.so");
    avx.open("libavx.so");
    REQUIRE(ref.shrink != nullptr && ref.expand != nullptr);
    REQUIRE(avx.shrink != nullptr && avx.expand != nullptr);

    const int64_t M = 6, K_full = 128, N_full = 96, R = 16, S = 2, rank = 8;
    const int32_t kSlots[M] = { 0, -1, 1, 0, -1, 1 };
    const float kScales[S] = { 1.5f, 0.75f };

    std::vector<uint16_t> x_bf16((size_t)(M * K_full));
    std::vector<float> x_f32((size_t)(M * K_full));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t k = 0; k < K_full; ++k) {
            const float v = std::sin(0.09f * (float)(m * 31 + k * 7) + 0.3f) * 1.25f;
            x_bf16[(size_t)(m * K_full + k)] = rad_f32_to_bf16(v);
            x_f32[(size_t)(m * K_full + k)] = rad_bf16_to_f32(x_bf16[(size_t)(m * K_full + k)]);
        }

    std::vector<std::vector<float>> a_full(S), b_full(S);
    for (int64_t sl = 0; sl < S; ++sl) {
        a_full[(size_t)sl].resize((size_t)(rank * K_full));
        b_full[(size_t)sl].resize((size_t)(N_full * rank));
        for (int64_t j = 0; j < rank; ++j)
            for (int64_t k = 0; k < K_full; ++k)
                a_full[(size_t)sl][(size_t)(j * K_full + k)] =
                    rad_bf16_to_f32(rad_f32_to_bf16(0.11f * std::cos(0.13f * (float)((sl + 1) * 97 + j * 41 + k))));
        for (int64_t n = 0; n < N_full; ++n)
            for (int64_t j = 0; j < rank; ++j)
                b_full[(size_t)sl][(size_t)(n * rank + j)] =
                    rad_bf16_to_f32(rad_f32_to_bf16(0.13f * std::sin(0.17f * (float)((sl + 1) * 59 + n * 19 + j))));
    }

    std::vector<int32_t> slot(kSlots, kSlots + M);
    std::vector<float> y_base((size_t)(M * N_full));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N_full; ++n)
            y_base[(size_t)(m * N_full + n)] =
                (kSlots[m] < 0 && n % 2 == 0) ? -0.0f : 0.25f * (float)((m * 13 + n) % 17 - 8);

    /* Exact fp64 reference */
    std::vector<double> y_ref((size_t)(M * N_full));
    for (int64_t m = 0; m < M; ++m) {
        const int32_t sl = kSlots[m];
        for (int64_t n = 0; n < N_full; ++n) {
            const size_t idx = (size_t)(m * N_full + n);
            if (sl < 0) { y_ref[idx] = (double)y_base[idx]; continue; }
            double delta = 0.0;
            for (int64_t j = 0; j < rank; ++j) {
                double ax = 0.0;
                for (int64_t k = 0; k < K_full; ++k)
                    ax += (double)a_full[(size_t)sl][(size_t)(j * K_full + k)] *
                          (double)x_f32[(size_t)(m * K_full + k)];
                delta += (double)b_full[(size_t)sl][(size_t)(n * rank + j)] * ax;
            }
            y_ref[idx] = (double)y_base[idx] + (double)kScales[sl] * delta;
        }
    }

    for (const auto& impl : { std::make_pair(ref.shrink, ref.expand),
                              std::make_pair(avx.shrink, avx.expand) }) {
        /* Mode 0: TP=1 full (2D); Mode 1: TP=2 column-parallel (N split); Mode 2: TP=2 row-parallel
         * (K split + AR); Mode 3: TP=1 rank-3 [M, 4, 32] activation (qwen35_ktq ssm_out layout). */
        for (int mode = 0; mode < 4; ++mode) {
            const int n_ranks = (mode == 0 || mode == 3) ? 1 : 2;
            const int64_t K_r = (mode == 2) ? K_full / 2 : K_full;
            const int64_t N_r = (mode == 1) ? N_full / 2 : N_full;
            std::vector<float> y_got(y_base);

            for (int r = 0; r < n_ranks; ++r) {
                const int64_t k0 = (mode == 2) ? r * K_r : 0;
                const int64_t n0 = (mode == 1) ? r * N_r : 0;

                std::vector<uint16_t> xr((size_t)(M * K_r));
                for (int64_t m = 0; m < M; ++m)
                    for (int64_t k = 0; k < K_r; ++k)
                        xr[(size_t)(m * K_r + k)] = x_bf16[(size_t)(m * K_full + k0 + k)];

                /* Pack via real lora::pack_modules() so site packing is covered end-to-end. */
                std::vector<uint16_t> la, lb;
                std::vector<float> sc;
                const std::string mod = "model.layers.0.self_attn.q_proj";
                for (int64_t sl = 0; sl < S; ++sl) {
                    lora::Site site;
                    site.pool = 0; site.weight = "blk.0.attn_q.weight"; site.max_rank = (int)R; site.R = R;
                    site.shard = mode == 2 ? RAD_SHARD_COL : (mode == 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE);
                    site.K_r = K_r; site.k_lo = k0; site.K_full = K_full; site.N_r = N_r;
                    site.parts_resolved = true; site.part_total = { N_full };
                    site.sources.push_back({ mod, true, 0, 0, 1 });
                    site.parts.push_back({ mod, n0, n0 + N_r, 0, 0 });
                    StTensor ta, tb;
                    ta.name = mod + ".lora_A.weight"; ta.dtype = RAD_F32; ta.dtype_str = "F32";
                    ta.shape = { rank, K_full }; ta.bytes = a_full[(size_t)sl].size() * 4;
                    ta.data = reinterpret_cast<const uint8_t*>(a_full[(size_t)sl].data());
                    tb.name = mod + ".lora_B.weight"; tb.dtype = RAD_F32; tb.dtype_str = "F32";
                    tb.shape = { N_full, rank }; tb.bytes = b_full[(size_t)sl].size() * 4;
                    tb.data = reinterpret_cast<const uint8_t*>(b_full[(size_t)sl].data());
                    std::map<std::string, lora::AdModule> mods;
                    mods[mod] = { mod, &ta, &tb, rank, (double)(kScales[sl] * (float)rank), kScales[sl] };
                    lora::AdapterInfo info;
                    std::vector<lora::PackedSite> packed;
                    std::string err;
                    REQUIRE_EQ(lora::pack_modules({ site }, (int)R, mods, &info, &packed, &err), RAD_OK);
                    REQUIRE_EQ(packed.size(), (size_t)1);
                    la.insert(la.end(), packed[0].a.begin(), packed[0].a.end());
                    lb.insert(lb.end(), packed[0].b.begin(), packed[0].b.end());
                    sc.insert(sc.end(), packed[0].scale.begin(), packed[0].scale.end());
                }

                std::vector<float> t((size_t)(M * R), std::nanf(""));
                RadParam sp[5] = { RAD_INT("M", M), RAD_INT("K", K_r), RAD_INT("R", R),
                                   RAD_INT("S", S), RAD_STR("dtype", "bf16") };
                RadTensor st[5]{};
                st[0].data = xr.data(); st[0].dtype = RAD_BF16;
                if (mode == 3) {
                    st[0].rank = 3;
                    st[0].shape[0] = M; st[0].shape[1] = 4; st[0].shape[2] = K_r / 4;
                    st[0].stride[0] = K_r; st[0].stride[1] = K_r / 4; st[0].stride[2] = 1;
                } else {
                    st[0].rank = 2;
                    st[0].shape[0] = M; st[0].shape[1] = K_r; st[0].stride[0] = K_r; st[0].stride[1] = 1;
                }
                /* st[1] is unused scale slot for float inputs */
                st[2].data = slot.data(); st[2].dtype = RAD_I32; st[2].rank = 1;
                st[2].shape[0] = M; st[2].stride[0] = 1;
                st[3].data = la.data(); st[3].dtype = RAD_BF16; st[3].rank = 3;
                st[3].shape[0] = S; st[3].shape[1] = R; st[3].shape[2] = K_r;
                st[3].stride[0] = R * K_r; st[3].stride[1] = K_r; st[3].stride[2] = 1;
                st[4].data = t.data(); st[4].dtype = RAD_F32; st[4].rank = 2;
                st[4].shape[0] = M; st[4].shape[1] = R; st[4].stride[0] = R; st[4].stride[1] = 1;
                RadArgs sargs{}; sargs.p = sp; sargs.n_p = 5; sargs.t = st; sargs.n_t = 5;
                REQUIRE_EQ(impl.first(&sargs, nullptr), RAD_OK);

                std::vector<float> y_loc((size_t)(M * N_r), 0.0f);
                if (mode != 2 || r == 0) {
                    for (int64_t m = 0; m < M; ++m)
                        for (int64_t n = 0; n < N_r; ++n)
                            y_loc[(size_t)(m * N_r + n)] = y_base[(size_t)(m * N_full + n0 + n)];
                }
                RadParam ep[5] = { RAD_INT("M", M), RAD_INT("N", N_r), RAD_INT("R", R),
                                   RAD_INT("S", S), RAD_STR("dtype", "f32") };
                RadTensor et[5]{};
                et[0].data = t.data(); et[0].dtype = RAD_F32; et[0].rank = 2;
                et[0].shape[0] = M; et[0].shape[1] = R; et[0].stride[0] = R; et[0].stride[1] = 1;
                et[1].data = slot.data(); et[1].dtype = RAD_I32; et[1].rank = 1;
                et[1].shape[0] = M; et[1].stride[0] = 1;
                et[2].data = lb.data(); et[2].dtype = RAD_BF16; et[2].rank = 3;
                et[2].shape[0] = S; et[2].shape[1] = N_r; et[2].shape[2] = R;
                et[2].stride[0] = N_r * R; et[2].stride[1] = R; et[2].stride[2] = 1;
                et[3].data = sc.data(); et[3].dtype = RAD_F32; et[3].rank = 2;
                et[3].shape[0] = S; et[3].shape[1] = N_r; et[3].stride[0] = N_r; et[3].stride[1] = 1;
                et[4].data = y_loc.data(); et[4].dtype = RAD_F32; et[4].rank = 2;
                et[4].shape[0] = M; et[4].shape[1] = N_r; et[4].stride[0] = N_r; et[4].stride[1] = 1;
                RadArgs eargs{}; eargs.p = ep; eargs.n_p = 5; eargs.t = et; eargs.n_t = 5;
                REQUIRE_EQ(impl.second(&eargs, nullptr), RAD_OK);

                for (int64_t m = 0; m < M; ++m)
                    for (int64_t n = 0; n < N_r; ++n) {
                        if (mode == 2 && r > 0) {
                            if (kSlots[m] >= 0) y_got[(size_t)(m * N_full + n)] += y_loc[(size_t)(m * N_r + n)];
                        } else {
                            y_got[(size_t)(m * N_full + n0 + n)] = y_loc[(size_t)(m * N_r + n)];
                        }
                    }
            }

            double max_err = 0.0;
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t n = 0; n < N_full; ++n) {
                    const size_t idx = (size_t)(m * N_full + n);
                    if (kSlots[m] < 0) {
                        uint32_t b0 = 0, b1 = 0;
                        std::memcpy(&b0, &y_base[idx], 4);
                        std::memcpy(&b1, &y_got[idx], 4);
                        CHECK_EQ(b0, b1);
                    } else {
                        max_err = std::max(max_err, std::fabs((double)y_got[idx] - y_ref[idx]));
                    }
                }
            }
            CHECK(max_err < 1e-4);
        }
    }
}

/* Column-sliced wide-parent fwht128 parity (e.g. mistrallarge5 / NemoChonk TP=2 ffn_latent_out):
 * full rotated parent activation is [M, 512] with scales [M, 4] (group=128). Each TP rank passes
 * a strided column slice view (data = base + k_lo, shape = [M, 256], stride = [512, 1]; scales
 * data = base + k_lo/128, shape = [M, 2], stride = [4, 1]). Summing both ranks' partial deltas
 * matches exact fp64 base(x) + scale * B * (A * x) across libref and libavx. */
TEST(lora_fwht128_wide_parent_col_slice_tp2_parity) {
    Lib ref, avx;
    ref.open("libref.so");
    avx.open("libavx.so");
    REQUIRE(ref.shrink != nullptr && ref.expand != nullptr);
    REQUIRE(avx.shrink != nullptr && avx.expand != nullptr);
    lora_cases::LaunchFn had_quant = nullptr;
    if (const auto* k = ref.plug.find_if([](const RadKernelInfo* r) {
            return r->op && !std::strcmp(r->op, "had_quant_act_i8g");
        }))
        had_quant = k->launch;
    REQUIRE(had_quant != nullptr);

    constexpr int64_t M = 6, K_full = 512, K_r = 256, G = 128, N = 48, R = 8, S = 2, rank = 6;
    const int32_t kSlots[M] = { 0, -1, 1, 1, -1, 0 };
    const float kScales[S] = { 1.25f, 0.5f };

    std::vector<float> x_full((size_t)(M * K_full));
    for (size_t i = 0; i < x_full.size(); ++i)
        x_full[i] = std::sin(0.19f * (float)i + 0.1f) * ((i % 41 == 0) ? 3.0f : 1.0f);

    /* Quantize the FULL [M, 512] parent buffer once (stride[0]=512, scale stride[0]=4). */
    std::vector<int8_t> q_parent((size_t)(M * K_full));
    std::vector<float>  s_parent((size_t)(M * (K_full / G)));
    {
        RadParam qp[2] = { RAD_INT("n", K_full), RAD_INT("group", G) };
        RadTensor qt[3]{};
        qt[0].data = x_full.data(); qt[0].dtype = RAD_F32; qt[0].rank = 2;
        qt[0].shape[0] = M; qt[0].shape[1] = K_full; qt[0].stride[0] = K_full; qt[0].stride[1] = 1;
        qt[1].data = q_parent.data(); qt[1].dtype = RAD_I8; qt[1].rank = 2;
        qt[1].shape[0] = M; qt[1].shape[1] = K_full; qt[1].stride[0] = K_full; qt[1].stride[1] = 1;
        qt[2].data = s_parent.data(); qt[2].dtype = RAD_F32; qt[2].rank = 2;
        qt[2].shape[0] = M; qt[2].shape[1] = K_full / G; qt[2].stride[0] = K_full / G; qt[2].stride[1] = 1;
        RadArgs qa{}; qa.p = qp; qa.n_p = 2; qa.t = qt; qa.n_t = 3;
        REQUIRE_EQ(had_quant(&qa, nullptr), RAD_OK);
    }

    std::vector<std::vector<float>> a_full(S), b_full(S);
    for (int64_t sl = 0; sl < S; ++sl) {
        a_full[(size_t)sl].resize((size_t)(rank * K_full));
        b_full[(size_t)sl].resize((size_t)(N * rank));
        for (size_t i = 0; i < a_full[(size_t)sl].size(); ++i)
            a_full[(size_t)sl][i] = std::cos(0.053f * (float)(i + 1) + 0.7f * (float)sl) * 0.2f;
        for (size_t i = 0; i < b_full[(size_t)sl].size(); ++i)
            b_full[(size_t)sl][i] = std::sin(0.037f * (float)(i + 3) - 0.5f * (float)sl) * 0.18f;
    }

    std::vector<int32_t> slot(kSlots, kSlots + M);
    std::vector<float> y_base((size_t)(M * N));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < N; ++n)
            y_base[(size_t)(m * N + n)] = (kSlots[m] < 0) ? -0.0f : 0.2f * (float)((m + n) % 11 - 5);

    for (const auto& impl : { std::make_pair(ref.shrink, ref.expand),
                              std::make_pair(avx.shrink, avx.expand) }) {
        std::vector<float> y_sum(y_base);
        for (int r = 0; r < 2; ++r) {
            const int64_t k_lo = (int64_t)r * K_r;
            std::vector<uint16_t> la, lb;
            std::vector<float> sc;
            const std::string mod = "model.layers.0.mlp.routed_expert_up_proj";
            for (int64_t sl = 0; sl < S; ++sl) {
                lora::Site site;
                site.pool = 0; site.weight = "blk.0.ffn_latent_out.weight";
                site.max_rank = (int)R; site.R = R; site.shard = RAD_SHARD_COL;
                site.K_r = K_r; site.k_lo = k_lo; site.K_full = K_full; site.N_r = N;
                site.fwht128_input = true; site.parts_resolved = true; site.part_total = { N };
                site.sources.push_back({ mod, true, 0, 0, 1 });
                site.parts.push_back({ mod, 0, N, 0, 0 });
                StTensor ta, tb;
                ta.name = mod + ".lora_A.weight"; ta.dtype = RAD_F32; ta.dtype_str = "F32";
                ta.shape = { rank, K_full }; ta.bytes = a_full[(size_t)sl].size() * 4;
                ta.data = reinterpret_cast<const uint8_t*>(a_full[(size_t)sl].data());
                tb.name = mod + ".lora_B.weight"; tb.dtype = RAD_F32; tb.dtype_str = "F32";
                tb.shape = { N, rank }; tb.bytes = b_full[(size_t)sl].size() * 4;
                tb.data = reinterpret_cast<const uint8_t*>(b_full[(size_t)sl].data());
                std::map<std::string, lora::AdModule> mods;
                mods[mod] = { mod, &ta, &tb, rank, (double)(kScales[sl] * (float)rank), kScales[sl] };
                lora::AdapterInfo info;
                std::vector<lora::PackedSite> packed;
                std::string err;
                REQUIRE_EQ(lora::pack_modules({ site }, (int)R, mods, &info, &packed, &err), RAD_OK);
                la.insert(la.end(), packed[0].a.begin(), packed[0].a.end());
                lb.insert(lb.end(), packed[0].b.begin(), packed[0].b.end());
                sc.insert(sc.end(), packed[0].scale.begin(), packed[0].scale.end());
            }

            /* Strided column-slice view directly into the wider [M, 512] / [M, 4] parent buffers! */
            std::vector<float> t((size_t)(M * R), std::nanf(""));
            RadParam sp[6] = { RAD_INT("M", M), RAD_INT("K", K_r), RAD_INT("R", R),
                               RAD_INT("S", S), RAD_INT("group", G), RAD_STR("dtype", "i8") };
            RadTensor st[5]{};
            st[0].data = q_parent.data() + k_lo; st[0].dtype = RAD_I8; st[0].rank = 2;
            st[0].shape[0] = M; st[0].shape[1] = K_r;
            st[0].stride[0] = K_full; st[0].stride[1] = 1;
            st[1].data = s_parent.data() + (k_lo / G); st[1].dtype = RAD_F32; st[1].rank = 2;
            st[1].shape[0] = M; st[1].shape[1] = K_r / G;
            st[1].stride[0] = K_full / G; st[1].stride[1] = 1;
            st[2].data = slot.data(); st[2].dtype = RAD_I32; st[2].rank = 1;
            st[2].shape[0] = M; st[2].stride[0] = 1;
            st[3].data = la.data(); st[3].dtype = RAD_BF16; st[3].rank = 3;
            st[3].shape[0] = S; st[3].shape[1] = R; st[3].shape[2] = K_r;
            st[3].stride[0] = R * K_r; st[3].stride[1] = K_r; st[3].stride[2] = 1;
            st[4].data = t.data(); st[4].dtype = RAD_F32; st[4].rank = 2;
            st[4].shape[0] = M; st[4].shape[1] = R; st[4].stride[0] = R; st[4].stride[1] = 1;
            RadArgs sargs{}; sargs.p = sp; sargs.n_p = 6; sargs.t = st; sargs.n_t = 5;
            REQUIRE_EQ(impl.first(&sargs, nullptr), RAD_OK);

            std::vector<float> y_p((size_t)(M * N), 0.0f);
            RadParam ep[5] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("R", R),
                               RAD_INT("S", S), RAD_STR("dtype", "f32") };
            RadTensor et[5]{};
            et[0].data = t.data(); et[0].dtype = RAD_F32; et[0].rank = 2;
            et[0].shape[0] = M; et[0].shape[1] = R; et[0].stride[0] = R; et[0].stride[1] = 1;
            et[1].data = slot.data(); et[1].dtype = RAD_I32; et[1].rank = 1;
            et[1].shape[0] = M; et[1].stride[0] = 1;
            et[2].data = lb.data(); et[2].dtype = RAD_BF16; et[2].rank = 3;
            et[2].shape[0] = S; et[2].shape[1] = N; et[2].shape[2] = R;
            et[2].stride[0] = N * R; et[2].stride[1] = R; et[2].stride[2] = 1;
            et[3].data = sc.data(); et[3].dtype = RAD_F32; et[3].rank = 2;
            et[3].shape[0] = S; et[3].shape[1] = N; et[3].stride[0] = N; et[3].stride[1] = 1;
            et[4].data = (r == 0 ? y_sum.data() : y_p.data()); et[4].dtype = RAD_F32; et[4].rank = 2;
            et[4].shape[0] = M; et[4].shape[1] = N; et[4].stride[0] = N; et[4].stride[1] = 1;
            RadArgs eargs{}; eargs.p = ep; eargs.n_p = 5; eargs.t = et; eargs.n_t = 5;
            REQUIRE_EQ(impl.second(&eargs, nullptr), RAD_OK);
            if (r > 0) {
                for (int64_t m = 0; m < M; ++m)
                    if (kSlots[m] >= 0)
                        for (int64_t n = 0; n < N; ++n)
                            y_sum[(size_t)(m * N + n)] += y_p[(size_t)(m * N + n)];
            }
        }

        double max_err = 0.0, max_delta = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            const int32_t sl = kSlots[m];
            for (int64_t n = 0; n < N; ++n) {
                const size_t idx = (size_t)(m * N + n);
                if (sl < 0) {
                    uint32_t b0 = 0, b1 = 0;
                    std::memcpy(&b0, &y_base[idx], 4);
                    std::memcpy(&b1, &y_sum[idx], 4);
                    CHECK_EQ(b0, b1);
                    continue;
                }
                double delta = 0.0;
                for (int64_t j = 0; j < rank; ++j) {
                    double ax = 0.0;
                    for (int64_t k = 0; k < K_full; ++k)
                        ax += (double)a_full[(size_t)sl][(size_t)(j * K_full + k)] *
                              (double)x_full[(size_t)(m * K_full + k)];
                    delta += (double)b_full[(size_t)sl][(size_t)(n * rank + j)] * ax;
                }
                delta *= (double)kScales[sl];
                max_err = std::max(max_err, std::fabs((double)y_sum[idx] - ((double)y_base[idx] + delta)));
                max_delta = std::max(max_delta, std::fabs(delta));
            }
        }
        CHECK(max_err < 0.05 * max_delta + 1e-3);
    }
}

RAD_TEST_MAIN()
