/* think_loop_guard_test.cpp -- OMNI-ONLY (DO NOT UPSTREAM):
 * Omni-Only: true (do not upstream)
 *
 * Comprehensive CPU-only unit & adversarial test suite for v3.3.0 Arm B2-Net Thinking-Only
 * Loop Breaker, Universal Remaining-Budget Safety Net, and Opt-In Soft Ceiling
 * (`core/think_loop_guard.{h,cpp}`).
 */
#include "rad_test.h"

#include "fleet/config.h"
#include "rad_core.h"
#include "server/metrics.h"

#ifdef RAD_OMNI_ONLY
#include "think_loop_guard.h"
#endif

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

using namespace rad;

namespace {

int parse_cli(std::initializer_list<const char*> extra, Config* c) {
    std::vector<const char*> argv;
    argv.push_back("radiance");
    argv.push_back("--model");
    argv.push_back("/tmp/dummy.rad");
    for (const char* a : extra) argv.push_back(a);
    std::vector<char*> mut;
    mut.reserve(argv.size());
    for (const char* a : argv) mut.push_back(const_cast<char*>(a));
    return config_parse(static_cast<int>(mut.size()), mut.data(), c);
}

#ifdef RAD_OMNI_ONLY

ReasoningSpan make_qwen_span(bool starts_open = true) {
    ReasoningSpan s{};
    s.open        = 248068; /* <think> */
    s.close       = 248069; /* </think> */
    s.starts_open = starts_open;
    s.set_open_seq(&s.open, 1);
    s.set_close_seq(&s.close, 1);
    return s;
}

ReasoningSpan make_nemo_span(bool starts_open = false) {
    ReasoningSpan s{};
    s.open        = 34; /* [THINK] */
    s.close       = 35; /* [/THINK] */
    s.starts_open = starts_open;
    s.set_open_seq(&s.open, 1);
    s.set_close_seq(&s.close, 1);
    return s;
}

ReasoningSpan make_multitok_span(bool starts_open = true) {
    /* 3-token BPE close sequence: </ (901), think (902), > (903); open: < (801), think (802), > (803) */
    ReasoningSpan s{};
    const int32_t open_seq[3]  = { 801, 802, 803 };
    const int32_t close_seq[3] = { 901, 902, 903 };
    s.starts_open = starts_open;
    s.set_open_seq(open_seq, 3);
    s.set_close_seq(close_seq, 3);
    return s;
}

CastMuseChannelInfo make_muse_info() {
    CastMuseChannelInfo info{};
    info.eom_tok   = 200007; /* <|eom|> */
    info.eot_tok   = 200008; /* <|eot|> */
    info.start_tok = 200022; /* <|start|> */
    info.msg_tok   = 200023; /* <|message|> */
    info.header_pieces[10] = "assistant";
    info.header_pieces[11] = " ";
    info.header_pieces[12] = "to=";
    info.header_pieces[13] = "self";
    info.header_pieces[14] = "user";
    info.header_pieces[15] = "commentary";
    info.header_pieces[16] = "\n";
    return info;
}

std::vector<int32_t> make_unique_tokens(int n, int32_t base = 10000) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out.push_back(base + i);
    return out;
}

/* Generate `n` tokens whose trailing 512-token window has approximately `target_unique` distinct
 * 4-grams WITHOUT repeating any 32-token span 3x verbatim: uses a controlled pool of distinct
 * 4-token blocks shuffled deterministically so consecutive 32-token blocks do not repeat 3x. */
std::vector<int32_t> make_controlled_novelty_stream(int n, int pool_blocks, int32_t base = 5000) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(n));
    uint64_t rng = 0x123456789ABCDEF0ull ^ static_cast<uint64_t>(pool_blocks * 2654435761u);
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
    };
    while (static_cast<int>(out.size()) < n) {
        const int b = static_cast<int>(next_u32() % static_cast<uint32_t>(pool_blocks));
        for (int k = 0; k < 4 && static_cast<int>(out.size()) < n; ++k) {
            out.push_back(base + b * 4 + k);
        }
    }
    return out;
}

/* Build a thinking prefix of length `n` (>= 1536) whose trailing 512 tokens sit in the
 * active-degradation novelty band [0.30, 0.50) — above LowNoveltyLoop (< 0.28) and below
 * VerbatimLoop's active novelty co-gate (< 0.60) — with zero 32-token verbatim repeats. */
std::vector<int32_t> make_active_loop_prefix(int n, int32_t base = 50000) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(n));
    const int head = std::max(0, n - 512);
    for (int i = 0; i < head; ++i) out.push_back(base + i);
    const std::vector<int32_t> tail = make_controlled_novelty_stream(n - head, 12, base + 200000);
    out.insert(out.end(), tail.begin(), tail.end());
    return out;
}

#endif /* RAD_OMNI_ONLY */

} /* namespace */

#ifdef RAD_OMNI_ONLY

/* 1. Verbatim span L=48 x 3 & L=32 x 4 non-overlapping triggers (at >= 1536 think tokens,
 *    trailing 512-tok unique 4-gram ratio < 0.60, W_verbatim = 1536, max consecutive gap <= 512) +
 *    negative tests (early < 1536 floor / hif_mc_01 regression, high-novelty working-draft re-reads
 *    hif_mc_07/hif_lk_01/hif_lk_02/hif_wc_02, distant gap > 512, overlapping repeats, wrap-around,
 *    dual L=48/L=32 non-shadowing, and hash collision). */
TEST(think_loop_guard_verbatim_positive_and_negative_cases) {
    ThinkLoopGuardConfig cfg{};
    CHECK_EQ(cfg.verbatim_window, 1536u);
    CHECK_EQ(cfg.verbatim_min_think_tok, 1536u);
    CHECK_EQ(cfg.verbatim_min_repeats, 3u);
    CHECK_EQ(cfg.verbatim_min_repeats_l32, 4u);
    CHECK_EQ(cfg.verbatim_max_gap, 512u);
    CHECK(std::fabs(cfg.verbatim_max_novelty - 0.60f) < 1e-6f);

    /* 1a. L = 32 repeating 4 non-overlapping times (once >= 1536 think tokens & novelty < 0.60)
     *     triggers; 3 repeats of L = 32 MUST NOT trigger! */
    {
        ThinkLoopGuardDetector det;
        for (int32_t t : make_active_loop_prefix(1536, 50000)) det.push(t);
        std::vector<int32_t> pat(32);
        for (int i = 0; i < 32; ++i) pat[i] = 1000 + i;

        /* 3 repeats -> must NOT trigger (requires 4 for L = 32) */
        for (int rep = 0; rep < 3; ++rep) {
            for (int32_t t : pat) {
                det.push(t);
                CHECK(!det.check_verbatim(cfg));
            }
        }
        /* 4th repeat -> triggers on exact last token of 4th copy (novelty in [0.28, 0.60)) */
        uint32_t span = 0, reps = 0;
        for (int i = 0; i < 31; ++i) {
            det.push(pat[i]);
            CHECK(!det.check_verbatim(cfg));
        }
        det.push(pat[31]);
        const float nov = static_cast<float>(det.unique_4grams()) / 509.0f;
        CHECK(nov >= 0.28f && nov < 0.60f);
        CHECK(!det.check_novelty(cfg));
        CHECK(det.check_verbatim(cfg, &span, &reps));
        CHECK_EQ(span, 32u);
        CHECK_EQ(reps, 4u);
    }

    /* 1b. L = 48 repeating 3 non-overlapping times (once >= 1536 think tokens & novelty < 0.60)
     *     triggers on exact last token of 3rd copy (i = 47), NOT prematurely at i = 31! */
    {
        ThinkLoopGuardDetector det;
        for (int32_t t : make_active_loop_prefix(1536, 60000)) det.push(t);
        std::vector<int32_t> pat48(48);
        for (int i = 0; i < 48; ++i) pat48[i] = 2000 + i;

        for (int rep = 0; rep < 2; ++rep) {
            for (int32_t t : pat48) {
                det.push(t);
                CHECK(!det.check_verbatim(cfg));
            }
        }
        for (int i = 0; i < 47; ++i) {
            det.push(pat48[i]);
            CHECK(!det.check_verbatim(cfg));
        }
        det.push(pat48[47]);
        const float nov = static_cast<float>(det.unique_4grams()) / 509.0f;
        CHECK(nov >= 0.28f && nov < 0.60f);
        uint32_t span = 0, reps = 0;
        CHECK(det.check_verbatim(cfg, &span, &reps));
        CHECK(span >= 48u);
        CHECK_EQ(reps, 3u);
    }

    /* 1c. Overlapping repeats must NOT falsely double-count:
     *     With floor + novelty satisfied, 127 identical tokens have 3 non-overlapping 32-tok spans
     *     and 2 non-overlapping 48-tok spans -> MUST NOT trigger; 128th token forms 4 non-overlapping
     *     32-tok spans -> triggers! */
    {
        ThinkLoopGuardDetector det;
        for (int32_t t : make_active_loop_prefix(1536, 70000)) det.push(t);
        for (int i = 0; i < 127; ++i) {
            det.push(777);
            CHECK(!det.check_verbatim(cfg));
        }
        det.push(777);
        uint32_t span = 0, reps = 0;
        CHECK(det.check_verbatim(cfg, &span, &reps));
        CHECK_EQ(reps, 4u);
    }

    /* 1d. Ring wrap-around (> 4096 tokens) + max consecutive gap (> 512) rejection:
     *     Occurrence 1 of an L = 48 block, followed by a 600-token gap (> verbatim_max_gap=512,
     *     still low novelty!), then Occurrence 2 and 3 -> MUST NOT trigger! A 3rd tight occurrence
     *     within gap <= 512 (after ring wrap-around > 4096) DOES trigger! */
    {
        ThinkLoopGuardDetector det;
        std::vector<int32_t> pat48(48);
        for (int i = 0; i < 48; ++i) pat48[i] = 3000 + i;

        for (int32_t t : make_active_loop_prefix(4100, 50000)) det.push(t);
        for (int32_t t : pat48) det.push(t);
        /* 600-token low-novelty gap (> 512 max_gap) between copy 1 and copy 2 */
        for (int32_t t : make_controlled_novelty_stream(600, 12, 310000)) {
            det.push(t);
            CHECK(!det.check_verbatim(cfg));
        }
        for (int rep = 0; rep < 2; ++rep) {
            for (int32_t t : pat48) {
                det.push(t);
                CHECK(!det.check_verbatim(cfg));
            }
        }
        /* Now a 3rd consecutive copy within gap <= 512 DOES trigger! */
        for (int i = 0; i < 47; ++i) {
            det.push(pat48[i]);
            CHECK(!det.check_verbatim(cfg));
        }
        det.push(pat48[47]);
        uint32_t span = 0, reps = 0;
        CHECK(det.check_verbatim(cfg, &span, &reps));
        CHECK(span >= 48u);
        CHECK_EQ(reps, 3u);
    }

    /* 1e. Hash-collision negative test (above 1536 floor & low novelty): force identical 64-bit
     *     span_hash_ and bucket linkage across 4 non-overlapping slots holding DIFFERENT token IDs
     *     -> exact memcmp MUST reject! */
    {
        ThinkLoopGuardDetector det;
        for (int32_t t : make_active_loop_prefix(1700, 80000)) det.push(t);
        const uint16_t s0 = static_cast<uint16_t>((det.ring_pos_ - 1u) & ThinkLoopGuardDetector::kRingMask);
        const uint16_t s1 = static_cast<uint16_t>((s0 - 60u) & ThinkLoopGuardDetector::kRingMask);
        const uint16_t s2 = static_cast<uint16_t>((s0 - 120u) & ThinkLoopGuardDetector::kRingMask);
        const uint16_t s3 = static_cast<uint16_t>((s0 - 180u) & ThinkLoopGuardDetector::kRingMask);
        const uint64_t h0 = det.span_hash_[s0];
        det.span_hash_[s1] = h0;
        det.span_hash_[s2] = h0;
        det.span_hash_[s3] = h0;
        det.next_[s0]      = s1;
        det.next_[s1]      = s2;
        det.next_[s2]      = s3;
        det.next_[s3]      = ThinkLoopGuardDetector::kEmpty;
        CHECK(!det.check_verbatim(cfg));
    }

    /* 1f. Live R9700 Gate 4 regressions (`hif_mc_01` + Re-Gate #1 `hif_mc_07`/`hif_lk_01`/`hif_lk_02`/`hif_wc_02`):
     *     - 3x re-quote of a 35-token draft paragraph at ~500 think tokens -> MUST NOT trigger!
     *     - Even 3x 48-token or 4x 32-token repeats at ~500 think tokens (< 1536 floor) -> MUST NOT trigger!
     *     - High-novelty (>= 0.78) working-draft re-reads: 3x 48-token draft quotes separated by
     *       fresh reasoning at 1,600-3,500 think tokens -> MUST NOT trigger (committed OR speculative)!
     *     - Dual-tracker independence: an intervening 32-tok suffix match at gap 32 must NOT
     *       shadow an L = 48 match at gap 48. */
    {
        /* (i) hif_mc_01: 3x re-quote of 35-token draft at ~500 think tokens */
        ThinkLoopGuardDetector det;
        std::vector<int32_t> draft35(35);
        for (int i = 0; i < 35; ++i) draft35[i] = 4100 + i;
        for (int i = 0; i < 200; ++i) det.push(90000 + i);
        for (int rep = 0; rep < 3; ++rep) {
            for (int32_t t : draft35) {
                det.push(t);
                CHECK(!det.check_verbatim(cfg));
            }
            for (int i = 0; i < 80; ++i) {
                det.push(91000 + rep * 100 + i);
                CHECK(!det.check_verbatim(cfg));
            }
        }
        CHECK(det.total_think() > 500u && det.total_think() < 1536u);

        /* (ii) Early < 1536 floor protects even 4x 48-token tight blocks */
        ThinkLoopGuardDetector det_early;
        for (int i = 0; i < 400; ++i) det_early.push(95000 + i);
        for (int rep = 0; rep < 4; ++rep) {
            for (int i = 0; i < 48; ++i) {
                det_early.push(4200 + i);
                CHECK(!det_early.check_verbatim(cfg));
            }
        }

        /* (iii) Re-Gate #1 working-draft re-reads (hif_mc_07 / hif_lk_01 / hif_lk_02 / hif_wc_02):
         *       3x 48-token draft paragraph re-quotes separated by 200-400 tokens of fresh reasoning
         *       at ~2,200 think tokens (trailing 512-tok unique 4-gram ratio >= 0.78) -> MUST NOT trigger
         *       on EITHER committed check_verbatim() OR speculative probe_draft_chain()! */
        ThinkLoopGuardDetector det_hi_nov;
        std::vector<int32_t> draft48(48);
        for (int i = 0; i < 48; ++i) draft48[i] = 4400 + i;
        for (int i = 0; i < 1600; ++i) det_hi_nov.push(100000 + i);
        for (int rep = 0; rep < 2; ++rep) {
            for (int32_t t : draft48) det_hi_nov.push(t);
            for (int i = 0; i < 250; ++i) det_hi_nov.push(110000 + rep * 300 + i);
        }
        for (int i = 0; i < 46; ++i) det_hi_nov.push(draft48[i]);
        const int32_t tail48[2] = { draft48[46], draft48[47] };
        uint32_t u_probe = 0;
        CHECK_EQ(det_hi_nov.probe_draft_chain(tail48, 2, cfg, nullptr, nullptr, &u_probe),
                 ThinkGuardTrigger::None);
        CHECK(static_cast<float>(u_probe) / 509.0f >= 0.78f);
        det_hi_nov.push(draft48[46]);
        det_hi_nov.push(draft48[47]);
        CHECK_EQ(det_hi_nov.unique_4grams(), u_probe);
        CHECK(!det_hi_nov.check_verbatim(cfg));

        /* (iv) Genuine active cyclic verbatim loop (period 160 <= 512, 3x copies at >= 1536 tokens,
         *      natural novelty ~0.38 < 0.60 and >= 0.28) -> MUST trigger VerbatimLoop identically on
         *      BOTH speculative probe_draft_chain() AND committed check_verbatim()! */
        ThinkLoopGuardDetector det_cyc;
        for (int i = 0; i < 1536; ++i) det_cyc.push(130000 + i);
        std::vector<int32_t> cyc160(160);
        for (int i = 0; i < 160; ++i) cyc160[i] = 4600 + i;
        for (int rep = 0; rep < 2; ++rep)
            for (int32_t t : cyc160) det_cyc.push(t);
        for (int i = 0; i < 158; ++i) det_cyc.push(cyc160[i]);
        const int32_t tail160[2] = { cyc160[158], cyc160[159] };
        uint32_t sp_p = 0, rp_p = 0, u_p = 0;
        CHECK_EQ(det_cyc.probe_draft_chain(tail160, 2, cfg, &sp_p, &rp_p, &u_p),
                 ThinkGuardTrigger::VerbatimLoop);
        CHECK(sp_p >= 48u);
        CHECK_EQ(rp_p, 3u);
        CHECK(static_cast<float>(u_p) / 509.0f >= 0.28f && static_cast<float>(u_p) / 509.0f < 0.60f);
        det_cyc.push(cyc160[158]);
        det_cyc.push(cyc160[159]);
        CHECK_EQ(det_cyc.unique_4grams(), u_p);
        uint32_t sp_c = 0, rp_c = 0;
        CHECK(det_cyc.check_verbatim(cfg, &sp_c, &rp_c));
        CHECK_EQ(sp_c, sp_p);
        CHECK_EQ(rp_c, rp_p);

        /* (v) Non-shadowing: copy 1 of pat48, copy 2 of pat48, a 32-tok suffix only,
         *     then copy 3 of pat48 -> L=48 tracker still finds all 3 copies of pat48! */
        ThinkLoopGuardDetector det_ns;
        for (int32_t t : make_active_loop_prefix(1536, 120000)) det_ns.push(t);
        std::vector<int32_t> pat48(48);
        for (int i = 0; i < 48; ++i) pat48[i] = 4300 + i;
        for (int32_t t : pat48) det_ns.push(t);
        for (int i = 0; i < 20; ++i) det_ns.push(125000 + i);
        for (int32_t t : pat48) det_ns.push(t);
        /* Intervening 32-tok suffix only (differs in preceding 16 tokens) */
        for (int i = 0; i < 16; ++i) det_ns.push(126000 + i);
        for (int i = 16; i < 48; ++i) det_ns.push(pat48[i]);
        /* Now 3rd full copy of pat48: gap from copy 2 is >= 96, gap from suffix is 48 */
        for (int i = 0; i < 47; ++i) det_ns.push(pat48[i]);
        det_ns.push(pat48[47]);
        uint32_t sp = 0, rp = 0;
        CHECK(det_ns.check_verbatim(cfg, &sp, &rp));
        CHECK(sp >= 48u);
        CHECK_EQ(rp, 3u);
    }
}

/* 2. Sustained 512-token low-novelty 4-gram check:
 *    - Exact O(1) incremental unique_4grams() parity with brute-force std::set over 5000 tokens.
 *    - Early < 1024 DP table does NOT fire.
 *    - 1024..2047: 26.5% does NOT fire (cf_1505_E guard), < 25% DOES fire.
 *    - >= 2048: 35% does NOT fire, < 28% DOES fire. */
TEST(think_loop_guard_novelty_exact_parity_and_thresholds) {
    ThinkLoopGuardConfig cfg{};

    /* 2a. Exact O(1) incremental unique_4grams() parity vs std::set across evictions & wrap-around. */
    {
        ThinkLoopGuardDetector det;
        std::vector<int32_t> stream = make_controlled_novelty_stream(5000, 90, 4000);
        for (size_t i = 0; i < stream.size(); ++i) {
            det.push(stream[i]);
            if (i + 1u == 512u || i + 1u == 1000u || i + 1u == 2048u ||
                i + 1u == 4096u || i + 1u == 5000u) {
                std::set<std::array<int32_t, 4>> ref;
                const size_t start = i + 1u - 512u;
                for (size_t j = 0; j < 509u; ++j) {
                    ref.insert({ stream[start + j], stream[start + j + 1],
                                 stream[start + j + 2], stream[start + j + 3] });
                }
                CHECK_EQ(det.unique_4grams(), static_cast<uint32_t>(ref.size()));
            }
        }
    }

    /* 2b. Early < 1024 DP table with very low novelty (< 20%) MUST NOT trigger novelty detector. */
    {
        ThinkLoopGuardDetector det;
        std::vector<int32_t> low = make_controlled_novelty_stream(1023, 6, 9000);
        for (int32_t t : low) {
            det.push(t);
            CHECK(!det.check_novelty(cfg));
        }
        /* Token 1024 pushes total_think_ to 1024 -> now < 25% DOES trigger! */
        det.push(9000);
        uint32_t u4 = 0;
        CHECK(det.check_novelty(cfg, &u4));
        CHECK(static_cast<float>(u4) / 509.0f < 0.25f);
    }

    /* 2c. 1024 <= think_tokens < 2048: ratio ~26.5% (in [0.25, 0.28)) MUST NOT fire before 2048,
     *     and MUST fire as soon as think_tokens reaches 2048 (threshold relaxes 0.25 -> 0.28). */
    {
        ThinkLoopGuardDetector det;
        /* Push 1536 unique tokens first, then 512 tokens with exact unique 4-grams = 135 (26.52%).
         * Build 135 distinct 4-grams in a 512-token segment: 135 unique tokens followed by a
         * repeating 4-token cycle (non-32-tok? wait: 4-token cycle of length 377 would repeat
         * 32-tok verbatim, so we check `check_novelty` directly here!). */
        for (int i = 0; i < 1535; ++i) det.push(100000 + i);
        /* Build a 512-token tail with ~135 unique 4-grams (ratio 0.2652 in [0.25, 0.28)):
         * 130 fresh unique tokens (127 unique 4-grams) + 382 tokens cycling a 4-tok block (+8 4-grams = 135). */
        std::vector<int32_t> mid_tail;
        mid_tail.reserve(512);
        for (int i = 0; i < 130; ++i) mid_tail.push_back(200000 + i);
        for (int i = 0; i < 382; ++i) mid_tail.push_back(300000 + (i % 4));
        for (int32_t t : mid_tail) det.push(t);
        CHECK_EQ(det.total_think(), 2047u);
        uint32_t u4_2047 = 0;
        const bool fire_2047 = det.check_novelty(cfg, &u4_2047);
        const float r_2047 = static_cast<float>(u4_2047) / 509.0f;
        CHECK(r_2047 >= 0.25f && r_2047 < 0.28f);
        CHECK(!fire_2047);

        /* Push 1 more token from the same 4-tok cycle -> total_think == 2048, ratio < 0.28 -> FIRES! */
        det.push(300000 + (382 % 4));
        CHECK_EQ(det.total_think(), 2048u);
        uint32_t u4_2048 = 0;
        CHECK(det.check_novelty(cfg, &u4_2048));
        CHECK(static_cast<float>(u4_2048) / 509.0f < 0.28f);
    }

    /* 2d. >= 2048 tokens with >= 35% unique 4-grams MUST NOT fire. */
    {
        ThinkLoopGuardDetector det;
        for (int i = 0; i < 2048; ++i) det.push(400000 + i);
        /* Append 512 tokens with ~200 unique 4-grams (~39.3% novelty). */
        for (int i = 0; i < 200; ++i) det.push(500000 + i);
        for (int i = 0; i < 312; ++i) det.push(600000 + (i % 4));
        uint32_t u4 = 0;
        const bool fired = det.check_novelty(cfg, &u4);
        CHECK(static_cast<float>(u4) / 509.0f > 0.35f);
        CHECK(!fired);
    }
}

/* 3. Universal remaining-budget safety net across max_tokens in {64, 128, 256, 512, 1024, 2048,
 *    4096, 8192, 16384} + opt-in --think-soft-ceiling. */
TEST(think_loop_guard_safety_net_and_soft_ceiling) {
    ThinkLoopGuardConfig cfg{};
    cfg.loop_breaker_enabled = false;
    cfg.safety_net_enabled   = true;
    cfg.soft_ceiling         = 0;

    /* Tiny max_tokens < 1024 MUST NOT trigger safety net (reserve == 0). */
    for (int64_t mt : { int64_t(0), int64_t(64), int64_t(128), int64_t(256), int64_t(512), int64_t(1023) }) {
        CHECK_EQ(cfg.safety_net_reserve(mt), (int64_t)0);
    }
    CHECK_EQ(cfg.safety_net_reserve(1024),  (int64_t)153);
    CHECK_EQ(cfg.safety_net_reserve(2048),  (int64_t)307);
    CHECK_EQ(cfg.safety_net_reserve(4096),  (int64_t)614);
    CHECK_EQ(cfg.safety_net_reserve(8192),  (int64_t)1228);
    CHECK_EQ(cfg.safety_net_reserve(16384), (int64_t)2048);
    CHECK_EQ(cfg.safety_net_reserve(32768), (int64_t)2048);

    const ReasoningSpan qspan = make_qwen_span(/*starts_open=*/true);
    const std::vector<int32_t> prompt = { 1, 2, 248068 };

    /* Verify exact boundary triggering for max_tokens in {64, 512, 2048, 4096, 8192, 16384}. */
    struct Case { int64_t max_tok; int64_t expect_trig_at; };
    const Case cases[] = {
        { 64,    -1 },
        { 512,   -1 },
        { 2048,  2048 - 307 },
        { 4096,  4096 - 614 },
        { 8192,  8192 - 1228 },
        { 16384, 14336 },
    };
    for (const Case& tc : cases) {
        ThinkLoopGuardSeq seq;
        seq.init_span(qspan, prompt, /*probe_prompt_open=*/false, /*effort_off=*/false,
                      /*loop_breaker_enabled=*/false);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);

        std::vector<ThinkGuardRowAction> acts;
        ThinkGuardStepPlan sp{};
        if (tc.expect_trig_at < 0) {
            CHECK(!seq.plan_step(cfg, nullptr, tc.max_tok - 1, tc.max_tok, 0, 1,
                                 nullptr, 0, nullptr, false, false, &acts, &sp));
            CHECK(acts.empty());
        } else {
            /* 1 token before boundary -> NO trigger */
            CHECK(!seq.plan_step(cfg, nullptr, tc.expect_trig_at - 1, tc.max_tok, 0, 1,
                                 nullptr, 0, nullptr, false, false, &acts, &sp));
            CHECK(acts.empty());
            /* Exact boundary -> triggers SafetyNet and forces </think> (248069) */
            CHECK(seq.plan_step(cfg, nullptr, tc.expect_trig_at, tc.max_tok, 0, 1,
                                nullptr, 0, nullptr, false, false, &acts, &sp));
            REQUIRE_EQ(acts.size(), 1u);
            CHECK_EQ(acts[0].row, 0);
            CHECK_EQ(acts[0].tok, 248069);
            CHECK_EQ(acts[0].reason, ThinkGuardTrigger::SafetyNet);
        }
    }

    /* Opt-in --think-soft-ceiling N = 500 triggers at think_tokens == 500, not 499. */
    {
        ThinkLoopGuardConfig c2{};
        c2.loop_breaker_enabled = false;
        c2.safety_net_enabled   = false;
        c2.soft_ceiling         = 500;

        ThinkLoopGuardSeq seq;
        seq.init_span(qspan, prompt, false, false, false);
        const std::vector<int32_t> body = make_unique_tokens(499, 100);
        seq.sync_committed(body, c2, nullptr);
        CHECK_EQ(seq.think_tokens(), (int64_t)499);

        std::vector<ThinkGuardRowAction> acts;
        ThinkGuardStepPlan sp{};
        CHECK(!seq.plan_step(c2, nullptr, 499, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, &sp));

        const int32_t t500 = 9999;
        (void)seq.commit_tokens(&t500, 1, nullptr, nullptr, c2, nullptr);
        CHECK_EQ(seq.think_tokens(), (int64_t)500);
        CHECK(seq.plan_step(c2, nullptr, 500, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, &sp));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 248069);
        CHECK_EQ(acts[0].reason, ThinkGuardTrigger::SoftCeiling);
    }
}

/* 4. Phase FSM: pre-opened vs inline <think>, closed-think prompt, non-thinking model,
 *    effort=off, Muse to=self vs to=user, zero action after EXITED_THINK (even on verbatim loops
 *    or literal </think> inside visible code), and multi-turn omni_5 reset! */
TEST(think_loop_guard_fsm_scoping_and_multiturn_reset) {
    ThinkLoopGuardConfig cfg{};

    /* 4a. Non-thinking model (empty ReasoningSpan) -> Disabled (0 overhead). */
    {
        ThinkLoopGuardSeq seq;
        seq.init_span(ReasoningSpan{}, { 1, 2, 3 }, true, false, true);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::Disabled);
        CHECK(seq.detector() == nullptr);
        std::vector<ThinkGuardRowAction> acts;
        CHECK(!seq.plan_step(cfg, nullptr, 15000, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, nullptr));
    }

    /* 4b. Thinking-OFF prompt already closed (<think>\n\n</think>\n\n) -> Disabled. */
    {
        const ReasoningSpan qspan = make_qwen_span(/*starts_open=*/false);
        const std::vector<int32_t> closed_prompt = { 10, 248068, 198, 248069, 198 };
        ThinkLoopGuardSeq seq;
        seq.init_span(qspan, closed_prompt, true, false, true);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::Disabled);
        /* Even if visible output emits literal <think> + 3x verbatim loop, NEVER fires! */
        std::vector<int32_t> vis;
        vis.push_back(248068);
        for (int rep = 0; rep < 4; ++rep)
            for (int i = 0; i < 32; ++i) vis.push_back(700 + i);
        seq.sync_committed(vis, cfg, nullptr);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::Disabled);
        std::vector<ThinkGuardRowAction> acts;
        CHECK(!seq.plan_step(cfg, nullptr, 15000, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, nullptr));
    }

    /* 4c. Inline [THINK] on token 0 (NemoChonk): starts Idle -> InThink on [THINK] -> ExitedThink on [/THINK].
     *     Once ExitedThink, visible code loops + remaining-budget=0 produce ZERO actions! */
    {
        const ReasoningSpan nspan = make_nemo_span(/*starts_open=*/false);
        ThinkLoopGuardSeq seq;
        seq.init_span(nspan, { 1, 2, 3 }, false, false, true);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::Idle);

        const int32_t open_t = 34;
        (void)seq.commit_tokens(&open_t, 1, nullptr, nullptr, cfg, nullptr);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);

        const int32_t close_t = 35;
        const ThinkGuardCommitEvent ev = seq.commit_tokens(&close_t, 1, nullptr, nullptr, cfg, nullptr);
        CHECK(ev.exited_think);
        CHECK_EQ(ev.closed_by, ThinkGuardTrigger::None); /* natural close -> 0 guard counter */
        CHECK_EQ(seq.phase(), ThinkGuardPhase::ExitedThink);
        CHECK(seq.detector() == nullptr); /* detector released on exit */

        /* Feed a massive verbatim loop + literal [THINK] + [/THINK] in visible answer! */
        std::vector<int32_t> vis_loop;
        vis_loop.push_back(34);
        for (int rep = 0; rep < 5; ++rep)
            for (int i = 0; i < 32; ++i) vis_loop.push_back(500 + i);
        vis_loop.push_back(35);
        (void)seq.commit_tokens(vis_loop.data(), static_cast<int>(vis_loop.size()),
                                nullptr, nullptr, cfg, nullptr);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::ExitedThink);
        std::vector<ThinkGuardRowAction> acts;
        CHECK(!seq.plan_step(cfg, nullptr, 16380, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, nullptr));
        CHECK(acts.empty());

        /* Multi-turn omni_5 tool-loop reset -> Turn 2 starts fresh! */
        seq.reset_turn_span(nspan, { 1, 2, 3, 99, 100 }, false, false, true);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::Idle);
        CHECK_EQ(seq.output_seen(), 0u);
        (void)seq.commit_tokens(&open_t, 1, nullptr, nullptr, cfg, nullptr);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);
        CHECK(seq.plan_step(cfg, nullptr, 14336, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, nullptr));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 35);
    }

    /* 4d. Inline model declines to open <think> on token 0 -> immediately ExitedThink (0 touch). */
    {
        const ReasoningSpan nspan = make_nemo_span(/*starts_open=*/false);
        ThinkLoopGuardSeq seq;
        seq.init_span(nspan, { 1, 2, 3 }, false, false, true);
        const int32_t ans_tok = 42;
        (void)seq.commit_tokens(&ans_tok, 1, nullptr, nullptr, cfg, nullptr);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::ExitedThink);
    }

    /* 4e. Muse Glimmer 1.5 (`to=self<|message|>` -> `<|eom|>`): triggers in `to=self`, NEVER in `to=user`. */
    {
        const CastMuseChannelInfo minfo = make_muse_info();
        /* Prompt ends at `<|start|>assistant` */
        const std::vector<int32_t> prompt = { 200022, 10 };
        ThinkLoopGuardSeq seq;
        seq.init_muse(minfo, prompt, false, true);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::Idle);

        /* Model opens ` to=self<|message|>` */
        const int32_t self_hdr[4] = { 11, 12, 13, 200023 };
        (void)seq.commit_tokens(self_hdr, 4, nullptr, nullptr, cfg, &minfo);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);

        /* SafetyNet fires `<|eom|>` (200007) inside `to=self` */
        std::vector<ThinkGuardRowAction> acts;
        ThinkGuardStepPlan sp{};
        CHECK(seq.plan_step(cfg, &minfo, 14336, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, &sp));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 200007);

        const int32_t eom = 200007;
        const int32_t r0 = 0;
        const ThinkGuardCommitEvent ev = seq.commit_tokens(&eom, 1, &r0, &sp, cfg, &minfo);
        CHECK(ev.exited_think);
        CHECK_EQ(ev.closed_by, ThinkGuardTrigger::SafetyNet);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::ExitedThink);

        /* Subsequent `to=user<|message|>` visible answer is 100% untouched! */
        const int32_t user_hdr[5] = { 200022, 10, 11, 12, 14 };
        (void)seq.commit_tokens(user_hdr, 5, nullptr, nullptr, cfg, &minfo);
        acts.clear();
        CHECK(!seq.plan_step(cfg, &minfo, 16000, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, &sp));
        CHECK(acts.empty());
    }
}

/* 5. Multi-token BPE close sequence (3 tokens: `</`, `think`, `>`) fed step-by-step across both
 *    plain decode and speculative decode, with zero duplicate tokens! */
TEST(think_loop_guard_multitoken_close_sequence) {
    ThinkLoopGuardConfig cfg{};
    cfg.loop_breaker_enabled = false;
    cfg.safety_net_enabled   = true;

    const ReasoningSpan mspan = make_multitok_span(/*starts_open=*/true);
    ThinkLoopGuardSeq seq;
    seq.init_span(mspan, { 801, 802, 803 }, false, false, false);
    CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);

    /* Step 1 (plain decode): hits SafetyNet at 14336 -> forces close_seq[0] = 901 (not final yet). */
    std::vector<ThinkGuardRowAction> acts;
    ThinkGuardStepPlan sp{};
    CHECK(seq.plan_step(cfg, nullptr, 14336, 16384, 0, 1, nullptr, 0, nullptr, false, false, &acts, &sp));
    REQUIRE_EQ(acts.size(), 1u);
    CHECK_EQ(acts[0].tok, 901);
    CHECK(!sp.any_final);
    const int32_t t0 = 901, r0 = 0;
    ThinkGuardCommitEvent ev = seq.commit_tokens(&t0, 1, &r0, &sp, cfg, nullptr);
    CHECK(!ev.exited_think);
    CHECK_EQ(ev.closed_by, ThinkGuardTrigger::None);
    CHECK_EQ(seq.force_pos(), 1u);

    /* Step 2 (speculative 3 drafts `[902, 903, 4444]`):
     *   row 0 forces 902 (matches draft 0!) ->
     *   row 1 forces 903 (matches draft 1!, FINAL!) ->
     *   row 2 is AFTER close -> MUST NOT BE FORCED! */
    acts.clear();
    const int32_t drafts[3] = { 902, 903, 4444 };
    CHECK(seq.plan_step(cfg, nullptr, 14337, 16384, 10, 4, drafts, 3, nullptr, false, true, &acts, &sp));
    REQUIRE_EQ(acts.size(), 2u);
    CHECK_EQ(acts[0].row, 10);
    CHECK_EQ(acts[0].tok, 902);
    CHECK_EQ(acts[1].row, 11);
    CHECK_EQ(acts[1].tok, 903);
    CHECK(sp.any_final && sp.row_final[1]);
    CHECK(!sp.row_forced[2]);
    CHECK(!sp.row_forced[3]);

    /* Commit `[902, 903, 4444, 5555]` -> completes close on 903, increments SafetyNet once! */
    const int32_t committed[4] = { 902, 903, 4444, 5555 };
    const int32_t ridx[4]      = { 0, 1, 2, 3 };
    ev = seq.commit_tokens(committed, 4, ridx, &sp, cfg, nullptr);
    CHECK(ev.exited_think);
    CHECK_EQ(ev.closed_by, ThinkGuardTrigger::SafetyNet);
    CHECK_EQ(seq.phase(), ThinkGuardPhase::ExitedThink);
    CHECK_EQ(seq.force_pos(), 0u);
}

/* 6. DFlash2 / MTP speculative multi-token step integration test:
 *    - Mid-step verbatim loop completes on draft 1 (out of 7 DFlash2 drafts) -> forces </think>
 *      at row 2, truncating post-trigger drafts d2..d6 cleanly!
 *    - Speculative draft equals </think> at row 2 -> accepts </think>, rows 3..7 unforced
 *      (ZERO duplicate </think></think>!).
 *    - Early draft d0 rejected before row 2 -> ZERO detector pollution and ZERO false counter!
 *    - Tree speculative verify branching: triggers ONLY on looping branch, leaves sibling branch
 *      untouched! */
TEST(think_loop_guard_speculative_dflash2_mtp_and_tree_safety) {
    ThinkLoopGuardConfig cfg{};
    const ReasoningSpan qspan = make_qwen_span(/*starts_open=*/true);

    /* Build a sequence past the 1536-token verbatim floor (with active-loop novelty in [0.30, 0.50))
     * that has committed 2 copies of a 48-tok pattern + 46 tokens of the 3rd copy. */
    std::vector<int32_t> pat(48);
    for (int i = 0; i < 48; ++i) pat[i] = 6000 + i;

    std::vector<int32_t> prefix = make_active_loop_prefix(1536, 70000);
    for (int rep = 0; rep < 2; ++rep)
        prefix.insert(prefix.end(), pat.begin(), pat.end());
    prefix.insert(prefix.end(), pat.begin(), pat.begin() + 46); /* 1678 tokens committed */
    const int64_t base_len = static_cast<int64_t>(prefix.size());

    ThinkLoopGuardSeq seq;
    seq.init_span(qspan, { 1, 248068 }, false, false, true);
    seq.sync_committed(prefix, cfg, nullptr);
    CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);
    CHECK_EQ(seq.latched_trigger(), ThinkGuardTrigger::None);

    /* 6a. DFlash2 proposes 7 drafts: d0=pat[46], d1=pat[47] (completes 3rd copy of L=48!), d2..d6 = junk.
     *     Row 0 (0 drafts) -> unforced.
     *     Row 1 (after d0) -> unforced.
     *     Row 2 (after d0, d1) -> VerbatimLoop triggers -> forces </think> (248069) on row 2!
     *     Rows 3..7 -> dead branch (d2 != 248069) -> NOT forced (verification rejects d2..d6!). */
    const int32_t dflash_drafts[7] = { pat[46], pat[47], 9100, 9101, 9102, 9103, 9104 };
    std::vector<ThinkGuardRowAction> acts;
    ThinkGuardStepPlan sp{};
    CHECK(seq.plan_step(cfg, nullptr, base_len, 16384, 5, 8, dflash_drafts, 7, nullptr, false, true, &acts, &sp));
    REQUIRE_EQ(acts.size(), 1u);
    CHECK_EQ(acts[0].row, 5 + 2);
    CHECK_EQ(acts[0].tok, 248069);
    CHECK_EQ(acts[0].reason, ThinkGuardTrigger::VerbatimLoop);

    /* Verify committed detector was NOT mutated by plan_step! */
    CHECK_EQ(seq.detector()->total_think(), static_cast<uint32_t>(base_len));

    /* 6b. Case A: Early draft d0 was REJECTED by target model (model emitted unrelated token 7777
     *     at row 0). Committed state stays clean and ZERO loop break counter fires! */
    {
        ThinkLoopGuardSeq seq_rej;
        seq_rej.init_span(qspan, { 1, 248068 }, false, false, true);
        seq_rej.sync_committed(prefix, cfg, nullptr);
        const int32_t tok_rej[1] = { 7777 };
        const int32_t row_rej[1] = { 0 };
        const ThinkGuardCommitEvent ev = seq_rej.commit_tokens(tok_rej, 1, row_rej, &sp, cfg, nullptr);
        CHECK(!ev.exited_think);
        CHECK_EQ(ev.closed_by, ThinkGuardTrigger::None);
        CHECK_EQ(seq_rej.phase(), ThinkGuardPhase::InThink);
        CHECK_EQ(seq_rej.latched_trigger(), ThinkGuardTrigger::None);
    }

    /* 6c. Case B: d0, d1 accepted; d2 rejected because row 2 forced </think> (248069) ->
     *     committed tokens are [pat[46], pat[47], 248069]; d2..d6 discarded cleanly! */
    {
        ThinkLoopGuardSeq seq_acc;
        seq_acc.init_span(qspan, { 1, 248068 }, false, false, true);
        seq_acc.sync_committed(prefix, cfg, nullptr);
        const int32_t tok_acc[3] = { pat[46], pat[47], 248069 };
        const int32_t row_acc[3] = { 0, 1, 2 };
        const ThinkGuardCommitEvent ev = seq_acc.commit_tokens(tok_acc, 3, row_acc, &sp, cfg, nullptr);
        CHECK(ev.exited_think);
        CHECK_EQ(ev.closed_by, ThinkGuardTrigger::VerbatimLoop);
        CHECK_EQ(seq_acc.phase(), ThinkGuardPhase::ExitedThink);
        /* Next step has ZERO forced rows -> immediate visible answer, zero duplicate </think>! */
        acts.clear();
        CHECK(!seq_acc.plan_step(cfg, nullptr, base_len + 3, 16384, 0, 8, dflash_drafts, 7, nullptr, false, true, &acts, nullptr));
        CHECK(acts.empty());
    }

    /* 6d. Case C: Drafter ITSELF happened to propose d2 == </think> (248069), followed by visible
     *     answer tokens d3..d6! Row 2 forces 248069, rows 3..7 see ExitedThink -> UNFORCED! */
    {
        const int32_t dflash_close[7] = { pat[46], pat[47], 248069, 4200, 4201, 4202, 4203 };
        acts.clear();
        ThinkGuardStepPlan sp_c{};
        CHECK(seq.plan_step(cfg, nullptr, base_len, 16384, 0, 8, dflash_close, 7, nullptr, false, true, &acts, &sp_c));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].row, 2);
        CHECK_EQ(acts[0].tok, 248069);
        CHECK(!sp_c.row_forced[3]);
        CHECK(!sp_c.row_forced[4]);

        const int32_t tok_c[5] = { pat[46], pat[47], 248069, 4200, 4201 };
        const int32_t row_c[5] = { 0, 1, 2, 3, 4 };
        const ThinkGuardCommitEvent ev = seq.commit_tokens(tok_c, 5, row_c, &sp_c, cfg, nullptr);
        CHECK(ev.exited_think);
        CHECK_EQ(ev.closed_by, ThinkGuardTrigger::VerbatimLoop);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::ExitedThink);
    }

    /* 6e. Tree verify: root 0 -> child 1 (pat[46]) -> child 2 (pat[47], loops!)
     *                         -> sibling child 3 (8888, productive -> MUST NOT force!). */
    {
        ThinkLoopGuardSeq seq_tree;
        seq_tree.init_span(qspan, { 1, 248068 }, false, false, true);
        seq_tree.sync_committed(prefix, cfg, nullptr);

        /* Tree nodes:
         *   k=1: draft[0] = pat[46], parent = 0
         *   k=2: draft[1] = pat[47], parent = 1  (completes 3rd copy of L=48 -> row 2 forces 248069!)
         *   k=3: draft[2] = 8888,    parent = 0  (diverges -> row 3 unforced!)
         *   k=4: draft[3] = 8889,    parent = 3  (productive -> row 4 unforced!) */
        const int32_t t_draft[4]  = { pat[46], pat[47], 8888, 8889 };
        const int32_t t_parent[4] = { 0, 1, 0, 3 };
        acts.clear();
        ThinkGuardStepPlan sp_t{};
        CHECK(seq_tree.plan_step(cfg, nullptr, base_len, 16384, 0, 5, t_draft, 4, t_parent, true, true, &acts, &sp_t));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].row, 2);
        CHECK_EQ(acts[0].tok, 248069);
    }

    /* 6f. Speculative probe_draft_chain respects verbatim_min_think_tok=1536 and L=32 x 4:
     *     - At 500 think tokens, 3x 48-tok draft completion MUST NOT trigger!
     *     - At >= 1536 think tokens, 3x 35-tok draft completion MUST NOT trigger; 4th copy DOES! */
    {
        ThinkLoopGuardDetector det_early;
        for (int i = 0; i < 400; ++i) det_early.push(80000 + i);
        for (int rep = 0; rep < 2; ++rep)
            for (int32_t t : pat) det_early.push(t);
        for (int i = 0; i < 46; ++i) det_early.push(pat[i]);
        const int32_t tail2[2] = { pat[46], pat[47] };
        CHECK_EQ(det_early.probe_draft_chain(tail2, 2, cfg), ThinkGuardTrigger::None);

        ThinkLoopGuardDetector det_32;
        for (int32_t t : make_active_loop_prefix(1536, 85000)) det_32.push(t);
        std::vector<int32_t> pat35(35);
        for (int i = 0; i < 35; ++i) pat35[i] = 6500 + i;
        for (int rep = 0; rep < 2; ++rep)
            for (int32_t t : pat35) det_32.push(t);
        for (int i = 0; i < 33; ++i) det_32.push(pat35[i]);
        const int32_t tail35[2] = { pat35[33], pat35[34] };
        /* 3rd copy of L=35 -> MUST NOT trigger */
        CHECK_EQ(det_32.probe_draft_chain(tail35, 2, cfg), ThinkGuardTrigger::None);
        det_32.push(pat35[33]);
        det_32.push(pat35[34]);
        for (int i = 0; i < 33; ++i) det_32.push(pat35[i]);
        /* 4th copy of L=35 -> triggers VerbatimLoop (L >= 32 x 4) */
        uint32_t sp35 = 0, rp35 = 0;
        CHECK_EQ(det_32.probe_draft_chain(tail35, 2, cfg, &sp35, &rp35), ThinkGuardTrigger::VerbatimLoop);
        CHECK_EQ(rp35, 4u);
        CHECK(sp35 >= 35u);
    }
}

/* 7. Speculative low-novelty probe parity: verify probe_draft_chain matches committed push()
 *    when novelty crosses the < 28% threshold mid-speculative-window WITHOUT any 32-tok verbatim repeat! */
TEST(think_loop_guard_speculative_novelty_probe_parity) {
    ThinkLoopGuardConfig cfg{};
    ThinkLoopGuardDetector det;

    /* Push 1536 unique tokens + 509 tokens with ~134 unique 4-grams (~26.3%, in [0.25, 0.28))
     * built from 82 unique tokens + 427 tokens from a shuffled 4-block pool (zero 32-tok verbatim
     * repeats!). */
    for (int i = 0; i < 1536; ++i) det.push(100000 + i);
    for (int i = 0; i < 82; ++i)   det.push(200000 + i);
    const std::vector<int32_t> low_tail = make_controlled_novelty_stream(430, 4, 300000);
    for (int i = 0; i < 427; ++i) det.push(low_tail[i]);
    CHECK_EQ(det.total_think(), 2045u);
    CHECK(!det.check_verbatim(cfg));
    CHECK(!det.check_novelty(cfg));

    const int32_t anc[3] = { low_tail[427], low_tail[428], low_tail[429] };
    uint32_t u_probe = 0;
    /* At +2 tokens (2047) -> still below 2048 and ratio in [0.25, 0.28) -> must NOT fire */
    CHECK_EQ(det.probe_draft_chain(anc, 2, cfg, nullptr, nullptr, &u_probe), ThinkGuardTrigger::None);
    /* At +3 tokens (2048) -> crosses 2048 with ratio < 0.28 -> MUST fire LowNoveltyLoop! */
    const ThinkGuardTrigger trig = det.probe_draft_chain(anc, 3, cfg, nullptr, nullptr, &u_probe);
    CHECK_EQ(trig, ThinkGuardTrigger::LowNoveltyLoop);

    /* Confirm exact numeric match between speculative O(dk) probe and committed push()! */
    for (int i = 0; i < 3; ++i) det.push(anc[i]);
    CHECK_EQ(det.unique_4grams(), u_probe);
    CHECK(det.check_novelty(cfg));
}

/* 8. CLI, YAML, Env flag parsing & Prometheus /metrics exposition. */
TEST(think_loop_guard_cli_yaml_env_and_metrics) {
    /* 8a. CLI defaults & overrides */
    {
        Config c;
        CHECK_EQ(parse_cli({}, &c), RAD_OK);
        CHECK(c.think_loop_breaker);
        CHECK(c.think_safety_net);
        CHECK_EQ(c.think_soft_ceiling, 0);

        Config c2;
        CHECK_EQ(parse_cli({ "--think-loop-breaker", "off", "--think-safety-net", "off",
                             "--think-soft-ceiling", "10240" }, &c2), RAD_OK);
        CHECK(!c2.think_loop_breaker);
        CHECK(!c2.think_safety_net);
        CHECK_EQ(c2.think_soft_ceiling, 10240);
        CHECK_EQ(c2.given.count("--think-loop-breaker"), 1u);
        CHECK_EQ(c2.given.count("--think-safety-net"), 1u);
        CHECK_EQ(c2.given.count("--think-soft-ceiling"), 1u);

        /* Invalid values rejected */
        Config bad;
        CHECK_EQ(parse_cli({ "--think-loop-breaker", "maybe" }, &bad), RAD_E_INVAL);
        CHECK_EQ(parse_cli({ "--think-safety-net", "bogus" }, &bad), RAD_E_INVAL);
        CHECK_EQ(parse_cli({ "--think-soft-ceiling", "-5" }, &bad), RAD_E_INVAL);
    }

    /* 8b. YAML fleet config round-trip */
    {
        const std::string yaml =
            "models:\n"
            "  qwen4:\n"
            "    model: /tmp/dummy.rad\n"
            "    think-loop-breaker: false\n"
            "    think-safety-net: false\n"
            "    think-soft-ceiling: 8192\n";
        fleet::FleetConfig fc{};
        CHECK_EQ(fleet::parse(yaml, "<test>", &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK(!fc.models[0].cfg.think_loop_breaker);
        CHECK(!fc.models[0].cfg.think_safety_net);
        CHECK_EQ(fc.models[0].cfg.think_soft_ceiling, 8192);
    }

    /* 8c. Environment variable fallback */
    {
        setenv("RADIANCE_THINK_LOOP_BREAKER", "0", 1);
        setenv("RADIANCE_THINK_SAFETY_NET", "off", 1);
        setenv("RADIANCE_THINK_SOFT_CEILING", "6144", 1);
        Config ce;
        const int rc = parse_cli({}, &ce);
        unsetenv("RADIANCE_THINK_LOOP_BREAKER");
        unsetenv("RADIANCE_THINK_SAFETY_NET");
        unsetenv("RADIANCE_THINK_SOFT_CEILING");
        CHECK_EQ(rc, RAD_OK);
        CHECK(!ce.think_loop_breaker);
        CHECK(!ce.think_safety_net);
        CHECK_EQ(ce.think_soft_ceiling, 6144);
        CHECK_EQ(ce.given["--think-loop-breaker"], std::string("environment (RADIANCE_THINK_LOOP_BREAKER)"));
        CHECK_EQ(ce.given["--think-safety-net"],   std::string("environment (RADIANCE_THINK_SAFETY_NET)"));
        CHECK_EQ(ce.given["--think-soft-ceiling"], std::string("environment (RADIANCE_THINK_SOFT_CEILING)"));
    }

    /* 8d. Prometheus metrics exposition (including ceiling_closes_total == 0 when soft_ceiling == 0) */
    {
        server::Metrics m("test-qwen4", 32768);
        server::LoopBreakerCounters lb{};
        lb.think_loop_breaker_on   = true;
        lb.think_safety_net_on     = true;
        lb.think_soft_ceiling      = 0;
        lb.think_loop_breaks       = 5;
        lb.think_safety_net_closes = 3;
        lb.think_ceiling_closes    = 0;
        m.sample_loop_breaker(lb);
        const std::string out = m.render();
        CHECK(out.find("radiance:think_loop_breaks_total{model_name=\"test-qwen4\",engine=\"0\"} 5") != std::string::npos);
        CHECK(out.find("radiance:think_safety_net_closes_total{model_name=\"test-qwen4\",engine=\"0\"} 3") != std::string::npos);
        CHECK(out.find("radiance:think_ceiling_closes_total{model_name=\"test-qwen4\",engine=\"0\"} 0") != std::string::npos);
    }
}

/* 9. Amortized O(1) latency sanity check: 4096 tokens + check_current every step well below budget. */
TEST(think_loop_guard_o1_latency_budget) {
    ThinkLoopGuardConfig cfg{};
    ThinkLoopGuardDetector det;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t hits = 0;
    for (int i = 0; i < 4096; ++i) {
        det.push(1000 + i);
        if (det.check_current(cfg) != ThinkGuardTrigger::None) ++hits;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_tok =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / 4096.0;
    CHECK_EQ(hits, 0u);
    /* Allow generous headroom under ASan/UBSan Debug builds (< 50 us/tok; < 0.2 us/tok Release). */
    CHECK(us_per_tok < 50.0);
}

/* 10. Round-1 audit regressions:
 *     - Row k == 64 (n_spec == RAD_SCHED_MAX_SPEC == 64) forced close, row_final[64], and commit.
 *     - near_boundary_ / needs_sync_step() persistence and clean reset on ExitedThink.
 *     - probe_draft_chain() clamp safety when called directly with dk > 64. */
TEST(think_loop_guard_row64_boundary_and_dk_clamp_regressions) {
    ThinkLoopGuardConfig cfg{};
    cfg.loop_breaker_enabled = false;
    cfg.safety_net_enabled   = true;
    const ReasoningSpan qspan = make_qwen_span(/*starts_open=*/true);

    /* 10a. Exact row k == 64 (64 drafts, 65 rows: k = 0..64) hits SafetyNet at 14336! */
    {
        ThinkLoopGuardSeq seq;
        seq.init_span(qspan, { 1, 248068 }, false, false, false);
        int32_t drafts64[64];
        for (int i = 0; i < 64; ++i) drafts64[i] = 12000 + i;

        /* output_size = 14336 - 64 = 14272 -> row 0..63 have t_gen = 14272..14335 (rem > 2048),
         * row 64 has t_gen = 14336 (rem == 2048 <= 2048) -> MUST force row 64 and record it! */
        std::vector<ThinkGuardRowAction> acts;
        ThinkGuardStepPlan sp{};
        CHECK(seq.plan_step(cfg, nullptr, 14272, 16384, 0, 65, drafts64, 64, nullptr, false, true, &acts, &sp));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].row, 64);
        CHECK_EQ(acts[0].tok, 248069);
        CHECK(sp.any_forced && sp.any_final);
        CHECK(sp.row_forced[64] && sp.row_final[64]);
        CHECK_EQ(sp.row_forced_tok[64], 248069);
        CHECK_EQ(sp.row_trigger[64], ThinkGuardTrigger::SafetyNet);

        /* Commit all 64 drafts + forced bonus token at ridx = 64 -> SafetyNet counter fires! */
        int32_t committed[65];
        int32_t ridx[65];
        for (int i = 0; i < 64; ++i) { committed[i] = drafts64[i]; ridx[i] = i; }
        committed[64] = 248069;
        ridx[64]      = 64;
        const ThinkGuardCommitEvent ev = seq.commit_tokens(committed, 65, ridx, &sp, cfg, nullptr);
        CHECK(ev.exited_think);
        CHECK_EQ(ev.closed_by, ThinkGuardTrigger::SafetyNet);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::ExitedThink);
        CHECK(!seq.needs_sync_step());
    }

    /* 10b. near_boundary_ persistence -> needs_sync_step() stays true until ExitedThink. */
    {
        ThinkLoopGuardSeq seq;
        seq.init_span(qspan, { 1, 248068 }, false, false, false);
        seq.set_last_max_tokens(16384);
        CHECK(!seq.needs_sync_step());
        const bool near = seq.near_trigger_boundary(14300, 16384, 64, cfg);
        CHECK(near);
        seq.set_near_boundary(near);
        CHECK(seq.needs_sync_step());
        const int32_t close_tok = 248069;
        (void)seq.commit_tokens(&close_tok, 1, nullptr, nullptr, cfg, nullptr);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::ExitedThink);
        CHECK(!seq.needs_sync_step());
    }

    /* 10c. Direct probe_draft_chain call with dk > 64 clamps safely without UB. */
    {
        ThinkLoopGuardConfig lcfg{};
        ThinkLoopGuardDetector det;
        for (int i = 0; i < 2048; ++i) det.push(50000 + i);
        int32_t big_anc[96];
        for (int i = 0; i < 96; ++i) big_anc[i] = 90000 + i;
        uint32_t u4 = 0;
        CHECK_EQ(det.probe_draft_chain(big_anc, 96, lcfg, nullptr, nullptr, &u4), ThinkGuardTrigger::None);
        CHECK_EQ(u4, 509u);
    }
}

/* 11. Live R9700 Gate 3a Bug 2 regressions: assistant `<think>\n...` prefill detection (both
 *     text-level `continued_text` when chat tokenization encodes `<think>` inside `input_spans`
 *     AND deep prompt-token scan for `continue_final_message: "reasoning_content"` / raw
 *     completions), plus closed `<think>...</think>` multi-turn & prefill safety! */
TEST(think_loop_guard_assistant_prefill_and_closed_multiturn_regressions) {
    ThinkLoopGuardConfig cfg{};
    const ReasoningSpan qspan_closed_flag = make_qwen_span(/*starts_open=*/false);

    /* 11a. Text-level continued_text state helper edge cases (incl. CommonMark fence/backtick hardening) */
    CHECK_EQ(think_guard_continued_text_state("<think>\nStep 1: checking state A -> B", "<think>", "</think>"),
             ThinkContinuedState::Open);
    CHECK_EQ(think_guard_continued_text_state("<think>\nWe match `<think>.*?</think>` cleanly. Still thinking",
                                              "<think>", "</think>"),
             ThinkContinuedState::Open);
    CHECK_EQ(think_guard_continued_text_state("<think>\nStep 1\n</think>\nVisible answer start",
                                              "<think>", "</think>"),
             ThinkContinuedState::Closed);
    CHECK_EQ(think_guard_continued_text_state("<think>\nRemember to wrap code in ``` blocks.\n</think>\nVisible",
                                              "<think>", "</think>"),
             ThinkContinuedState::Closed);
    CHECK_EQ(think_guard_continued_text_state("Use ``<think>`` to open a reasoning block.", "<think>", "</think>"),
             ThinkContinuedState::None);
    CHECK_EQ(think_guard_continued_text_state("````md\n```xml\n<think>\n```\n````\nVisible", "<think>", "</think>"),
             ThinkContinuedState::None);
    CHECK_EQ(think_guard_continued_text_state("~~~\n<think>\n~~~\nVisible", "<think>", "</think>"),
             ThinkContinuedState::None);
    CHECK_EQ(think_guard_continued_text_state("```xml\n<think>\n```\nVisible prose", "<think>", "</think>"),
             ThinkContinuedState::None);
    CHECK_EQ(think_guard_continued_text_state("Plain visible assistant prefill", "<think>", "</think>"),
             ThinkContinuedState::None);

    /* 11a2. Review P1 regressions:
     *       - Even when `span_in.starts_open == true`, a CLOSED `continued_text` or CLOSED prompt
     *         tail (`<think>\n\n</think>\n\n`) MUST disable the guard (never inject spurious `</think>`).
     *       - `think_guard_prompt_has_unclosed_open` does NOT blindly return true on `starts_open`
     *         when the prompt itself closed thinking. */
    {
        const ReasoningSpan qspan_open_flag = make_qwen_span(/*starts_open=*/true);
        const std::vector<int32_t> closed_tail = { 10, 248068, 198, 248069, 198 };
        CHECK(!think_guard_prompt_has_unclosed_open(closed_tail, qspan_open_flag));

        ThinkLoopGuardSeq seq_closed_cont;
        seq_closed_cont.init_span(qspan_open_flag, { 1, 2, 3 }, true, false, true, true,
                                  "<think>\nDone.\n</think>\nVisible answer: ", "<think>", "</think>");
        CHECK_EQ(seq_closed_cont.phase(), ThinkGuardPhase::Disabled);

        ThinkLoopGuardSeq seq_closed_prompt;
        seq_closed_prompt.init_span(qspan_open_flag, closed_tail, true, false, true, false);
        CHECK_EQ(seq_closed_prompt.phase(), ThinkGuardPhase::Disabled);
    }

    /* 11b. Live Gate 3a scenario: assistant prefill `messages=[user, assistant: "<think>\nStep 1..."]`
     *      where `r->sp.reasoning.has_close_seq() == true && starts_open == false`, and prompt tokens
     *      contain NO control token `248068` (because `<think>` was in `input_spans`).
     *      Guard MUST enter `InThink` and trigger SafetyNet cleanly! */
    {
        const std::vector<int32_t> plain_bpe_prompt = { 10, 20, 27, 26865, 29, 198, 100, 101, 102 };
        ThinkLoopGuardSeq seq;
        seq.init_span(qspan_closed_flag, plain_bpe_prompt,
                      /*probe_prompt_open=*/true, /*effort_off=*/false,
                      /*loop_breaker_enabled=*/true, /*deep_prompt_scan=*/true,
                      "<think>\nStep 1: re-checking state A -> state B -> still stuck.",
                      "<think>", "</think>");
        CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);
        std::vector<ThinkGuardRowAction> acts;
        ThinkGuardStepPlan sp{};
        /* max_tokens=4096 -> reserve=614 -> triggers at output_size = 3482 */
        CHECK(seq.plan_step(cfg, nullptr, 3482, 4096, 0, 1, nullptr, 0, nullptr, false, false, &acts, &sp));
        REQUIRE_EQ(acts.size(), 1u);
        CHECK_EQ(acts[0].tok, 248069);
        CHECK_EQ(acts[0].reason, ThinkGuardTrigger::SafetyNet);
    }

    /* 11c. Closed assistant prefill `"<think>\nDone.\n</think>\nVisible"` -> MUST stay Disabled! */
    {
        const std::vector<int32_t> prompt = { 10, 20, 30, 40 };
        ThinkLoopGuardSeq seq;
        seq.init_span(qspan_closed_flag, prompt,
                      /*probe_prompt_open=*/true, /*effort_off=*/false,
                      /*loop_breaker_enabled=*/true, /*deep_prompt_scan=*/true,
                      "<think>\nDone reasoning.\n</think>\nHere is the answer: ",
                      "<think>", "</think>");
        CHECK_EQ(seq.phase(), ThinkGuardPhase::Disabled);
        std::vector<ThinkGuardRowAction> acts;
        CHECK(!seq.plan_step(cfg, nullptr, 3900, 4096, 0, 1, nullptr, 0, nullptr, false, false, &acts, nullptr));
    }

    /* 11d. Deep prompt-token scan: `continue_final_message: "reasoning_content"` (or raw completion)
     *      with control token `<think>` (248068) 200 tokens before prompt end and NO `</think>`. */
    {
        std::vector<int32_t> long_prefill_prompt = { 1, 2, 248068 };
        for (int i = 0; i < 200; ++i) long_prefill_prompt.push_back(500 + i);
        CHECK(think_guard_prompt_has_unclosed_open(long_prefill_prompt, qspan_closed_flag));

        ThinkLoopGuardSeq seq;
        seq.init_span(qspan_closed_flag, long_prefill_prompt,
                      /*probe_prompt_open=*/true, /*effort_off=*/false,
                      /*loop_breaker_enabled=*/true, /*deep_prompt_scan=*/true);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);
    }

    /* 11e. Multi-turn history with CLOSED `<think>...</think>` followed by visible answer + user2
     *      -> MUST NOT falsely enter `InThink` under either shallow OR deep prompt scan! */
    {
        std::vector<int32_t> mt_closed = { 1, 2, 248068, 100, 101, 248069 };
        for (int i = 0; i < 120; ++i) mt_closed.push_back(800 + i);
        CHECK(!think_guard_prompt_has_unclosed_open(mt_closed, qspan_closed_flag));

        ThinkLoopGuardSeq seq_shallow, seq_deep;
        seq_shallow.init_span(qspan_closed_flag, mt_closed, true, false, true, false);
        seq_deep.init_span(qspan_closed_flag, mt_closed, true, false, true, true);
        CHECK_EQ(seq_shallow.phase(), ThinkGuardPhase::Idle);
        CHECK_EQ(seq_deep.phase(), ThinkGuardPhase::Idle);
    }

    /* 11f. Short prompt ending directly with `<think>\n` (`starts_open == false, probe_prompt_open=true`)
     *      enters `InThink` cleanly even without `deep_prompt_scan`! */
    {
        const std::vector<int32_t> prompt_open_tail = { 1, 2, 3, 248068, 198 };
        ThinkLoopGuardSeq seq;
        seq.init_span(qspan_closed_flag, prompt_open_tail, true, false, true, false);
        CHECK_EQ(seq.phase(), ThinkGuardPhase::InThink);
    }
}

#else /* !RAD_OMNI_ONLY: verify flags are cleanly absent in stock build */

TEST(think_loop_guard_absent_without_rad_omni_only) {
    Config c1, c2, c3;
    CHECK_EQ(parse_cli({ "--think-loop-breaker", "off" }, &c1), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--think-safety-net", "off" }, &c2), RAD_E_INVAL);
    CHECK_EQ(parse_cli({ "--think-soft-ceiling", "10240" }, &c3), RAD_E_INVAL);
}

#endif /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
