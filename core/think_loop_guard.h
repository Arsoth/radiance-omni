/* core/think_loop_guard.h -- OMNI-ONLY (DO NOT UPSTREAM):
 * Omni-Only: true (do not upstream)
 *
 * v3.3.0 Native C++ Arm B2-Net Thinking-Only Loop Breaker & Universal Remaining-Budget
 * Safety Net (see V330_B2_SMART_TRIGGER_REPORT.md, Section 5).
 *
 * Design invariants:
 *   1. Strictly thinking-phase scoped (`IDLE -> IN_THINK -> EXITED_THINK`): ZERO touch on
 *      visible output, tool calls, code fences, or non-thinking models (if a model has no
 *      thinking close tag, phase stays `Disabled` at 0% overhead).
 *   2. Universal & HATS-independent: auto-detects each model's actual think open/close token
 *      sequence from RadChatFormat / tokenizer (`<think>`/`</think>`, `[THINK]`/`[/THINK]`,
 *      `<|channel>thought`..`<channel|>`, Muse `to=self<|message|>`..`<|eom|>`, or multi-token
 *      BPE sequences) and cooperates seamlessly with HATS `think_exit=1` (zero duplicate close).
 *   3. Strictly O(1) amortized CPU (< 5 us/tok), 0 B VRAM, zero decode-hot-path heap allocs:
 *      - Pure Loop Detector (`--think-loop-breaker`, default ON):
 *          (a) Verbatim span cycle (active once think_tokens >= 1536 and trailing 512-token
 *              unique 4-gram ratio < 0.60 to prevent false triggers on high-novelty working-draft
 *              re-reads): rolling 64-bit Rabin-Karp hash over trailing W_verbatim = 1536 thinking
 *              tokens with max consecutive repeat gap <= 512 detecting either L >= 48 tokens
 *              repeating >= 3 non-overlapping times OR L >= 32 tokens repeating >= 4
 *              non-overlapping times, verified by exact token-ID `std::memcmp`.
 *          (b) Sustained low-novelty 4-gram check: exact O(1) incremental 512-token sliding
 *              window of 4-grams (backward-shift open-addressed table, exact 4-token keys):
 *              triggers if unique 4-gram ratio < 0.28 once think_tokens >= 2048, or < 0.25
 *              when 1024 <= think_tokens < 2048.
 *      - Universal Remaining-Budget Safety Net (`--think-safety-net`, default ON):
 *          Triggers when max_tokens >= 1024 and remaining_tokens <= min(2048, int(0.15 * max_tokens))
 *          where remaining_tokens = max_tokens - generated_tokens.
 *      - Opt-In Soft Ceiling (`--think-soft-ceiling N`, default 0 = OFF):
 *          Triggers when think_tokens >= N.
 *   4. Speculative decoding (DFlash2 / MTP / tree verify) safe:
 *      Probes speculative draft paths without mutating committed state, emits exact
 *      Sampler::ForcedRow at the trigger boundary (truncating post-trigger drafts and discarding
 *      stale proposals with zero KV rewind / zero re-prefill), supports single- and multi-token
 *      close sequences, and commits telemetry strictly on actually committed tokens.
 *   5. 100% bit-identical output on all untouched sequences.
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include "cvec.h"
#include "rad_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace rad {

/* Maximum speculative window width supported in plan_step (matches RAD_SCHED_MAX_SPEC + 1). */
static constexpr int kThinkGuardMaxPos = 65;

enum class ThinkGuardPhase : uint8_t {
    Disabled    = 0, /* Non-thinking model, effort=off, or prompt already closed <think> */
    Idle        = 1, /* Waiting for inline think open sequence at turn start */
    InThink     = 2, /* Actively inside thinking block */
    ExitedThink = 3, /* Close tag emitted (naturally, via HATS, or forced); zero touch hereafter */
};

enum class ThinkGuardTrigger : uint8_t {
    None           = 0,
    VerbatimLoop   = 1, /* L in {48, 32} repeating >= 3 non-overlapping times in trailing W = 4096 */
    LowNoveltyLoop = 2, /* 512-tok unique 4-gram ratio < 28% (>=2048) or < 25% (1024..2047) */
    SafetyNet      = 3, /* remaining_tokens <= min(2048, int(0.15 * max_tokens)) (max_tokens>=1024) */
    SoftCeiling    = 4, /* Opt-in think_tokens >= soft_ceiling */
};

inline const char* think_guard_trigger_name(ThinkGuardTrigger t) {
    switch (t) {
        case ThinkGuardTrigger::None:           return "none";
        case ThinkGuardTrigger::VerbatimLoop:   return "verbatim_loop";
        case ThinkGuardTrigger::LowNoveltyLoop: return "low_novelty_loop";
        case ThinkGuardTrigger::SafetyNet:      return "safety_net";
        case ThinkGuardTrigger::SoftCeiling:    return "soft_ceiling";
    }
    return "none";
}

inline bool think_guard_is_loop_trigger(ThinkGuardTrigger t) {
    return t == ThinkGuardTrigger::VerbatimLoop || t == ThinkGuardTrigger::LowNoveltyLoop;
}

/* Configuration for v3.3.0 Arm B2-Net Thinking-Only Loop Guard. */
struct ThinkLoopGuardConfig {
    bool     loop_breaker_enabled    = true;
    bool     safety_net_enabled      = true;
    int32_t  soft_ceiling            = 0;

    /* Locked empirical defaults (V330_B2_SMART_TRIGGER_REPORT.md, Section 5 + live R9700
     * Gate 4 calibration):
     *   - Verbatim loop detector requires `total_think >= verbatim_min_think_tok` (1536) AND
     *     trailing 512-token unique 4-gram ratio `< verbatim_max_novelty` (0.60) so high-novelty
     *     working-draft revisions/re-reads (0.78-0.97) never false-trigger.
     *   - Inside trailing W_verbatim = 1536 thinking tokens with max consecutive repeat gap
     *     `<= verbatim_max_gap` (512), triggers on either:
     *       * L >= 48 tokens repeating >= `verbatim_min_repeats` (3) non-overlapping times, OR
     *       * L >= 32 tokens repeating >= `verbatim_min_repeats_l32` (4) non-overlapping times,
     *     both verified by exact token-ID `std::memcmp`. */
    uint32_t verbatim_window          = 1536u;
    uint32_t verbatim_min_think_tok   = 1536u;
    uint32_t verbatim_min_repeats     = 3u;
    uint32_t verbatim_min_repeats_l32 = 4u;
    uint32_t verbatim_max_gap         = 512u;
    float    verbatim_max_novelty     = 0.60f;

    uint32_t novelty_window          = 512u;
    uint32_t novelty_early_min_tok   = 1024u;
    uint32_t novelty_main_min_tok    = 2048u;
    float    novelty_early_thresh    = 0.25f;
    float    novelty_main_thresh     = 0.28f;

    int32_t  safety_net_min_max_tok  = 1024;
    int32_t  safety_net_max_reserve  = 2048;
    float    safety_net_frac         = 0.15f;

    bool any_enabled() const {
        return loop_breaker_enabled || safety_net_enabled || soft_ceiling > 0;
    }

    int64_t safety_net_reserve(int64_t max_tokens) const {
        if (!safety_net_enabled) return 0;
        if (max_tokens < static_cast<int64_t>(safety_net_min_max_tok)) return 0;
        const int64_t pct = static_cast<int64_t>(
            static_cast<double>(max_tokens) * static_cast<double>(safety_net_frac));
        return std::min<int64_t>(static_cast<int64_t>(safety_net_max_reserve),
                                 std::max<int64_t>(0, pct));
    }
};

/* One forced-close row planned for a logit row of a sequence (plain or speculative). */
struct ThinkGuardRowAction {
    int32_t           row    = 0;
    int32_t           tok    = -1;
    ThinkGuardTrigger reason = ThinkGuardTrigger::None;
};

/* Per-step planning metadata retained between stage() and commit_tokens() for one sequence.
 * Uses full kThinkGuardMaxPos (65) boolean arrays so row k == 64 (RAD_SCHED_MAX_SPEC == 64)
 * is tracked identically to rows 0..63 without 64-bit bitmask truncation. */
struct ThinkGuardStepPlan {
    bool              any_forced = false;
    bool              any_final  = false;
    bool              row_forced[kThinkGuardMaxPos]     = {};
    bool              row_final[kThinkGuardMaxPos]      = {};
    ThinkGuardTrigger row_trigger[kThinkGuardMaxPos]    = {};
    int32_t           row_forced_tok[kThinkGuardMaxPos] = {};
    uint8_t           row_force_pos[kThinkGuardMaxPos]  = {}; /* 0-based close_seq index forced on row k */

    void recompute_flags() {
        any_forced = false;
        any_final  = false;
        for (int k = 0; k < kThinkGuardMaxPos; ++k) {
            if (row_forced[k]) any_forced = true;
            if (row_final[k])  any_final  = true;
        }
    }
};

/* Edge-triggered telemetry event returned by commit_tokens(). */
struct ThinkGuardCommitEvent {
    ThinkGuardTrigger closed_by       = ThinkGuardTrigger::None; /* non-None when guard completed close */
    ThinkGuardTrigger latched         = ThinkGuardTrigger::None; /* non-None when loop just latched */
    bool              exited_think    = false;
    int64_t           think_tokens    = 0;
    uint32_t          matched_span    = 0;
    uint32_t          matched_repeats = 0;
    uint32_t          unique_4grams   = 0;
};

/* Fixed-size, zero-hot-path-allocation O(1) thinking-token pure loop detector (~108 KiB/active
 * thinking sequence; lazily allocated ONLY while `phase == InThink`, 0 B VRAM).
 *
 * Maintains:
 *   1. Trailing W = 4096 thinking-token circular buffer + O(1) 64-bit Rabin-Karp index for
 *      32-token spans with exact `std::memcmp` verification (which mathematically captures all
 *      >= 3 non-overlapping repetitions of both L = 48 and L = 32 inside W = 4096, and reports
 *      the actual longest common verbatim suffix length up to 256).
 *   2. Exact O(1) incremental 512-token sliding 4-gram reference-counted open-addressed hash table
 *      (1024 slots, <= 0.50 load factor, exact 4 x int32_t keys, backward-shift deletion). */
struct ThinkLoopGuardDetector {
    static constexpr uint32_t kRingCap     = 4096u;
    static constexpr uint32_t kRingMask    = kRingCap - 1u;
    static constexpr uint32_t kIndexSpan   = 32u;
    static constexpr uint32_t kLongSpan    = 48u;
    static constexpr uint32_t kMaxMatchLen = 256u;
    static constexpr uint32_t kBucketCap   = 8192u;
    static constexpr uint32_t kBucketMask  = kBucketCap - 1u;
    static constexpr uint32_t kNovWin      = 512u;
    static constexpr uint32_t kNovFourGrams = kNovWin - 3u; /* 509 */
    static constexpr uint32_t kNovCap      = 1024u;         /* <= 0.50 load */
    static constexpr uint32_t kNovMask     = kNovCap - 1u;
    static constexpr uint16_t kEmpty       = 0xFFFFu;
    static constexpr uint64_t kHashBase    = 0x9E3779B97F4A7C15ull;

    struct FourGramSlot {
        int32_t  t[4]  = {};
        uint16_t count = 0;
    };

    /* Trailing W = 4096 ring + Rabin-Karp 32-token span hash index. */
    std::array<int32_t,  kRingCap>   ring_{};
    std::array<uint64_t, kRingCap>   span_hash_{};
    std::array<uint16_t, kBucketCap> head_{};
    std::array<uint16_t, kRingCap>   prev_{};
    std::array<uint16_t, kRingCap>   next_{};
    std::array<uint16_t, kRingCap>   bucket_{};

    /* Exact O(1) incremental 512-token 4-gram multiset. */
    std::array<FourGramSlot, kNovCap> nov_table_{};

    uint32_t total_think_   = 0u;
    uint32_t win_count_     = 0u;
    uint32_t ring_pos_      = 0u;
    uint32_t unique_4grams_ = 0u;
    uint64_t h_span_        = 0ull;
    uint64_t pow_span_      = 1ull;

    ThinkLoopGuardDetector();

    static inline uint64_t mix_tok(int32_t tok) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    static inline uint32_t hash4_idx(const int32_t t[4]) {
        uint64_t h = mix_tok(t[0]);
        h = h * 0x9E3779B97F4A7C15ull + mix_tok(t[1]);
        h = h * 0xBF58476D1CE4E5B9ull + mix_tok(t[2]);
        h = h * 0x94D049BB133111EBull + mix_tok(t[3]);
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
        return static_cast<uint32_t>(h) & kNovMask;
    }

    static inline uint64_t pow_u64(uint64_t base, uint32_t exp) {
        uint64_t r = 1ull;
        while (exp > 0u) {
            if (exp & 1u) r *= base;
            base *= base;
            exp >>= 1u;
        }
        return r;
    }

    void reset();

    uint32_t total_think()   const { return total_think_; }
    uint32_t win_count()     const { return win_count_; }
    uint32_t unique_4grams() const { return unique_4grams_; }

    /* O(1) push of one strictly committed thinking token. */
    void push(int32_t tok);

    /* Exact `std::memcmp`-backed equality of two length-`len` spans in `ring_`. */
    bool ring_spans_equal(uint32_t a_start, uint32_t b_start, uint32_t len) const;

    /* Detector (a): Active once `total_think_ >= cfg.verbatim_min_think_tok` (default 1536) and
     * trailing 512-token unique 4-gram ratio < `cfg.verbatim_max_novelty` (default 0.60).
     * Triggers when either L >= 48 repeats >= 3 non-overlapping times OR L >= 32 repeats >= 4
     * non-overlapping times inside trailing W_verbatim = 1536 thinking tokens with max
     * consecutive occurrence gap <= `cfg.verbatim_max_gap` (default 512), verified by exact
     * token-ID `std::memcmp`. */
    bool check_verbatim(const ThinkLoopGuardConfig& cfg,
                        uint32_t* out_span = nullptr,
                        uint32_t* out_repeats = nullptr) const;

    /* Detector (b): Trailing 512-token unique 4-gram ratio < 0.28 (think_tokens >= 2048) or
     * < 0.25 (1024 <= think_tokens < 2048). O(1) check. */
    bool check_novelty(const ThinkLoopGuardConfig& cfg,
                       uint32_t* out_unique = nullptr) const;

    /* Combined O(1) check on current committed state. */
    ThinkGuardTrigger check_current(const ThinkLoopGuardConfig& cfg,
                                    uint32_t* out_span = nullptr,
                                    uint32_t* out_repeats = nullptr,
                                    uint32_t* out_unique = nullptr) const;

    /* Const, zero-mutation, zero-heap-allocation speculative probe: evaluates whether appending
     * `anc[0..dk-1]` (dk in 1..64) to the committed thinking ring would trigger either
     * VerbatimLoop or LowNoveltyLoop at the exact end of `anc`. */
    ThinkGuardTrigger probe_draft_chain(const int32_t* anc, int dk,
                                        const ThinkLoopGuardConfig& cfg,
                                        uint32_t* out_span = nullptr,
                                        uint32_t* out_repeats = nullptr,
                                        uint32_t* out_unique = nullptr) const;

private:
    void     unlink_slot(uint16_t slot);
    void     nov_insert(const int32_t t[4]);
    void     nov_erase(const int32_t t[4]);
    uint16_t nov_lookup(const int32_t t[4]) const;
};

/* Per-sequence token-ID-native state machine (`Disabled | Idle -> InThink -> ExitedThink`). */
class ThinkLoopGuardSeq {
public:
    void reset();

    /* Initialize for standard `<think>`/`</think>`, `[THINK]`/`[/THINK]`,
     * `<|channel>thought`..`<channel|>`, or multi-token BPE close sequences.
     * - If `!span_in.has_close_seq()` or `effort_off` -> `Disabled` (0 overhead).
     * - If `continued_text` (assistant prefill) contains an unclosed `open_tag` -> `InThink`;
     *   if it contains a closed `close_tag` with no subsequent `open_tag` -> `Disabled`.
     * - If prompt already closed thinking (`reasoning_prompt_closed_think`) -> `Disabled`.
     * - If `span_in.starts_open` (or `probe_prompt_open` finds an unclosed `open_seq` in the
     *   prompt tail — or trailing 8192 tokens when `deep_prompt_scan` is set for assistant
     *   prefills / raw completions) -> `InThink`.
     * - Else -> `Idle` (enters `InThink` iff turn starts with `open_seq`). */
    void init_span(const ReasoningSpan& span_in,
                   const std::vector<int32_t>& prompt,
                   bool probe_prompt_open,
                   bool effort_off,
                   bool loop_breaker_enabled,
                   bool deep_prompt_scan = false,
                   std::string_view continued_text = {},
                   std::string_view open_tag = {},
                   std::string_view close_tag = {});

    /* Initialize for Muse Glimmer 1.5 (`to=self<|message|>` -> `<|eom|>`). */
    void init_muse(const CastMuseChannelInfo& info,
                   const std::vector<int32_t>& prompt,
                   bool effort_off,
                   bool loop_breaker_enabled);

    /* Cleanly reset for a new assistant generation turn (e.g. multi-turn tool loop). */
    void reset_turn_span(const ReasoningSpan& span_in,
                         const std::vector<int32_t>& prompt,
                         bool probe_prompt_open,
                         bool effort_off,
                         bool loop_breaker_enabled,
                         bool deep_prompt_scan = false,
                         std::string_view continued_text = {},
                         std::string_view open_tag = {},
                         std::string_view close_tag = {}) {
        init_span(span_in, prompt, probe_prompt_open, effort_off, loop_breaker_enabled,
                  deep_prompt_scan, continued_text, open_tag, close_tag);
    }

    void reset_turn_muse(const CastMuseChannelInfo& info,
                         const std::vector<int32_t>& prompt,
                         bool effort_off,
                         bool loop_breaker_enabled) {
        init_muse(info, prompt, effort_off, loop_breaker_enabled);
    }

    bool              initialized()     const { return initialized_; }
    bool              is_muse()         const { return is_muse_; }
    ThinkGuardPhase   phase()           const { return phase_; }
    ThinkGuardTrigger latched_trigger() const { return latched_trigger_; }
    uint8_t           force_pos()       const { return force_pos_; }
    size_t            output_seen()     const { return output_seen_; }
    int64_t           think_tokens()    const { return is_muse_ ? muse_.self_body : rc_.body; }
    bool              is_forcing()      const { return latched_trigger_ != ThinkGuardTrigger::None || force_pos_ > 0u; }
    bool              near_boundary()   const { return near_boundary_; }
    bool              needs_sync_step() const { return is_forcing() || near_boundary_; }
    void              set_near_boundary(bool v) {
        near_boundary_ = (phase_ == ThinkGuardPhase::InThink) ? v : false;
    }
    int64_t           last_max_tokens() const { return last_max_tokens_; }
    void              set_last_max_tokens(int64_t mt) { if (mt > 0) last_max_tokens_ = mt; }

    /* True when this sequence is in `InThink` and either actively forcing or within `pipe_lead`
     * tokens of a deterministic boundary (SafetyNet or SoftCeiling), signaling `Engine::issue_ahead`
     * to pause pipelining so exact host drafts are visible at the boundary. */
    bool near_trigger_boundary(int64_t output_size, int64_t max_tokens, int64_t pipe_lead,
                               const ThinkLoopGuardConfig& cfg) const;

    /* Catch up on committed tokens `output[output_seen_ .. end)` before step planning (used only
     * for pre-seeded/defensive catch-up when commit_tokens was not yet called for those tokens). */
    void sync_committed(const std::vector<int32_t>& output,
                        const ThinkLoopGuardConfig& cfg,
                        const CastMuseChannelInfo* muse_info);

    /* Plan forced-close actions across `n_pos = 1 + n_spec` rows (plain, chain, or tree).
     * Never mutates committed detector state; if `!host_drafts_available` (`e.dev == true`),
     * evaluates only row 0 from committed state. */
    bool plan_step(const ThinkLoopGuardConfig& cfg,
                   const CastMuseChannelInfo* muse_info,
                   int64_t output_size,
                   int64_t max_tokens,
                   int32_t first_row,
                   int n_pos,
                   const int32_t* draft,
                   int n_draft,
                   const int32_t* draft_parent,
                   bool spec_is_tree,
                   bool host_drafts_available,
                   std::vector<ThinkGuardRowAction>* out_actions,
                   ThinkGuardStepPlan* out_plan) const;

    /* Advance committed state across strictly newly committed tokens `new_toks[0..n_new-1]`,
     * where `new_toks[j]` came from local step row `row_indices[j]` (defaulting to `j`).
     * Updates phase, multi-token `force_pos_`, O(1) loop detector, and returns edge-triggered
     * telemetry events. */
    ThinkGuardCommitEvent commit_tokens(const int32_t* new_toks,
                                        int n_new,
                                        const int32_t* row_indices,
                                        const ThinkGuardStepPlan* step_plan,
                                        const ThinkLoopGuardConfig& cfg,
                                        const CastMuseChannelInfo* muse_info);

    /* Read-only access to the detector (nullptr unless currently InThink with loop breaker on). */
    const ThinkLoopGuardDetector* detector() const { return det_.get(); }
    ThinkLoopGuardDetector*       detector_mut()   { return det_.get(); }

private:
    void ensure_detector(bool loop_breaker_enabled);
    void release_detector();
    void push_committed_think_token(int32_t tok, const ThinkLoopGuardConfig& cfg,
                                    ThinkGuardCommitEvent* ev);

    bool                 initialized_          = false;
    bool                 is_muse_              = false;
    bool                 loop_enabled_         = false;
    bool                 closed_event_emitted_ = false;
    bool                 near_boundary_        = false;
    ThinkGuardPhase      phase_                = ThinkGuardPhase::Disabled;
    ThinkGuardTrigger    latched_trigger_      = ThinkGuardTrigger::None;
    uint8_t              force_pos_            = 0;
    size_t               output_seen_          = 0;
    int64_t              last_max_tokens_      = 0;
    ReasoningSpan        span_{};
    ReasoningCount       rc_{};
    CastMuseChannelState muse_{};
    CastMuseChannelState muse_init_{};
    std::unique_ptr<ThinkLoopGuardDetector> det_;
};

/* Case-insensitive check for `reasoning_effort == "off" || "none"`. */
bool think_guard_effort_is_off(std::string_view effort);

/* Assistant-prefill (`continue_final_message`) text-level think state. */
enum class ThinkContinuedState : uint8_t {
    None   = 0, /* No unquoted open/close delimiter found in continued assistant text */
    Open   = 1, /* Last unquoted delimiter is `open_tag` -> generation continues inside thinking */
    Closed = 2, /* Last unquoted delimiter is `close_tag` -> thinking already closed in prefill */
};

/* Inspect assistant-prefill text for an unclosed or closed think delimiter (ignoring delimiters
 * inside inline backticks or fenced code blocks). Needed because chat tokenization encodes
 * assistant-message `input_spans` without special/control tokens. */
ThinkContinuedState think_guard_continued_text_state(std::string_view continued_text,
                                                     std::string_view open_tag,
                                                     std::string_view close_tag);

/* Scan up to trailing `max_scan` tokens of `prompt` for the last occurrence of `span`'s open
 * sequence vs close sequence; returns true iff an `open_seq` appears with no subsequent
 * `close_seq` (catches long `continue_final_message: "reasoning_content"` and raw completion
 * prefills beyond `reasoning_prompt_starts_open`'s 8-token tail window). */
bool think_guard_prompt_has_unclosed_open(const std::vector<int32_t>& prompt,
                                          const ReasoningSpan& span,
                                          size_t max_scan = 8192u);

/* Resolve per-request ReasoningSpan for ThinkLoopGuard, validating every token ID against
 * `n_vocab`. Priority: request span (`req_span`) > engine default span (`default_span`).
 * Returns an empty span (`!has_close_seq()`) for non-thinking models so the guard stays
 * cleanly Disabled at 0% overhead. */
ReasoningSpan think_guard_resolve_span(const ReasoningSpan& req_span,
                                       const ReasoningSpan& default_span,
                                       int64_t n_vocab);

} /* namespace rad */

#endif /* RAD_OMNI_ONLY */
