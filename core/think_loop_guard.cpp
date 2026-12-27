/* core/think_loop_guard.cpp -- OMNI-ONLY (DO NOT UPSTREAM):
 * Omni-Only: true (do not upstream)
 *
 * Implementation of the v3.3.0 Native C++ Arm B2-Net Thinking-Only Loop Breaker &
 * Universal Remaining-Budget Safety Net.
 */
#ifdef RAD_OMNI_ONLY

#include "think_loop_guard.h"

#include <cctype>

namespace rad {

/* ================================================================== helpers */

bool think_guard_effort_is_off(std::string_view effort) {
    if (effort.size() != 3u && effort.size() != 4u) return false;
    char buf[4];
    for (size_t i = 0; i < effort.size(); ++i)
        buf[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(effort[i])));
    const std::string_view lo(buf, effort.size());
    return lo == "off" || lo == "none";
}

namespace {
inline std::string_view trim_tag_ws(std::string_view s) {
    while (!s.empty() && (s.front() == '\r' || s.front() == '\n' || s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t'))
        s.remove_suffix(1);
    return s;
}
} /* namespace */

ThinkContinuedState think_guard_continued_text_state(std::string_view continued_text,
                                                     std::string_view open_tag,
                                                     std::string_view close_tag) {
    const std::string_view ot = trim_tag_ws(open_tag);
    const std::string_view ct = trim_tag_ws(close_tag);
    if (continued_text.empty() || ct.empty()) return ThinkContinuedState::None;

    ThinkContinuedState st = ThinkContinuedState::None;
    char   fence_char    = '\0'; /* '`' or '~' when inside a fenced code block */
    size_t fence_len     = 0u;
    size_t inline_bt_len = 0u;   /* >0 when inside an inline backtick code span */
    bool   at_line_start = true;
    const size_t n       = continued_text.size();

    auto rest_of_line_ws = [&](size_t pos) -> bool {
        while (pos < n && continued_text[pos] != '\n') {
            const char c = continued_text[pos];
            if (c != ' ' && c != '\t' && c != '\r') return false;
            ++pos;
        }
        return true;
    };

    for (size_t i = 0; i < n;) {
        const char ch = continued_text[i];
        if (ch == '\n') {
            inline_bt_len = 0u;
            at_line_start = true;
            ++i;
            continue;
        }
        if (ch == '`' || ch == '~') {
            size_t run = 1u;
            while (i + run < n && continued_text[i + run] == ch) ++run;
            if (inline_bt_len == 0u && at_line_start && run >= 3u) {
                if (fence_char == '\0') {
                    fence_char = ch;
                    fence_len  = run;
                } else if (fence_char == ch && run >= fence_len && rest_of_line_ws(i + run)) {
                    fence_char = '\0';
                    fence_len  = 0u;
                }
            } else if (ch == '`' && fence_char == '\0') {
                if (inline_bt_len == 0u) {
                    inline_bt_len = run;
                } else if (inline_bt_len == run) {
                    inline_bt_len = 0u;
                }
            }
            at_line_start = false;
            i += run;
            continue;
        }
        if (fence_char == '\0' && inline_bt_len == 0u) {
            if (!ot.empty() && i + ot.size() <= n &&
                continued_text.substr(i, ot.size()) == ot) {
                st = ThinkContinuedState::Open;
                at_line_start = false;
                i += ot.size();
                continue;
            }
            if (i + ct.size() <= n &&
                continued_text.substr(i, ct.size()) == ct) {
                st = ThinkContinuedState::Closed;
                at_line_start = false;
                i += ct.size();
                continue;
            }
        }
        if (ch != ' ' && ch != '\t' && ch != '\r') at_line_start = false;
        ++i;
    }
    return st;
}

bool think_guard_prompt_has_unclosed_open(const std::vector<int32_t>& prompt,
                                          const ReasoningSpan& span,
                                          size_t max_scan) {
    if (!span.has_close_seq()) return false;
    const int olen = span.effective_open_len();
    if (olen <= 0 || prompt.size() < static_cast<size_t>(olen)) return false;
    const size_t n = prompt.size();
    const size_t scan_start = (max_scan > 0u && n > max_scan) ? (n - max_scan) : 0u;
    const int64_t opos = reasoning_find_last_open(prompt, scan_start, span);
    if (opos < 0) return false;
    const int64_t cpos = reasoning_find_last_close(
        prompt, static_cast<size_t>(opos) + static_cast<size_t>(olen), span);
    return cpos < 0;
}

ReasoningSpan think_guard_resolve_span(const ReasoningSpan& req_span,
                                       const ReasoningSpan& default_span,
                                       int64_t n_vocab) {
    auto valid_tok = [&](int32_t t) -> bool {
        return t >= 0 && (n_vocab <= 0 || static_cast<int64_t>(t) < n_vocab);
    };
    auto valid_seq = [&](const int32_t* seq, int len) -> bool {
        if (!seq || len <= 0 || len > kReasoningMaxSeq) return false;
        for (int i = 0; i < len; ++i)
            if (!valid_tok(seq[i])) return false;
        return true;
    };
    auto copy_close_checked = [&](const ReasoningSpan& src, ReasoningSpan* dst) -> bool {
        const int cl = src.effective_close_len();
        int32_t tmp[kReasoningMaxSeq];
        for (int i = 0; i < cl; ++i) tmp[i] = src.effective_close_tok(i);
        if (!valid_seq(tmp, cl)) return false;
        dst->close = (cl == 1) ? tmp[0] : -1;
        dst->set_close_seq(tmp, cl, /*update_single=*/false);
        dst->close_first_alt_n = 0;
        dst->close_last_alt_n  = 0;
        for (uint8_t i = 0; i < src.close_first_alt_n; ++i)
            if (valid_tok(src.close_first_alt[i])) dst->add_close_first_alt(src.close_first_alt[i]);
        for (uint8_t i = 0; i < src.close_last_alt_n; ++i)
            if (valid_tok(src.close_last_alt[i])) dst->add_close_last_alt(src.close_last_alt[i]);
        return true;
    };
    auto copy_open_checked = [&](const ReasoningSpan& src, ReasoningSpan* dst) -> bool {
        const int ol = src.effective_open_len();
        int32_t tmp[kReasoningMaxSeq];
        for (int i = 0; i < ol; ++i) tmp[i] = src.effective_open_tok(i);
        if (!valid_seq(tmp, ol)) return false;
        dst->open = (ol == 1) ? tmp[0] : -1;
        dst->set_open_seq(tmp, ol, /*update_single=*/false);
        dst->open_first_alt_n = 0;
        dst->open_last_alt_n  = 0;
        for (uint8_t i = 0; i < src.open_first_alt_n; ++i)
            if (valid_tok(src.open_first_alt[i])) dst->add_open_first_alt(src.open_first_alt[i]);
        for (uint8_t i = 0; i < src.open_last_alt_n; ++i)
            if (valid_tok(src.open_last_alt[i])) dst->add_open_last_alt(src.open_last_alt[i]);
        return true;
    };

    ReasoningSpan out{};
    out.starts_open = req_span.starts_open;
    if (valid_tok(req_span.frame)) out.frame = req_span.frame;
    else if (valid_tok(default_span.frame)) out.frame = default_span.frame;

    bool have_close = false;
    if (req_span.has_close_seq()) {
        have_close = copy_close_checked(req_span, &out);
    } else if (default_span.has_close_seq()) {
        have_close = copy_close_checked(default_span, &out);
    }
    if (!have_close) return ReasoningSpan{};

    if (req_span.effective_open_len() > 0) {
        (void)copy_open_checked(req_span, &out);
    } else if (default_span.effective_open_len() > 0) {
        (void)copy_open_checked(default_span, &out);
    }
    return out;
}

/* ================================================================== ThinkLoopGuardDetector */

ThinkLoopGuardDetector::ThinkLoopGuardDetector() {
    reset();
}

void ThinkLoopGuardDetector::reset() {
    pow_span_      = pow_u64(kHashBase, kIndexSpan - 1u);
    total_think_   = 0u;
    win_count_     = 0u;
    ring_pos_      = 0u;
    unique_4grams_ = 0u;
    h_span_        = 0ull;
    head_.fill(kEmpty);
    prev_.fill(kEmpty);
    next_.fill(kEmpty);
    bucket_.fill(kEmpty);
    for (FourGramSlot& s : nov_table_) s.count = 0u;
}

void ThinkLoopGuardDetector::unlink_slot(uint16_t slot) {
    const uint16_t b = bucket_[slot];
    if (b == kEmpty) return;
    const uint16_t p = prev_[slot];
    const uint16_t n = next_[slot];
    if (p != kEmpty) next_[p] = n;
    else             head_[b] = n;
    if (n != kEmpty) prev_[n] = p;
    prev_[slot]   = kEmpty;
    next_[slot]   = kEmpty;
    bucket_[slot] = kEmpty;
}

void ThinkLoopGuardDetector::nov_insert(const int32_t t[4]) {
    uint32_t idx = hash4_idx(t);
    for (uint32_t probe = 0u; probe < kNovCap; ++probe) {
        FourGramSlot& s = nov_table_[idx];
        if (s.count == 0u) {
            std::memcpy(s.t, t, sizeof(s.t));
            s.count = 1u;
            ++unique_4grams_;
            return;
        }
        if (std::memcmp(s.t, t, sizeof(s.t)) == 0) {
            ++s.count;
            return;
        }
        idx = (idx + 1u) & kNovMask;
    }
}

void ThinkLoopGuardDetector::nov_erase(const int32_t t[4]) {
    uint32_t idx = hash4_idx(t);
    for (uint32_t probe = 0u; probe < kNovCap; ++probe) {
        FourGramSlot& s = nov_table_[idx];
        if (s.count == 0u) return;
        if (std::memcmp(s.t, t, sizeof(s.t)) == 0) {
            if (s.count > 1u) {
                --s.count;
                return;
            }
            /* Count dropped 1 -> 0: backward-shift deletion (zero tombstones). */
            --unique_4grams_;
            uint32_t hole = idx;
            uint32_t cur  = (hole + 1u) & kNovMask;
            while (nov_table_[cur].count != 0u) {
                const uint32_t home = hash4_idx(nov_table_[cur].t);
                if (((cur - home) & kNovMask) >= ((cur - hole) & kNovMask)) {
                    nov_table_[hole] = nov_table_[cur];
                    hole = cur;
                }
                cur = (cur + 1u) & kNovMask;
            }
            nov_table_[hole].count = 0u;
            return;
        }
        idx = (idx + 1u) & kNovMask;
    }
}

uint16_t ThinkLoopGuardDetector::nov_lookup(const int32_t t[4]) const {
    uint32_t idx = hash4_idx(t);
    for (uint32_t probe = 0u; probe < kNovCap; ++probe) {
        const FourGramSlot& s = nov_table_[idx];
        if (s.count == 0u) return 0u;
        if (std::memcmp(s.t, t, sizeof(s.t)) == 0) return s.count;
        idx = (idx + 1u) & kNovMask;
    }
    return 0u;
}

void ThinkLoopGuardDetector::push(int32_t tok) {
    /* 1. Evict the 4-gram leaving the trailing 512-token window BEFORE overwriting ring_[slot]. */
    if (win_count_ >= kNovWin) {
        const uint32_t old_base = ring_pos_ - kNovWin;
        const int32_t old_g[4] = {
            ring_[(old_base + 0u) & kRingMask],
            ring_[(old_base + 1u) & kRingMask],
            ring_[(old_base + 2u) & kRingMask],
            ring_[(old_base + 3u) & kRingMask],
        };
        nov_erase(old_g);
    }

    /* 2. Update trailing W = 4096 ring and O(1) 32-token rolling Rabin-Karp hash index. */
    const uint16_t slot = static_cast<uint16_t>(ring_pos_ & kRingMask);
    unlink_slot(slot);

    const uint64_t m_new = mix_tok(tok);
    if (win_count_ >= kIndexSpan) {
        const int32_t old_tok = ring_[(ring_pos_ - kIndexSpan) & kRingMask];
        h_span_ = (h_span_ - mix_tok(old_tok) * pow_span_) * kHashBase + m_new;
    } else {
        h_span_ = h_span_ * kHashBase + m_new;
    }

    ring_[slot] = tok;
    ++ring_pos_;
    ++win_count_;
    ++total_think_;

    if (win_count_ >= kIndexSpan) {
        span_hash_[slot] = h_span_;
        const uint16_t b = static_cast<uint16_t>((h_span_ ^ (h_span_ >> 32)) & kBucketMask);
        const uint16_t old_head = head_[b];
        prev_[slot]   = kEmpty;
        next_[slot]   = old_head;
        bucket_[slot] = b;
        if (old_head != kEmpty) prev_[old_head] = slot;
        head_[b] = slot;
    }

    /* 3. Insert the new 4-gram entering the trailing 512-token window. */
    if (win_count_ >= 4u) {
        const uint32_t new_base = ring_pos_ - 4u;
        const int32_t new_g[4] = {
            ring_[(new_base + 0u) & kRingMask],
            ring_[(new_base + 1u) & kRingMask],
            ring_[(new_base + 2u) & kRingMask],
            ring_[(new_base + 3u) & kRingMask],
        };
        nov_insert(new_g);
    }
}

bool ThinkLoopGuardDetector::ring_spans_equal(uint32_t a_start, uint32_t b_start,
                                              uint32_t len) const {
    uint32_t rem = len;
    uint32_t pa  = a_start & kRingMask;
    uint32_t pb  = b_start & kRingMask;
    while (rem > 0u) {
        const uint32_t ca = kRingCap - pa;
        const uint32_t cb = kRingCap - pb;
        const uint32_t n  = std::min(rem, std::min(ca, cb));
        if (std::memcmp(&ring_[pa], &ring_[pb], static_cast<size_t>(n) * sizeof(int32_t)) != 0)
            return false;
        pa = (pa + n) & kRingMask;
        pb = (pb + n) & kRingMask;
        rem -= n;
    }
    return true;
}

bool ThinkLoopGuardDetector::check_verbatim(const ThinkLoopGuardConfig& cfg,
                                            uint32_t* out_span,
                                            uint32_t* out_repeats) const {
    if (out_span) *out_span = 0u;
    if (out_repeats) *out_repeats = 0u;

    if (total_think_ < cfg.verbatim_min_think_tok) return false;
    if (std::isfinite(cfg.verbatim_max_novelty) && cfg.verbatim_max_novelty > 0.0f) {
        if (win_count_ < kNovWin) return false;
        const float nov_ratio =
            static_cast<float>(unique_4grams_) / static_cast<float>(kNovFourGrams);
        if (nov_ratio >= cfg.verbatim_max_novelty) return false;
    }

    const uint32_t S   = kIndexSpan;
    const uint32_t L48 = kLongSpan;
    const uint32_t R48 = std::clamp<uint32_t>(cfg.verbatim_min_repeats, 2u, 8u);
    const uint32_t R32 = std::clamp<uint32_t>(cfg.verbatim_min_repeats_l32, 2u, 8u);
    const uint32_t min_need = std::min<uint32_t>(S * R32, L48 * R48);
    const uint32_t W   = std::clamp<uint32_t>(cfg.verbatim_window, min_need, kRingCap);
    const uint32_t max_gap = cfg.verbatim_max_gap;
    if (win_count_ < min_need) return false;

    const uint32_t avail     = std::min<uint32_t>(win_count_, W);
    const uint32_t max_age32 = (avail >= S)   ? (avail - S)   : 0u;
    const uint32_t max_age48 = (avail >= L48) ? (avail - L48) : 0u;
    bool           can_32    = (avail >= S * R32) && (max_gap == 0u || max_gap >= S);
    bool           can_48    = (avail >= L48 * R48) && (max_gap == 0u || max_gap >= L48);
    if (!can_32 && !can_48) return false;
    const uint16_t s         = static_cast<uint16_t>((ring_pos_ - 1u) & kRingMask);
    const uint64_t h         = span_hash_[s];
    const uint32_t s_start32 = (static_cast<uint32_t>(s) - (S - 1u)) & kRingMask;
    const uint32_t s_pfx16   = (static_cast<uint32_t>(s) - (L48 - 1u)) & kRingMask;

    uint32_t ages32[8];
    ages32[0] = 0u;
    uint32_t matches32        = 1u;
    uint32_t last_match_age32 = 0u;

    uint32_t ages48[8];
    ages48[0] = 0u;
    uint32_t matches48        = 1u;
    uint32_t last_match_age48 = 0u;

    auto finish_hit = [&](const uint32_t* ages, uint32_t count, uint32_t base_span) -> bool {
        uint32_t max_l = kMaxMatchLen;
        for (uint32_t m = 1u; m < count; ++m) {
            const uint32_t gap = ages[m] - ages[m - 1u];
            if (gap < max_l) max_l = gap;
        }
        const uint32_t oldest_avail = avail - ages[count - 1u];
        if (oldest_avail < max_l) max_l = oldest_avail;

        uint32_t matched_l = base_span;
        while (matched_l < max_l) {
            const int32_t ref_tok = ring_[(static_cast<uint32_t>(s) - matched_l) & kRingMask];
            bool all_eq = true;
            for (uint32_t m = 1u; m < count; ++m) {
                const uint32_t um = (static_cast<uint32_t>(s) - ages[m]) & kRingMask;
                if (ring_[(um - matched_l) & kRingMask] != ref_tok) {
                    all_eq = false;
                    break;
                }
            }
            if (!all_eq) break;
            ++matched_l;
        }
        if (out_span) *out_span = matched_l;
        if (out_repeats) *out_repeats = count;
        return true;
    };

    /* Bucket chains are strictly newest-first (increasing age); break once outside window/gap. */
    uint16_t u = next_[s];
    for (uint32_t guard = 0u; u != kEmpty && guard < kRingCap; ++guard, u = next_[u]) {
        const uint32_t age = (static_cast<uint32_t>(s) - static_cast<uint32_t>(u)) & kRingMask;
        if (age == 0u || age > max_age32) break;
        if (max_gap > 0u) {
            if (can_32 && age - last_match_age32 > max_gap) can_32 = false;
            if (can_48 && age - last_match_age48 > max_gap) can_48 = false;
            if (!can_32 && !can_48) break;
        }
        const bool want32 = can_32 && (age - last_match_age32 >= S);
        const bool want48 = can_48 && (age <= max_age48) && (age - last_match_age48 >= L48);
        if (!want32 && !want48) continue;
        if (span_hash_[u] != h) continue;

        const uint32_t u_start32 = (static_cast<uint32_t>(u) - (S - 1u)) & kRingMask;
        if (!ring_spans_equal(s_start32, u_start32, S)) continue;

        if (want48) {
            const uint32_t u_pfx16 = (static_cast<uint32_t>(u) - (L48 - 1u)) & kRingMask;
            if (ring_spans_equal(s_pfx16, u_pfx16, L48 - S)) {
                ages48[matches48++] = age;
                last_match_age48 = age;
                if (matches48 >= R48) return finish_hit(ages48, matches48, L48);
            }
        }
        if (want32) {
            ages32[matches32++] = age;
            last_match_age32 = age;
            if (matches32 >= R32) return finish_hit(ages32, matches32, S);
        }
    }
    return false;
}

bool ThinkLoopGuardDetector::check_novelty(const ThinkLoopGuardConfig& cfg,
                                           uint32_t* out_unique) const {
    if (out_unique) *out_unique = unique_4grams_;
    if (win_count_ < kNovWin || total_think_ < cfg.novelty_early_min_tok) return false;
    const float thresh = (total_think_ >= cfg.novelty_main_min_tok)
                             ? cfg.novelty_main_thresh
                             : cfg.novelty_early_thresh;
    if (!std::isfinite(thresh) || thresh <= 0.0f) return false;
    const float ratio = static_cast<float>(unique_4grams_) / static_cast<float>(kNovFourGrams);
    return ratio < thresh;
}

ThinkGuardTrigger ThinkLoopGuardDetector::check_current(const ThinkLoopGuardConfig& cfg,
                                                        uint32_t* out_span,
                                                        uint32_t* out_repeats,
                                                        uint32_t* out_unique) const {
    if (!cfg.loop_breaker_enabled) return ThinkGuardTrigger::None;
    if (check_verbatim(cfg, out_span, out_repeats)) return ThinkGuardTrigger::VerbatimLoop;
    if (check_novelty(cfg, out_unique)) return ThinkGuardTrigger::LowNoveltyLoop;
    return ThinkGuardTrigger::None;
}

ThinkGuardTrigger ThinkLoopGuardDetector::probe_draft_chain(const int32_t* anc, int dk,
                                                            const ThinkLoopGuardConfig& cfg,
                                                            uint32_t* out_span,
                                                            uint32_t* out_repeats,
                                                            uint32_t* out_unique) const {
    if (out_span) *out_span = 0u;
    if (out_repeats) *out_repeats = 0u;
    if (out_unique) *out_unique = unique_4grams_;
    if (!cfg.loop_breaker_enabled || !anc || dk <= 0) return ThinkGuardTrigger::None;
    if (dk > kThinkGuardMaxPos - 1) dk = kThinkGuardMaxPos - 1;

    const uint32_t udk        = static_cast<uint32_t>(dk);
    const uint32_t virt_win   = win_count_ + udk;
    const uint32_t virt_total = total_think_ + udk;
    const uint32_t S          = kIndexSpan;
    const uint32_t L48        = kLongSpan;
    const uint32_t R48        = std::clamp<uint32_t>(cfg.verbatim_min_repeats, 2u, 8u);
    const uint32_t R32        = std::clamp<uint32_t>(cfg.verbatim_min_repeats_l32, 2u, 8u);
    const uint32_t min_need   = std::min<uint32_t>(S * R32, L48 * R48);
    const uint32_t W          = std::clamp<uint32_t>(cfg.verbatim_window, min_need, kRingCap);
    const uint32_t max_gap    = cfg.verbatim_max_gap;

    /* Virtual token accessor: age = 0 is anc[dk - 1], age = dk - 1 is anc[0],
     * age = dk is ring_[(ring_pos_ - 1) & kRingMask], etc. */
    auto tok_at_age = [&](uint32_t age) -> int32_t {
        if (age < udk) return anc[udk - 1u - age];
        const uint32_t r_age = age - udk;
        return ring_[(ring_pos_ - 1u - r_age) & kRingMask];
    };

    /* 0. Compute exact speculative trailing 512-token unique 4-gram count ONCE (O(dk), zero heap
     *    alloc, zero mutation) whenever needed by either the verbatim novelty co-gate or the
     *    low-novelty loop detector. */
    const bool need_verb_nov = std::isfinite(cfg.verbatim_max_novelty) && cfg.verbatim_max_novelty > 0.0f;
    const bool want_eff_u    = (virt_win >= kNovWin) &&
                               (virt_total >= cfg.novelty_early_min_tok ||
                                (need_verb_nov && virt_total >= cfg.verbatim_min_think_tok));
    bool     has_eff_u  = false;
    uint32_t eff_u      = unique_4grams_;
    float    eff_ratio  = 1.0f;

    if (want_eff_u) {
        struct DeltaEntry {
            int32_t t[4];
            int16_t delta;
        };
        constexpr int kMaxDeltas = kThinkGuardMaxPos * 2;
        DeltaEntry deltas[kMaxDeltas];
        int n_deltas = 0;

        auto add_delta = [&](const int32_t g[4], int16_t d) {
            for (int i = 0; i < n_deltas; ++i) {
                if (std::memcmp(deltas[i].t, g, sizeof(deltas[i].t)) == 0) {
                    deltas[i].delta = static_cast<int16_t>(deltas[i].delta + d);
                    return;
                }
            }
            if (n_deltas < kMaxDeltas) {
                std::memcpy(deltas[n_deltas].t, g, sizeof(deltas[n_deltas].t));
                deltas[n_deltas].delta = d;
                ++n_deltas;
            }
        };

        const int lim = std::min<int>(dk, kThinkGuardMaxPos - 1);
        for (int j = 0; j < lim; ++j) {
            const uint32_t cur_win = win_count_ + static_cast<uint32_t>(j);
            if (cur_win >= kNovWin) {
                const uint32_t age0 = (udk - 1u - static_cast<uint32_t>(j)) + kNovWin;
                const int32_t old_g[4] = {
                    tok_at_age(age0),
                    tok_at_age(age0 - 1u),
                    tok_at_age(age0 - 2u),
                    tok_at_age(age0 - 3u),
                };
                add_delta(old_g, -1);
            }
            if (cur_win + 1u >= 4u) {
                const uint32_t a = udk - 1u - static_cast<uint32_t>(j);
                const int32_t new_g[4] = {
                    tok_at_age(a + 3u),
                    tok_at_age(a + 2u),
                    tok_at_age(a + 1u),
                    tok_at_age(a),
                };
                add_delta(new_g, +1);
            }
        }

        int32_t u = static_cast<int32_t>(unique_4grams_);
        for (int i = 0; i < n_deltas; ++i) {
            if (deltas[i].delta == 0) continue;
            const int32_t c0 = static_cast<int32_t>(nov_lookup(deltas[i].t));
            const int32_t c1 = c0 + static_cast<int32_t>(deltas[i].delta);
            if (c0 == 0 && c1 > 0) ++u;
            else if (c0 > 0 && c1 <= 0) --u;
        }
        eff_u     = static_cast<uint32_t>(std::max<int32_t>(0, u));
        eff_ratio = static_cast<float>(eff_u) / static_cast<float>(kNovFourGrams);
        has_eff_u = true;
        if (out_unique) *out_unique = eff_u;
    }

    /* 1. Verbatim cycle probe over virtual stream `ring_ + anc[0..dk-1]` (exact parity with
     *    check_verbatim(): min floor + active novelty co-gate + tight consecutive gap). */
    const bool verb_nov_ok = !need_verb_nov || (has_eff_u && eff_ratio < cfg.verbatim_max_novelty);
    if (verb_nov_ok && virt_total >= cfg.verbatim_min_think_tok && virt_win >= min_need) {
        const uint32_t avail     = std::min<uint32_t>(virt_win, W);
        const uint32_t max_age32 = (avail >= S)   ? (avail - S)   : 0u;
        const uint32_t max_age48 = (avail >= L48) ? (avail - L48) : 0u;
        bool           can_32    = (avail >= S * R32) && (max_gap == 0u || max_gap >= S);
        bool           can_48    = (avail >= L48 * R48) && (max_gap == 0u || max_gap >= L48);

        if (can_32 || can_48) {
            /* Compute 64-bit Rabin-Karp hash of the trailing S tokens (ages S-1 down to 0). */
            uint64_t h_cand = 0ull;
            for (uint32_t i = S; i-- > 0u;) {
                h_cand = h_cand * kHashBase + mix_tok(tok_at_age(i));
            }

            auto virt_spans_eq_range = [&](uint32_t age_b, uint32_t k0, uint32_t k1) -> bool {
                for (uint32_t k = k0; k < k1; ++k) {
                    if (tok_at_age(k) != tok_at_age(age_b + k)) return false;
                }
                return true;
            };

            uint32_t ages32[8];
            ages32[0] = 0u;
            uint32_t matches32        = 1u;
            uint32_t last_match_age32 = 0u;

            uint32_t ages48[8];
            ages48[0] = 0u;
            uint32_t matches48        = 1u;
            uint32_t last_match_age48 = 0u;

            auto finish_probe_hit = [&](const uint32_t* ages, uint32_t count,
                                        uint32_t base_span) -> ThinkGuardTrigger {
                uint32_t max_l = kMaxMatchLen;
                for (uint32_t m = 1u; m < count; ++m) {
                    const uint32_t gap = ages[m] - ages[m - 1u];
                    if (gap < max_l) max_l = gap;
                }
                const uint32_t oldest_avail = avail - ages[count - 1u];
                if (oldest_avail < max_l) max_l = oldest_avail;

                uint32_t matched_l = base_span;
                while (matched_l < max_l) {
                    const int32_t ref_tok = tok_at_age(matched_l);
                    bool all_eq = true;
                    for (uint32_t m = 1u; m < count; ++m) {
                        if (tok_at_age(ages[m] + matched_l) != ref_tok) {
                            all_eq = false;
                            break;
                        }
                    }
                    if (!all_eq) break;
                    ++matched_l;
                }
                if (out_span) *out_span = matched_l;
                if (out_repeats) *out_repeats = count;
                return ThinkGuardTrigger::VerbatimLoop;
            };

            /* Check earlier spans ending inside `anc` itself if `dk >= S + 1` (rare, e.g. big trees). */
            for (uint32_t age = S; age < udk && age <= max_age32; ++age) {
                if (max_gap > 0u) {
                    if (can_32 && age - last_match_age32 > max_gap) can_32 = false;
                    if (can_48 && age - last_match_age48 > max_gap) can_48 = false;
                    if (!can_32 && !can_48) break;
                }
                const bool want32 = can_32 && (age - last_match_age32 >= S);
                const bool want48 = can_48 && (age <= max_age48) && (age - last_match_age48 >= L48);
                if (!want32 && !want48) continue;
                if (!virt_spans_eq_range(age, 0u, S)) continue;
                if (want48 && virt_spans_eq_range(age, S, L48)) {
                    ages48[matches48++] = age;
                    last_match_age48 = age;
                    if (matches48 >= R48) return finish_probe_hit(ages48, matches48, L48);
                }
                if (want32) {
                    ages32[matches32++] = age;
                    last_match_age32 = age;
                    if (matches32 >= R32) return finish_probe_hit(ages32, matches32, S);
                }
            }

            /* Probe committed Rabin-Karp bucket for matches ending inside `ring_`. */
            if ((can_32 || can_48) && win_count_ >= S) {
                const uint16_t b = static_cast<uint16_t>((h_cand ^ (h_cand >> 32)) & kBucketMask);
                const uint16_t s_newest = static_cast<uint16_t>((ring_pos_ - 1u) & kRingMask);
                const uint32_t ring_avail = std::min<uint32_t>(win_count_, kRingCap);
                const uint32_t ring_max_r_age = (ring_avail >= S) ? (ring_avail - S) : 0u;

                uint16_t u = head_[b];
                for (uint32_t guard = 0u; u != kEmpty && guard < kRingCap; ++guard, u = next_[u]) {
                    const uint32_t r_age = (static_cast<uint32_t>(s_newest) - static_cast<uint32_t>(u)) & kRingMask;
                    if (r_age > ring_max_r_age) break;
                    const uint32_t age = udk + r_age;
                    if (age > max_age32) break;
                    if (max_gap > 0u) {
                        if (can_32 && age - last_match_age32 > max_gap) can_32 = false;
                        if (can_48 && age - last_match_age48 > max_gap) can_48 = false;
                        if (!can_32 && !can_48) break;
                    }
                    const bool want32 = can_32 && (age - last_match_age32 >= S);
                    const bool want48 = can_48 && (age <= max_age48) && (age - last_match_age48 >= L48);
                    if (!want32 && !want48) continue;
                    if (span_hash_[u] != h_cand) continue;
                    if (!virt_spans_eq_range(age, 0u, S)) continue;

                    if (want48 && virt_spans_eq_range(age, S, L48)) {
                        ages48[matches48++] = age;
                        last_match_age48 = age;
                        if (matches48 >= R48) return finish_probe_hit(ages48, matches48, L48);
                    }
                    if (want32) {
                        ages32[matches32++] = age;
                        last_match_age32 = age;
                        if (matches32 >= R32) return finish_probe_hit(ages32, matches32, S);
                    }
                }
            }
        }
    }

    /* 2. Low-novelty 4-gram check (reusing exact `eff_ratio` computed in Step 0). */
    if (has_eff_u && virt_total >= cfg.novelty_early_min_tok) {
        const float thresh = (virt_total >= cfg.novelty_main_min_tok)
                                 ? cfg.novelty_main_thresh
                                 : cfg.novelty_early_thresh;
        if (std::isfinite(thresh) && thresh > 0.0f && eff_ratio < thresh) {
            return ThinkGuardTrigger::LowNoveltyLoop;
        }
    }

    return ThinkGuardTrigger::None;
}

/* ================================================================== ThinkLoopGuardSeq */

void ThinkLoopGuardSeq::reset() {
    initialized_          = false;
    is_muse_              = false;
    loop_enabled_         = false;
    closed_event_emitted_ = false;
    near_boundary_        = false;
    phase_                = ThinkGuardPhase::Disabled;
    latched_trigger_      = ThinkGuardTrigger::None;
    force_pos_            = 0;
    output_seen_          = 0;
    last_max_tokens_      = 0;
    span_                 = ReasoningSpan{};
    rc_                   = ReasoningCount{};
    muse_.reset();
    muse_init_.reset();
    det_.reset();
}

void ThinkLoopGuardSeq::ensure_detector(bool loop_breaker_enabled) {
    if (!loop_breaker_enabled) return;
    if (!det_) det_ = std::make_unique<ThinkLoopGuardDetector>();
}

void ThinkLoopGuardSeq::release_detector() {
    det_.reset();
}

void ThinkLoopGuardSeq::init_span(const ReasoningSpan& span_in,
                                  const std::vector<int32_t>& prompt,
                                  bool probe_prompt_open,
                                  bool effort_off,
                                  bool loop_breaker_enabled,
                                  bool deep_prompt_scan,
                                  std::string_view continued_text,
                                  std::string_view open_tag,
                                  std::string_view close_tag) {
    reset();
    initialized_  = true;
    is_muse_      = false;
    loop_enabled_ = loop_breaker_enabled;

    if (effort_off || !span_in.has_close_seq()) {
        phase_ = ThinkGuardPhase::Disabled;
        return;
    }

    span_ = span_in;

    /* 1. Assistant prefill text (`continue_final_message`): evaluate BEFORE `starts_open` so a
     *    closed prefill (`<think>...</think>\nVisible`) always disables the guard even if the
     *    model's default span has `starts_open == true`, and an open prefill (`<think>\n...`)
     *    always enters `InThink` even when chat tokenization encoded `<think>` inside
     *    `input_spans` without special control tokens. */
    ThinkContinuedState cs = ThinkContinuedState::None;
    if (!continued_text.empty() && !close_tag.empty()) {
        cs = think_guard_continued_text_state(continued_text, open_tag, close_tag);
        if (cs == ThinkContinuedState::Closed) {
            phase_ = ThinkGuardPhase::Disabled;
            return;
        }
        if (cs == ThinkContinuedState::Open) {
            span_.starts_open = true;
        }
    }

    /* 2. Prompt-token check when continued_text did not explicitly open thinking:
     *    check closed tail even when `span_.starts_open` was inherited so `<think>\n\n</think>\n\n`
     *    (`enable_thinking: false`) never falsely enters `InThink`. */
    if (cs != ThinkContinuedState::Open) {
        ReasoningSpan closed_probe = span_;
        closed_probe.starts_open = false;
        if (reasoning_prompt_closed_think(prompt, closed_probe)) {
            phase_ = ThinkGuardPhase::Disabled;
            return;
        }
        if (!span_.starts_open && probe_prompt_open) {
            const bool prompt_open =
                deep_prompt_scan
                    ? think_guard_prompt_has_unclosed_open(prompt, span_)
                    : reasoning_prompt_starts_open(prompt, span_);
            if (prompt_open) span_.starts_open = true;
        }
    }

    rc_.start(span_);
    if (rc_.inside()) {
        phase_ = ThinkGuardPhase::InThink;
        ensure_detector(loop_breaker_enabled);
    } else if (rc_.st == ReasoningCount::Done) {
        phase_ = ThinkGuardPhase::ExitedThink;
    } else {
        phase_ = ThinkGuardPhase::Idle;
    }
}

void ThinkLoopGuardSeq::init_muse(const CastMuseChannelInfo& info,
                                  const std::vector<int32_t>& prompt,
                                  bool effort_off,
                                  bool loop_breaker_enabled) {
    reset();
    initialized_  = true;
    is_muse_      = true;
    loop_enabled_ = loop_breaker_enabled;

    if (effort_off || !info.valid()) {
        phase_ = ThinkGuardPhase::Disabled;
        return;
    }

    muse_.start_from_prompt(info, prompt);
    muse_init_ = muse_;
    if (muse_.in_self()) {
        phase_ = ThinkGuardPhase::InThink;
        ensure_detector(loop_breaker_enabled);
    } else {
        phase_ = ThinkGuardPhase::Idle;
    }
}

bool ThinkLoopGuardSeq::near_trigger_boundary(int64_t output_size, int64_t max_tokens,
                                              int64_t pipe_lead,
                                              const ThinkLoopGuardConfig& cfg) const {
    if (!initialized_ || phase_ == ThinkGuardPhase::Disabled ||
        phase_ == ThinkGuardPhase::ExitedThink) {
        return false;
    }
    if (is_forcing()) return true;
    if (phase_ != ThinkGuardPhase::InThink) return false;
    const int64_t lead = std::max<int64_t>(0, pipe_lead);
    if (cfg.safety_net_enabled) {
        const int64_t reserve = cfg.safety_net_reserve(max_tokens);
        if (reserve > 0 && (max_tokens - (output_size + lead)) <= reserve) return true;
    }
    if (cfg.soft_ceiling > 0) {
        if (think_tokens() + lead >= static_cast<int64_t>(cfg.soft_ceiling)) return true;
    }
    return false;
}

void ThinkLoopGuardSeq::push_committed_think_token(int32_t tok, const ThinkLoopGuardConfig& cfg,
                                                   ThinkGuardCommitEvent* ev) {
    if (!cfg.loop_breaker_enabled || tok < 0) return;
    ensure_detector(true);
    det_->push(tok);
    if (latched_trigger_ == ThinkGuardTrigger::None) {
        uint32_t sp = 0u, rep = 0u, u4 = 0u;
        const ThinkGuardTrigger trig = det_->check_current(cfg, &sp, &rep, &u4);
        if (trig != ThinkGuardTrigger::None) {
            latched_trigger_ = trig;
            if (ev) {
                ev->latched         = trig;
                ev->matched_span    = sp;
                ev->matched_repeats = rep;
                ev->unique_4grams   = u4;
                ev->think_tokens    = think_tokens();
            }
        }
    }
}

void ThinkLoopGuardSeq::sync_committed(const std::vector<int32_t>& output,
                                       const ThinkLoopGuardConfig& cfg,
                                       const CastMuseChannelInfo* muse_info) {
    if (!initialized_ || phase_ == ThinkGuardPhase::Disabled ||
        phase_ == ThinkGuardPhase::ExitedThink) {
        output_seen_ = output.size();
        return;
    }
    if (output_seen_ > output.size()) {
        /* Defensive rollback if output ever shrank (should never happen for live seq ids). */
        if (is_muse_) {
            if (!muse_info || !muse_info->valid()) return;
            muse_ = muse_init_;
            phase_ = muse_.in_self() ? ThinkGuardPhase::InThink : ThinkGuardPhase::Idle;
        } else {
            rc_.start(span_);
            phase_ = rc_.inside() ? ThinkGuardPhase::InThink : ThinkGuardPhase::Idle;
        }
        latched_trigger_      = ThinkGuardTrigger::None;
        force_pos_            = 0;
        near_boundary_        = false;
        closed_event_emitted_ = false;
        output_seen_          = 0;
        release_detector();
        if (phase_ == ThinkGuardPhase::InThink) ensure_detector(cfg.loop_breaker_enabled);
    }
    if (output_seen_ < output.size()) {
        const size_t n_new = output.size() - output_seen_;
        (void)commit_tokens(output.data() + output_seen_, static_cast<int>(n_new),
                            nullptr, nullptr, cfg, muse_info);
    }
}

bool ThinkLoopGuardSeq::plan_step(const ThinkLoopGuardConfig& cfg,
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
                                  ThinkGuardStepPlan* out_plan) const {
    if (out_plan) *out_plan = ThinkGuardStepPlan{};
    if (!initialized_ || !cfg.any_enabled() || n_pos <= 0 ||
        phase_ == ThinkGuardPhase::Disabled || phase_ == ThinkGuardPhase::ExitedThink) {
        return false;
    }
    if (is_muse_ && (!muse_info || !muse_info->valid())) return false;
    const int clen = is_muse_ ? 1 : span_.effective_close_len();
    if (clen <= 0) return false;

    const int eff_n_pos = std::min<int>(n_pos, kThinkGuardMaxPos);
    const int lim_pos   = (host_drafts_available && draft && n_draft > 0)
                              ? std::min<int>(eff_n_pos, 1 + n_draft)
                              : 1;
    const int64_t reserve = cfg.safety_net_reserve(max_tokens);

    /* Per-node speculative state (chain or tree). */
    ReasoningCount       node_rc[kThinkGuardMaxPos];
    CastMuseChannelState node_muse[kThinkGuardMaxPos];
    ThinkGuardPhase      node_phase[kThinkGuardMaxPos];
    ThinkGuardTrigger    node_latched[kThinkGuardMaxPos];
    uint8_t              node_fp[kThinkGuardMaxPos];
    int32_t              node_forced_tok[kThinkGuardMaxPos];
    bool                 node_forced[kThinkGuardMaxPos];
    bool                 node_dead[kThinkGuardMaxPos];
    int32_t              node_depth[kThinkGuardMaxPos];
    int32_t              node_parent[kThinkGuardMaxPos];

    bool any_action = false;

    for (int k = 0; k < lim_pos; ++k) {
        node_forced[k]     = false;
        node_forced_tok[k] = -1;
        node_dead[k]       = false;
        node_fp[k]         = 0;
        node_latched[k]    = ThinkGuardTrigger::None;

        if (k == 0) {
            node_parent[0]  = -1;
            node_depth[0]   = 0;
            node_phase[0]   = phase_;
            node_latched[0] = latched_trigger_;
            node_fp[0]      = (clen > 1 && force_pos_ > 0 && static_cast<int>(force_pos_) < clen)
                                  ? force_pos_ : 0;
            if (is_muse_) node_muse[0] = muse_;
            else          node_rc[0]   = rc_;
        } else {
            int p = k - 1;
            if (spec_is_tree && draft_parent) {
                const int pj = draft_parent[k - 1];
                if (pj >= 0 && pj < k) p = pj;
            }
            node_parent[k]  = p;
            node_depth[k]   = node_depth[p] + 1;
            node_dead[k]    = node_dead[p];
            node_phase[k]   = node_phase[p];
            node_latched[k] = node_latched[p];
            node_fp[k]      = node_fp[p];

            if (node_dead[k] || node_phase[k] == ThinkGuardPhase::ExitedThink ||
                node_phase[k] == ThinkGuardPhase::Disabled) {
                continue;
            }

            const int32_t dtok = draft[k - 1];
            /* If parent row was forced, verification accepts this child ONLY if dtok == forced_tok. */
            if (node_forced[p]) {
                if (dtok != node_forced_tok[p]) {
                    node_dead[k] = true;
                    continue;
                }
                if (clen == 1) {
                    node_phase[k]   = ThinkGuardPhase::ExitedThink;
                    node_latched[k] = ThinkGuardTrigger::None;
                    node_fp[k]      = 0;
                    continue;
                }
                const int next_fp = static_cast<int>(node_fp[p]) + 1;
                if (next_fp >= clen) {
                    node_phase[k]   = ThinkGuardPhase::ExitedThink;
                    node_latched[k] = ThinkGuardTrigger::None;
                    node_fp[k]      = 0;
                    continue;
                }
                node_fp[k] = static_cast<uint8_t>(next_fp);
            }

            /* Advance reasoning tracker by the parent's draft token `dtok`. */
            if (is_muse_) {
                node_muse[k] = node_muse[p];
                const bool was_in = node_muse[k].in_self();
                node_muse[k].push(*muse_info, dtok);
                const bool now_in = node_muse[k].in_self();
                if (was_in && !now_in) {
                    node_phase[k]   = ThinkGuardPhase::ExitedThink;
                    node_latched[k] = ThinkGuardTrigger::None;
                    node_fp[k]      = 0;
                } else if (!was_in && now_in) {
                    node_phase[k] = ThinkGuardPhase::InThink;
                }
            } else {
                node_rc[k] = node_rc[p];
                const bool was_in = node_rc[k].inside();
                node_rc[k].push(span_, dtok);
                const bool now_in = node_rc[k].inside();
                if (was_in && !now_in) {
                    node_phase[k]   = ThinkGuardPhase::ExitedThink;
                    node_latched[k] = ThinkGuardTrigger::None;
                    node_fp[k]      = 0;
                } else if (!was_in && now_in) {
                    node_phase[k] = ThinkGuardPhase::InThink;
                } else if (node_rc[k].st == ReasoningCount::Done) {
                    node_phase[k] = ThinkGuardPhase::ExitedThink;
                }
            }
        }

        if (node_dead[k] || node_phase[k] != ThinkGuardPhase::InThink) continue;

        /* Determine whether row k must force a close token. */
        ThinkGuardTrigger trig = node_latched[k];
        const int64_t t_gen    = output_size + static_cast<int64_t>(node_depth[k]);
        const int64_t t_think  = is_muse_ ? node_muse[k].self_body : node_rc[k].body;

        if (trig == ThinkGuardTrigger::None && reserve > 0 && (max_tokens - t_gen) <= reserve) {
            trig = ThinkGuardTrigger::SafetyNet;
        }
        if (trig == ThinkGuardTrigger::None && cfg.soft_ceiling > 0 &&
            t_think >= static_cast<int64_t>(cfg.soft_ceiling)) {
            trig = ThinkGuardTrigger::SoftCeiling;
        }
        /* For speculative rows k > 0, probe the loop detector on the thinking-only draft suffix
         * from root to k (zero mutation of committed detector state!). */
        if (trig == ThinkGuardTrigger::None && cfg.loop_breaker_enabled && k > 0 &&
            phase_ == ThinkGuardPhase::InThink && det_ != nullptr) {
            int32_t anc[kThinkGuardMaxPos];
            int dk = 0;
            int chain[kThinkGuardMaxPos];
            int cl = 0;
            for (int cur = k; cur > 0 && cl < kThinkGuardMaxPos; cur = node_parent[cur]) {
                chain[cl++] = cur;
            }
            for (int ci = cl - 1; ci >= 0; --ci) {
                anc[dk++] = draft[chain[ci] - 1];
            }
            if (dk > 0) {
                trig = det_->probe_draft_chain(anc, dk, cfg);
            }
        }

        if (trig == ThinkGuardTrigger::None) continue;

        /* Resolve exact close token to force on row k. */
        int32_t close_tok = -1;
        uint8_t emit_pos  = 0;
        if (is_muse_) {
            close_tok = muse_info->eom_tok;
            emit_pos  = 0;
        } else if (clen == 1) {
            close_tok = span_.effective_close_tok(0);
            emit_pos  = 0;
        } else {
            int idx = 0;
            if (node_fp[k] > 0 && static_cast<int>(node_fp[k]) < clen) {
                idx = static_cast<int>(node_fp[k]);
            } else if (node_rc[k].close_matched > 0 &&
                       static_cast<int>(node_rc[k].close_matched) < clen) {
                idx = static_cast<int>(node_rc[k].close_matched);
            }
            close_tok = span_.effective_close_tok(idx);
            emit_pos  = static_cast<uint8_t>(idx);
        }
        if (close_tok < 0) continue;

        node_forced[k]     = true;
        node_forced_tok[k] = close_tok;
        node_latched[k]    = trig;
        node_fp[k]         = emit_pos;
        any_action         = true;

        if (out_actions) {
            out_actions->push_back(ThinkGuardRowAction{ first_row + k, close_tok, trig });
        }
        if (out_plan && k >= 0 && k < kThinkGuardMaxPos) {
            out_plan->any_forced       = true;
            out_plan->row_forced[k]    = true;
            if (static_cast<int>(emit_pos) + 1 >= clen) {
                out_plan->any_final   = true;
                out_plan->row_final[k] = true;
            }
            out_plan->row_trigger[k]    = trig;
            out_plan->row_forced_tok[k] = close_tok;
            out_plan->row_force_pos[k]  = emit_pos;
        }
    }

    return any_action;
}

ThinkGuardCommitEvent ThinkLoopGuardSeq::commit_tokens(const int32_t* new_toks,
                                                       int n_new,
                                                       const int32_t* row_indices,
                                                       const ThinkGuardStepPlan* step_plan,
                                                       const ThinkLoopGuardConfig& cfg,
                                                       const CastMuseChannelInfo* muse_info) {
    ThinkGuardCommitEvent ev{};
    if (!initialized_ || !new_toks || n_new <= 0) return ev;

    if (phase_ == ThinkGuardPhase::Disabled || phase_ == ThinkGuardPhase::ExitedThink) {
        output_seen_ += static_cast<size_t>(n_new);
        return ev;
    }

    const int clen = is_muse_ ? 1 : span_.effective_close_len();

    for (int i = 0; i < n_new; ++i) {
        const int32_t tok  = new_toks[i];
        const int     ridx = row_indices ? row_indices[i] : i;
        ++output_seen_;

        if (phase_ == ThinkGuardPhase::ExitedThink || phase_ == ThinkGuardPhase::Disabled)
            continue;

        const bool row_forced =
            step_plan != nullptr && ridx >= 0 && ridx < kThinkGuardMaxPos &&
            step_plan->row_forced[ridx];
        const ThinkGuardTrigger row_trig =
            row_forced ? step_plan->row_trigger[ridx] : ThinkGuardTrigger::None;
        const int32_t row_ftok =
            row_forced ? step_plan->row_forced_tok[ridx] : -1;
        const uint8_t row_fpos =
            row_forced ? step_plan->row_force_pos[ridx] : 0u;

        const ThinkGuardPhase prev_phase = phase_;

        if (is_muse_) {
            if (!muse_info || !muse_info->valid()) {
                phase_ = ThinkGuardPhase::Disabled;
                release_detector();
                continue;
            }
            const bool was_in = muse_.in_self();
            muse_.push(*muse_info, tok);
            const bool now_in = muse_.in_self();
            if (was_in && !now_in) {
                phase_          = ThinkGuardPhase::ExitedThink;
                near_boundary_  = false;
                ev.exited_think = true;
                ev.think_tokens = muse_.self_body;
                if (!closed_event_emitted_ && row_forced && tok == row_ftok &&
                    row_trig != ThinkGuardTrigger::None) {
                    ev.closed_by          = row_trig;
                    closed_event_emitted_ = true;
                }
                latched_trigger_ = ThinkGuardTrigger::None;
                force_pos_       = 0;
                release_detector();
                continue;
            }
            if (!was_in && now_in) {
                phase_ = ThinkGuardPhase::InThink;
                ensure_detector(cfg.loop_breaker_enabled);
                continue;
            }
            if (phase_ == ThinkGuardPhase::InThink && prev_phase == ThinkGuardPhase::InThink) {
                push_committed_think_token(tok, cfg, &ev);
            }
            continue;
        }

        /* Standard `<think>`/`</think>`, `[THINK]`/`[/THINK]`, Gemma `<|channel>thought`, or
         * multi-token BPE close sequences. */
        const bool was_in = rc_.inside();
        rc_.push(span_, tok);
        const bool now_in = rc_.inside();

        if (was_in && !now_in) {
            /* Completed close_seq -> EXITED_THINK. */
            phase_          = ThinkGuardPhase::ExitedThink;
            near_boundary_  = false;
            ev.exited_think = true;
            ev.think_tokens = rc_.body;
            if (!closed_event_emitted_ && row_forced && tok == row_ftok &&
                row_trig != ThinkGuardTrigger::None) {
                ev.closed_by          = row_trig;
                closed_event_emitted_ = true;
            }
            latched_trigger_ = ThinkGuardTrigger::None;
            force_pos_       = 0;
            release_detector();
            continue;
        }

        if (!was_in && now_in) {
            /* Just entered thinking (inline `<think>` on token 0). */
            phase_ = ThinkGuardPhase::InThink;
            ensure_detector(cfg.loop_breaker_enabled);
            continue;
        }

        if (!was_in && rc_.st == ReasoningCount::Done) {
            /* Model declined to open thinking on token 0 -> visible output untouched. */
            phase_         = ThinkGuardPhase::ExitedThink;
            near_boundary_ = false;
            release_detector();
            continue;
        }

        if (phase_ == ThinkGuardPhase::InThink && prev_phase == ThinkGuardPhase::InThink) {
            /* Handle multi-token close continuation (`clen > 1`). */
            if (clen > 1) {
                if (row_forced && tok == row_ftok && static_cast<int>(row_fpos) + 1 < clen) {
                    force_pos_ = static_cast<uint8_t>(row_fpos + 1u);
                    if (row_trig != ThinkGuardTrigger::None) latched_trigger_ = row_trig;
                    continue;
                }
                if (force_pos_ > 0) {
                    /* Diverged mid-forced-close (e.g. grammar refused close token): reset cursor. */
                    force_pos_ = 0;
                }
            }
            push_committed_think_token(tok, cfg, &ev);
        }
    }

    return ev;
}

} /* namespace rad */

#endif /* RAD_OMNI_ONLY */
