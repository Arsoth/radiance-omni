/* state_edit.h -- OMNI-ONLY — DO NOT UPSTREAM:
 * Arm C: One-Shot Post-Prefill Recurrent-State Editing (LPTune-style GDN & GDP State Edit,
 * optionally Route-Gated via CAST).
 *
 * Math (latentport.lptune.v1, Apache-2.0):
 *   S_new[l, h, v, k] = S[l, h, v, k] + eff_scale * (B[l, h, v, k] + G[l, h, k] * (S[l, h, v, k] / rms_v))
 * where rms_v = sqrt(mean_v(S[l, h, :, k]^2) + eps) reduces along the value axis (dim 2, head_v).
 *
 * Invariants:
 *   1. Strictly opt-in (`--state-edit <path>`, default OFF = 0.00 ms / 0 B overhead).
 *   2. Runs AT MOST ONCE per sequence, strictly AFTER prefill + prefix-cache checkpoint save +
 *      token-0 sampling + CAST route readback, and strictly BEFORE decode step 1 consumes token 0.
 *   3. Prefix-cache checkpoints ALWAYS store the unedited recurrent state; edits apply solely to
 *      each sequence's private working recurrent slot (`KVManager::state_slot(seq, kv_group)`).
 *   4. Speculative verify & rollback steps NEVER re-trigger the edit; preemption resets the
 *      per-sequence latch so re-prefill cleanly applies once again.
 *   5. Under `--state-edit-route-gate on`, edits fire ONLY on sequences whose latched CAST prefill
 *      route matches `state_edit_routes` (default
 *      `reason,agentic,coding_math_reason,agentic_tools,code_tech,math_general,code_review`),
 *      leaving all other routes and unsteered requests 100% bit-identical (`0.00 ms`).
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include "rad_abi.h"
#include "rad_device.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {

/* Host-side validated LPTune recurrent-state edit adapter.
 * Stores bias pre-transposed into Radiance's [L, H_all, head_v, head_k] layout and gain as
 * [L, H_all, head_k] in FP32, with every element verified finite at load time. */
struct StateEditAdapter {
    std::string          source_path;
    std::string          adapter_name;
    std::string          op_name;
    int64_t              n_layers   = 0;
    int64_t              n_head_all = 0;
    int64_t              head_v     = 0;
    int64_t              head_k     = 0;
    float                base_scale = 0.07f;
    float                epsilon    = 1e-12f;
    std::vector<int32_t> layers;      /* optional global layer indices from lptune.json/config.json */
    std::vector<float>   bias_vk;     /* [n_layers, n_head_all, head_v, head_k] F32 */
    std::vector<float>   gain;        /* [n_layers, n_head_all, head_k] F32 */

    bool loaded() const { return n_layers > 0 && n_head_all > 0 && head_v > 0 && head_k > 0; }
    void clear();

    /* Load from an adapter directory (containing lptune.safetensors + optional lptune.json/config.json)
     * or directly from a .safetensors file (with optional sibling JSON sidecar). */
    int load(const std::string& path, std::string* err = nullptr);

    /* Extract contiguous TP head slice [head_off, head_off + n_head_local) across all layers:
     *   out_bias: [n_layers, n_head_local, head_v, head_k]
     *   out_gain: [n_layers, n_head_local, head_k] */
    int slice_for_rank(int64_t head_off, int64_t n_head_local,
                       std::vector<float>* out_bias,
                       std::vector<float>* out_gain) const;
};

/* Decision returned by `StateEditSeqTracker::evaluate(...)` for exact telemetry attribution. */
enum class StateEditDecision : uint8_t {
    Apply = 0,          /* Fire one-shot post-prefill state edit on this sequence */
    IgnoreNotEligible,  /* Non-prefill, intermediate chunk, or already applied */
    SkippedRoute,       /* Skipped by CAST route gate or `--state-edit-min-margin` */
    SkippedNothink,     /* Skipped because thinking is disabled (`--state-edit-skip-nothink on`) */
    SkippedOther,       /* Skipped for other reasons (`scale==0`, `parcel_out`/`embed`, finished on tok 0, etc.) */
};

/* Pure host state-machine governing one-shot application, preemption reset, and CAST route gating.
 * Decoupled from Engine/GPU so unit tests verify every transition deterministically on CPU. */
class StateEditSeqTracker {
public:
    void configure(bool route_gated, bool skip_nothink, const std::string& routes_csv,
                   float min_margin = 0.0f);
    void clear();

    bool route_gated() const { return route_gated_; }
    bool skip_nothink() const { return skip_nothink_; }
    float min_margin() const { return min_margin_; }
    const std::vector<std::string>& target_routes() const { return target_routes_; }

    /* Call when a sequence begins/resumes prefill; resets the one-shot latch if starting from
     * position 0 (fresh or post-preemption re-prefill) or restoring a clean prefix checkpoint. */
    void on_prefill_chunk(uint64_t seq, int32_t ctx_len, bool restored_ckpt);

    /* Explicit preemption reset (e.g. KV eviction -> re-prefill). */
    void on_preempt(uint64_t seq);

    /* Latch the CAST prefill route ID and optional exact FP32 router decision margin read back
     * from GPU (`route_id == -1` = abstained, `>= 0` = route id). */
    void on_cast_route(uint64_t seq, int32_t route_id,
                       float margin = -1.0f, bool has_margin = false);

    /* Query latched CAST route/margin for diagnostics (returns false if no route latched). */
    bool latched_route(uint64_t seq, int32_t* out_route_id,
                       float* out_margin = nullptr, bool* out_has_margin = nullptr) const;

    /* Classify whether `seq` should apply or why it is skipped on this step. */
    StateEditDecision evaluate(uint64_t seq,
                               bool is_prefill,
                               bool produces_token,
                               bool is_running,
                               bool thinking_disabled,
                               const std::vector<std::string>& route_names,
                               bool eff_scale_zero = false,
                               bool skipped_other_req = false) const;

    /* Decide whether `seq` should receive the one-shot post-prefill state edit on this step. */
    bool should_apply(uint64_t seq,
                      bool is_prefill,
                      bool produces_token,
                      bool is_running,
                      bool thinking_disabled,
                      const std::vector<std::string>& route_names) const;

    void mark_applied(uint64_t seq);
    bool has_applied(uint64_t seq) const;
    void on_finish(uint64_t seq);
    void prune_dead(const std::function<bool(uint64_t)>& is_live);

    size_t tracked_count() const { return entries_.size(); }

private:
    struct Entry {
        bool    applied       = false;
        bool    has_route     = false;
        int32_t cast_route_id = -2;
        bool    has_margin    = false;
        float   cast_margin   = -1.0f;
    };

    bool matches_route(int32_t route_id, const std::vector<std::string>& route_names) const;

    bool  route_gated_  = false;
    bool  skip_nothink_ = false;
    float min_margin_   = 0.0f;
    std::vector<std::string> target_routes_;
    std::unordered_map<uint64_t, Entry> entries_;
};

/* Per-rank uploaded device buffers and resolved kernel handle for `recurrent_state_edit`. */
struct StateEditRankDev {
    int                  device       = 0;
    void*                bias_dev     = nullptr;  /* [L, n_head_local, head_v, head_k] F32 */
    void*                gain_dev     = nullptr;  /* [L, n_head_local, head_k] F32 */
    int64_t              head_off     = 0;
    int64_t              n_head_local = 0;
    const RadKernelInfo* kernel       = nullptr;
};

/* Parse a comma-separated list of CAST route names into trimmed non-empty lowercase/exact strings. */
std::vector<std::string> state_edit_parse_routes(const std::string& csv);

/* Invoke `recurrent_state_edit` on one rank for one sequence's private recurrent state slot.
 * `state_layer0_ptr` points to layer 0's state for this sequence slot (`kv.state_ptr(g, 0, slot)`),
 * `layer_stride_bytes` is `KVGroupPlan::layer_stride()`, and `pool_layer_slots` maps each adapter
 * layer [0..L-1] to its pool layer index in `kv_gdn_state` / `kv_gdp_state`.
 * Uses a single batched launch whenever `pool_layer_slots` is contiguous and stride-aligned,
 * falling back to per-layer launches otherwise. */
int state_edit_launch_rank(const StateEditRankDev& rk,
                           void* state_slot_base_layer0,
                           uint32_t state_dtype,
                           int64_t layer_stride_bytes,
                           int64_t head_v,
                           int64_t head_k,
                           const std::vector<int32_t>& pool_layer_slots,
                           bool contiguous_layers,
                           int32_t first_pool_layer,
                           float eff_scale,
                           float eps,
                           RadStream stream,
                           bool* out_launched = nullptr);

}  /* namespace rad */

#endif /* RAD_OMNI_ONLY */
