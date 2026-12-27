# Radiance Omni `v3.3.0` Release Notes

- **Target Repository:** [`github.com/rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni)
- **Release Type:** SemVer Minor Release (`v3.2.0` → **`v3.3.0`**)
- **Upstream Base:** [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) **`v2.11.0` → `v2.13.0`** (audited & hardened across `PRs #136–#141, #143`, plus CI/packaging `PRs #131–#135`, docs `PR #144`, and `v3.3.0` Omni features `PRs #142, #145–#149`)
- **Container Images (GHCR):**
  - **AMD ROCm (RDNA4 / RDNA3 / Strix Halo) & CPU:** `ghcr.io/rkcth/radiance-omni:v3.3.0` (and `:latest`)
  - **NVIDIA Unified Ada (`sm_89`, RTX 40-series / L40S) + Blackwell (`sm_120`, RTX 50-series / RTX PRO 6000):** `ghcr.io/rkcth/radiance-omni:cuda-v3.3.0` and `ghcr.io/rkcth/radiance-omni:blackwell-v3.3.0` (single unified `89-real;120-real;120-virtual` CUDA 12.8 build; `:cuda-latest` / `:blackwell-latest`)
- **Zero-Docker Native Linux Packages (GitHub Release Assets):**
  - Relocatable `.tar.zst` bundles + `.deb` packages + `SHA256SUMS.txt` for **NVIDIA CUDA 12 (`sm_89` + `sm_120`)** and **AMD ROCm**, installable with zero `sudo` via `install.sh --native --version v3.3.0`
- **Plugin ABI:** `RAD_ABI_VERSION == 53u` (bumped `52u → 53u` in lockstep with upstream `v2.13.0` and NVIDIA `libbw` parity; 100% clean stock `-DRAD_OMNI_ONLY=OFF` build)
- **`.omni` Container Compatibility:** **100% compatible with all existing `v3.2.0` `.omni` bundles** (`container_abi: 1`) — existing owners get every `v3.3.0` speed, quality, loop-breaker, LoRA, vision, and KV upgrade with **zero model re-downloads**!

---

## Executive Highlights

1. **All-Time `NemoChonk-Nano-95B` Sealed-Vault QualityBench Record (`N = 1,324`, `TP=2`, Zero-Flag Boot):** **`78.51%` Macro-5** (`+4.31 pp` vs Stock `74.20%`, `+2.85 pp` vs `v3.1.0`), **`83.16%` Micro-5 (`1,101 / 1,324`)**, **`98.33%` AIME (`59/60`, all-time record)**, **`82.86%` LiveCodeBench v6 (`145/175`, `+18.29 pp`)**, **`92.05%` IFEval Strict**, **`88.25%` BFCL**, **`0 / 1,324` empty visible answers** (down from Stock `58`), **`1` truncation** (down from Stock `59`, `-98.3%`), and **`720.4 tok/s`** sustained (`+62.8%` vs Stock, `1.87×` faster wall time `62.5m` vs `117.0m`), with `0` errors, `0` crashes, and `0` log warnings.
2. **Data-Driven Workload Profiles (`--profile balanced|quality|multi-agent|long-context`) + Non-Blocking Auto-Update & Atomic Rollback (`PR #142`, `OMNI-ONLY`):** Declarative `manifest_schema_version: 2`, cached remote refresh (`6h` TTL, strict safe-flag allowlist), 24h background SHA-256 staging, atomic `current.next → current` swap, 1-command `radiance-omni rollback`, and `min_engine_version` hard gating (`54/54` CLI tests PASS).
3. **Multi-Agent Vision-Tower Engine Isolation, Rank-0-Only TP ViT & Gemma-4 Hybrid KV Pool Fix (`PR #145`, `OMNI-ONLY`):** Headroom-gated `--vision-tower-placement auto` + `--mm-max-patches 4096/2048` guardrail (`1× 32 GB` Muse 1.5 `7T+1V`: **`+84.3%` tok/s**, **`4.06×` lower stall**, **`7.01×` faster 1080p TTFT**, `0` KV lost; `16 GB` safety: zero OOM / zero KV starvation on Muse 16 GB & Qwen3.8-27B); `TP=2` Rank-0-only ViT saves `852 MiB` on Qwen4 and **`3.24 GiB`** on Muse 1.5 rank 1, cutting Qwen4 stall **`9.33×`** to `96.8 ms` and boosting Muse `TP=2` **`+133.8%`**; Gemma-4 hybrid SWA+Global pool splitter unlocks **`6.99×` global `bf16` KV (`46.9K → 327.8K` tok)** and **`5.96×` at `--max-num-seqs 256`** with `0` preemptions.
4. **Native C++ `Arm B2-Net` Thinking-Only Loop Breaker & Universal Safety Net (`PR #146`, `OMNI-ONLY`):** Default-ON `--think-loop-breaker on` + `--think-safety-net on` + opt-in `--think-soft-ceiling 0` across all 4 model families (`Qwen`, `NemoChonk`, `Muse 1.5`, `Gemma 4`), `0` KV rewind, `10/10` bit-identical untouched outputs, `-0.10%` `c=4` overhead, **`0/180` FPR** on `dev_hard_if_60`, **`0/24` `vis_empty`** across all 4 families, and **`0/2` false-positive regressions** on `N=1,324` NemoChonk Sealed Vault.
5. **Quantization-Universal Runtime LoRA (`PR #147`):** Extends runtime PEFT adapters across **`EXL3`/`KTQ`** (`Muse 1.5 m500`, `Qwen3.8-27B 16 GB`, `Gemma-4 KTQ`), **`W4A8`** (`Gemma-4-31B-it`, `pack_i8_step_row` preserving fused norm+quant kernels), and **`IQ4R`/`IQ5R`/`IQ6R`/`IQ8R`** (`Qwen4`, `NemoChonk`, `Qwen3.8-Flash-Next`) on AMD `libr4d`, NVIDIA `libbw` (`0 B` spills across all 16 `bw_lora_*` kernels), `libavx`, and `libref` — live verified `60/60` `r4d_selftest`, `5/5` flagship `.omni` models (`0` refusals), `12/12` mixed-batch FV-A3 isolation (`0` slot bleed), `0.0 MB` VRAM leak on dynamic load/unload, and zero overhead at `--max-loras 0`.
6. **Opt-In Gemma-4 `PRO-KV` (`arXiv:2612.19709`) + `bf16`-SWA Split + 4-Token `<bos>` Lossless Sink (`PR #148`, AMD `libr4d`/`libref`, `OMNI-ONLY`):** Strictly opt-in (`default: bf16` lossless), `52/52` live GPU `r4d_selftest` PASS, cuts `i4r` excess PPL **`-82%`** (`1.135× → 1.024×`), unlocks **`2.84×` `TP=2` global KV (`930K` tok)** & **`401K` tok (`1.53×` full `262K`) on `1× 32 GB`**, **`+21.5%` `c=1` decode** (`116.9 → 142.1 tok/s`), higher DFlash acceptance (`14.42%`), and 100% prefix-cache & `1080p` OCR parity.
7. **Online EWMA Adaptive Causal DFlash2 Depth (`d ∈ {3, 5, 7}`) with Lossless Block Verification + NVIDIA `libbw` Polish (`PR #149`, `OMNI-ONLY`):** Auto-enabled on `NemoChonk TP=2` (`+9.9%` `c=1` HA `279.3 tok/s`, peak **`429.5 tok/s` `+41.5%`**, `+14.6%` Hard Coding vs `d=7`, **`698.0 tok/s` `c=8`** beating both `d=3` & `d=7`) and `Qwen4 TP=2` (`+8.2%` `c=4`), zero regression on `1× 32 GB / 16 GB ExpertTiered`; NVIDIA `libbw` adds 8-token cooperative `h128/gqa16 I6-4R` decode + `gram_accum` + `gemma4_audio` (`rel_sinusoid`, `conv2d`, `attn_local_rel`) — **`618/618` `bw_selftest --cpu-dry-run` PASS**, `26/26` `gemma4-31b-audio-bf16` declare PASS, **`0 B` spills across all 94 kernel instances (`sm_89` + `sm_120`)**.
8. **Full Audited Upstream `StillDeadcode/radiance v2.11.0 → v2.13.0` Parity (`PRs #136–#141, #143`):** Complete Wave 1 security/crash/concurrency hardening (`v2.12.1`), ABI-53 + NVIDIA `libbw` schema parity lockstep, Muse Glimmer 1.5 `tool_choice`/`parallel_tool_calls` & shared DFlash2 `lm_head`, Mistral 5 Flash 422B & `TensorFold` DFlash2 coexistence beside Omni `tlwu` DFlash2, runtime LoRA on rotated int8, GLP fold-site cvecs, `--per-card-budget`, and new Tier-2 architectures (`minicpm5moe`, `clef4`).

---

## 1. Locked `NemoChonk-Nano-95B` Sealed-Vault QualityBench (`N = 1,324`, `TP=2`, Zero-Flag Boot)

Strict one-shot locked Release-Candidate gate on `2× AMD Radeon AI PRO R9700 (gfx1201, TP=2, P2P=on, tp-wire=exact)` launched with **zero tuning flags** (`radiance nemochonk-nano-95b-a7b-iq8r-df2-v2.omni --tp 2 --port 18033`; `seed=42`, `max_tokens=16384`, `c=8`, official sampling `T=1.0, top_p=1.0, min_p=0.005`, `--hats-tools-neutral off`, `0` retries, `0` parameter edits):

| Metric / Suite | **`NemoChonk` Stock** (`TP=2`, MTP `d=3`) | **`NemoChonk` `v3.1.0` Omni** (`TP=2`, MTP `d=3`) | **`NemoChonk` `v3.3.0`** (`TP=2`, DFlash2 EWMA + B2-Net) | **Δ vs Stock** | **Δ vs `v3.1.0`** |
|---|---:|---:|---:|---:|---:|
| **AIME 2024+2025 (`60`)** | `55/60` (`91.67%`) | `58/60` (`96.67%`) | **`59/60` (`98.33%`)** 🏆 | **`+6.66 pp`** (`+4/-0`) | **`+1.66 pp`** (`+1/-0`) |
| **BFCL (`400`)** | `351/400` (`87.75%`) | `351/400` (`87.75%`) | **`353/400` (`88.25%`)** | **`+0.50 pp`** | **`+0.50 pp`** |
| **IFEval Strict (`541`)** | `497/541` (`91.87%`) | `436/541` (`80.59%`) | **`498/541` (`92.05%`)** *(loose `94.27%`)* | **`+0.18 pp`** | **`+11.46 pp`** |
| **BigCodeBench-Hard (`148`)** | `52/148` (`35.14%`) | `51/148` (`34.46%`) | `46/148` (`31.08%`)\* | `-4.06 pp` | `-3.38 pp` |
| **LiveCodeBench v6 (`175`)** | `113/175` (`64.57%`) | `138/175` (`78.86%`) | **`145/175` (`82.86%`)** 🏆 | **`+18.29 pp`** (`+26` Hard) | **`+4.00 pp`** |
| **5-Benchmark Macro Avg** | `74.20%` | `75.66%` | **`78.51%`** 🏆 | **`+4.31 pp`** | **`+2.85 pp`** |
| **Total Micro Pass (`N=1,324`)** | `1,068/1,324` (`80.66%`) | `1,034/1,324` (`78.10%`) | **`1,101/1,324` (`83.16%`)** 🏆 | **`+2.50 pp` (`+33`)** | **`+5.06 pp` (`+67`)** |
| **`16K` Truncations (`length`)** | `59` | `0` | **`1`** (`lcb6/arc196_d`, non-empty) | **`-98.3%` (`-58`)** | `+1` |
| **Empty Visible (`vis_empty`)** | `58` | `8` | **`0`** 🏆 | **`-100.0%` (`-58`)** | **`-100.0%` (`-8`)** |
| **Wall Makespan (`TP=2`)** | `117.0 m` (`7,018 s`) | `49.7 m` (`2,982 s`) | **`62.5 m` (`3,751 s`)** | **`1.87×` faster** | `0.79×` *(IFEval restored)* |
| **Aggregate Throughput (`tok/s`)** | `442.6 tok/s` | `650.2 tok/s` | **`720.4 tok/s`** 🏆 | **`+62.8%`** | **`+10.8%`** |
| **Errors / Crashes / Warnings** | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** | Clean | Clean |

*\*Matches `Qwen3.8-Flash-Next` Omni (`31.08%`) and `Qwen3.8-27B` Omni (`31.08%`) with `0` truncations and `0` empty outputs (within symmetric `T=1.0` binomial 1σ ≈ `±3.9 pp`).*

**Live `v3.3.0` Telemetry Highlights on `N = 1,324`:**
- **`B2-Net` Loop Breaker & Safety Net:** Triggered `2` real verbatim thinking loop breaks on `ifeval` (**`0 / 2` false-positive regressions** — `ifeval/2118` passed `strict=True` after breaking its loop, `ifeval/1498` saved ~12K wasted loop tokens with identical outcome to Stock); `0` safety-net closes needed (`vis_empty`: `58 → 0`).
- **`Causal DFlash2 EWMA` (`candidates=[3, 5, 7]`, lossless `verify=block`):** Observed `152,528` steps and performed `183` adaptive depth switches across concurrency buckets (`c1 → d=7` at `α=0.8358`, `c2_3 → d=5` at `α=0.7672`, `c4+ → d=3` at `α=0.7269`), lifting per-slot acceptance to **`45.62%`** (`2.379` tokens/target step vs Stock `2.220`), `67.7 ms` mean TTFT.

---

## 2. Standalone `v3.3.0` Omni-Only Features & Upgrades

### 2.1 Data-Driven Workload Profiles & Non-Blocking Auto-Update (`PR #142`, `OMNI-ONLY — DO NOT UPSTREAM`)
- **Two-Layer Declarative Profiles (`manifest_schema_version: 2`):** Adds `--profile balanced|quality|multi-agent|long-context` (aliases `heavy-multi-agent`, `agents`, `long`, `max-quality`) to `radiance-omni`, tuning concurrency, KV precision, TTC suppression, vision-tower guardrails, and host-RAM `kvstream` hints per hardware tier (`16 GB` / `32 GB` / `64 GB` / `96 GB`) and per model with zero C++ engine rebuilds when new `.omni` models ship.
- **Cached Remote Refresh & Strict Safety Allowlist:** `6h` TTL remote manifest refresh (`--offline` / `--refresh`) enforces a strict safe-tuning flag allowlist (blocking executable paths, network/auth overrides, and anti-benchmaxxing flags — `omni_*` tools and `--hats-tools-neutral off` stay active across all profiles). Explicit user CLI flags and `--extra-arg` always hold 100% precedence.
- **Zero-Freeze Auto-Update & Atomic Rollback:** Detached `24h` background update checks (`--no-auto-update` / `RADIANCE_OMNI_NO_AUTO_UPDATE=1`), SHA-256 verification against release `SHA256SUMS.txt`, monotonic next-launch atomic `current.next → current/previous` symlink swap, 1-command `radiance-omni rollback`, and `min_engine_version` / `container_abi` hard gating. Verified **`54/54` CLI tests PASS**. See [`docs/WORKLOAD_PROFILES.md`](WORKLOAD_PROFILES.md).

### 2.2 Multi-Agent Vision-Tower Engine Isolation, Rank-0-Only TP ViT & Gemma-4 Hybrid KV Pool Fix (`PR #145`, `OMNI-ONLY — DO NOT UPSTREAM`)
- **Headroom-Gated `--vision-tower-placement auto` + `--mm-max-patches 4096/2048` Guardrail:** Places vision towers in VRAM only when post-static VRAM fits the tower alongside zero expert eviction, safe KV floor, and `>= 1.5 GiB` margin; otherwise pins in host RAM automatically.
  - **`1× 32 GB` Muse 1.5 (`7T + 1V` mixed load):** **`+84.3%` throughput**, **`4.06×` lower stall**, **`7.01×` faster 1080p TTFT**, `0` KV lost.
  - **`16 GB` Safety:** Zero OOM and zero KV starvation on Muse 16 GB SuperQuant and Qwen3.8-27B 16 GB.
- **Rank-0-Only Replicated TP ViT Execution:** Exact backward buffer dataflow analysis (`encoder_supports_rank0_only()`) skips redundant peer-rank ViT execution and replicated VRAM/staging on `TP > 1`, saving **`852 MiB`** on `Qwen4` and **`3.24 GiB`** on `Muse 1.5` rank 1, cutting `Qwen4` stall **`9.33×` to `96.8 ms`**, and boosting `Muse 1.5 TP=2` throughput **`+133.8%`**.
- **Lossless Encoder Decode Yield & Wave 2B Compressed-Video Fix:** Guarantees `>= 1` decode step yield between GPU encoder passes (zero stall on cache hits) and fixes Wave 2B's compressed-video `B.enc` pass modality bug (`BatchBuilder::encoder_part_modality()`).
- **Gemma-4 / Hybrid SWA+Global KV Pool-Splitter Fix:** Stops high-concurrency sliding-window groups from starving global KV layers, unlocking **`6.99×` global `bf16` KV (`46.9K → 327.8K` tok)** and **`5.96×` at `--max-num-seqs 256`** with **`0` preemptions** (plus `Scheduler::window_room()` bounded SWA admission guard).

### 2.3 Native C++ `Arm B2-Net` Thinking-Only Loop Breaker & Universal Safety Net (`PR #146`, `OMNI-ONLY — DO NOT UPSTREAM`)
- **Zero-KV-Rewind O(1) Token-ID FSM (`core/think_loop_guard.{h,cpp}`):** Strictly scoped to thinking blocks across all 4 model families (`<think>`/`</think>`, `[THINK]`/`[/THINK]`, `<|channel>thought`/`<channel|>`, Muse `to=self`/`<|eom|>`, plus multi-token BPE sequences and continued assistant prefills). Zero touch on visible prose, tool calls, code fences, or non-thinking models.
- **Default-ON Safeguards + Opt-In Soft Ceiling:**
  - `--think-loop-breaker on` *(default)*: 64-bit Rabin-Karp exact-`memcmp` verbatim repeat detector (`L >= 48 × 3` or `L >= 32 × 4` within `W = 1536`, gap `<= 512`, co-gated on trailing 512-tok unique 4-gram novelty `< 0.60` and `>= 1536` think tokens) + low-novelty stagnation guard (`< 28%` at `>= 2048`, `< 25%` at `1024..2047`).
  - `--think-safety-net on` *(default)*: Forces clean thinking close when `max_tokens >= 1024` and remaining budget `<= min(2048, 0.15 × max_tokens)`, cooperating cleanly with HATS `think_exit=1`.
  - `--think-soft-ceiling 0` *(opt-in, default OFF)*: Exact thinking token cap when explicitly requested.
- **Verified Live Silicon Receipts:** `0` KV rewind, **`10/10` bit-identical** untouched outputs, **`-0.10%`** `c=4` overhead, **`0/180` FPR** on `dev_hard_if_60`, **`0/24` `vis_empty`** across all 4 model families, and **`0/2` false-positive regressions** on `N=1,324` NemoChonk Sealed Vault.

### 2.4 Quantization-Universal Runtime LoRA (`PR #147`)
- Extends runtime PEFT adapters across **all flagship quantization families** on AMD `libr4d`, NVIDIA `libbw`, `libavx`, and `libref` with zero weight mutation and frozen `RAD_ABI_VERSION == 53u`:
  - **`EXL3` / `KTQ`** (`Muse 1.5 m500`, `Qwen3.8-27B 16 GB`, `Gemma-4 KTQ`): logical `[N_r, K_r]` reconstruction, plain FP activation routing into `lora_shrink`, and FV-A3 mixed-batch row-gather gating.
  - **`W4A8` / `W8A8`** (`Gemma-4-31B-it`): `pack_i8_step_row` (`rad_host::i8_step_pos`) column permutation at slot pack time preserving all fused `rmsnorm_quant_i8` / `gelu_mul_quant_i8` / `attn_paged_quant_i8` junctions.
  - **`IQ4R` / `IQ5R` / `IQ6R` / `IQ8R`** (`Qwen4`, `NemoChonk`, `Qwen3.8-Flash-Next`): rotated `w5a8i8` alongside `i8a8h` & `w4a8i8_asym`, group-aligned column-sliced `fwht128` inputs, and rank-3 activations.
- **Live Silicon & CUDA Receipts:** **`60/60` `r4d_selftest` PASS**, **`5/5` flagship `.omni` models (`0` refusals)**, **`12/12` mixed-batch FV-A3 isolation (`0` slot bleed)**, **`0.0 MB` VRAM leak** on dynamic load/unload, **`0 B` spills across all 16 NVIDIA `bw_lora_*` kernels**, and zero overhead at `--max-loras 0`.

### 2.5 Opt-In Gemma-4 `PRO-KV` (`arXiv:2612.19709`) + `bf16`-SWA Split + 4-Token `<bos>` Lossless Sink (`PR #148`, `OMNI-ONLY — DO NOT UPSTREAM`)
- **Strictly Opt-In (`default: bf16` lossless preserved):** Individually ablatable flags (`--kv-sliding-bf16 on`, `--kv-sink-tokens 4`, `--kv-prokv on`) exploiting Gemma-4's exact `v_from_k=1` identity (`μ_K = μ_V · W_kn`) and `partial_rotary_factor=0.25` (64 rotary pairs) across `libref` and `libr4d` (`r4d_prokv.hip`, scalar split-KV decode/verify, WMMA prefill, and DFlash2 tree verify).
- **Live Silicon Receipts:** **`52/52` live GPU `r4d_selftest` PASS** (`0` skipped), cuts `i4r` excess PPL **`-82%` (`1.135× → 1.024×`)**, unlocks **`2.84×` `TP=2` global KV (`930K` tok)** & **`401K` tok (`1.53×` full `262K`) on `1× 32 GB`**, **`+21.5%` `c=1` decode** (`116.9 → 142.1 tok/s`), higher DFlash acceptance (`14.42%`), and 100% prefix-cache & `1080p` OCR parity.

### 2.6 Online EWMA Adaptive Causal DFlash2 Depth (`d ∈ {3, 5, 7}`) + NVIDIA `libbw` Polish (`PR #149`, `OMNI-ONLY — DO NOT UPSTREAM`)
- **Online EWMA Expected-Tokens/ms Depth Selector (`CausalDflashEwma`):** Tracks per-concurrency-bucket (`c=1`, `c=2..3`, `c>=4`) unbiased right-censored geometric MLE acceptance rate `α` and measured `step_ms(d)` strictly between steps (100% lossless alongside exact joint Block Verification `--draft-verify block`), with warmup, cooldown, `>= 3%` hysteresis, and single-rung upward ramping (`3 → 5 → 7`).
  - **`NemoChonk TP=2` (auto-enabled):** **`+9.9%` `c=1` HA (`279.3 tok/s`)**, peak **`429.5 tok/s` (`+41.5%`)**, **`+14.6%` Hard Coding vs `d=7`**, **`698.0 tok/s` `c=8`** beating both fixed `d=3` and fixed `d=7`.
  - **`Qwen4 TP=2` (auto-enabled):** **`+8.2%` `c=4`** throughput win; **`1× 32 GB / 16 GB` `ExpertTiered`** stays on fixed `d=3` with zero regression.
- **NVIDIA `libbw` (`sm_89` + `sm_120`) Polish:** Adds 8-token cooperative `h128/gqa16 I6-4R` decode (`8×` fewer `__syncthreads()`), `gram_accum` (cuBLASLt + spill-free `64×64` tiled fallback), and `gemma4_audio` (`rel_sinusoid`, `conv2d`, `attn_local_rel`) — **`618/618` `bw_selftest --cpu-dry-run` PASS**, **`26/26` `gemma4-31b-audio-bf16` declare PASS**, and **`0 B` spills across all 94 kernel instances (`sm_89` + `sm_120`)**.

### 2.7 Informational Highlight — Uncensored Quality Falsification Receipt
- Head-to-head evaluation confirmed `Qwen4-35B-A3B`'s built-in **`auto_uncensored`** profile (`0 B` extra weights, per-request opt-in via `"control_vector": "auto_uncensored"`) beat both **`OS-Software/Heretic-v3`** and **`AtomicChat v6`** with **`100%` compliance** and **`+7.50 pp` higher Disjoint-Dev accuracy** while leaving default `auto` safety 100% untouched.

---

## 3. Per-Contribution Upstream Attribution & Inline Omni Hardening (`StillDeadcode/radiance v2.11.0 → v2.13.0`)

Built with warm gratitude on top of **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**. Upstream `radiance-ro` publishes one squashed commit per release (`v2.12.0` `45bdf760`, `v2.12.1` `60883f88`, `v2.13.0` `fdf733d9`); original contributor handles below are verified verbatim against upstream `NOTICE` and git history (PR numbers cited only where explicitly recorded upstream).

### Wave 1A — Zero-ABI Security & Stability Hardening (`Omni PR #136`)
- **Imported from upstream `v2.12.1` (`V121-01`–`V121-04`, `@Deadcode`) + `v2.13.0` (`V13-01` HTTP/GBNF, `@ErikBAndersen`, `@zjardyn`):**
  - Host-only PIE, `-fstack-protector-strong`, `-fstack-clash-protection`, `-ftrivial-auto-var-init=zero`, `_FORTIFY_SOURCE`, `relro`/`now`/`noexecstack`, non-root `Dockerfile` / Compose hardening, `docker/build.sh` quoting, `hfget.sh` HTTPS/token hardening, Python script guards; Jinja AST/exec/concat DoS caps & `__int128` overflow guards; JSON Schema recursion cap (`128`) & `uniqueItems: true` rejection (`@zjardyn`); iterative `Json::destroy_nested()`, UTF-8 regex bounds, `O_NONBLOCK`/`O_NOFOLLOW` file-IO & `config.cpp` `dry_run`; constant-time `same_secret()`, keyless cross-origin WebSocket refusal, unprivileged `/stats` & `/sessions` redaction, and `SO_REUSEADDR` instead of `SO_REUSEPORT` (`@ErikBAndersen`).
  - *Omni fixes/hardening (`#136`):* Strictly isolated host hardening flags from `hipcc`/`nvcc` device TUs and disabled `_FORTIFY_SOURCE` under ASan/TSan; fixed POSIX `sh` backslash check, dot-segment rejection, `mktemp` manifest, and parent symlink checks in `hfget.sh`; added same-`is_input` string-part coalescing in Jinja to close empty-string vector OOM DoS; hardened companion `.json` `O_NOFOLLOW` in `cvec.cpp`, UID-scoped `/tmp/radiance-<euid>/hf` with `0700` `prepare_download_root()`, fail-closed `fleet/plugin_options.cpp` scan cache, PEFT regex ReDoS caps (`<= 4` unbounded, `{m,n} <= 64`), and preserved `--dashboard-readonly-remote` + `.omni#hats`.

### Wave 1B — Device, Fleet & Scheduler Stability Fixes (`Omni PR #137`)
- **Imported from upstream `v2.12.1` (`V121-05`–`V121-07`, `@Deadcode`), `v2.12.0` (`V12-01` core, `V12-09` safe subset, `V12-10` — `@Deadcode`, `@oguska` [`StillDeadcode/radiance#1421`], `@ben0112`, `@meeow`, `@maxexcloo`, `@a935027590`, `@phrac`, `@bitsandhops`, `@mabe9000`, `@sodre90` [`forget_ring` only]), + `v2.13.0` (`V13-01` sched, `V13-02` — `@demilenos`, `@oguska`):**
  - Symlink/TOCTOU hardening (`O_EXCL|O_NOFOLLOW|0600`, `DirectFile::is_owned_regular`), async DMA `paging.cpp` `pause`/`copy_guard`, fixed-slot `mover.cpp` donation budget check, fair FIFO `TpCardPause` ticket lock, non-blocking GPU-completed `TpsPending` accounting, `--lora-dir` RSS leak fix, `--prefix-cache-ttl-stop`, `park: {weights: ram}`, stale `took_` index cleanup (`@demilenos`), deferred fleet GPU queue reservation + HSA code-object unload + `dma_close` qid=0 fix + Linux PID-namespace KFD guard (`@oguska`), NUMA `bind` (`@ben0112`), unified `g_spare` (`@meeow`), and `#1421` flex expert growth (`@oguska`).
  - *Omni fixes/hardening (`#137`):* Fixed upstream nested `TpCardPause` self-deadlock (`Engine::start → load_weights → copy_table`) via thread-local re-entrancy depth; tracked active `TpStepLock` cards in `g_tp_step_active` so host-spare repin waits on active steps; locked `m->dev_mu[ord]` under `reg().mu` in `release_code()`, bumped `g_stub_epoch`, and destroyed HSA handles outside locks; hardened `DmaQueue` close/reopen TOCTOU, reverse-cleaned `dma_open()` on failure, preserved `errno` before `::close()` in `stamps_file()`, protected shared-root prefix chains in `PrefixCache::expire(..., keep_last=true)`, fixed atomic `m.pinned` load in `Fleet::prefix_ttl_tick()`, and verified `TpsPending` across Host, HIP, and CUDA.

### Wave 1C — AVX2 CPU Tail, GGUF, `libquant`, KLD, Vision Cache & Tooling (`Omni PR #138`)
- **Imported from upstream `v2.12.0` (`V12-06`, `V12-07`, `V12-13`, `V12-15` zero-ABI subset — `@befcake`, `@ErikBAndersen`, `@Deadcode`, `@John McDonough`, `@zjardyn`, `@entrope`, `@kopavel`) + `v2.13.0` (`V13-09`, `V13-03` converter subset — `@steki`, `@Deadcode`):**
  - Tenant-scoped `ds41vision::Cache` image embedding reuse & escaped literal media markers (`@befcake`); plain AVX2 CPU tail + NUMA worker placement, AVX2+FMA TCQ trellis, GGML K/IQ dequantizers, SentencePiece score merges, `qwen4exp` GGUF splits, and `rad-tokcheck .gguf` (`@ErikBAndersen`); AVX-512/AVX2 blocked Cholesky+`trtri` in `libquant` (`@Deadcode`, `@John McDonough`) + Swift-Qwen4 recipe (`@zjardyn`); `rad-sidecar --copy`, HiDPI dashboard chart fix (`@kopavel`), `chain_scalar_audit` improvements (`@entrope`); `--kld-progress`, VLM image KLD, `rad-info --weights-dump` (`@steki`); and `rad-convert --reuse` with missing untouched shards (`@Deadcode`).
  - *Omni fixes/hardening (`#138`):* Bypassed unscoped global `enc_cache_` for DS4.1 typed images, cleared vision cache on `Engine::park()`, added `X-Radiance-Project`/`Forwarded` scope headers, fixed exact `charge` eviction order; restricted `spm_merges_from_scores()` to `RAD_TT_NORMAL` with NaN-safe sort, hardened `checkpoint.cpp` against 0-D/overflow splits, fixed NUMA slot leak & `CPU_SETSIZE` bounds; replaced per-panel threads with RAII-joined `FastCholPool` + `std::isfinite` checks; hardened `Kld::prepare_media()`/`load_ref()` bounds + `O_NOFOLLOW` + 64 MiB media cap; prevented `rad-info --weights-dump` self-overwrite/SIGBUS via `stat` dev/ino check + 4 MiB chunked streaming; tracked `missing_shard_tensors_` in `rad-convert --reuse` so tensors missing from present shards are never silently dropped.

### Wave 1D — Zero-ABI GPU Kernel Bugfixes & Ubuntu 22.04 CI Fixes (`Omni PR #139` + CI `PRs #131–#135`)
- **Imported from upstream `v2.12.1` (`V121-08`, `@Deadcode`), `v2.12.0` (`V12-01` GPU subset, `V12-14` chain-off guard — `@HumbleTurtle`, `@Deadcode`, `@elestril`), + `v2.13.0` (`V13-01` struct padding, `@mabe9000`):**
  - Multi-workgroup `gen_kv_len_trim` lifting `max_seqs <= 64` cap (fixes default `--max-num-seqs 256`); linked-list counter-slab spill across `libr4d`/`libr3d`/`libhalo` preventing `RAD_E_FULL` after `>4096` init/fini cycles; 1D flattened grid avoiding gfx12 `blockIdx.y` (`TTMP7`) trap-state leak; `dsa_sel_choose_kernel` cross-wave WAR race & 4-rank collective drain (`@HumbleTurtle`); explicit zero-initialized HIP kernarg struct padding (`@mabe9000`); and AQL chain-off guard (`@elestril`).
  - *Omni fixes/hardening (`#139` + `#131–#135`):* Added unsigned index & underflow-free clamping in `gen_kv_len_trim`; added spare-head slab caching + `std::nothrow`/`try-catch` across `extern "C"` boundaries (0 leaked bytes, 0 thrashing); upgraded `dsa_sel_choose_kernel` `lds_barrier()` to `__syncthreads()`; added 64-bit grid overflow guards (`<= 0x7fffffffULL`); added `r4d_selftest` regressions (`n=259`, `>4096` live-holder churn); audited `libbw` confirming zero 64-seq/4096-slab caps; and hardened Ubuntu 22.04 native CI (`kfd_ioctl.h`/`io_uring.h`/`stat.h` UAPI headers, `16G` swap, `CUDA_JOBS=1`, `libdav1d` drop on 22.04, valid `free-disk-space` SHA).

### Wave 2A — ABI 52 → 53, Op Schema Reconciliation & NVIDIA `libbw` Parity Lockstep (`Omni PR #140`)
- **Imported from upstream `v2.12.0` + `v2.13.0` (`@Deadcode`):**
  - Bumped `RAD_ABI_VERSION 52u → 53u`, imported all upstream ABI-53 structs/exports (`control_vector_glp`, `call_channel_{open,close}`, `sigma_prev2`, `text_rows`, `RadPrefetchNext` fields, `RadVideoGenCont`, `RAD_FILL_KV_SCALES`, `abi/rad_expert_split.h`), and synced 4 new + 14 modified ops across `abi/rad_op_schemas.h`, `libref`, `libavx`, `libr4d`, `libgeneric`, `libr3d`, `libr2d`, `libhalo`, and tools.
  - *Omni fixes/hardening & NVIDIA `libbw` lockstep (`#140`):* Raised `RAD_MAX_FUSE_PARAMS 12 → 24` (preventing 19-param `fuse_qkv_norm_rope_kv_store` overflow); reconciled the `ar_rmsnorm_post_had_quant_i8g` schema collision between Omni `arch/ricursive` and upstream `arch/museglimmer` (`post_eps` + `sp`); hardened `rad_expert_split.h` against `ERANGE`/signed overflow UB and `flow_sampler`/`kfixture` against domain/zero-len UB; preserved all 7 Omni-only ops, `RAD_I6_4R = 40`, and HATS/CAST v3 ABI; and shipped full **NVIDIA `libbw` (`sm_89` + `sm_120`) lockstep parity** for `gdp_{chunk,update}` (`lower_bound`), `qk_norm_rope_gate*` (`no_norm`, optional `q_w`/`k_w`), `qkv_norm_rope*` (`q_mult`, `yarn_*`, optional weights), `router_sigmoid_topk` (`logit_bias`), `router_scored_topk` (`sigmoid_logit`), `row_topk` (shortlist `ids`), and `act_mul` (`sigmoid`) + 11 new `bw_selftest` cases.

### Wave 2B — Tier-1 Flagship Upgrades: Muse Glimmer 1.5 & NemoChonk / Mistral 5 Flash 422B (`Omni PR #141`)
- **Imported from upstream `v2.12.0` (`V12-02`, `V12-03`, `V12-01` AR) + `v2.13.0` (`V13-04`, `V13-07`) — `@neuromanMD`, `@Sergey7210`, `@Kezi`, `@eniga`, `@AustinM731`, `@meeow`, `@xominous`, `@arnebenjamin`, `@demilenos`, `@vick2djax`, `@gostar`, `@jintakhan`, `@HumbleTurtle`, `@Deadcode`:**
  - **Muse Glimmer 1.5:** `tool_choice` (`required`/named) & `parallel_tool_calls` grammar (`@eniga`), spaced ASCII tool headers (`@arnebenjamin`), fenced ATEM guard (`@neuromanMD`), space-prefixed thinking opener (`@Sergey7210`), shared BF16 DFlash2 `lm_head` (`@demilenos`), plain BF16 linears beside rotated IQ8R (`@eniga`), uneven TP FFN split (`@AustinM731`), fused `ar_rmsnorm_post_had_quant_i8g` (`@meeow`), `gqa16` chained rows (`@Kezi`, `@xominous`), and compressed video.
  - **NemoChonk / Mistral 5 Flash 422B:** Mistral 5 Flash 422B support (`@vick2djax`, `@gostar`), SDSA KV streaming `bf16`/`fp8_ds` (`@jintakhan`), TensorFold DFlash2 (`h128/gqa3`, `@xominous`), TP8 & 8-rank coded two-shot AR, fused 4-rank coded AR + `wres_write`, `wres_read REG_CACHE`, `group=256` quant, per-layer pruned expert widths, and `pack_wave_bases` (`@HumbleTurtle`).
  - *Omni fixes/hardening (`#141`):* Coexisted upstream `TensorFold` DFlash2 cleanly beside Omni `tlwu` DFlash2 (`dflash2_is_tlwu()`) and preserved `nemochonk_ktq` shortlist, GDP `state_copies=3`, Omni `i6r`/`i4r`/`i6-4r` WMMA & `O_PSPLIT`, and `e3f827d5` ATEM recovery; restored `wire==6` (`ricursive`), added overflow-safe coded AR bounds and `drain==4` system fence in 2-rank `post_had_quant_i8g`; guarded `MuseJunction` fusion with full `steered()` (`op_gate`/`has_tap`); made spaced-header check chunk-invariant & isolated `in_fence` from `MCh::ToolCall`; fixed `DenseQ::col_span()` and `calib_bf16()` guards. Live `2× R9700` Gate verified **`3,968/3,968` `r4d_selftest` ok**, **`100.000%` top-1 KLD parity vs `v3.2.0`** across Muse 1.5, NemoChonk (`+13.8%` `c=1`), and Qwen4 (`+9.8%` `c=1`), plus `6/6` live `tool_choice`/ATEM tests PASS.

### Wave 2C — Runtime LoRA on Rotated Int8, GLP Fold-Site Cvecs, `--per-card-budget`, New Arches & AMD Kernels (`Omni PR #143`)
- **Imported from upstream `v2.12.0` (`V12-05`, `V12-08`, `V12-11` ex-`pdfium`, `V12-12`, `V12-14`) + `v2.13.0` (`V13-03` safe wins, `V13-05`, `V13-06`, `V13-08`, `V13-10`, `V13-11`, `V13-12`) — `@diman8`, `@naghs`, `@chillchin`, `@Deadcode`, `@everplays`, `@asf0`, `@sweetfan9939`, `@C_Tamas`, `@befcake`, `@gostar`, `@maxexcloo`, `@brockhold`, `@keptn42`, `@beantownbytes`, `@meeow`, `@vick2djax`, `@elestril`, `@testeddoughnut`, `@Kezi`, `@mabe9000`, `@oopsdump`, `@HumbleTurtle`:**
  - Runtime LoRA on rotated int8 GEMMs & PEFT `lora_alpha` merge (`@diman8`); DeepSeek-V4.1 GLP fold-site control vectors `hc_project_mean` (`@naghs`); opt-in `--per-card-budget` & upfront expert-split refusal (`@chillchin`, `@Deadcode`); new Tier-2 arches `arch/minicpm5moe` (`@everplays`), `arch/clef4` (`@sweetfan9939`), `Flint-DFlash2` & `nemotron35_embed` (`@asf0`), `StillDeadcode/radiance#1469` MTP fix; DS4.1 DSpark / mixed-rate / 6-rank AR (`@C_Tamas`, `@befcake`); media/video/Anima `flow_sampler` (`@maxexcloo`, `@brockhold`); and `libr3d` / `libhalo` / `libcdna` / `libr2d` / `libgeneric` / `libr4d` kernel expansions.
  - *Omni fixes/hardening (`#143`):* Caught and fixed **two upstream ASan+UBSan bugs in `libavx`** (`HeadDec`/`ZpDec` multi-ISA ODR collision in `avx_gemm.cpp` and signed overflow UB `thr - 1` in `avx_qsa.cpp`); hardened `core/server/images.cpp` `mask_feather` & `mask_crop` against zero-width/negative/overflow/OOB hostile rects (+ 5-case ASan+UBSan test) and `upscaled min_gen_area` canvas; restored CSPRNG `new_video_id()`, `decoder_available()` gating, and `file_sha256()` `O_NOFOLLOW|O_NONBLOCK|S_ISREG`; hardened `core/engine_lora_merge.cpp` (`uses_in <= 16` raw validation under `merge_gate`, `%.17g` key, `(name, version)` cache key, saturating `lora::rank_bound()`); fixed `rad_block_moe_q.h` misindexed cohort check & calibration guards; enforced GLP validation & prevented `.omni#hats` auto-enable on GLP fold-site models; removed duplicate `hc_project_mean_kernel` in `r4d_hc_bf16.hip`; fixed misplaced `#if RAD_AR_EXTENDED` brace in `kernelcommon/rad_ar_entry.h`; and verified `libbw` rotated-int8 LoRA parity.

---

## 4. Intentionally Skipped or Held Upstream Changes (`v2.11.0 → v2.13.0`)

Per our Defensive Upstream Ingestion & Trade-Off Escalation Policy (`AGENTS.md`), the following upstream changes were **intentionally skipped or held**:

- **`V12-04` (`v2.12.0`, `@Deadcode`) — Scheduler Default Overhaul, `--draft-hybrid on` Flip, & Removal of 4 CLI Flags (`HOLD / DEFERRED`):** Upstream flipped `--prefill-interleave` (`auto:1 → auto:0.25`), `--prefill-span-pass` (`piece → step`), `--prefill-span-first` (`off → on`), and `--draft-hybrid` (`off → on`), and hard-deleted `--mixed-step-target-ms`, `--long-prefill-token-threshold`, `--prefill-room-gate`, and `--sched-policy`. Held pending isolated TTFT/ITL & DFlash2 A/B evidence and to avoid breaking existing operator CLI scripts without a deprecation path.
- **`V12-09` (`v2.12.0`, `@sodre90` subset) — Dropping Cumulative CU-Occupancy Bounds on Chained AQL Launches (`HOLD / REJECTED`):** Removing `pkt_blocks`/`pkt_waves` residency barriers in `core/device/aql.cpp` removes a hardware-queue deadlock/starvation safeguard under heavy concurrent chained execution; held to preserve rock-solid RDNA4 stability (`V12-09`'s NUMA `bind`, `g_spare`, and `#1421` flex growth were cleanly accepted in `PR #137`).
- **`V12-11` (`v2.12.0`, `@maxexcloo` subset) — Bundling Third-Party `pdfium` Binary (`SKIPPED`):** Omitted from slim Omni containers and native `.tar.zst`/`.deb` bundles to avoid heavy binary bloat and third-party C++ attack surface; lightweight `rad-pdf` remains the default.
- **`V12-16` (`v2.12.0`, `@Deadcode`) — Static `configs/qwen4_35b_a3b_*.yaml` Example Configs (`SKIPPED`):** Superseded by Omni's zero-YAML `omni_defaults` (`i6-4r`, `checkpoint-interval=2048`, embedded `.omni` HATS/CAST); static `i8`/no-HATS example YAMLs would downgrade Omni users.
- **`V12-17` / `V13-13` (`v2.12.0`–`v2.13.0`, `@Deadcode`) — Upstream `CMakeLists.txt` Version Overwrites (`REJECTED`):** Omni maintains decoupled `v3.x.y` versioning (`v3.2.0 → v3.3.0`).
- **`V13-03` (`v2.13.0`, unverified subset) — `heavy_spill` / `r_heavy` Prefill-Ring-Skip Heuristic & `16 MiB` TP4 P2P Window Cap (`HELD`):** Unverified trade-off heuristics held pending empirical R9700 TP2/TP4 A/B testing (`PR #143` explicitly audited and removed the leaked `heavy_spill` hunk during Round-1 dual review).
- **Standing Policy Protections Preserved:** Both `tlwu` and `TensorFold` NemoChonk DFlash2 coexist cleanly; Omni's `i6r`/`i4r`/`i6-4r` WMMA & `O_PSPLIT` kernels remain intact; and `omni_*` tools + `--hats-tools-neutral off` stay active by default alongside caller tools (zero BFCL benchmaxxing).

---

## 5. `.omni` Bundle Compatibility & Quick Upgrade

All **9 `v3.2.0` `.omni` bundles** and **5 `.omnipatch` delta updaters** remain **100% compatible** with `v3.3.0` (`docs/omni_manifest.json` preserves every verified SHA-256 unchanged — zero model re-downloads required!).

```bash
# Option 1: Zero-Docker Native Linux Bundle (.tar.zst, zero sudo, atomic rollback)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.3.0
export PATH="$HOME/.local/bin:$PATH"

# Option 2: Native .deb Package (Ubuntu 22.04+ / Linux Mint 21+ / Debian; swap cuda -> rocm for AMD)
curl -fLO https://github.com/rkcth/radiance-omni/releases/download/v3.3.0/radiance-omni-cuda_3.3.0-1_amd64.deb
sudo apt install ./radiance-omni-cuda_3.3.0-1_amd64.deb

# Option 3: Docker CLI Mode (AMD ROCm :v3.3.0 or NVIDIA RTX 40/50-series :cuda-v3.3.0)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Launch with v3.3.0 data-driven workload profiles & zero-flag safeguards:
radiance-omni run nemochonk                         # 78.51% Macro-5 / 98.33% AIME / 720.4 tok/s w/ EWMA DF2 + B2-Net!
radiance-omni run qwen4 --profile multi-agent       # Multi-agent throughput + native C++ omni_5 tools!
radiance-omni run gemma4 --profile long-context     # 6.99x global bf16 KV (AMD libr4d opt-in PRO-KV: pass --extra-arg '--kv-prokv on' --extra-arg '--kv-sliding-bf16 on' --extra-arg '--kv-sink-tokens 4' --extra-arg '--kv-cache-dtype i4r')
radiance-omni rollback                              # 1-command atomic rollback for native installs
```
