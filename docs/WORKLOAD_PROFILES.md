# Radiance Omni Workload Profiles & Non-Blocking Auto-Update (`OMNI-ONLY`)

> **OMNI-ONLY — DO NOT UPSTREAM** (`Omni-Only: true (do not upstream)`)

`radiance-omni` uses a **data-driven two-layer JSON manifest** (`docs/omni_manifest.json`) to tune concurrency, KV-cache precision, TTC suppression, vision-tower guardrails, and host-RAM KV streaming per hardware tier (`16 GB`, `32 GB`, `64 GB`, `96 GB`) and per model — with **zero C++ engine rebuilds** when new `.omni` models ship.

---

## 1. Quick Start

```sh
# Balanced default (~2 concurrent agents per 16 GB VRAM)
radiance-omni run muse

# Peak quality (higher-precision KV only where measurable KLD exists)
radiance-omni run muse --profile quality

# High-concurrency multi-agent throughput (aliases: heavy-multi-agent, agents)
radiance-omni run qwen4 --profile multi-agent
radiance-omni run qwen4 --profile agents --dry-run

# Maximum per-session context window + host-RAM kvstream spillover hints
radiance-omni run qwen3.8-27b --profile long-context --dry-run

# Inspect all curated models and resolved flags for your detected GPUs
radiance-omni models --profile multi-agent
radiance-omni models --profile quality --json
```

---

## 2. The 4 Workload Profiles

| Profile | Aliases | Target Concurrency | KV & Memory Strategy | Vision, TTC & Multi-Turn Tuning |
|---|---|---|---|---|
| **`balanced`** *(default)* | `default` | **~2 agents / 16 GB VRAM** (`16 GB → 2`, `32 GB → 4`, `64 GB → 8`, `96 GB → 12`) | Keeps each model's empirically verified zero-drop KV (`i6-4r`, `i6r`, `fp8`, `bf16`) | Uses engine DirectOmni defaults (no extra YAML needed) |
| **`quality`** | `max-quality`, `fidelity` | `16 GB → 1`, `32 GB → 2`, `64 GB → 2`, `96 GB → 4` | Upgrades KV **only where measurable KLD exists** (e.g. Muse 1.5 `16 GB → i8`, `32 GB → bf16`; Flash-Next `→ bf16`) and prefers higher-precision variants when VRAM & disk fit. Models with zero measurable KV loss (Qwen4, Qwen3.8-27B, NemoChonk, Gemma 4) stay identical to `balanced` KV so VRAM is never wasted. | Keeps full context & verified HATS/CAST steering |
| **`multi-agent`** | `heavy-multi-agent`, `agents` | **>= 2 agents / 16 GB VRAM** (`16 GB → 2–4`, `32 GB → 4–8`, `64 GB → 8–16`, `96 GB → 12–16`, tuned per model) | Compact verified KV (`i4r` on Qwen4/Qwen3.8-27B 16 GB, `i6-4r` on Muse/32 GB+, `fp8` on NemoChonk, `bf16` on Gemma 4), `max-num-batched-tokens: 4096` | Explicitly disables throughput-hurting TTC (`--ttc-default-mode off`, `--ttc-max-n 1`, `--ttc-route-n 1`), sets `msg-boundary-ckpt: on`, `prefix-resume: nearest`, `omni-drop-prior-think: auto`, and applies parameterized `mm-max-patches` (`2048` on 16 GB, `4096` on 32 GB+) + `vision-tower-placement` (`ram` on 16–32 GB, `vram` on 64 GB+) **only on vision-capable models** (`has_vision: true`, omitted if `--mm-max-patches 0`) |
| **`long-context`** | `long`, `longctx`, `mega-context` | `1–2` mega-context sessions (`128K` on 16 GB, `256K` on 32–64 GB, `512K` on 96 GB) | Tightest NIAH-verified KV (`i4r` / `i6-4r` / `fp8` / `bf16`) | Automatically adds host-RAM `kvstream` hints (`kv-resident`, `kv-host-tokens`) when detected host RAM meets the model's threshold (skipped conservatively if RAM is low or unknown) |

> **Zero Benchmaxxing Policy:** No workload profile ever disables `omni_*` tools, strips offline KBs, or enables `--hats-tools-neutral on` (manifest validation uses a strict safe-tuning allowlist that rejects any tool-disabling, `--hats-tools-neutral`, network-boundary, or executable-path flag). Engine auto-defaults keep `omni_5` active on Qwen4 and full HATS/CAST steering active across all models; pass `--with-tools` to explicitly activate native C++ `omni_5` on any model.

---

## 3. Per-Flag User Overrides (100% Precedence)

Any explicit CLI flag or repeatable `--extra-arg` **always overrides** the profile's computed value with zero duplication:

```sh
# Override specific knobs on top of a profile
radiance-omni run qwen4 --profile multi-agent \
  --max-num-seqs 6 \
  --mm-max-patches 2048 \
  --vision-tower-placement ram \
  --dry-run

# Or pass arbitrary engine flags via repeatable --extra-arg
radiance-omni run muse --profile quality \
  --extra-arg="--kv-cache-dtype i8" \
  --extra-arg --max-model-len --extra-arg 65536 \
  --dry-run
```

When only DirectOmni-native flags are active (such as default `balanced`), `radiance-omni` invokes `radiance <model.omni> ...` directly. When a profile or override sets extended engine keys (`--kv-cache-dtype`, `--mm-max-patches`, `--vision-tower-placement`, `--kv-resident`, `--max-num-batched-tokens`, `--ttc-default-mode`, etc.), `radiance-omni` renders a validated private (`0600`) runtime YAML config (`$XDG_CACHE_HOME/radiance-omni/configs/<name>.yaml`, preserving the `"default"` model alias) and passes `--config` cleanly in both native and Docker modes (bind-mounting only that single file in Docker).

---

## 4. Two-Layer Data-Driven Manifest & Cached Refresh

`docs/omni_manifest.json` (`manifest_schema_version: 2`, backward-compatible `schema_version: 1`) separates:
1. **Top-level `profiles`:** Shared defaults across hardware tiers (`16gb`, `32gb`, `64gb`, `96gb`), `vision_tier_defaults`, aliases, and `kvstream_defaults`.
2. **Per-model / per-variant `profile_overrides`, `has_vision`, & `min_engine_version`:** Model-specific KV, backend (`amd`/`nvidia`), tier, and `kvstream` tuning. Adding a brand-new `.omni` model only updates `docs/omni_manifest.json` — no engine rebuild required.

`radiance-omni` caches the validated manifest at `$XDG_CACHE_HOME/radiance-omni/manifest.json` with a **6-hour TTL** and a **2-second** network timeout:
- Strictly validates JSON schema (`manifest_schema_version <= 2`), HTTPS-only URLs (no HTTPS→HTTP downgrade redirects), filenames, SHA-256 digests, and an explicit allowlist of safe workload-tuning flags before accepting any remote manifest.
- Normal `radiance-omni run` reads the local/cached manifest immediately (`0 ms` startup wait) and refreshes stale manifests asynchronously in the background worker; pass `--refresh` for an immediate foreground refresh.
- Falls back cleanly to the last valid cache or bundled manifest when offline.
- Opt out of all network manifest/update calls with `--offline` or `RADIANCE_OMNI_OFFLINE=1`.

---

## 5. Non-Blocking Auto-Update & Atomic Rollback

Following the Chrome / VS Code update model, normal launches **never freeze** waiting for network checks:

- **Background check (at most once per 24h):** Cached in `$XDG_CACHE_HOME/radiance-omni/update_state.json` with a strict `2s` timeout and detached double-forked worker (zero zombies). Disable anytime via `--no-auto-update`, `RADIANCE_OMNI_NO_AUTO_UPDATE=1`, `RADIANCE_OMNI_AUTO_UPDATE=0`, or `--offline`.
- **Staged native swap (zero disruption):** For user-managed native `.tar.zst` installs (`~/.local/share/radiance-omni` or `~/.local/opt/radiance-omni`), compatible same-major & same-ABI updates are streamed to disk, SHA-256 verified against the GitHub Release's independent `SHA256SUMS.txt`, safely extracted with strict member/symlink confinement, smoke-tested into `releases/<ver>`, pointed to by `current.next`, and atomically swapped into `current` on the **next launch** while preserving `previous` for instant rollback and pruning obsolete generations.
- **Sticky rollback:** Rolling back via `radiance-omni rollback` / `radiance-omni self-update --rollback` clears `current.next` and records `rolled_back_from` in `update_state.json` so background auto-update will never silently re-stage the version you rolled back from.
- **Hard gate only when required:** If a selected model's `min_engine_version` (or `container_abi`) exceeds the installed engine, `radiance-omni run` stops clearly with a 1-command upgrade prompt — or upgrades cleanly in the foreground if `--auto-update-now` is passed. Breaking major upgrades (`v3.x → v4.0`) always require explicit `--allow-major`.

```sh
# Inspect engine update status & staged releases
radiance-omni self-update --check

# Stage a verified native update into current.next (applies on next launch)
radiance-omni self-update --stage

# Apply immediately (native atomic swap, or Docker pinned-tag pull)
radiance-omni self-update --apply

# Instant 1-command atomic rollback (native installs)
radiance-omni self-update --rollback
radiance-omni rollback
```

Native installer staging & rollback flags (`install.sh`):
```sh
sh install.sh --native --version v3.3.0 --stage
sh install.sh --activate-staged
sh install.sh --rollback
```
