# Runtime LoRA across quantized trunks

Radiance serves runtime PEFT LoRA adapters (`lora:` in YAML or `POST /v1/load_lora_adapter`,
docs/GUIDE.md) directly across all flagship quantization families with zero mutation of quantized
base weights and no extra kernel library:

- **Plain FP (`bf16` / `f16` / `f32`):** `gemm_nt`, `gemm_nt_bias` (without `act`).
- **Rotated INT8 / IQR (`IQ8R`, `IQR-V4`, `IQ4R`/`IQ6R`, `W8A8 fwht128`, rotated `w4a8i8_asym` / `w5a8i8`):**
  `gemm_nt_q` at `i8a8h` (group 128 or 256) or `w4a8i8_asym` / `w5a8i8` (group 128) in the 128-wide
  Hadamard basis.
- **WMMA step-order INT8 (`W4A8`, `W8A8`, e.g. Gemma-4-31B-it `W4A8`):** untransformed
  `gemm_nt_q` over `quant_act_i8`'s per-row INT8 codes (`rmsnorm_quant_i8`, `ar_rmsnorm_quant_i8`,
  `gelu_mul_quant_i8`, `attn_paged_quant_i8` stay fused).
- **EXL3 / KTQ (`ktqi_dense`, `exl3i_dense`, e.g. Muse 1.5 KTQ, Qwen3.8-27B EXL3/KTQ, Gemma-4 KTQ):**
  trellis dense linears reading exact plain BF16/F16/F32 activations (`ktqi_actq` / `exl3i_actq` is
  automatically declined for targeted weights so the plain activation buffer is always populated,
  while `ktqi_nt_prep` stays active; FV-A3 last-layer row gather is bypassed on active LoRA batches
  so `batch->lora_slot` stays aligned across mixed batches).

## 1. Why each adapter basis is exact

### 1a. Rotated `fwht128` basis (`IQ8R`, `IQR-V4`, `w4a8i8_asym` / `w5a8i8`)

The GEMM's input is the int8 codes of `H128(x)` with one f32 scale per code group, row-major: what
`had_quant_act_i8g` writes, or what a fused `_had_quant_i8g` producer (a norm, a gated activation)
writes. `H` is the unnormalised 128-point Walsh-Hadamard matrix, and a group of 256 is two
128-wide rotations under one scale. The adapter's shrink reads those same codes and scales. Its
`A` is rotated into their basis when the slot is packed: each 128-column block of a row of `A` goes
through the same transform and is divided by 128 (`pack_fwht128_row`, `core/lora/lora.cpp`).
Since `H . H = 128 I`,

    (A H / 128) . (H x) = A x

so `lora_shrink` returns `A . x` with no rotation at run time, and `lora_expand` adds
`scale . B . t` to the GEMM's own output, before a row-parallel GEMM's all-reduce, as for any other
site. What it costs is the activation's int8 rounding, which the base GEMM already pays.

### 1b. WMMA step-order INT8 (`W4A8`, `W8A8`)

Untransformed `w4a8` and `w8a8` GEMMs read `quant_act_i8`'s per-row INT8 codes (`s8` shape
`[M, 1]`), where each 16-column block swaps dwords 1 and 2 (`rad_host::i8_step_pos`). Because
`i8_step_pos` is an involution on every 16-column chunk, permuting each row of `A` by
`i8_step_pos` at slot pack time (`pack_i8_step_row`, `core/lora/lora.cpp`) produces the exact
inner product `<perm(A), perm(q)> = <A, q>` using the existing `lora_shrink` INT8 kernel at
`group = K` with zero runtime permutation and keeping all fused `*_quant_i8` junctions intact.

### 1c. EXL3 / KTQ (`ktqi_dense`, `exl3i_dense`)

`ktqi_dense` / `exl3i_dense` compute their base product over trellis-encoded weights (`record`,
`suh`, `svh`, optional `suh1`) and accept plain BF16/F16/F32 activations as operand `a`. When runtime
LoRA targets a KTQ/EXL3 weight, `Builder::decl_op` declines `ktqi_actq` / `exl3i_actq` for that
weight's shared-input group (zero overhead when `--max-loras 0`), so the plugin emits the plain
BF16 activation before `ktqi_dense` (still allowing `ktqi_nt_prep` multi-`suh` pre-rotation).
`lora_shrink` reads exact plain floating-point activations with zero extra quantization error, and
`lora_expand` adds `scale . B . t` onto `y` before any row-parallel all-reduce.

## 2. What is a site, and what is refused

`op_is_site()` (`core/lora/lora.cpp`) decides from the op and the weight alone:

- `gemm_nt` and `gemm_nt_bias` (without `act`) over plain or layout-decoded weights;
- `gemm_nt_q` at `i8a8h` over an `fwht128` int8, `trellis` or `affine` weight at a scale group of
  128 or 256;
- `gemm_nt_q` at `w4a8i8_asym` / `w5a8i8` over an `fwht128` affine U4/U5 weight with an f16 scale
  and a u8/u4/u5 zero per 128;
- `gemm_nt_q` at `w4a8` or `w8a8` over an untransformed weight with known encoding (requiring
  `K % 16 == 0`, full row of int8 codes, and `[M, 1]` f32 per-row scale);
- `ktqi_dense` and `exl3i_dense` over non-R16, non-row-spanned trellis weights with known encoding
  (`record`, `suh`, `svh`, optional `suh1`), reading plain floating-point activations with no `u8`
  `aq` buffer.

`lora_declare` then checks the GEMM's read set and refuses at startup, each by its reason:

- transformed `w4a8` / `w8a8` weights (e.g. `had_quant_act_i8`), `w2a8` (asymmetric 3-read draft
  heads), unknown encodings, or `gemm_nt_q_bias` in step order;
- a GEMM over rotated parts (`pb1`/`pb2`) or a widened input (K beyond the weight's columns);
- `gemm_nt_q_bias` over rotated weights and every transform other than `fwht128`;
- `ktqi_dense` / `exl3i_dense` over R16-permuted weights, row-spanned heads (`row0`/`rec_rows`),
  or stale `u8` `aq` inputs;
- a rotated weight slice whose first column is not on a 128-column block: a row-parallel weight
  whose per-rank width is not a multiple of 128, an uneven column span, or a column slice of a
  checkpoint tensor (`RAD_MAP_COLS`) starting inside a block. A generator drops such a site and
  serves its module from the base; a text model stops.

A kernel library serves the pair if its `lora_shrink` takes `i8` activations with their f32 scale
stream. A library that does not leaves the op unresolved, and declare refuses it; nothing computes
in the wrong basis.

A plain fp GEMM (`gemm_nt`, `gemm_nt_bias` without `act`) over a transform-basis weight is also a
site: it is fed plain activations, provided the kernel library presents the planes in the plain
basis at load (a kernel with no such layout hook is refused at declare by its own layout). A
`prefetch` neither carries nor invalidates an adapter: it only stages the planes.

## 3. Addressing

A runtime adapter is selected by the model name, `"<base>:<adapter>"` (the per-request `loras`
field is image/video only; chat routes by `model`). Strength is fixed per card at load -- not
settable per request in this build. A single resident container serves both the base and the
adapted card. Loaded adapters are children in the fleet view too -- `/admin/fleet` (and so the
built-in dashboard) lists each as id `base:adapter` with `parent` set and no bytes of its own;
an adapter is not a model one parks or unloads, the parent carries it.

With an adapter loaded, a fused op that reads a targeted weight other than through a plain GEMM
(`gemm_nt_q_multi` over q|k|v, the gated folds) is declined and its GEMMs run unfused, base requests
included.

## 4. Cost and verification

Two small ops per targeted GEMM and the slot pools (`max-loras` x `max-lora-rank`). The tests:

- `tests/lora_ops_test.cpp`: libref's quantiser, libref's and libavx's shrink over the rotated
  codes at group 128 and 256, two slots and base rows, held to the double-precision `A x` within
  half a code.
- `tests/lora_test.cpp`: sites and refusals on a text model's program, including the alignment
  rules at one, two and three ranks.
- `tests/declare_matrix_test.cpp`: the real qwen4exp and qwen35 plugins over real recipes, with an
  adapter on q/k/v/o, the delta net's `out_proj` and the (shared) `down_proj`, at one and two
  ranks, against each GPU kernel library in the build (skipped when none is; libr4d alone in the
  author's): nothing is refused, every adapter op resolves, each of `attn_output`, `ssm_out` and
  the (shared) down projection has at least one rotated site and no plain GEMM reading it, and no
  site is in a drafter.
- `tests/engine_e2e_test.cpp`: a tiny LLaMA in a rotated int8 container, on the host backend at
  one rank, with a runtime adapter on all seven projections scores as the same container converted
  from the merged checkpoint; base rows, mixed base/adapter steps and side-by-side decode are
  exact.

## 5. History

Before this, the core refused a text model's adapter on a rotated GEMM (the gate was generators
only), and on qwen4exp / qwen35 the residual-writing projections (`attn_output`, `ssm_out`,
`ffn_down_shexp`) took a detour when an adapter targeted them (#475, #479): a plain bf16 `gemm_nt`
over a view of the weight's planes, which a kernel library (`plugin/lora_plain`, removed from the
tree in 2.5.0) decoded to plain bf16 at load. Without that plugin the startup failed (#587). The
detour is gone: those projections keep their i8a8h GEMMs and carry the adapter as above. The
difference in results is the activation's precision: the detour multiplied bf16 activations by a
bf16 copy of the weight, base product included; the int8 path keeps the container's own base
product and computes the delta from the int8 codes. Against the detour rebuilt out of tree, on
Qwen4-35B-A3B (IQR-V4, two ranks), the two paths are indistinguishable beyond the detour's own
base-row drift (KL 0.016 between its base rows and the int8 ones): with an adapter on all three
projections, KL between the paths stays at 0.014-0.016 while the adapter's effect grows from 0.015
to 0.054 (8x), which bounds a mismatch in the delta to about a quarter of its norm. That
adapter's effect is mostly its o_proj; on `out_proj` and the shared `down_proj` alone it stays
within the drift, and those two rest on the declare test above and on exact base and mixed rows.
