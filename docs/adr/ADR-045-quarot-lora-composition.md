# ADR-045: QuaRot + LoRA Composition at Inference Time

**Status**: Accepted
**Date**: 2026-05-16
**Depends on**: ADR-044 (QuaRot rotated quantization, v0 shipped in v0.2.0)

## Context

ADR-044 shipped rotation-aware Q4 quantization: Hadamard rotation absorbed into weight matrices, RMSNorm fusion, forward-equivalence validated. When this record was written, the Metal Q4 forward path (`MetalQwen35State`) ran Qwen3.5-0.8B at 23.96 PPL against 25.57 for unrotated Q4.

**Superseded**: that quality comparison was taken before later forward-path fixes and no longer holds. On the corrected forward path, offline QuaRot v0 Q4 has higher perplexity than unrotated Q4. See ADR-044, amendment of 2026-07-06 and its section "Conclusion superseded (2026-07-06)", and ADR-072, finding W4.

The next step is **LoRA adapter injection on top of the QuaRot Q4 base**. This combines the best quantized base (QuaRot Q4) with personalization (LoRA). Nobody has shipped this combination — it requires rotation-aware adapter composition that no existing inference engine implements.

### What exists in lattice today

| Component                           | Location                                        | Status                                                                                                                                                                         |
| ----------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `LoraHook` trait                    | `crates/inference/src/lora_hook.rs`             | Active, CPU-only                                                                                                                                                               |
| `LoraAdapter` / `LoraLayer`         | `crates/tune/src/lora/mod.rs`                   | Active, loads PEFT safetensors                                                                                                                                                 |
| `LoraConfig` (rank, alpha, targets) | `crates/tune/src/lora/mod.rs`                   | Active                                                                                                                                                                         |
| CPU forward LoRA injection          | `crates/inference/src/model/qwen35/model.rs:17` | Active — `Qwen35Model.lora` field, called per projection                                                                                                                       |
| Metal Q4 forward path               | `crates/inference/src/forward/metal_qwen35.rs`  | Active — LoRA dispatch after each projection (PR #37)                                                                                                                          |
| QuaRot seed in artifact             | `config.json` in quantize_quarot output         | Shipped — `inject_quarot_seed` at `crates/inference/src/quant/quarot/convert.rs:136` writes the seed into the output `config.json` under both `text_config` and top-level keys |
| `RandomizedHadamard` reconstruction | `crates/quant/src/quarot/hadamard.rs`           | Active — deterministic from seed                                                                                                                                               |

### Gaps (remaining)

1. **No batch LoRA kernel.** Prefill falls back to sequential forward_step when adapter loaded. A batch LoRA GEMM (`M > 1`) would restore prefill throughput.
2. **`in_proj_b` / `in_proj_a` unsupported.** Consumed inside fused GDN recurrence kernels with no separate dispatch point. Rejected at load time.
3. **QuaRot seed auto-detection.** Caller must supply `quarot_seed` explicitly; no artifact metadata yet.

## Decision

### The Math (counter-rotation derivation)

In a QuaRot-converted model, the residual stream carries `h_rot = R · h` instead of `h`. For a linear projection with weight `W`:

- **Original**: `y = W · h`
- **QuaRot runtime**: input is `R · h`, weight is `W_rot = W · R^T`. Output: `W_rot · (R · h) = W · R^T · R · h = W · h` ✓

With a LoRA adapter `(B, A)` trained on the **unrotated** model:

- **Original**: `y = W · h + s · B · A · h`
- **QuaRot runtime (naive)**: `W_rot · (R · h) + s · B · A · (R · h) = W · h + s · B · A · R · h` ✗
- **Discrepancy**: `B · A · R · h ≠ B · A · h` (the adapter sees the rotated activation)

**Fix — rotate adapter matrices at load time:**

**Input-side projections** (A receives rotated input `R · h`):
Replace `A` with `A_cr = A · R^T`. Then at runtime:

```
s · B · A_cr · (R · h) = s · B · (A · R^T) · (R · h) = s · B · A · R^T · R · h = s · B · A · h  ✓
```

**Output-side projections** (output must be in rotated residual basis):
Replace `B` with `B_rot = R · B`. Then at runtime:

```
s · B_rot · A · x = s · (R · B) · A · x = R · (s · B · A · x)  ✓
```

The delta lands in the rotated residual basis, matching the base projection's output.

Both corrections are **exact** (R is orthogonal: `R^T · R = I`). Zero approximation error. Zero runtime overhead — the rotations are absorbed at adapter load time.

### Cost of adapter rotation

The `RandomizedHadamard` operates in-place via Walsh-Hadamard transforms (`O(d log d)` per vector), NOT dense matrix multiplication. No `d × d` matrix is materialized.

Per LoRA layer:

- **Input-side** (A rotation): `rank` WHT applications of length `d_in`. Cost: `O(rank × d_in × log(d_in))`. For rank=16, d=1024: ~160K FLOPs.
- **Output-side** (B rotation): `rank` WHT applications of length `d_out`. Cost: `O(rank × d_out × log(d_out))`. Same order.

Memory: only a sign vector (`d × 4 bytes` = 4 KB for d=1024) plus the activation buffer being transformed in-place. No dense R matrix.

`R` is reconstructed from the seed via `RandomizedHadamard::new(seed, dim)`. The seed MUST be persisted in the QuaRot artifact metadata (see §Prerequisites below).

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Adapter Load (one-time, CPU)                           │
│                                                         │
│  1. Load PEFT safetensors → LoraAdapter (A, B per layer)│
│  2. Read seed from QuaRot artifact metadata             │
│  3. Reconstruct R = RandomizedHadamard(seed, d)         │
│  4. For each (layer, module):                           │
│     - Input-side:  A_cr = A · R^T  (counter-rotate A)  │
│     - Output-side: B_rot = R · B   (rotate B)          │
│     - Not in plan: ERROR (refuse unknown targets)       │
│  5. Upload corrected matrices to Metal buffers:         │
│     - Input-side:  upload (B, A_cr)                     │
│     - Output-side: upload (B_rot, A)                    │
│  6. Drop sign vector (transient)                        │
└─────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│  Metal Forward (per token, GPU)                         │
│                                                         │
│  For each adapted projection in layer:                  │
│    base_out = Q4_GEMV(W_rot, x)        [existing]      │
│    lora_out = scale * B' @ (A' @ x)    [new kernel]    │
│    out = base_out + lora_out                            │
│  (B' and A' are whichever was rotated at load time)     │
└─────────────────────────────────────────────────────────┘
```

### Prerequisites (dependencies on prior work)

The QuaRot converter (`quantize_quarot`) MUST persist rotation metadata in the output artifact. Without it, the adapter loader cannot reconstruct the correct `RandomizedHadamard`. Required fields (to be added in a converter update):

```json
{
  "quarot": {
    "kind": "randomized_hadamard",
    "seed": 12648430,
    "hidden_dim": 1024,
    "plan": "qwen35_residual_stream_linear_layers"
  }
}
```

Until this metadata exists, the caller must supply the seed explicitly. The `load_lora_adapter` API accepts `quarot_seed: Option<u64>` for this reason — `None` means no rotation correction (unrotated base), `Some(seed)` triggers the correction. A future version will auto-detect from artifact metadata and refuse to load an adapter against a QuaRot base without it.

### Which projections get counter-rotated?

The rotation `R` is the **residual-stream** rotation. It's absorbed input-side into projections that consume the residual stream directly. From the `RotationPlan` (ADR-044 step 3a):

| Projection          | Absorbs R?   | LoRA target? | Rotate A?     | Rotate B?   |
| ------------------- | ------------ | ------------ | ------------- | ----------- |
| `q_proj`            | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `k_proj`            | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `v_proj`            | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `o_proj`            | Yes (output) | Yes          | No            | **B ← R·B** |
| `gate_proj`         | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `up_proj`           | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `down_proj`         | Yes (output) | Yes          | No            | **B ← R·B** |
| `in_proj_qkv` (GDN) | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `in_proj_z` (GDN)   | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `in_proj_a` (GDN)   | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `in_proj_b` (GDN)   | Yes (input)  | Yes          | **A ← A·R^T** | No          |
| `out_proj` (GDN)    | Yes (output) | Yes          | No            | **B ← R·B** |

Rules:

- **Input-side** (`W ← W·R^T`): counter-rotate A so `B·(A·R^T)·(R·h) = B·A·h` ✓
- **Output-side** (`W ← R·W`): rotate B so `(R·B)·A·x = R·(B·A·x)` — delta lands in rotated residual basis ✓

The plan data structure already encodes which side each projection uses — reuse it at adapter load time.

### Metal LoRA kernel design

Two options:

**(a) Fused kernel**: `out = Q4_GEMV(W, x) + scale * B @ (A @ x)` in a single dispatch. Maximum throughput (one pass over x, one output write). Complex kernel; tightly couples Q4 layout to LoRA.

**(b) Separate dispatch**: existing `Q4_GEMV(W, x)` writes to output buffer; new `LoRA_GEMV(B, A, x, scale)` adds to the same buffer. Two dispatches, slightly more overhead, but decoupled and testable independently.

**Decision: (b) separate dispatch for v1.** Rationale:

- The Q4 GEMV kernel is already complex and battle-tested; don't destabilize it.
- The LoRA GEMV is `d_out × rank + rank × d_in` FLOPs — tiny relative to the Q4 GEMV (which is `d_out × d_in / block_size`). The dispatch overhead is negligible vs the actual compute.
- Testable independently: LoRA kernel can be validated against CPU reference without touching the Q4 path.
- Fusion becomes a v2 optimization if profiling shows dispatch overhead matters.

The LoRA Metal kernels (two-phase separate dispatch):

```
// Phase 1 (lora_gemv_a): A' @ x → intermediate (rank × 1)
// Phase 2 (lora_gemv_b_accum): output[i] += scale * B'[i,:] @ intermediate
// A' = A_cr for input-side modules; A' = A for output-side modules
// B' = B for input-side modules; B' = B_rot for output-side modules
```

For rank ≤ 64 and d ≤ 4096, this is a small matmul — a single threadgroup can handle it. No tiling needed at these dimensions.

### API surface

```rust
// In MetalQwen35State:
pub fn load_lora_adapter(
    &mut self,
    layers: Vec<LoraLayerData>,  // raw per-projection A/B matrices
    scale: f32,                  // LoRA scaling factor (alpha/rank)
    quarot_seed: Option<u64>,    // None = unrotated base; Some = apply rotation correction
) -> Result<(), InferenceError>;

pub fn unload_lora_adapter(&mut self);
pub fn has_lora_adapter(&self) -> bool;
```

`LoraLayerData` is defined in `lattice-inference` (not `lattice-tune`) to avoid an
upward dependency. Each entry names `layer_idx`, `module`, `rank`, `d_in`, `d_out`,
and the raw `a`/`b` weight vectors. The loader validates module names against the
layer type (full-attention vs GDN) and checks dimensions against the model config.

When `quarot_seed` is `Some(seed)`:

1. Reconstruct `R` from seed + hidden_dim using a fixed Qwen3.5 residual-stream plan.
2. Call `rotate_adapter_for_quarot` which, for each (layer, module):
   - Input-side: computes `A_cr = A · R^T`, uploads `(B, A_cr)` to Metal buffers.
   - Output-side: computes `B_rot = R · B`, uploads `(B_rot, A)` to Metal buffers.
   - Unknown module: **errors** (fail-closed).
3. Store adapter state; forward-path dispatch wired in Step 4.

When `quarot_seed` is `None` (unrotated Q4 base): skip rotation correction, upload A/B directly.

### Testing strategy

| Test                                                 | What it validates                                                 |
| ---------------------------------------------------- | ----------------------------------------------------------------- |
| Counter-rotation unit test                           | `B · (A · R^T) · (R · h) == B · A · h` for random A, B, h, R      |
| Metal LoRA kernel vs CPU reference                   | `GPU_LoRA_GEMV(B, A, x) == scale * B @ (A @ x)` on synthetic data |
| End-to-end PPL with identity adapter                 | PPL unchanged when adapter is all-zeros (no-op injection)         |
| End-to-end PPL unrotated-base + adapter              | Match CPU LoraHook path on `Qwen35Model`                          |
| End-to-end PPL QuaRot-base + counter-rotated adapter | Match CPU path with manually counter-rotated adapter              |
| LoRA load/unload cycle                               | No memory leak, state resets cleanly                              |

### Risks

1. **Adapter compatibility**: adapters trained on a different tokenizer / model revision won't match. The governed manifest records `base_model_rev` and `tokenizer_rev`, and the loader fail-closes on status, bounded file size, SHA-256 mismatch, parse errors, rank/alpha/module/dimension validation, **and** (as of issue #610) base/tokenizer revision agreement against the running model — see §Governance Manifest Completion below. A config hash (beyond the two revision strings) is still not compared at load time.
2. **Multi-adapter / MoLoRA**: a simple weighted decode-time mixture has shipped as a CPU pre-blend: `A_blend = vconcat(A_i)`, `B_blend = hconcat(w_i * B_i)`, then the existing single-adapter Metal path loads the rank-sum adapter. Learned/router mixture code is feature-gated behind `mixture`; W2-barycenter composition remains research background rather than the shipped blend path. The counter-rotation still applies to each expert's A matrix before/within composition.
3. **Adapter rank explosion at Q4 precision**: the Q4 GEMV operates in reduced precision; the LoRA addition is f32/f16. This is actually _good_ — the adapter delta is the high-precision correction on top of the quantized base. No precision loss on the personalization signal.
4. **GDN layers**: Qwen3.5's GDN (Gated Delta Network) layers have `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`. If users target these with LoRA (uncommon but possible), the same counter-rotation logic applies — the plan already covers them.

### Governance Manifest Completion (Issue #610, 2026-07-03)

Issue #439 (PR #444) shipped the governed manifest schema and fail-closed loader, but an audit (#610) found three gaps against the original #439 field-set intent. This section records the closing decisions.

**1. `ManifestEntry` field set.** #439 specified `{name, owner, uri, base_model_rev, tokenizer_rev, integrity_sha256, dtype, approved}`. `owner: String` and `dtype: String` were added (both free-form provenance strings, not enforced against tensor bytes at load time). `approved: bool` was **not** added as a separate field: `status: AdapterStatus` (`Approved | Quarantined | Revoked`) is a strict superset — `status == Approved` **is** `approved == true`, and the `Quarantined`/`Revoked` variants already have distinct fail-closed error messages the loader and its tests depend on. Adding a redundant `approved: bool` alongside `status` would create two sources of truth for the same governance decision with no defined precedence when they disagree. `AdapterStatus::as_str()` was added for callers that need a plain string form (e.g. embedding into a safetensors header) without re-deriving it from serde.

**2. Safetensors header embedding.** `save_peft_safetensors` gained an `Option<&AdapterGovernance>` parameter (`AdapterGovernance { name, owner, base_model_rev, tokenizer_rev, dtype, status }`, all plain strings) embedded under `gov_name` / `gov_owner` / `gov_base_model_rev` / `gov_tokenizer_rev` / `gov_dtype` / `gov_status` metadata keys when supplied. `integrity_sha256` is **deliberately excluded**: it is a SHA-256 hash of the complete safetensors file, header included; a header field cannot coherently hold a hash of "this file including this field" (writing the hash changes the header bytes, which changes the true hash — there is no fixed point short of a cryptographic preimage). The manifest remains the sole authority for whole-file integrity (Check 4). A reader, `read_peft_header_governance`, round-trips the six fields back out for tooling/tests; it is `pub(crate)` for now (no external consumer requested one).

**3. Revision enforcement (the substantive gap).** `load_adapters_from_manifest` gained an eleventh check and a new `running: Option<&RunningRevisions<'_>>` parameter (`RunningRevisions { base_model_rev, tokenizer_rev, allow_mismatch }`), mirroring the existing `model_config: Option<&Qwen35Config>` idiom used for dimension validation. `None` skips enforcement entirely (e.g. offline manifest validation with no live model context). `Some` compares both fields with plain string equality — the literal `"none"` sentinel some entries use for "untracked" is **not** treated as a wildcard, to avoid a magic-string bypass in an otherwise-strict fail-closed path. Default is strict (`RunningRevisions::strict`, `allow_mismatch: false`): any mismatch rejects the adapter. `RunningRevisions::permissive` (`allow_mismatch: true`) lets a mismatch through for controlled migrations, and the override is recorded — never silent — via a new `LoadedAdapter::rev_mismatch_overridden: bool` field. The check is appended as "Check 11" after the existing ten rather than renumbering them, to keep the change additive per #610's own guidance (and to minimize merge-conflict surface with #615's planned shared-descriptor extraction, which is out of scope here).

## Implementation Steps

| Step | Scope                                                                                                                                                                                         | Status                                                                           |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| 1    | Adapter rotation library: `quarot::lora::rotate_adapter_for_quarot(layers, seed, hidden_dim, plan)` — input-side A counter-rotation + output-side B rotation, fail-closed for unknown targets | **Done** (PR #35)                                                                |
| 2    | Metal LoRA GEMV kernels: `lora_gemv_a` + `lora_gemv_b_accum` MSL shaders, pipeline compilation                                                                                                | **Done** (PR #35)                                                                |
| 3    | `MetalQwen35State::load_lora_adapter` API: orchestrates rotation + buffer upload + Rust dispatch wrapper                                                                                      | **Done** (PR #36)                                                                |
| 4    | Forward path integration: dispatch LoRA kernel after each adapted Q4 GEMV                                                                                                                     | **Done** (PR #37)                                                                |
| 5    | End-to-end validation: PPL with adapter vs CPU reference path                                                                                                                                 | Pending                                                                          |
| 6    | `bin/chat_metal` adapter flag: `--lora-dir <PATH>` for interactive use                                                                                                                        | Done — `--lora` flag implemented at `crates/inference/src/bin/chat_metal.rs:405` |

Steps 1-4 complete. Prefill falls back to sequential when adapter active (no batch LoRA kernel).
`in_proj_b`/`in_proj_a` rejected at load time (consumed inside fused kernels).

## Success Criteria

- PPL with a PEFT adapter on the QuaRot Q4 base matches PPL on the CPU unrotated path with the same adapter (within Q4 quantization noise, < 0.1 PPL).
- Adapter load time < 500ms for rank-16 adapters on Qwen3.5-0.8B (dominated by the WHT rotation + Metal buffer upload, not I/O).
- No GPU dispatch and no adapter buffer access when no adapter is loaded (early `None` return in `dispatch_lora_if_active`).
- The rotation correction is invisible to the user: `load_lora_adapter` applies the correction when `quarot_seed` is provided. Auto-detection from artifact metadata is a future enhancement (requires converter update per §Prerequisites).

## Alternatives Considered

| Alternative                                            | Pros                             | Cons                                                                                       | Verdict                                                        |
| ------------------------------------------------------ | -------------------------------- | ------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| Train adapters in the rotated basis                    | No load-time transform needed    | Requires rotated model at train time; not backwards-compatible with existing PEFT adapters | Reject for v1 (offer as v2 "native QuaRot LoRA training" mode) |
| Runtime rotation of adapter output (`R · (B · A · x)`) | No adapter modification          | Per-token `d×d` matmul overhead on GPU — unacceptable for decode latency                   | Reject                                                         |
| CPU-side LoRA with GPU→CPU→GPU round-trip              | Reuses existing `LoraHook` trait | Round-trip latency kills decode throughput (~5× slower)                                    | Reject                                                         |
| Fused Q4+LoRA kernel                                   | Maximum throughput               | Couples Q4 layout to LoRA; complex; hard to test                                           | Defer to v2 optimization                                       |

## References

- ADR-044: QuaRot rotated quantization (this builds on)
- ADR-043: LoRA serving verification (existing LoRA correctness framework)
- W2-Barycenter-Adapter-Blending was the research background for multi-adapter composition;
  the shipped decode mixture uses weighted rank-sum CPU pre-blend, not W2 barycenter transport
- Hu et al. 2021, "LoRA: Low-Rank Adaptation of Large Language Models", arXiv:2106.09685
- Ashkboos et al. 2024, "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs", arXiv:2404.00456

## Amendment 1 (2026-11-28): input-side correction under RMSNorm fusion

The accepted body above is unchanged. This amendment corrects the input-side derivation in §The Math and adds the artifact and loader contract it requires.

### What the derivation missed

§The Math treats the input to an input-side projection as `h`, the output of an untouched RMSNorm. ADR-044's conversion does not leave that norm untouched. Qwen3.5 RMSNorm scales by `(1 + γ)`, and the fusion step folds `diag(1 + γ)` into every downstream input-side weight and then sets the norm's `γ` to zero. After conversion the base weight is `W_rot = W · diag(1 + γ) · R^T`, and the activation every input-side projection reads, base matmul and adapter alike, is `R · n`, where `n = h / rms(h)` is the normalized activation with no `(1 + γ)` scale.

The adapter was trained on `diag(1 + γ) · n`. With `A_cr = A · R^T` the runtime adapter output is `s · B · A · n`, which differs from the trained `s · B · A · diag(1 + γ) · n` whenever `γ ≠ 0`. The base path stays exact because its `(1 + γ)` moved into `W_rot`; the adapter path loses it.

### Corrected input-side rule

For every input-side module the load-time correction is

```
A_cr = A · diag(1 + γ) · R^T
```

so that `s · B · A_cr · (R · n) = s · B · A · diag(1 + γ) · n`. Here `γ` is the pre-fusion weight of the norm the fusion plan names for that module:

| Module                         | Norm whose pre-fusion `γ` applies |
| ------------------------------ | --------------------------------- |
| `q_proj`, `k_proj`, `v_proj`   | `input_layernorm`                 |
| GDN `in_proj_qkv`, `in_proj_z` | `input_layernorm`                 |
| `gate_proj`, `up_proj`         | `post_attention_layernorm`        |

The fusion plan also folds `input_layernorm` into GDN `in_proj_b` and `in_proj_a`. Those modules are refused at adapter load today (§Gaps, item 2); if they become servable, the same rule applies to them.

Output-side modules (`o_proj`, GDN `out_proj`, `down_proj`) are unchanged: their input is not a fused norm output, and `B_rot = R · B` remains exact.

The derivation in §The Math, and the statement at its end that both corrections are exact, holds for input-side modules only when `γ = 0` for the corresponding norm. For a real checkpoint that is not the case.

### Where `γ` comes from

An adapter must be loadable from the converted artifact alone, so the converter persists the pre-fusion norm weights. The home is `quantize_index.json`, which already carries `quarot_seed` for the rotation (the planned `quarot` block in §Prerequisites was realized as that field). A new top-level field, versioned from its first release:

```json
"prefusion_norms": {
  "version": 1,
  "scale": "one_plus_weight",
  "dtype": "f32",
  "hidden_dim": 1024,
  "entries": [
    { "layer": 0, "norm": "input_layernorm", "tensor": "quarot.prefusion.layers.0.input_layernorm.weight" },
    { "layer": 0, "norm": "post_attention_layernorm", "tensor": "quarot.prefusion.layers.0.post_attention_layernorm.weight" }
  ]
}
```

- One entry per norm the fusion plan fuses, holding the checkpoint's weight `γ` as read before fusion (the stored value is `γ`, and `scale` names how the loader turns it into `1 + γ`).
- Each `tensor` names an unquantized entry in the manifest's `tensors` list, one hidden-length f32 vector per fused norm. This follows the precedent of the original final norm, which the converter already stores beside the quantized tensors under a reserved `quarot.` name. The vectors live in tensor files rather than inline JSON so the manifest stays inside the size bound its reader enforces.
- The loader refuses an unknown `version`, a `hidden_dim` that disagrees with the model, a missing or duplicated entry for a fused norm, a tensor of the wrong length, and any non-finite value.
- An absent field means the artifact predates this amendment.

### Existing artifacts

The adapter loader refuses, with a dedicated typed error, when all three hold: the base is QuaRot-rotated, the adapter contains at least one input-side module, and the artifact carries no `prefusion_norms`. The error names both remedies: reconvert with a converter that writes the field, or use the explicit entry point below.

One explicit entry point takes the original norm weights from the caller (the unconverted checkpoint's `input_layernorm` and `post_attention_layernorm` weights per layer), validated against the same rules as the artifact field, so an already-converted artifact can be used without reconversion. There is no silent path: an adapter with input-side modules on a rotated base loads only with `γ` from the artifact or from that entry point. Adapters with output-side modules only are unaffected and load as before.

### What could have been affected

Every load of an adapter with input-side modules on a QuaRot-rotated base applied `A · R^T` without `diag(1 + γ)`. Loading with `quarot_seed = None` resolves to the base's own seed on a rotated base, so the callers below take the same path whether or not they pass a seed.

| Path                                                                                 | Input-side modules on a rotated base                                                   | Effect                                                                                                                                                                                                            |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `eval_perplexity --random-lora-rank` with `--quarot-q4-dir`                          | yes (`q_proj`, `in_proj_qkv`, `in_proj_z`, `gate_proj`)                                | The perplexity measured an adapter other than the one generated. The adapter is random, so no quality claim rests on it, but any perplexity recorded for that combination does not describe the intended adapter. |
| `metal_decode_bench` group `forward_step/lora_rank8` (base `qwen3.5-0.8b-q4-quarot`) | yes (`q_proj`, `k_proj`, `v_proj`, `in_proj_qkv`, `in_proj_z`, `gate_proj`, `up_proj`) | Timing only. Shapes and dispatches are the same, so the throughput figure is unaffected; it never checked outputs.                                                                                                |
| `bench_lora_mixture`                                                                 | `q_proj` with `A = 0`                                                                  | Delta is zero either way; timing unaffected.                                                                                                                                                                      |
| `chat_metal --lora` on a QuaRot Q4 directory                                         | yes, for any PEFT adapter targeting them                                               | Generated text used the wrong adapter delta.                                                                                                                                                                      |
| Serving provider adapter load on a QuaRot Q4 worker                                  | yes, same as above                                                                     | Served outputs used the wrong adapter delta.                                                                                                                                                                      |
| Router admission reference path                                                      | yes: it admits input-side modules on a rotated base and loads with `None`              | Reference outputs used the wrong adapter delta.                                                                                                                                                                   |
| Multi-adapter blend load                                                             | yes, same resolution                                                                   | Same as above.                                                                                                                                                                                                    |
| Existing QuaRot LoRA tests                                                           | buffer comparison on an output-side module only                                        | Could not detect this.                                                                                                                                                                                            |

A search of the repository's documentation, scripts, workflows and crate READMEs found no recorded number from any of these paths. Numbers recorded outside the repository were not searched.

### Acceptance

1. A conversion-level test that compares the converted base plus rotated adapter against the unconverted base plus original adapter on the same input: passes for `γ = 0`, fails on the code before the fix for nonzero `γ`, passes after it.
2. The same comparison for a GDN `in_proj` module and for a `gate_proj`/`up_proj` module, so both fused norms are covered.
3. A refusal test: rotated base, adapter with an input-side module, artifact without `prefusion_norms`, returns the typed error.
4. The explicit entry point given the original norm weights produces the same adapter as a load from an artifact that carries them.
5. An end-to-end test on the Metal path that compares model outputs with the adapter loaded on a converted base against the unconverted reference, with input-side modules in the adapter.
6. A manifest round-trip test for `prefusion_norms` and refusal tests for an unknown version and a wrong-length tensor.
