# ADR-112: One token mean per pretraining update

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune, lattice-backward

## Context

Requirement: pretraining, post-training and RL infrastructure in lattice. This ADR covers the pretraining part only; post-training and RL are separate, later ADR sets.

The LoRA loop updates one sample at a time. Its attention backward omits base-weight gradients. Scratch training needs all weights at one version across uneven batches.

## Decision

Build a Rust pretraining path in `lattice-tune` over CPU f32 derivatives in `lattice-backward`. Keep LoRA’s per-example gradient scaling as explicit legacy mode. Label its sample log `example NLL sum`.

### Key Design Choices

**Shape and I1.** Use the [pretraining plan](INDEX.md#pretraining-plan-labels) §2a. Ten full-attention Qwen3.5 blocks, interval 1, width 256, SwiGLU 704, four Q and two KV heads of width 64, gated Q, shared Q/K scales per head dimension, no biases, tied byte BPE and context 1,024. Q plus gate, K, V and O have 512+128+128+256 output rows. Count one table and all scales.

`8192×256 + 10×(4×256² + 3×256×704 + 2×256 + 2×64) + 256 = 10,131,968`.

Propose the preset’s ε=1e−6, θ=10⁷ and rotary fraction ¼ (16 of 64). In `pretrain/init.rs`, `init_tensor(name,seed,len,std)` draws normals once per physical matrix. Propose σ=.02, divided by √(2L) for O and down projections. Seed SplitMix64 from the first LE u64 of SHA-256 over `I1v1`, LE u64 seed and canonical UTF-8 name. Draw i uses the [SplitMix64 mixer](https://prng.di.unimi.it/splitmix.c) on seed_key+(i+1)×0x9e3779b97f4a7c15 modulo 2⁶⁴. For pair j use draws 2j and 2j+1, map high 52 bits x to (x+½)/2⁵² and apply the f64 Box–Muller transform, cosine then sine, cast to f32. Pin the math build and stream version. Reject duplicate stream keys. `init_norm(len,identity)` fills 0 for 1+γ, 1 for direct scales.

**One step.**

1. Take up to 16 ordered ADR-110 windows (proposed). Shift IDs left for labels, put ignored 0 last. For n windows consumed since run start, score the next window’s first min(S−1,max(0,budget−n(S−1))) rows. Assign quotas before worker dispatch. For S=4 and budget 7 the quotas are [3,3,1] across all workers. Count both sides of EOT (ID 2). Causal attention crosses EOT, positions reset per window.
2. Gather embeddings. In each block apply pre-norm, interleaved Q/gate and K,V projections, Q/K norms, partial RoPE, causal grouped attention, sigmoid gate, O and residual. Then pre-norm, SwiGLU, down and residual. Apply final norm and tied head.
3. B4 `chunked_cross_entropy(h,w,targets,mask,chunk)` computes global row log-sum-exp across vocabulary tiles. Replay tiles for p−one_hot, zero masked rows. Return summed NLL, dH and dW without a full positions×vocabulary buffer. Cap all live logits and dlogits together. A proposed two-buffer tile of 1,024 rows × 256 columns × 4 bytes each uses 2,097,152 bytes. Test peak live bytes and reject oversized allocations before launch. Reverse the blocks, adding residual branches and shared KV contributions. B1 `linear_backward_seq(x,w,g,t,d_in,d_out)` returns GW and GᵀX. Add head and lookup gradients to one table.
4. G1 `GradAccumulator.add(raw_grad,valid_u64)` and a parallel loss sum feed `finish()`. Divide each total once by the step’s checked valid count. Skip empty contributions. Reject zero valid count or nonfinite state. A zero gradient is valid. Clip, stage ADR-113, then commit weights, moments, clocks, RNG and cursor together. Failure replays the same IDs.

**D11.** Use one window per logical position chunk and fixed index tiles for other sums. Sum sequentially within chunks, then fold partials in index order. Preserve individual partials across microbatch boundaries. Sort scatter by (ID, ordinal, position). Pin strict GEMM and reduction order independently of worker count. Keep residuals, log-sum-exp, softmax, norm and other training reductions, gradients, masters and moments f32. Allow BF16 GEMM inputs only after ADR-115, accumulating in f32.

**Amendment 1 (2026-12-21). Global gradient clipping.** The one exception to the f32 reduction rule is the global gradient norm in [ADR-113](ADR-113-adamw-schedule.md). A finite f32 gradient can overflow when squared in f32. After token averaging and before the moment update, visit each physical scalar once in ascending flat offset order (tensor names in byte order, tied weights once). Convert each f32 gradient to f64, square it, and add the product to one f64 sum starting at zero. Use separate multiply and add operations in that order, with no partial sums or reassociation. Return the f64 square root r before clipping. Reject a nonfinite gradient, norm or limit, or a nonpositive limit C, before changing the plane.

If r > C, form f64(C)/r once in f64. Multiply each widened gradient by this scale in f64 and round once to f32. Otherwise leave the plane unchanged. This exception leaves model normalization, gradients in storage, masters and moments in f32.

For the f32 plane [1, 3] and C = 1, require pre-clip norm bits `0x40094c583ada5b53` (f64) and clipped bits `[0x3ea1e89b, 0x3f72dce9]` (f32). Rounding the norm and scale to f32 before multiplication gives `0x3f72dce8` for the second scalar and must fail the check. For two copies of `f32::MAX` and C = 1, require norm bits `0x47f6a09e4fde9d66` and clipped bits `0x3f3504f3` for each scalar.

### Alternatives Considered

| Alternative       | Pros           | Cons                       | Why Not             |
| ----------------- | -------------- | -------------------------- | ------------------- |
| Mean of means     | Simple         | Weights short samples more | Can reverse descent |
| Update per window | Less buffering | Changes parameter version  | Breaks accumulation |

## Consequences

### Positive

- The same derivatives qualify CPU and accelerated paths.

### Negative

- Fixed folds constrain parallelism. Head replay adds a product.

### Risks

- A forward and backward can share the same error. Compare per-position logits with independent inference.

### Checks

- Every backward ships an independent f64 scalar central difference for inputs and weights, including norms, gates and ties. Proposed small fixtures use h=1e−5 in f64 and absolute error ≤1e−5+1e−3×|reference|. Check replaced outputs too. Compare B1 dX to t `linear_vjp` calls. For B4 compact valid rows, call `cross_entropy_backward` with start 0 and compare after dividing the new dlogits by count in the test only. Check dH/dW, arbitrary holes, extreme logits and chunks 1, nondivisor and V on a tiny fixture within the cap.
- G1 must give (1−3/2)/4=−⅛ versus (1−½)/2=¼, and [1] with [−½,−½,0] gives zero. Require identical bits for identical chunk folds. For regrouped B1 dot sums bound the difference by `2mu/(1−mu) Σ|gᵢxᵢ|`, u=2⁻²⁴, m the maximum rounded operations per path, mu<1. Each path’s relative factors accumulate to at most mu/(1−mu), then apply the triangle inequality. Assume normal-range round-to-nearest arithmetic.
- I1 seed 7, n=65,536 (proposed). Require identical bytes on rerun, distinct name streams, exact scales, |mean|≤4σ/√n and |sample variance/σ²−1|≤4√(2/(n−1)). A1 composes every backward operation of the shape on `260×128+2×(4×128²+3×128×384+2×128+2×32)+128=460,032` parameters. Check whole-model directional differences plus coordinates per tensor. Propose repeating IDs 4 through 131, seed 7, constant LR .001, zero decay, ADR-113 remaining settings. Require mean NLL <0.1 within 500 updates.

## References

- The [pretraining plan](INDEX.md#pretraining-plan-labels) D11, D15, I1/B1/B4/G1/A1, local qualification. Unspecified thresholds and algorithms are D2 proposals.
- At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`, `crates/arch/src/qwen35_config.rs:1227–1244,2539–2549` (qwen35_0_8b, compute_layer_types), `crates/backward/src/attention_gqa.rs:43–67,479–486,507–528` (AttnGrads, gqa_forward_with_cache), `crates/models/qwen35/src/model/qwen35/norm.rs:6–20` (qwen35_rms_norm).
- Same pin, `crates/backward/src/ops.rs:44–84,101–108` (cross_entropy_backward, linear_vjp), `crates/tune/src/lora/train_core.rs:925,945–954,1065` (nll_and_grads), `crates/tune/src/train_support/full_driver.rs:1614–1632,1657–1659` (run).
