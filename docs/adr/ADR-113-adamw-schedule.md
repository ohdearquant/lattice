# ADR-113: Clipped AdamW and a step-indexed warmup cosine

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune

## Context

Requirement: pretraining infrastructure in Rust inside lattice, built before any training run.

The LoRA optimizer corrects bias per key. Scratch training can share a clock only while every physical tensor participates in every committed update.

## Decision

Implement O1 in `pretrain/adamw.rs` and O2 in `pretrain/schedule.rs`. Use the ADR-112 mean gradient. Optimize the tied table once.

### Key Design Choices

`FlatAdamW { params, m, v, step }` holds f32 planes in canonical tensor-name byte order. Zero moments and completed-step u64 initially. Bind names, shapes, offsets and decay groups to ADR-114. Reject missing gradients. An explicit zero participates. Keep per-key clocks for sparse or frozen-key runs outside this mode.

`clip_grad_norm` follows [ADR-112 D11, Amendment 1](ADR-112-pretraining-loop.md). Compute r=√Σg² in f64 once over the token-averaged gradient in ascending flat offset order, counting each tied parameter once. Require a finite f32 limit C>0. If r>C, form C/r in f64, multiply each widened gradient by this scale and round once to f32. Reject nonfinite inputs or intermediates before modifying the gradient. Clip before moments and keep decay outside them.

For `step(grads, lr, betas, eps, wd)`, t=step+1. In f32 compute

- m ← β₁m+(1−β₁)g and v ← β₂v+(1−β₂)g².
- m̂=m/(1−β₁ᵗ), v̂=v/(1−β₂ᵗ). Match the reference’s multiplication order and integer powers. Reject t beyond i32 range.
- θ ← θ−lr·wd·θ, then θ ← θ−lr·m̂/(√v̂+ε). Stage and validate all planes before commit.

Proposed starting values are β=(.9,.95), ε=1e−8, C=1, wd=.1 on matrices including the table and 0 on scales. Validate finite inputs, 0≤β<1, ε>0, wd≥0.

`lr_at(t,W,U,P,F)` uses the upcoming update. Require 1≤W<U, 1≤t≤U and finite P≥F≥0. Use f64 then cast once to f32.

- Through W use P·t/W.
- Afterwards use F+(P−F)(1+cos(π(t−W)/(U−W)))/2. Return exact endpoints P and F.

Propose P=.0003, F=.00003 and W=ceil(.02U). With 16 windows, 16×1023=16,368 labels. 200,000,000=12,218×16,368+15,776 gives U=12,219 and W=245. Freeze U across restarts. An aborted attempt consumes no schedule entry.

### Alternatives Considered

| Alternative         | Pros            | Cons                     | Why Not              |
| ------------------- | --------------- | ------------------------ | -------------------- |
| Coupled L2          | Single gradient | Decay changes moments    | Different update     |
| Clip per microbatch | Local bound     | Nonlinear before summing | Changes cancellation |

## Consequences

### Positive

- A single committed count reconstructs the learning rate and both bias corrections.

### Negative

- Masters, moments and gradient occupy 4×4×10,131,968=162,111,488 bytes before staging or activations.

### Risks

- Skipping one key silently invalidates a shared clock. Reject partial coverage before mutation.

### Checks

- Compare a full step bitwise with `AdamState::step` using `decoupled=true` per key. With θ=2, g=2 after clipping, β=(½,¾), ε=2, lr=⅛ and wd=¼, get m=1, v=1, θ=2−1/16−1/16=1.875. Repeat for m=1.5, v=1.75, θ=1.75390625.
- Clip [3,4] at 2.5 to [1.5,2]. Zero stays zero. Opposite raw sums cancel before clipping. Inject NaN and verify unchanged state. Round-trip `to_bytes/from_bytes` with bound masters.
- W=2, U=6, P=1, F=¼ gives rates ½, 1, ⅝, ¼ at t=1,2,4,6. Compare nearest f32, monotonic segments, invalid inputs and the first resumed rate.

## References

- The [pretraining plan](INDEX.md#pretraining-plan-labels) O1/O2. At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`, `crates/tune/src/lora/optimizer.rs:14–24,75–109,120–130` (AdamState, step, to_bytes).
- [Loshchilov and Hutter, arXiv:1711.05101](https://arxiv.org/pdf/1711.05101#page=3), Algorithm 2, lines 6–12, separates decay from the moment update. The lr×wd convention follows the pinned code. Schedule and hyperparameters are local proposals.
