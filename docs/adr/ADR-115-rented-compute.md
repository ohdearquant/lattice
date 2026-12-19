# ADR-115: Qualify one rented A100 against the CPU trainer

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune

## Context

> “we can add cuda backend as needed for pre-training, since those almost always rely on renting for time being” — project owner

The first model must prove a reusable rental path. A peak FLOP rate omits small products, replay, masks, memory traffic and host synchronization. A standalone WGPU GEMM allocates and reads back buffers. The GPU AdamW entry reports missing bindings.

## Decision

Qualify one A100 SXM 40 GB using cuBLASLt for products. Keep the Rust CPU reference mandatory and Metal for local comparisons. This is a conditional engineering choice. Only the project owner authorizes and purchases a rental. A rental is a precondition for the first training run only: the backend is built behind its feature and unit-tested without a GPU where it can be.

### Key Design Choices

**Rust boundary.** Put optional `pretrain-cuda` under `lattice-tune`, disabled by default. Isolate checked driver and Lt C bindings. No new external crate. Keep derivatives and graph ownership in Rust. To meet the Rust constraint, prototype `no_std` Rust kernels compiled separately to PTX for sm_80 with a pinned nightly and core build. Verify this toolchain before rental. If the kernels need a crate of their own, that crate needs explicit approval before it is created. This replaces the [pretraining plan](INDEX.md#pretraining-plan-labels)’s NVRTC C strings. Document the training-only CUDA and unsafe FFI exception for review before implementation. Leave inference unchanged.

Keep buffers resident. Upload IDs and masks. Use Lt for XWᵀ, GW, GᵀX, head tiles and batched QKᵀ, PV and their reverse products. Reduce shared KV gradients in fixed order. Write device kernels for masked softmax, norms and scales, RoPE, gates, residuals, tiled CE, gather and sorted scatter, clipping and AdamW. Check shape, stride, workspace, lifetimes and every launch. Fence before metrics and saves. Reject hidden CPU fallbacks.

Start with f32 pedantic compute, TF32 off, one stream, owned workspace. Save and replay each algorithm with the same cuBLAS version. Qualify BF16 operands separately under ADR-112.

**S1.** Count multiply-add as two FLOPs. Let M=L(4d²+3df), E=Vd, R=L(2d+2h)+d for head width h and N=M+E+R. Three products per matrix, a replayed head and two square attention products each with two backwards give matrix FLOPs per executed position

`X=6M+8E+12LdS=6N−6R+2E+12LdS`.

This excludes elementwise work and retains probabilities. At L=10,d=256,f=704,V=8192,h=64,S=1024, M=8,028,160 and E=2,097,152 give X=96,403,456. Processing every row costs `ceil(200000000/1023)×1024×X=19,299,595,532,107,776` FLOPs, about 96,497,978 per valid label.

**Cost test.** Prices checked 2026-12-19. Sustained rates and engineer-weeks are planning assumptions. Common CPU work 4–6 weeks and release 2–3 from the plan’s scenario. Additional ranges below are D2 estimates for binding, residency, kernels and parity. The Lt range allocates 1–2 weeks to bindings and PTX, 2–3 to kernels and 1–2 to parity. Own GEMMs add 4–7. WGPU assumes 2–3 for residency, 2–4 for shaders and 1–2 for parity. Use train hours H=FLOPs/(3.6×10¹⁵×rate), then budget ceil(4+1.25H) hours for setup and overhead. Exclude development rental, storage, transfer and tax.

| Path                      | Extra engineer-weeks | Assumed TF/s | Train h | Budget h × USD/h |
| ------------------------- | -------------------- | ------------ | ------- | ---------------- |
| CPU, DigitalOcean 32 vCPU | 0                    | .30          | 17.87   | 27×1.00 = 27.00  |
| Lambda A100, Lt           | 4–7                  | 2            | 2.68    | 8×1.99 = 15.92   |
| Same A100, own GEMMs      | 8–14                 | 2            | 2.68    | 8×1.99 = 15.92   |
| Lambda A6000, WGPU/Vulkan | 5–9                  | 1            | 5.36    | 11×1.09 = 11.99  |

The hand-written case gets no assumed speedup. The A6000 case requires a suitable exposed Vulkan adapter and reopening WGPU scope. No availability or performance is established.

### Alternatives Considered

| Alternative    | Pros                        | Cons                           | Why Not                               |
| -------------- | --------------------------- | ------------------------------ | ------------------------------------- |
| CPU alone      | Earliest correctness result | Misses rental GPU objective    | Retain as reference                   |
| Own CUDA GEMMs | Layout control              | More kernels to validate       | Require a measured bottleneck         |
| WGPU/Vulkan    | Portable, cheaper scenario  | Resident training work remains | Reconsider on checked end-to-end cost |

## Consequences

### Positive

- Reuse vendor products while testing one Rust training graph.

### Negative

- Device builds require a second toolchain and installed NVIDIA libraries.

### Risks

- At .5 TF/s the same formula needs 18 h and $35.82. A 16 h attempt would exceed budget.

### Checks

- `pretrain/flops.rs` tests `flops_per_token` as X and `train_flops` against executed positions using checked u128. A1 with S=128 gives `6×425984+8×33280+12×2×128²=3,215,360`. Test partial budgets separately.
- Proposed screening limits pending the per-path tolerances (D3). From identical state compare each kernel and a full update, including logits, gradients, moments and weights. Require finite elementwise error ≤a+b|CPU| on fixed small fixtures. Propose (a,b)=(1e−5,1e−3) f32 and (.002,.02) BF16. Over 100 free-running updates on identical batches compare CPU, GPU and GPU resumed at 50. Require every absolute paired mean NLL gap ≤.01 f32 or .05 BF16 nats/target. Require D3 itself before admission. Do not infer determinism from tolerance.
- After local S0/A1/C1 and rights clearance, time synchronized steady updates, validation, saves and a forced fresh restore. Record valid targets/s, peak bytes, transfers and fallback count. Under the plan’s 16 h scenario require ≥6,000 training targets/s, rounded up from 200,000,000×1.25/(12×3600)=5,787.04. Stop if actual remaining time or spend exceeds the authorized cap. Avoid counting measured overhead twice.

## References

- The [pretraining plan](INDEX.md#pretraining-plan-labels) D14/S1 and rental decision. [Lambda single GPU](https://lambda.com/pricing), [DigitalOcean CPU-Optimized Regular](https://www.digitalocean.com/pricing/droplets), [NVIDIA Vulkan devices](https://developer.nvidia.com/vulkan-driver).
- [Rust PTX target](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html), [A100 compute capability](https://developer.nvidia.com/cuda/gpus), [cuBLAS §§2.1.4, 3.3.5 and Lt matmul Table 1](https://docs.nvidia.com/cuda/cublas/index.html).
- At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`, `crates/compute/src/forward/gpu_gemm.rs:269–354` (dispatch), `crates/tune/src/train/gpu/optimizers.rs:35–46` (update_adamw), `crates/compute/src/forward/cpu/blas.rs:24–29` (accelerate), `AGENTS.md:32–36,381–384` (Common Rules and Design Principles).
