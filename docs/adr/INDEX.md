# Architecture Decision Records

Global ADR index for the Lattice project. Numbered sequentially, grouped by crate.

These records move to [`docs/decisions/`](../decisions/README.md) one topic at a time. A record that has moved names its
successor below and in its old file.

## lattice-inference (ADR-001 to ADR-011, ADR-040 to ADR-053)

| ADR                                            | Title                                                                                           |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| [001](ADR-001-pure-rust-transformer-engine.md) | Pure Rust Transformer Engine                                                                    |
| [002](ADR-002-simd-dispatch.md)                | SIMD Dispatch Strategy                                                                          |
| [003](ADR-003-safetensors-loading.md)          | SafeTensors Weight Loading                                                                      |
| [004](ADR-004-kv-cache.md)                     | KV Cache Design                                                                                 |
| [005](ADR-005-tokenizer-architecture.md)       | Tokenizer Architecture                                                                          |
| [006](ADR-006-speculative-decoding.md)         | Moved to [GEN0002](../decisions/GEN-generation/0002-speculative-decoding/ADR.md)                |
| [007](ADR-007-rope-positional-encoding.md)     | Rotary Positional Encoding (RoPE)                                                               |
| [008](ADR-008-lora-injection.md)               | LoRA Injection via Trait Hook                                                                   |
| [009](ADR-009-model-architectures.md)          | Model Architectures (BERT and Qwen3); clarification [090](ADR-090-shared-decoder-generation.md) |
| [010](ADR-010-attention-mechanisms.md)         | Attention Mechanisms                                                                            |
| [011](ADR-011-sampling-strategies.md)          | Sampling Strategies; moved to [GEN0001](../decisions/GEN-generation/0001-token-sampling/ADR.md) |
| [040](ADR-040-gated-attention.md)              | Gated Attention (G1 SDPA-Output)                                                                |
| [041](ADR-041-differential-attention.md)       | Differential Attention                                                                          |
| [042](ADR-042-native-sparse-attention.md)      | Native Sparse Attention                                                                         |
| [043](ADR-043-lora-serving-verification.md)    | LoRA Serving Verification                                                                       |
| [044](ADR-044-quarot-rotated-quantization.md)  | QuaRot Hadamard-Rotated Quantization                                                            |
| [045](ADR-045-quarot-lora-composition.md)      | QuaRot + LoRA Composition                                                                       |
| [046](ADR-046-structured-output.md)            | Structured Output (JSON Schema Constrained Decoding)                                            |
| [047](ADR-047-paged-kv-cache.md)               | Paged KV Cache                                                                                  |
| [048](ADR-048-continuous-batching.md)          | Continuous Batching with Disaggregated Prefill/Decode                                           |
| [049](ADR-049-vision-encoder.md)               | Vision Encoder                                                                                  |
| [050](ADR-050-rejection-sampling.md)           | Moved to [GEN0002](../decisions/GEN-generation/0002-speculative-decoding/ADR.md)                |
| [051](ADR-051-quarot-mtp-rotation.md)          | Moved to [GEN0002](../decisions/GEN-generation/0002-speculative-decoding/ADR.md)                |
| [052](ADR-052-gdn-speculative-state.md)        | Moved to [GEN0002](../decisions/GEN-generation/0002-speculative-decoding/ADR.md)                |
| [053](ADR-053-moe-metal-dispatch.md)           | MoE Metal Dispatch with Expert Coalescing                                                       |

## lattice-embed (ADR-012 to ADR-019, ADR-121)

| ADR                                               | Title                                                                              |
| ------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [012](ADR-012-simd-strategy.md)                   | Runtime SIMD Detection Strategy                                                    |
| [013](ADR-013-simd-foundation.md)                 | SIMD Foundation Layer                                                              |
| [014](ADR-014-embedding-service.md)               | Moved to [EMB0002](../decisions/EMB-embedding/0002-embedding-service/ADR.md)       |
| [015](ADR-015-embedding-cache.md)                 | Moved to [EMB0002](../decisions/EMB-embedding/0002-embedding-service/ADR.md)       |
| [016](ADR-016-model-variants.md)                  | Moved to [EMB0003](../decisions/EMB-embedding/0003-supported-models/ADR.md)        |
| [017](ADR-017-native-embedding-service.md)        | Moved to [EMB0002](../decisions/EMB-embedding/0002-embedding-service/ADR.md)       |
| [018](ADR-018-quantized-vectors.md)               | Quantized Vector Tiers                                                             |
| [019](ADR-019-backfill-pipeline.md)               | Moved to [EMB0007](../decisions/EMB-embedding/0007-moving-to-another-model/ADR.md) |
| [121](ADR-121-ordered-embedding-normalization.md) | Moved to [EMB0004](../decisions/EMB-embedding/0004-name-of-a-vector-space/ADR.md)  |

## lattice-fann (ADR-020 to ADR-026)

| ADR                                     | Title                     |
| --------------------------------------- | ------------------------- |
| [020](ADR-020-neural-net-primitives.md) | Neural Network Primitives |
| [021](ADR-021-zero-alloc.md)            | Zero-Allocation Inference |
| [022](ADR-022-gradient-guards.md)       | Gradient Guard Strategy   |
| [023](ADR-023-activation-functions.md)  | Activation Functions      |
| [024](ADR-024-network-builder.md)       | Network Builder Pattern   |
| [025](ADR-025-gpu-backend.md)           | GPU Backend               |
| [026](ADR-026-training-loop.md)         | Training Loop             |

## lattice-tune (ADR-027 to ADR-034, ADR-054, ADR-056 to ADR-057, ADR-120)

| ADR                                          | Title                                 |
| -------------------------------------------- | ------------------------------------- |
| [027](ADR-027-finetuning-pipeline.md)        | Fine-Tuning Pipeline                  |
| [028](ADR-028-teacher-providers.md)          | Multi-Provider Teacher Strategy       |
| [029](ADR-029-model-registry.md)             | Model Registry with Lineage           |
| [030](ADR-030-knowledge-distillation.md)     | Knowledge Distillation Pipeline       |
| [031](ADR-031-lora-adapter-management.md)    | LoRA Adapter Management               |
| [032](ADR-032-training-callbacks.md)         | Training Callbacks                    |
| [033](ADR-033-jit-adaptation.md)             | JIT Adaptation                        |
| [034](ADR-034-dataset-pipeline.md)           | Dataset Pipeline                      |
| [054](ADR-054-rolora-rotation-aware-lora.md) | Rotation-Aware LoRA Training (RoLoRA) |
| [056](ADR-056-lora-tuning-pipeline.md)       | LoRA Tuning Pipeline                  |
| [057](ADR-057-lora-consumer-api.md)          | LoRA Full-Lifecycle Consumer API      |
| [120](ADR-120-checked-fann-edit.md)          | A checked edit to one FANN weight     |

## lattice-transport (ADR-035 to ADR-039, ADR-055)

| ADR                                      | Title                               |
| ---------------------------------------- | ----------------------------------- |
| [035](ADR-035-sinkhorn-solver.md)        | Sinkhorn-Knopp Balanced OT Solver   |
| [036](ADR-036-log-domain-stability.md)   | Log-Domain Numerical Stability      |
| [037](ADR-037-cost-matrices.md)          | Cost Matrix Abstractions            |
| [038](ADR-038-barycenters.md)            | Wasserstein Barycenters             |
| [039](ADR-039-divergence-measures.md)    | Sinkhorn Divergence                 |
| [055](ADR-055-online-drift-detection.md) | Online Distribution Drift Detection |

## workspace / CI (ADR-058)

| ADR                                      | Title                                     |
| ---------------------------------------- | ----------------------------------------- |
| [058](ADR-058-cpu-perf-regression-ci.md) | CPU Performance Regression Tracking in CI |

## architecture / research (ADR-059 onward)

| ADR                                                           | Title                                                                                                        | Status                | Depends on                                                                     |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | --------------------- | ------------------------------------------------------------------------------ |
| [059](ADR-059-composable-layer-architecture.md)               | Composable Layer Architecture                                                                                | Proposed              | ADR-010                                                                        |
| [060](ADR-060-pruning-toolbox.md)                             | Pruning Toolbox                                                                                              | Proposed              | ADR-044, ADR-059, ADR-061 Phase 1                                              |
| [061](ADR-061-inference-metrics-infrastructure.md)            | Inference Metrics & Experiment Runner                                                                        | Proposed              | ADR-059                                                                        |
| [062](ADR-062-metal-fa2-prefill.md)                           | Metal FA2 Prefill + KV Cache Quantization                                                                    | Proposed              | ADR-047                                                                        |
| [063](ADR-063-serving-architecture.md)                        | Serving Architecture — CLI, HTTP, API Compat                                                                 | Proposed              | ADR-048, ADR-046, ADR-047                                                      |
| [064](ADR-064-ci-gate-taxonomy.md)                            | CI Gate Taxonomy and Promotion Policy                                                                        | Proposed              | ADR-058, ADR-063                                                               |
| [065](ADR-065-feature-promotion-gates.md)                     | Feature promotion gates: merge measured primitives, not ideas                                                | Proposed              | ADR-064                                                                        |
| [066](ADR-066-output-correctness-gate-architecture.md)        | Output-correctness gate architecture                                                                         | Accepted              | ADR-064, ADR-065, ADR-063                                                      |
| [067](ADR-067-gpu-decode-perf-regression-gates.md)            | GPU/Decode Performance Regression Gate System (Self-Hosted M2 Max)                                           | Proposed              | ADR-058, 061, 064                                                              |
| [068](ADR-068-grammar-wire-contract.md)                       | Pluggable Custom-Grammar Wire Contract for the OpenAI-Compatible Serving Surface                             | Proposed              | ADR-046, 063                                                                   |
| [069](ADR-069-vision-encoder-qwen35-recalibration.md)         | Vision Encoder Recalibration for Qwen3.5-0.8B                                                                | Proposed              | none                                                                           |
| [070](ADR-070-cpu-embedding-batched-encode.md)                | Moved to [EMB0005](../decisions/EMB-embedding/0005-speed-on-the-processor/ADR.md)                            | Moved                 | Shipped without padding                                                        |
| [071](ADR-071-gdn-state-object-priority.md)                   | GDN Recurrent State as a First-Class Serveable Object — Priority and Scope                                   | Proposed              | none                                                                           |
| [072](ADR-072-weight-quantization-priority.md)                | Weight Quantization Priority (Metal)                                                                         | Accepted (2026-07-14) | ADR-044, 051                                                                   |
| [073](ADR-073-kv-cache-quantization-priority.md)              | KV-Cache Quantization Priority (Metal)                                                                       | Proposed              | ADR-048, 062, 072                                                              |
| [074](ADR-074-mtp-speculative-decoding-priority.md)           | Moved to [GEN0002](../decisions/GEN-generation/0002-speculative-decoding/ADR.md)                             | Moved                 | ADR-006, 050, 051, 073; related [090](ADR-090-shared-decoder-generation.md)    |
| [075](ADR-075-moe-expert-offload-priority.md)                 | MoE Expert-Offload Priority (Metal)                                                                          | Proposed              | ADR-053, 072, 073, 074                                                         |
| [076](ADR-076-adaptive-reasoning-priority.md)                 | Adaptive Reasoning-Budget Priority (Metal + CPU)                                                             | Proposed              | ADR-073, 074                                                                   |
| [077](ADR-077-pruning-distill-priority.md)                    | Pruning + Distillation Priority (Metal + CPU)                                                                | Proposed              | ADR-060, 073, 076                                                              |
| [078](ADR-078-multimodal-serving-deferral-priority.md)        | Multimodal / Vision Serving Priority (Deferral)                                                              | Superseded            | ADR-049, 069, 071                                                              |
| [079](ADR-079-adaptive-micro-lora-brain.md)                   | Adaptive Micro-LoRA Brain — Composed Train→Govern→Compose→Route→Consume Loop                                 | Proposed              | ADR-008/031/043/045/054/056/057                                                |
| [080](ADR-080-consolidation-duplicated-contracts.md)          | Consolidation of Duplicated Numeric-Contract Helpers (Softmax, HTTP Serving, Decode Policy, GEMM Validation) | Accepted              | ADR-058, ADR-064, ADR-066; related [090](ADR-090-shared-decoder-generation.md) |
| [081](ADR-081-prefill-gemm-optimization-priority.md)          | Prefill GEMM Optimization Priority (Metal)                                                                   | Proposed              | none                                                                           |
| [082](ADR-082-gemma4-e2b-support.md)                          | Gemma 4 E2B Support — Staged Multimodal Ladder (Vision + Audio)                                              | Accepted              | ADR-069; related [090](ADR-090-shared-decoder-generation.md)                   |
| [083](ADR-083-backward-simd-dispatch.md)                      | Backward SIMD Dispatch Contract                                                                              | Accepted              | ADR-002, ADR-058                                                               |
| [084](ADR-084-fallible-inference-validation-helpers.md)       | Fallible Validation for Unstable Inference Helpers                                                           | Accepted              | ADR-046                                                                        |
| [085](ADR-085-explicit-quantization-simd.md)                  | Explicit Quantization SIMD Dispatch                                                                          | Accepted              | ADR-058                                                                        |
| [086](ADR-086-retire-legacy-qwen-decode-api.md)               | Retire the Legacy Generic Qwen Decode API                                                                    | Accepted              | ADR-080                                                                        |
| [087](ADR-087-bench-compare-gate-calibration-and-coverage.md) | Bench-compare Gate Calibration, Coverage, and Admissible Structural Proof                                    | Accepted              | ADR-058, ADR-064                                                               |
| [088](ADR-088-sealed-native-embedding-attestation.md)         | Moved to [EMB0004](../decisions/EMB-embedding/0004-name-of-a-vector-space/ADR.md)                            | Moved                 | Withdrawn on 2026-10-27, told in appendix 01                                   |
| [089](ADR-089-paddleocr-vl-cpu-reference-gated-by-goldens.md) | PaddleOCR-VL: CPU reference forward per slice, each gated by HF goldens, before any accelerated path         | Proposed              |                                                                                |
| [090](ADR-090-shared-decoder-generation.md)                   | Shared decoder generation with model-owned execution sessions                                                | Accepted              | Clarifies 009; inherits 080/082; legacy batch-verifier disposition             |
| [091](ADR-091-learned-mixture-weights.md)                     | Learned mixture weights over a resident LoRA pool                                                            | Accepted (2026-09-17) | ADR-079                                                                        |
| [092](ADR-092-model-owned-decoder-execution.md)               | Model-owned decoder execution and a neutral serving boundary                                                 | Accepted (2026-09-17) | ADR-009, ADR-080, ADR-082, ADR-086, ADR-090                                    |
| [093](ADR-093-per-request-mixture-routing.md)                 | Mixture routing is decided per request, and a weight change does not rebuild the adapter                     | Accepted (2026-09-21) | ADR-091                                                                        |
| [094](ADR-094-where-the-routing-code-lives.md)                | Where the routing code lives, and what feeds it                                                              | Accepted (2026-09-21) | ADR-091, ADR-093                                                               |
| [095](ADR-095-the-learning-surface.md)                        | The learning surface — feedback endpoint, router state, and what the API reports                             | Accepted (2026-09-21) | ADR-091, ADR-093, ADR-094                                                      |
| [096](ADR-096-producing-a-router-artifact.md)                 | Producing a router artifact — schema lineage, bootstrap, the learned action, and admission                   | Accepted (2026-09-21) | ADR-091 (proposes an amendment to decision 1), ADR-093, ADR-094, ADR-095       |
| [097](ADR-097-option-letter-scoring.md)                       | Option-letter scoring: one prefill, logits read at the option letters                                        | Proposed (2026-10-05) | none                                                                           |
| [098](ADR-098-decision-readout.md)                            | A multi-slot decision read-out and a `/v1/systemone` endpoint                                                | Accepted (2026-11-25) | Extends ADR-097                                                                |
| [099](ADR-099-linux-cpu-embedding-gemm-threading-budget.md)   | Moved to [EMB0005](../decisions/EMB-embedding/0005-speed-on-the-processor/ADR.md)                            | Moved                 | Its budget for the whole process was never built                               |
| [100](ADR-100-foreign-quantized-checkpoints.md)               | Loading foreign quantized checkpoints without a foreign runtime                                              | Proposed (2026-10-14) | ADR-072                                                                        |
| [101](ADR-101-time-series-forecasting.md)                     | Time-series forecasting (historical inference module; now lattice-forecast)                                  | Proposed (2026-10-15) | ADR-003, ADR-096                                                               |
| [102](ADR-102-metal-execution-reorganisation.md)              | Reorganising Metal execution around shared mechanisms and typed model sessions                               | Proposed (2026-10-16) | Extends ADR-090; ADR-074, ADR-087                                              |
| [103](ADR-103-inference-crate-decomposition.md)               | Splitting lattice-inference into focused crates behind a facade                                              | Accepted (2026-10-19) | ADR-102                                                                        |
| [104](ADR-104-embedding-vector-space-identity.md)             | Moved to [EMB0004](../decisions/EMB-embedding/0004-name-of-a-vector-space/ADR.md)                            | Moved                 | ADR-003, ADR-005, ADR-103                                                      |
| [105](ADR-105-lattice-lora.md)                                | lattice-lora, One Home for Adapter Format and Execution Contracts                                            | Proposed              | ADR-008, ADR-031, ADR-045, ADR-057, ADR-091, ADR-102, ADR-103                  |
| [106](ADR-106-inkling2-loop-model.md)                         | Running Inkling 2 Mini, a looped mixture-of-experts text model, on the CPU                                   | Proposed (2026-11-23) | ADR-092, ADR-100, ADR-103                                                      |
| [107](ADR-107-cpu-bf16-weight-store.md)                       | An opt-in bf16 weight store for the Qwen3.5 CPU path                                                         | Proposed (2026-11-26) | ADR-098                                                                        |
| [118](ADR-118-prompt-fork-checkpoints.md)                     | Owned prompt checkpoints for repeated requests over one document                                             | Proposed (2026-12-20) | ADR-047, ADR-062, ADR-071, ADR-073, ADR-102                                    |
| [122](ADR-122-mapped-bf16-weights.md)                         | Read-only BF16 weights for dense CPU inference                                                               | Proposed (2026-12-23) | ADR-107                                                                        |
| [123](ADR-123-qwen4-moe-metal.md)                             | Running Qwen4-35B-A3B on Metal                                                                               | Proposed (2026-12-26) | ADR-053, ADR-072, ADR-073, ADR-075, ADR-081, ADR-103                           |
| [124](ADR-124-shared-metal-parts.md)                          | Shared Metal parts for five model families                                                                   | Proposed (2026-12-26) | ADR-052, ADR-053, ADR-081, ADR-102, ADR-103, ADR-106, ADR-123                  |
| [125](ADR-125-nemotron-h-metal.md)                            | Running Nemotron-Labs-Cascade-3-30B-A3B on Metal                                                             | Proposed (2026-12-26) | ADR-052, ADR-103, ADR-118, ADR-124                                             |
| [126](ADR-126-muse-glimmer-metal.md)                          | Running Muse-Glimmer-1.5-30B on Metal                                                                        | Proposed (2026-12-26) | ADR-081, ADR-103, ADR-124                                                      |
| [127](ADR-127-q8-projections-for-bert-encoders.md)            | Moved to [EMB0006](../decisions/EMB-embedding/0006-products-in-8-bits/ADR.md)                                | Moved                 | Steps 1 and 2 are in the code, hidden until the speed is measured              |

### Model families on Metal

The parts these families share are decided in ADR-124. The order is the order of work.

| Order | Family                          | Record        | Metal state                    |
| ----- | ------------------------------- | ------------- | ------------------------------ |
| 1     | Qwen4-35B-A3B                   | ADR-123       | in progress                    |
| 2     | Inkling-2-Mini                  | ADR-106       | in progress                    |
| 3     | Nemotron-Labs-Cascade-3-30B-A3B | ADR-125       | in progress                    |
| 4     | Muse-Glimmer-1.5-30B            | ADR-126       | planned                        |
| 5     | DeepSeek-V4.1-Flash             | to be written | planned; needs experts on disk |

## pretraining (ADR-108 to ADR-117)

These ADRs cover pretraining only. Post-training and RL infrastructure are separate, later ADR sets.

| ADR                                  | Title                                                     | Status                | Relates to                |
| ------------------------------------ | --------------------------------------------------------- | --------------------- | ------------------------- |
| [108](ADR-108-corpus-rights.md)      | Rights review for the English prose corpus                | Proposed (2026-12-19) |                           |
| [109](ADR-109-token-shards.md)       | Versioned token shards and a checked memory-mapped reader | Proposed (2026-12-19) | ADR-108, ADR-117          |
| [110](ADR-110-packed-sampling.md)    | Packed windows, deterministic order and resume            | Proposed (2026-12-19) | ADR-109                   |
| [111](ADR-111-preprocessing.md)      | Reproducible preprocessing from reviewed text to IDs      | Proposed (2026-12-19) | ADR-108, ADR-109, ADR-117 |
| [112](ADR-112-pretraining-loop.md)   | One token mean per pretraining update                     | Proposed (2026-12-19) | ADR-110                   |
| [113](ADR-113-adamw-schedule.md)     | Clipped AdamW and a step-indexed warmup cosine            | Proposed (2026-12-19) | ADR-112                   |
| [114](ADR-114-checkpoint-resume.md)  | Restart from one committed checkpoint generation          | Proposed (2026-12-19) | ADR-110, ADR-113          |
| [115](ADR-115-rented-compute.md)     | Qualify one rented A100 against the CPU trainer           | Proposed (2026-12-19) | ADR-112, ADR-114          |
| [116](ADR-116-heldout-evaluation.md) | Held-out evaluation and the first model's stopping rule   | Proposed (2026-12-19) | ADR-110, ADR-111, ADR-117 |
| [117](ADR-117-byte-bpe.md)           | Deterministic byte BPE for the first decoder              | Proposed (2026-12-19) | ADR-005                   |

### Pretraining plan labels

ADR-108 to ADR-117 and the documents under [`docs/pretraining/`](../pretraining/) name the parts of the pretraining plan by these labels.

| Label  | Meaning                                                                                                                                                                                                    | Decided in                                           |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| §2a    | The first model: ten full-attention Qwen3.5 blocks, width 256, SwiGLU 704, four query and two key-value heads of width 64, a tied 8,192-row byte BPE table and context 1,024, 10,131,968 parameters in all | ADR-112                                              |
| D1     | The data path: corpus review, shards, sampler and preprocessing                                                                                                                                            | ADR-108 to ADR-111                                   |
| D2     | The trainer: update loop, optimizer, checkpoint, rented compute and evaluation                                                                                                                             | ADR-112 to ADR-116                                   |
| T, T1  | The tokenizer, and its first implementation unit (fit, serialize and verify)                                                                                                                               | ADR-117, [T1](../pretraining/T1-byte-bpe-trainer.md) |
| D3     | Numerical tolerances for each execution path                                                                                                                                                               | ADR-115 (proposed screening limits)                  |
| D6     | The corpus of the first run                                                                                                                                                                                | ADR-108, ADR-109                                     |
| D7     | The tokenizer of the first run                                                                                                                                                                             | ADR-117                                              |
| D8     | What a resume promises on a GPU                                                                                                                                                                            | ADR-114                                              |
| D11    | Fixed reduction order                                                                                                                                                                                      | ADR-112                                              |
| D12    | Which positions a window serves and scores                                                                                                                                                                 | ADR-110                                              |
| D14    | The rented-compute backend                                                                                                                                                                                 | ADR-115                                              |
| D15    | The loss reduction: one token mean per update                                                                                                                                                              | ADR-112                                              |
| K1     | The corpus format and its reader                                                                                                                                                                           | ADR-109, ADR-110                                     |
| I1     | Weight initialization                                                                                                                                                                                      | ADR-112                                              |
| B1, B4 | Sequence linear backward, and chunked cross-entropy                                                                                                                                                        | ADR-112                                              |
| G1     | The gradient accumulator                                                                                                                                                                                   | ADR-112                                              |
| A1     | A two-block, 460,032-parameter whole-model check                                                                                                                                                           | ADR-112                                              |
| O1, O2 | AdamW, and the learning-rate schedule                                                                                                                                                                      | ADR-113                                              |
| C1     | The checkpoint                                                                                                                                                                                             | ADR-114                                              |
| E1v    | Held-out evaluation                                                                                                                                                                                        | ADR-116                                              |
| S0     | Loading and decoding a checkpoint at the first model's shape, checked against the trainer's logits                                                                                                         | ADR-116                                              |
| S1     | The FLOP model                                                                                                                                                                                             | ADR-115                                              |

## informational

| ADR                             | Title                            | Status        |
| ------------------------------- | -------------------------------- | ------------- |
| [AUDIT](ADR-ALIGNMENT-AUDIT.md) | ADR Alignment Audit (2026-06-30) | Informational |
