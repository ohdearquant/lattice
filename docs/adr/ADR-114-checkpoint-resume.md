# ADR-114: Restart from one committed checkpoint generation

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune

## Context

> “I would like us to have the pre-training infrastructure though. I kind of want everything we need in order to build that in future.” — project owner

A saved model can serve while its next training update is irreproducible. The existing adapter state binds data, configuration and adapter bytes. Full training also requires the exact sampler position and numerical execution plan.

## Decision

C1 `pretrain/checkpoint.rs` exposes `save_checkpoint` and `load_checkpoint` at complete update boundaries only. Advance no durable cursor ahead of its weights. A crash discards prefetch and unfinished accumulation.

### Key Design Choices

**Generation v1.** Publish an immutable directory. Use existing tune support for safetensors, SHA-256 and optional JSON. Integers in binary files are little-endian. In JSON encode counters as decimal strings and f32 settings as eight hex digits of their u32 bits.

| Member                          | Required contents                                                                                                        |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `model.safetensors`             | Named row-major F32 masters, one physical copy per tensor. Tied head uses the embedding.                                 |
| `config.json`, `tokenizer.json` | Exact serving bytes including model shape and tokenizer policy via the bound manifest.                                   |
| `adam.bin`                      | ASCII `LTADAM01`, u64 completed updates, u64 scalar count N, 32-byte layout SHA-256, N f32 m then N f32 v. Length 56+8N. |
| `manifest.json`                 | Schema, generation, file sizes and SHA-256 for the other members, tensor layout, run and continuation fields below.      |
| `CURRENT` in parent             | Generation basename and manifest SHA-256 separated by one space, then LF.                                                |

Hash the exact stored UTF-8 layout array bytes, ordered by name, with shape, offset, dtype, aliases and decay group. Stream O1’s moment encoding. `from_bytes` reattaches validated masters. No duplicate weights, gradients, half copies, device pointers or worker queues.

Bind the following in the manifest.

- Source revision, build, CPU features, math mode, fixed chunk plan, model and precision, initialization version and seed, every RNG stream’s algorithm, key, next counter and any cached variate.
- ADR-110 sampler version, split, manifest and tokenizer hashes, seed, S, epoch, next global permutation ordinal, committed valid count and budget. Include window grouping, masks, controls, validation plan, best score and checkpoint pointer.
- Completed t, next t+1, β, ε, decay, clip, W/U/P/F. GPU runs also bind device and SM count, driver, toolkit, library versions, kernel digest, stream policy and per-GEMM shape, strides, dtype, algorithm and workspace.

**Publication.** Fence device work. Stream to a fresh sibling directory, sync files and directory, reopen and validate, rename to its final name and sync the parent. Sync a temporary pointer, atomically replace `CURRENT` and sync the parent again. Require a filesystem supporting these semantics. Retain the previous and best generations. Copy verified generations off the rental before teardown.

**Restore.** Verify all lengths, hashes, schema, exact key set, shapes, ties, finite values, counters, expected run identity and compatible execution plan before replacing live state. Reject truncation, trailing bytes, duplicate keys and overflow. For a single pass let M be available windows, G the group size, B the valid budget and n=epoch×M+next_ordinal. Require 0≤t≤U=ceil(B/(G(S−1))), n=min(Gt,ceil(B/(S−1)))≤M and committed_valid=min(B,(S−1)n). For multi-epoch fixtures replay the recorded short-group flush policy. Reconstruct the permutation and mirrors. A changed backend may import the portable state as a new run with recorded lineage. Refuse incompatible exact replay.

### Alternatives Considered

| Alternative    | Pros                     | Cons                    | Why Not                   |
| -------------- | ------------------------ | ----------------------- | ------------------------- |
| Weights alone  | Small                    | Resets moments and data | Changes trajectory        |
| In-place files | Lower temporary disk use | Torn generations        | Cursor can outrun weights |

## Consequences

### Positive

- Serving consumes model, config and tokenizer independently of optimizer state.

### Negative

- Retaining generations costs disk space and synchronization time.

### Risks

- Identical checkpoint bytes cannot ensure a deterministic GPU reduction.
- The hashes detect corruption, truncation and a mismatched run, not deliberate modification: whoever can rewrite checkpoint storage can rewrite the manifest and `CURRENT` too. A checkpoint is restored only from storage the run controls. Restoring from storage another party can write needs a signature or MAC checked against a key kept outside that storage, which this ADR does not provide.

### Checks

- Compare saved and restored master, moment, clock, sampler and RNG bits on every backend. Inject crashes at each sync and rename, corrupt each member and substitute a valid foreign tokenizer. Rehash a fixture with ordinal and valid count reduced consistently but unchanged t. Reject it before mutation. After interrupted publication observe one complete generation or an explicit error.
- Strict CPU, same binary, host, FP mode and kernels. Use A1, S=128, G=16, k=W=3 and B=95×127+1=12,066, so window 96 contributes one label. Run 2k continuously and k, save, fresh process, k with identical U=2k. Cross `RAYON_NUM_THREADS` 1 and 4 in both directions. Compare every subsequent loss bit, parameter, m, v, LR, cursor, next IDs, masks and RNG draws across all runs. Include a partial final budget and a separate epoch crossing. Reject a GEMM path that changes bits.
- GPU continuation must meet ADR-115’s loss band. Claim bitwise continuation only after every used kernel repeats identically on identical input bytes and this full restart test passes on that pinned device family and stack. Replay the recorded Lt plan or fail.

## References

- The [pretraining plan](INDEX.md#pretraining-plan-labels) D8, D11, C1. [Safetensors format](https://github.com/safetensors/safetensors#format).
- At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`, `crates/tune/src/train_support/full_driver/train_state.rs:27–61,66–80` (TrainState, to_bytes, from_bytes), `crates/tune/Cargo.toml:19,25,44–48,58` (features and dependencies), `crates/models/qwen35/src/model/qwen35/loading.rs:645–664` (load_weights_in_store) and `crates/models/qwen35/src/model/qwen35/weights.rs:53–56` (logits_weight).
