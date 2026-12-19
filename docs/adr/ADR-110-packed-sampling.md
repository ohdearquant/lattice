# ADR-110: Packed windows, deterministic order and resume

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune

## Context

Requirement: pretraining, post-training and RL infrastructure in lattice. This ADR covers the pretraining part only; post-training and RL are separate, later ADR sets.

D12 defines which positions are served. The trainer also needs a label count and a restart point that survives worker replacement.

## Decision

Implement `PackedSampler::<S>::new(seed: u64, seq_len: usize)` in `crates/tune/src/pretrain/sampler.rs`. Require `seq_len == S` with `S > 0`. Training requires S ≥ 2. Bind the verified split and epoch before iteration. Yield `Result<[u32; S], DataError>` in global ordinal order.

### Key Design Choices

**Coverage.** Concatenate shard payloads in manifest order into logical stream X, including exactly one end-of-text ID E after each document. Use checked cumulative lengths to span shard edges. Let L=|X| and M=floor(L/S). At ordinal p in [0,M), return X[iS..(i+1)S] with i=P[p]. For every absolute position k, its multiplicity over a complete epoch is 1 if 0 ≤ k < MS and 0 otherwise. The intervals partition that prefix and swaps preserve membership. The same final L mod S positions drop each epoch. No per-shard rounding, wrapping or padding. M=0 yields an empty epoch and blocks training.

**Order v1.** Begin with P=[0,…,M−1]. For j from M−1 down to 1, set b=j+1. Start attempt a at zero per j. Hash ASCII `LT-PERM-1` followed by seed, zero-based epoch, j and a, each u64 LE. Interpret the first eight SHA-256 bytes as u64 LE x. Reject x ≥ floor(2^64/b)b, increment a and retry. Compute the bound in u128, fail on overflow. Swap P[j] with P[x mod b]. For M<2 do nothing. Freeze validation and sealed test at epoch zero with recorded seeds.

**Evaluation.** On that bound sampler expose read-only `source_window(&self, q: u64) -> Option<u64>` returning P[q] for q < M. For scored row t, locate target `P[q] × S + t + 1` in the split, then use shard prefixes, document offsets and ADR-111 byte ends. Never infer provenance by matching IDs.

**Training.** Feed all S IDs. At t < S−1 predict `ids[t+1]`, including both sides of E. Set the final target to 0 and mask it by position. Reset positions and state only at window start. Causal attention crosses E within a window. Each complete window contributes S−1 targets. Sum losses and gradients across workers and microbatches and normalize once by global valid count. For budget T define `n(q) = epoch × M + q` and `c(q) = min(T, n(q) × (S−1))` with checked wide arithmetic. Assign only windows with n(q) < ceil(T/(S−1)). Score the first c(q+1)−c(q) labels at global ordinal q. No worker spends the budget independently. Report a stopped prefix separately from a complete epoch. Never read the tail for a label.

**Restart.** Persist sampler version, split, manifest and tokenizer hashes, seed, S, epoch, next global ordinal p, committed valid count and target budget. All counters are u64. Publish with model, optimizer, schedule and RNG only after a successful update over a contiguous prefix. Require unchanged identity, p ≤ M, n(p) ≤ ceil(T/(S−1)) and committed count c(p). For D2’s single pass with 16 windows per update, check `0 ≤ t ≤ ceil(T/(16(S−1)))` and `n(p)=min(16t,ceil(T/(S−1)))` against completed step t. Regenerate P and seek to p. At p=M start the next epoch at zero only if the run policy permits another pass. At budget completion stop. Discard uncommitted prefetch on failure.

**Workers.** For W>0 workers, r in [0,W) owns remaining ordinals q with q mod W=r. Merge by q into fixed global update groups. Drain short groups, with idle ranks contributing zero sums and counts where collectives require it. Commit on agreement. After failure restore the last durable prefix and repartition the suffix. Worker count cannot change sample order. Floating-point reduction reproducibility is a separate trainer contract.

### Alternatives Considered

| Alternative        | Pros                      | Cons                                 | Why Not                       |
| ------------------ | ------------------------- | ------------------------------------ | ----------------------------- |
| S+1 with lookahead | More labels               | Can touch the tail or another window | Keep K1 self-contained        |
| Isolate documents  | Prevents context transfer | Requires segment resets and masks    | Separate experiment under D12 |

## Consequences

### Positive

- A cursor reconstructs the remaining order without serializing a worker queue.

### Negative

- A u64 permutation takes 8 × M bytes. The first token of each window receives no loss.

### Risks

- Tail positions never rotate into training. Log omitted ranges and count cross-document labels.

### Implementation checks

- For a synthetic S=4, E=9 fixture, use separate shards for documents [10,…,15] and [20,…,25]. L=14, M=3. In source order expect [10,11,12,13], [14,15,9,20], [21,22,23,24]. Tail [25,9] is never served. Reassemble by source index to recover the long first document intact. Count positions even with repeated IDs. Expect 3×3=9 labels including 9→20, whose target belongs to the second document.
- Seed 7 gives swap partners (0,1) in epoch 0 and (2,1) in epoch 1 by the hash rule. Expect P=[2,1,0] then [0,1,2]. Inject a rejected draw. Test L below, at and above S.
- Compare uninterrupted output with every legal checkpoint cut, reordered prefetch, more workers than windows and changed W. Fail a step and replay its IDs. On the fixture a budget of 7 gives valid counts [3,3,1] for every W. Reject stale digests.

## References

- The [pretraining plan](INDEX.md#pretraining-plan-labels) D12/K1. Brown et al., [arXiv:2005.14165](https://arxiv.org/pdf/2005.14165#page=43), Appendix B, p. 43, final paragraph, sentences beginning “During training we always train” and “Sequences with multiple documents” support full windows and EOT without special masking. Tail and order are local choices.
- At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`, `crates/tune/src/lora/train_core.rs:925,945–954,1065` (nll_and_grads) divides logit gradients by position count while returning summed NLL. Do not apply that reduction to pretraining sums.
