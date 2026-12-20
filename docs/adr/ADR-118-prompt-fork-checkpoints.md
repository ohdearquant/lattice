# ADR-118: Owned prompt checkpoints for repeated requests over one document

**Status**: Proposed
**Date**: 2026-12-20
**Crate**: lattice-model-qwen35 (Metal)

## Context

A common agent workload sends many requests that share one long prefix: a system prompt and a document, followed by a short question that differs per request. Each request today prefills the whole prefix again, except in one case.

The Metal Qwen3.5 session keeps one cross-turn prefix entry (`MetalCrossTurnPrefixCache`). It is keyed by `CrossTurnSlotId`, holds the GDN recurrent state at the prefix boundary plus up to three earlier GDN checkpoints, and owns no copy of the full-attention KV rows: it describes the rows still sitting in the live `MetalKvCache` (ADR-073, KV8). That design serves one conversation that only appends. It misses the document workload in two ways:

1. A request from another slot is a miss, even when its prompt shares the whole document.
2. Any other generation on the session overwrites the live KV rows, so after one unrelated request the entry is dropped and the document is prefilled again.

The option-scoring prefix (`MetalScoringPrefix`) has the same shape: it owns the GDN snapshot and borrows the live KV rows, so it lives only until the next mutation.

ADR-047 designed a paged KV cache whose prefix pages are shared copy-on-write, keyed by `(adapter_id, token_hash)`. ADR-062 records that the page cache was built but never wired into the forward path. Metal decode and prefill attention read one flat buffer per full-attention layer, `[max_cache_len × kv_dim]` in token order, so adopting pages means new block-table kernels for every attention path.

## Decision

Add an owned prompt checkpoint to the Metal Qwen3.5 session. A checkpoint is a prefix that was prefilled once, and a copy of everything needed to resume from its last token:

- the prefix token ids;
- for each full-attention layer, a private copy of the K and V rows `[0, len)`. Because the live layout is token-major, this is one contiguous copy of `len × kv_dim` elements per buffer;
- the GDN state of every linear-attention layer at the boundary (`GdnSnapshot`, the same object the cross-turn entry holds);
- the KV element type it was copied in, checked against the live cache on restore.

Restoring a checkpoint copies its rows back into the live KV buffers, restores the GDN state, sets the position to `len` and drops the cross-turn entry and scoring prefix, as any other mutation of live state does. The request then prefills only its own suffix.

### Key Design Choices

**Lookup.** A request names no checkpoint. The session finds the longest stored checkpoint whose token ids are a strict prefix of the request's ids, comparing ids exactly (a hash only narrows the search). A checkpoint keeps no logits, and the existing prefill refuses an empty suffix, so a request must have at least one token after the checkpoint; a request exactly equal to a checkpoint uses the next shorter one or misses. A request that matches none runs as today.

**Multi-token prediction.** A request that will draft with the MTP head does not look up checkpoints in this version. That path rebuilds the draft head's KV cache from the hidden state of every prompt position (`mtp_prefill` over the full prompt), and a checkpoint does not keep those rows. The decision is made before any live state changes. Storing the draft head's rows in the checkpoint can be added later with its own acceptance run.

**Budget.** The store has a byte budget set by the caller, zero by default, so behavior is unchanged until a caller opts in. Each checkpoint is charged its exact allocation length. Inserting past the budget evicts least-recently-restored checkpoints; a checkpoint larger than the whole budget is not stored. On Qwen3.5-0.8B (6 full-attention layers, `kv_dim` 512, 18 GDN layers) a checkpoint costs `len × 24,576` bytes of f32 KV (`len × 12,288` with f16 KV) plus 20,201,472 bytes of GDN state, so an 8,192-token document costs about 211 MiB in f32.

**Invalidation.** Checkpoints belong to one session and its weights. Any adapter change clears every checkpoint, at the same call sites that clear the cross-turn entry now (ADR-102). A checkpoint is never shared across sessions or threads.

**Where the checkpoint is taken.** An explicit call prefills a prefix and stores it. The cross-turn path does not create checkpoints implicitly; implicit insertion can come later, once the explicit path is measured.

**Self-speculative decoding.** A restore happens before any draft or verify step of the request, so the GDN checkpoint pool used by speculation (allocated on first use) is untouched.

### Alternatives Considered

| Alternative | Pros | Cons | Why Not |
| --- | --- | --- | --- |
| Keep the single slot-keyed entry | No new memory | Misses other slots; lost after any other request | Does not serve the workload |
| Key the single entry by content, still borrowing live rows | Small change | Still lost after any interleaved request | Same failure as today when requests interleave |
| Paged KV with copy-on-write prefix pages (ADR-047) | No copy on restore; sharing between concurrent sequences | Block-table kernels for every attention path; touches decode, prefill, speculation | Much larger change; can replace this later behind the same lookup |
| Re-prefill every request | Nothing to build | Prefill cost grows with document length on every request | The cost this ADR removes |

## Acceptance

Measured on Apple silicon with Qwen3.5-0.8B, with a document of 8,192 tokens and 16 questions of about 64 tokens:

1. **Same output.** For each question, greedy generation from a restored checkpoint produces the same tokens as generation that prefills the full prompt, for at least 64 tokens. A run whose tokens differ is a failure.
2. **Time to first token.** The median time from request to first token with a restore is at most 10% of the median with full prefill. If it is not, the ADR is withdrawn rather than tuned.
3. **Restore cost.** The copy of rows and state is reported separately from the suffix prefill, with its bytes.
4. **Memory.** The store's charged bytes equal the sum of its allocation lengths, and the budget is never exceeded.

A test with the restore disabled must fail check 1 or check 2, so the measurement shows the checkpoint is doing the work.

Three tests go with the implementation. The first stores a checkpoint for document A, runs a request over document B, then restores A and compares against full prefill, which shows the checkpoint owns its rows rather than borrowing the live ones. The second checks that the restore and miss counters and the charged bytes match the requests made. The third reports how far the logits move when the checkpoint boundary does not fall on the prefill chunk grid: off-grid boundaries can change the last bits of scores without changing tokens, and check 1 is on tokens.

## Consequences

### Positive

- Repeated questions over one document prefill the document once.
- Interleaved requests over different documents each keep their checkpoint, up to the budget.

### Negative

- Each checkpoint holds a copy of its KV rows; memory grows with document length and checkpoint count, bounded only by the budget.
- A restore costs a copy proportional to the prefix length.
- A second reuse mechanism sits beside the cross-turn entry until one of them subsumes the other.

### Risks

- A checkpoint restored after a change that should have cleared it would produce wrong output silently. A test loads an adapter after storing a checkpoint and asserts the next matching request prefills in full; a second test restores into a cache of the other KV element type and asserts a refusal.

## References

- ADR-047: paged KV cache and its prefix cache.
- ADR-062: Metal FA2 prefill, phase 3 (prefix cache wiring).
- ADR-071: GDN state object priorities.
- ADR-073: KV cache quantization, KV8 (cross-turn reuse owns no storage).
- ADR-102: Metal execution reorganisation (adapter loads clear cross-turn entries).
