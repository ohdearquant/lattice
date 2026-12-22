# ADR-121: Ordered binary64 normalization for exact embedding bytes

**Status** Proposed · 2026-12-22
**Scope** `lattice-compute`, `lattice-arch`, `lattice-embed`; the BERT, Qwen3-Embedding and EmbeddingGemma2 normalization step

## Context

A store that keeps embeddings and checks them later needs to know whether recomputing a text reproduces the stored bytes. The space identity names the normalization as `l2` (BERT) or `l2-after-prefix-dimension` (Qwen3-Embedding, EmbeddingGemma2), but not how it is computed. [`lattice_compute::pool::l2_normalize`](https://github.com/ohdearquant/lattice/blob/e242a33b16f661b7f55ca736bfe8e930b214e8e7/crates/compute/src/pool.rs#L460-L494) picks a NEON, AVX2+FMA or scalar kernel at run time, and each sums the squares in binary32 in its own order. EmbeddingGemma2 carries its own normalization function, which slices to the prefix dimension and then sums, divides and takes the square root in binary64, so its default output already differs from the dispatched kernel (computed from the two procedures for `[1, 3, 0]`, the second element is `0x3f72dce9` there and `0x3f72dce8` from the scalar kernel).

Measured on one Apple silicon machine (aarch64 with NEON), release builds:

- **Normalization alone.** 2,000 seeded vectors per dimension, uniform in [-0.02, 0.02]. The NEON and scalar kernels disagree in at least one element for 1,386 vectors at d=384 (at most 10 ulp), 1,626 at d=768 (16 ulp), 1,642 at d=1024 (15 ulp), 1,803 at d=2560 (27 ulp) and 1,829 at d=4096 (32 ulp). An ordered binary64 reference is within 3 ulp of NEON and up to 30 ulp of scalar, and matches neither bit for bit.
- **BGE-small forward on the CPU** (revision 5c38ec7c, 32 texts of 6 to 107 tokens). Pre-normalization pooled vectors and normalized outputs are bit-identical across repeated runs, between the single-text and packed batch paths, across packed batch sizes 1, 2, 8 and 32, and under reversed batch order. A one-bit change was detected by the same comparison.

On one machine the forward pass is stable and the normalization is what changes when the SIMD path changes.

## Decision

1. Add an ordered normalization kernel to `lattice-compute`. Sum `x * x` in index order in binary64, take the square root in binary64, divide each element by it in binary64 (the quotient is rounded to binary64), then convert the quotient to binary32. Use no SIMD, no fused multiply-add and no reassociation. A zero vector is returned unchanged and the kernel reports the zero norm to the caller in its return value. A vector with a non-finite element is refused and left unchanged.
2. Give it its own identity. Add the normalization values `l2-ordered-f64-v1` and `l2-ordered-f64-v1-after-prefix-dimension`, and a matching `Normalization` variant in `lattice-arch` (the enum is already non-exhaustive). The existing `l2` and `l2-after-prefix-dimension` keep their current meaning, so no stored identity changes meaning: the dispatched kernel for BERT and Qwen3-Embedding, and EmbeddingGemma2's own function for EmbeddingGemma2.
3. Route the normalization step of BERT, Qwen3-Embedding and EmbeddingGemma2 through the normalization the loaded identity names. The ordered normalization is chosen at load. The default stays what each model uses today until callers move: the dispatched kernel for BERT and Qwen3-Embedding, and its own function for EmbeddingGemma2. Only an ordered identity uses the shared ordered kernel, which EmbeddingGemma2 applies after slicing to the prefix dimension.
4. State the population. Exact bytes are claimed only for an equal space identity (normalization included), backend and CPU SIMD path. The ordered normalization removes the SIMD path from the normalization step only. Two cases are unmeasured: the forward pass across SIMD paths (NEON, AVX2+FMA, scalar fallback), and Metal against CPU for Qwen3-Embedding and EmbeddingGemma2. Until they are measured, the identity makes no claim across them. Per-vector results already report the backend; they do not report the CPU SIMD path.

## Acceptance

- Golden bits: fixed vectors at d=3, 384 and 1024, with expected binary32 bits computed from the definition in step 1, compared exactly on every hosted runner (Linux x86_64, Linux aarch64, macOS). The kernel has no dispatch, so the same fixtures passing on all three is the cross-ISA check for the normalization step.
- Refusals: NaN or infinity in any position is refused and the vector is unchanged; a zero vector is unchanged.
- Identity: an identity with an ordered normalization differs from the same identity with the dispatched one, and every existing identity test passes unchanged.
- Controls: accumulating in binary32, and summing in reverse order, must each fail the golden test and pass again after restoration.
- Performance: the implementing PR carries a bench-compare of the dispatched and ordered kernels at d=384, 1024 and 4096. The ordered kernel is one scalar pass and is opt-in.

## Consequences and alternatives

Ordered outputs are not bit-equal to vectors made with the dispatched kernel, so a store adopting the new identity recomputes its vectors. EmbeddingGemma2's own function is also binary64, but it is not claimed bit-equal to the ordered kernel, so a Gemma store moving to the ordered identity recomputes too; retiring that function would need its own measurement. Returning the pre-normalization vector and letting each consumer normalize was rejected: it puts the same arithmetic in two places, makes unnormalized vectors a public contract, and leaves lattice's own search on the dispatched kernel. Making the three dispatched kernels agree bit for bit was rejected for now: it ties every SIMD reduction to one order and costs throughput on the default path. Open items are the forward-pass measurement on x86 and on the scalar fallback, and Metal against CPU for Qwen3-Embedding and EmbeddingGemma2.
