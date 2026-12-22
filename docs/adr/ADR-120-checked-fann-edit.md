# ADR-120: A checked edit to one FANN weight

**Status** Proposed · 2026-12-21
**Scope** `lattice-tune`, CPU, crate-private tests

## Context

A caller has an exact FANN model, a proposed replacement for one weight, and independently specified outputs. We want to tell whether that replacement changes only the intended parameter and satisfies the supplied examples. Choosing a replacement, training, serving and editing a transformer projection are separate decisions.

## Decision

Use a private test module in `lattice-tune`. Use the existing [FANN v1 codec](https://github.com/ohdearquant/lattice/blob/45201febdf72cc3f17cb47be7ad8bd5b955128e0/crates/fann/src/network/serialization.rs#L14-L57), [row and column accessors](https://github.com/ohdearquant/lattice/blob/45201febdf72cc3f17cb47be7ad8bd5b955128e0/crates/fann/src/layer.rs#L600-L624), [CPU forward](https://github.com/ohdearquant/lattice/blob/45201febdf72cc3f17cb47be7ad8bd5b955128e0/crates/fann/src/network/mod.rs#L130-L150) and [existing dependencies](https://github.com/ohdearquant/lattice/blob/45201febdf72cc3f17cb47be7ad8bd5b955128e0/crates/tune/Cargo.toml#L41-L50). Add no feature, public item, runtime path, storage format or dependency.

1. Take immutable base bytes, an approved request and ordered cases. Bound the experiment to 2 MiB of model bytes, 64 cases and 65,536 total input and expected-output scalars. Check counts with bounded arithmetic before hashing cases, allocating a draft or comparing duplicate inputs. These local limits admit the 512-wide square fixture and bound pairwise comparisons to 2,016.
2. Bind the request to SHA-256 of the exact base bytes. Address one weight by zero-based layer in execution order, output row and input column. Reject a bias or invalid index before flattening. Require a canonical round trip, finite parameters including biases and leaky slopes, finite old and new values, exact stored old f32 bits and a numerically different replacement. The old guard distinguishes signed zeros. A change of zero sign alone is a no-op.
3. Require at least one target and one preservation case, full dimensions, finite values and exact componentwise numeric equality (absolute tolerance zero). A target must differ from the baseline. A preservation case must agree with both versions. Use the same CPU execution profile throughout. Reject inconsistent expectations for bit-identical inputs before writing.
4. In a single linear layer one weight affects only its own row. A target needing two rows to change rules out every one-weight solution there. At a named final linear layer a required change to another row rules out that coordinate. Never extend this inference to hidden layers or coupled activations. A proposed value missing its target is a candidate failure.
5. Decode privately. After baseline checks call the setter once and read back the proposed bits. Independently locate the four-byte slot using the 12-byte v1 prefix, each layer's 9-byte header, optional 4-byte leaky slope, row-major weights and biases. Check the original slot, replacement, length and every byte outside the slot. Decode the resulting bytes again, verify all cases and require an exact round trip. Return only the checked bytes and receipt. Discard drafts on any refusal. The base and its live activation buffers are never borrowed mutably.

### Receipt and replay

Keep the version-one receipt as a separate output. Retain the independently approved request, ordered case payloads, base bytes and receipt as content-addressed test artifacts outside the edited model. Do not add an approval store to the library. The receipt contains the request, result SHA-256 and ordered case SHA-256 values. For each case hash ASCII `FANN.edit.case.v1` plus NUL, u64 index, role byte (0 target, 1 preserve), f32 positive-zero tolerance, then input and expected output, each prefixed by its u64 length. Encode integers and f32 bits little-endian.

Replay requires the independently retained approval, base and cases. Check version, request and case commitments, repeat the operation, then compare the entire regenerated receipt before releasing bytes. A receipt establishes reproducibility against the retained inputs. It cannot authenticate approval, establish the origin of labels or promise bitwise agreement across CPU kernels.

## Acceptance

Use linear rows `[2, -1]`, `[1, 3]` and biases `[1, -2]`. Replace (0,0,1) from −1 to 2. The first output increases by three times the second input. Require (2,1) → (7,3), (0,−2) → (−3,−8) and unchanged (1,0) → (3,−1). Only bytes [25,29) of 45 may differ. Adding (0,1) → (0,1) as a preservation case must reject the edit.

Require zero writes on stale inputs and certified impossibility, exactly one private write for a failed candidate, and unchanged input on all paths. Exercise non-square layers, a preceding leaky slope, hidden fan-out, softmax, overflow, an off-slot write, one ULP of error, signed zero, limits and altered replay data. Deliberately remove the old-bit guard, transpose the coordinate and accept a modified result digest in three separate controls. Each must fail its designated assertion and pass again after restoration.

## Consequences and alternatives

This proves behavior only on supplied examples. Verification costs model-sized work and two forward passes per case. A clone alone leaves the serialized result unchecked. In-place rollback exposes partial updates. Adapter blending can change many coefficients. A later projection ADR must define immutable base identity, projection layout, factor scaling, overlay identity and separate probes before any transformer edit.

## Amendment 1. Checked rank-one replay on the same fixture

Keep the single-weight operation and receipt unchanged. A separate CPU experiment lives entirely under `#[cfg(test)]` in `crates/tune/src/checked_edit/tests/rank_one.rs`. The approval, record and helpers are private to that module. No production changes, new crate-visible or public items, model writes, wire format, loader, serving or training.

Retain the approval independently of the record. Bind the exact 45-byte base by SHA-256, layer 0, key `ffn_output`, linear 2×2 layout, f32, rank 1, α and scale ½, and the ordered row-major f32 bits of A (1×2) then B (2×1). Use the seven probes in source order and the case commitments defined above. The third and sixth preserve the baseline. The other five must change it. A private version-one record binds the approval, overlay execution mode, ordered commitments and all seven observed pairs of output bits.

Before applying, check the fixture, layout, finite inputs, expectations, factors and scale. On replay also check version, mode, approval and ordered commitments against independently retained inputs. Run the base first, then apply the adapter once per probe to its rounded output. Require finite baseline, overlay and unloaded outputs. Compare expected and unloaded baseline bits exactly. Keep the model bytes unchanged on success and failure. Reject a nonfinite overlay before comparing its value. Recompute the entire record and require equality on replay. Return no record on failure.

For A = [0, 2] and B = [3, 1]ᵀ the input (0, 2⁻²⁵) gives `(3f800001, bfffffff)`. Premerging gives `(3f800000, bfffffff)`. Keep this one-ULP witness and the following independent controls. Run one fault at a time. Each named test must fail with its fault and pass after restoration.

- `replay_binds_factors` requires `Err(Replay)` before any application when substituting A = [0, 4] and B = [1.5, 0.5]ᵀ despite identical outputs. Erase both factors from the shared identity to admit the swap.
- `premerge_refused_before_apply` requires `Err(Replay)` and zero adapter calls for a record marked premerged. Remove only the early mode check. The final comparison still refuses after seven calls, so the count must fail.
- `overflow_is_nonfinite` requires `Err(NonFinite)` on probe two with A = [0, 2¹²⁷] and B = [3, 1]ᵀ × 2⁻¹²⁶. Remove the overlay finiteness check to observe `Err(Miss(1))` at zero-based index 1.
- `replay_checks_output_bits` requires `Err(Replay)` after seven calls when the low bit of probe five's first recorded output is flipped. Skip the final comparison to accept the altered record.
