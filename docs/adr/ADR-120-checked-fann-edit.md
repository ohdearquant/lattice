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
