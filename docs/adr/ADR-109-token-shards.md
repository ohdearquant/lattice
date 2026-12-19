# ADR-109: Versioned token shards and a checked memory-mapped reader

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune

## Context

> “I would like us to have the pre-training infrastructure though. I kind of want everything we need in order to build that in future.” — project owner

D6 and K1 need random windows over a corpus larger than a minibatch. A shuffled read must detect a bad index or a different tokenizer before any optimizer update.

## Decision

After the `pretrain` feature and module (#3503), add Rust `ShardWriter` and `ShardReader` in `crates/tune/src/pretrain/shard.rs`. Use workspace `lattice-weights` for its guarded `memmap2` reader, `memmap2` to name the owned map and `sha2` for integrity. Gate the reader dependencies under pretraining. Stream selected windows to D2. D2 owns vocabulary-chunked loss and its memory tests.

### Key Design Choices

Version 1 is a D1 proposal. Byte ranges are half-open. Integers are unsigned little-endian, digests raw, with no padding.

| Bytes    | Field                                                        |
| -------- | ------------------------------------------------------------ |
| 0..8     | ASCII `LATTOK01`                                             |
| 8..12    | u16 version = 1, u16 header length = 128                     |
| 12..16   | u32 flags = 0                                                |
| 16..32   | u64 document count D, u64 token count N including separators |
| 32..40   | u32 vocabulary size V, u32 end-of-text ID E                  |
| 40..72   | SHA-256 of T’s exact tokenizer.json                          |
| 72..104  | SHA-256 of this shard’s ordered ADR-108 ledger bytes         |
| 104..128 | 24 zero bytes reserved                                       |
| 128..B   | D+1 u64 token offsets, B = 128 + 8(D+1)                      |
| B..C     | N u32 IDs, C = B + 4N                                        |
| C..C+32  | SHA-256 of bytes [0,C). Exact EOF at C+32                    |

`push_doc(&[u32])` takes nonempty ordinary IDs. Append E exactly once, then record the exclusive end. Start offsets at zero. Spool IDs to disk, retain offsets, finish the ledger, then stream header, index, payload and digest into a fresh file. Sync, reopen and verify before ADR-111 publishes it. Never overwrite a mapped inode.

`ShardReader::open` requires a trusted manifest digest and an immutable local snapshot. Stage fresh files in a private directory, close writers and exclude modification or truncation for the mapping lifetime. Refuse storage without that guarantee. Same-user writes and previously open writers remain outside the helper’s protection [1].

Validate every shard before serving the split. Use `mmap_trust::open_trusted_mmap_file`, read the fixed header and check D > 0, N ≥ 2D, E < V, exact length, checked arithmetic and addressability before mapping or allocating from counts. Call `map_and_verify_trusted` on that handle [1]. No new unsafe block. Recheck mapped header and length, decode bounded slices with `from_le_bytes` and match manifest order, ledger rows, V, controls, both header digests and recomputed trailer. Require offsets from 0 to N with adjacent difference ≥ 2. Every interval ends in E and contains only in-range non-control IDs before it.

On error return shard, byte offset where known and reason. Abort the split without skipping, repairing or advancing the cursor. Reacquire and revalidate. A checksum cannot authenticate its own manifest.

### Alternatives Considered

| Alternative           | Pros            | Cons                   | Why Not                 |
| --------------------- | --------------- | ---------------------- | ----------------------- |
| u16 IDs               | Smaller payload | Caps usable ID range   | K1 specifies u32        |
| Read all IDs into RAM | Simple indexing | Heap grows with corpus | Violates streaming goal |

## Consequences

### Positive

- Token k starts at B + 4k. Index boundaries also locate provenance.

### Negative

- Verification scans the full split and may warm the page cache. Measure resident memory separately.

### Risks

- A live external write can invalidate mapping safety. Treat loss of snapshot integrity as fatal.

### Implementation checks

- Codec fixture with V=32, E=9, D=1, offsets [0,7], IDs [10,11,12,13,14,15,9] and mock digest fields of 32 bytes each, respectively 0x01 and 0x02 repeated. C=128+16+28=172. Expect 204 bytes and trailer `5810d250c66305f773299aa14c55a35c0d16b0bb7e2a0708cb0e921245ab2927`.
- Round-trip multiple real ledger rows. Cut at every byte, append junk and flip each region. For malformed flags, counts, offsets, IDs and separators recompute trailer and trusted fixture manifest. Assert the specific structural error. Refuse wrong tokenizer, swapped shard and mutable storage.

## References

- At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`, `Cargo.toml:82,102,154` (workspace dependencies), `Cargo.lock:2248–2249` (memmap2), `crates/tune/Cargo.toml:48` (sha2).
- [1] Same pin, `crates/weights/src/lib.rs:22` (mmap_trust) and `crates/weights/src/mmap_trust.rs:500–532,610,961–981` (TrustedMmapFile, open_trusted_mmap_file, map_and_verify_trusted).
- [memmap2 0.9.11, MmapOptions safety](https://docs.rs/memmap2/0.9.11/memmap2/struct.MmapOptions.html#safety). The [pretraining plan](INDEX.md#pretraining-plan-labels) D6, K1.
