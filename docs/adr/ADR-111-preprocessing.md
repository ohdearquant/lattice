# ADR-111: Reproducible preprocessing from reviewed text to IDs

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune

## Context

Requirement: pretraining infrastructure in Rust inside lattice, built before any training run.

K1 must preserve long documents and consume T1’s exact encoding. The supervised `load_jsonl` tokenizes fields separately, appends EOS and skips overlength examples [1]. That changes D12 coverage.

## Decision

Run a Rust preprocessor offline before rental. T owns training and tokenizer.json. D1 owns document identity, splits, ordinary encoding calls and publication. Use the workspace tokenizer dependency for ordinary encoding. Keep JSON generation in T’s crate free of new dependencies [2].

### Key Design Choices

1. **Freeze inputs.** Verify ADR-108 approvals and original hashes. Extract approved byte ranges in order, require valid UTF-8, map CRLF and lone CR to LF, preserve other bytes including whitespace. Record source-to-clean byte ranges. Require unique IDs and valid boundaries. Record empty or whitespace-only exclusions in a signed list. Stop on any unaccounted input.
2. **Split before fitting.** Link authors, aliases, editions, series, related works and exact clean duplicates into connected families. Keep the bytewise lowest approved ID per exact duplicate set, retaining all links. For near copies compare sets of consecutive five-word sequences, splitting on ASCII whitespace and lowercasing ASCII only for comparison. Flag pairs sharing at least 80% of the smaller set by integer cross multiplication. Review texts shorter than five words separately. Review flagged pairs, freeze exclusions and group remaining overlaps. These are proposed screening parameters. Freeze an approved family-to-split table before fitting. Exclude families used in exploratory tokenizer probes from the sealed test. Reject leakage. Only the sealed preparation job and final evaluator may read test contents. Export counts and hashes for preflight.
3. **Fit once.** In each split sort by stable UTF-8 document ID bytes. Pass only train documents in that order to T1, as separate strings. Pin T’s exact JSON SHA-256, control map, byte mapping, merge order, normalization off, pretokenizer and implementation revision. For T’s proposed `lattice-byte-bpe-v1`, require the Qwen3.5 split pattern, PAD=0, BOS=1, E=EOS=2 and disabled UNK=3. Byte b maps to 4+b, merge rank r to 260+r. Require 4+256+7,932=8,192 dense IDs (the [pretraining plan](INDEX.md#pretraining-plan-labels) §2a and T’s interface). Reload with the production BPE parser. Cache `vocab_bytes(V)` once and verify ordinary entries against `token_bytes_for_id` [3].
4. **Encode.** Call T’s proposed `BpeTokenizer::encode_ordinary(&self, text: &str) -> Result<Vec<u32>, InferenceError>` once per whole document without length cap, BOS, EOS, padding or added-token matching. Reject controls, unknown IDs, missing or empty byte mappings and any mismatch between concatenated token bytes and cleaned input. Pass ordinary IDs to ADR-109 once. Keep a bounded queue and drain by document ordinal. Before a document would exceed the pinned shard token cap including E, close the nonempty shard. Give an oversized document its own shard.
5. **Attribute evaluation.** For each validation and test shard store exactly N u64 LE exclusive byte ends in document-local cleaned UTF-8. Start at zero per document. Add each ordinary ID’s cached byte length, repeat the last end for E. Verify increments and final lengths. Map through the ledger to source bytes. Attribute each scored non-control target to its own work and family, even in a cross-shard window. Use `text BPB = sum(text NLL in nats) / (ln(2) × scored text bytes)` with a nonzero denominator. Exclude E and unscored bytes. Preserve byte fragments across scalar boundaries [3].
6. **Publish.** For ledgers and split manifests use versioned compact UTF-8 JSON, keys sorted by UTF-8 bytes, unique keys, decimal integers, lowercase hex digests, one final LF and no volatile run fields. Escape only quotes, backslashes and U+0000–001F (lowercase `\u00xx` for controls). Pin split ID, input, approval, split-table, recipe, code, lockfile and tokenizer hashes, controls, shard cap, ordered shard names, D, N, trailer digests, ledger and sidecar hashes. Record S, L, M, tail, target budget and valid capacity M(S−1). Hash exact manifest bytes outside the manifest. Verify files in a fresh generation, sync files and directories and atomically publish the generation pointer last. Restrict test material separately.
7. **Rebuild.** Any change to tokenizer bytes, controls, normalization or encoder revision creates a new generation. Reject policies incompatible with the selected profile. Reuse verified cleaned inputs and frozen splits, regenerate all IDs, ledgers, offsets, sidecars, checksums and target counts. Reject mixed generations and old cursors. A changed train set requires renewed review and fitting. Stop on a budget shortfall.

### Publication authority

For steps 1 through 6, one publisher under the run's control checks the [ADR-108 review records](ADR-108-corpus-rights.md) outside the supplied data. It creates the ledgers and shards in private staging that excludes other writers. Before publishing the pointer or handing off the generation, it records that generation's approval hash and exact manifest digest in private run storage outside the generation. Verify the manifest against those pins before passing its expected shard digests to the [immutable snapshot reader](ADR-109-token-shards.md). Internal consistency alone cannot establish approval.

### Alternatives Considered

| Alternative               | Pros          | Cons                            | Why Not                    |
| ------------------------- | ------------- | ------------------------------- | -------------------------- |
| Tokenize at training time | Less disk     | Repeated CPU work across passes | Harder to audit and resume |
| Translate old IDs         | Appears cheap | Merge boundaries can change     | Requires original bytes    |

## Consequences

### Positive

- Identical frozen inputs have a byte-comparable output independent of worker completion order.

### Negative

- Rebuilding costs a full pass and temporary storage. Whole-document encoding requires space for the largest admitted document.

### Risks

- The similarity screen can miss paraphrases. Review family links and overlap reports before release.

### Implementation checks

- Compare single-worker and reversed parallel completion byte for byte, including a long book, literal control spelling, combining marks, split UTF-8 scalar and CRLF. Place repeated IDs in two families sharing a window. Move the shard boundary and require identical per-family NLL and byte totals. Fail malformed UTF-8 and stale approval.
- Reject a cross-split edition and an exact duplicate bridging two split families. In T1 fixtures require identical IDs before and after reload. Change held-out text alone and require identical fitted JSON. Change a merge at fixed vocabulary size and reject all old cursors. Interrupt publication and reopen the previous generation.
- Publish a synthetic generation from private staging with matching independent approval and reopen it from the run's pins. Keep all internal hashes consistent and require publication to fail in three separate runs. Supply an imported ledger that asserts its own approval, give a second writer access to staging, or remove the independent approval. In each case leave the prior pins and generation pointer unchanged.

## References

At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`.

- [1] `crates/tune/src/train_support.rs:47–65` (load_jsonl).
- [2] `Cargo.toml:153` (lattice-tokenizer), `crates/tokenizer/Cargo.toml:20–30` (dependencies).
- [3] `crates/tokenizer/src/bpe.rs:38,253–255,691–730,865–874,1058–1070,1219–1225,1470–1472` (QWEN35_SPLIT_PATTERN, from_tokenizer_json_str, vocab_bytes, token_bytes_for_id, encode_text_without_added_tokens, tokenize_regular_segment_into, decode, pattern dispatch). The ordinary helper is crate-private and the public bridge is internal glue at `crates/tokenizer/src/lib.rs:30–35,54–57`. T must expose a supported path.
