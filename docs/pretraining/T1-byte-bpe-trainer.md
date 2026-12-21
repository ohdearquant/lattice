# T1 — Train, serialize and verify byte BPE

**Owner** lattice-tokenizer. **Dependencies** none beyond existing crates. **Design** ADR-117. **Status** proposed, Rust NOT RUN.

## Public boundary

    pub fn train_bpe<'a>(
        corpus: impl Iterator<Item = &'a str>,
        vocab_size: u32,
        special_tokens: SpecialTokens,
    ) -> Result<String, TrainError>

    impl BpeTokenizer {
        pub fn encode_ordinary(&self, text: &str)
            -> Result<Vec<u32>, InferenceError>
    }

Add `crates/tokenizer/src/bpe_train.rs` and tests. Export via `src/lib.rs`. Share the scanner, pattern and byte map with `src/bpe.rs`. Offer the same fit through `BpeTrainer::new / observe(&str) / finish` so D1 can drop each document after counting. The iterator wrapper delegates to it. SpecialTokens v1 must match ADR-117. V includes controls. Return exact JSON with LF. No partial artifacts. On reload check policy and parent closure before accepting a file as v1. The ordinary encoder checks IDs are in [4,V) and verifies concatenated bytes against input. Generic tokenizer semantics stay unchanged.

At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`, `crates/tokenizer/src/lib.rs:11–19,30–35,54–57` exports BpeTokenizer and hides the bridge. `crates/tokenizer/src/bpe.rs:13,38,865–874,1333–1355,1752–1795` supplies InferenceError, pattern, ordinary path, byte map and scanner. Keep D1 separate from `crates/tune/src/train_support.rs:47–65` (load_jsonl splits fields and drops long samples). No gradient change is needed in T1. `crates/backward/src/attention_gqa.rs:52–69` documents the frozen-base GQA backward scope.

## Rust algorithm

1. Count exact pretoken byte strings in a bounded hash table backed by a byte arena, using only train documents with checked u64 frequencies. Never concatenate documents. Sort distinct byte strings lexicographically to assign stable word IDs. Initialize each as its own doubly linked sequence of byte IDs stored in an arena. Count all adjacent starts, including overlaps, weighted by word frequency.
2. Maintain a pair table with weighted count, intrusive occurrence list and index into a binary max heap. Keep one heap entry per live eligible pair. Order by count descending, then (left ID, right ID) ascending. Hash order and scheduling never break ties. Limit learned symbols to 256 original bytes as a proposed storage guard. Longer pairs stay ineligible.
3. Snapshot the winning starts, sort by arena position (word, original offset), and recheck liveness, adjacency and IDs. Replace nonoverlapping matches left to right. For L A B R remove existing LA, AB, BR occurrences with their weights, splice X=AB, and add LX, XR where present. Update only changed heap entries. Remove zero counts and recycle slots. For aaa, aa counts twice but merges once. Reject duplicate spellings or control collisions. Stop at V. Return explicit errors for V<260, arithmetic overflow, bad controls, resource exhaustion or no eligible pair before V.
4. Emit ADR-117 JSON by hand from ordered vectors. Pin the compiler, lockfile and policy. Validate canonical reserialization, reload and compare against independent rank replay. Record SHA-256 outside the file. D1 passes whole documents, appends ID 2 once and records the digest. D2 uses matching IDs and byte spans.

## Capacity and time planning

Let D be distinct pieces, U their total initial bytes, P peak live pair types including transient entries. Initial edges = U−D. Each successful splice removes one node, so M≤U−D and there are at most U−D+5M edge edits. With expected constant-time lookup, heap work is O((U+M) log(P+1)). For snapshots of size k add Σ k log(k+1) sorting work, plus the scan and dictionary sort.

Proposed 16 GiB profile, with checked fixed capacities and u32 indices. Allocate six u32 fields per node (symbol, previous, next, word, two occurrence links), one u32 snapshot slot per node, 16 bytes/word and 64 bytes/pair (32 record, 16 open-address index at half load, 4 heap, 4 free list, 8 spare). At U=2²⁶, D=2²², P=2²³ the arena budget is 28U+16D+64P = 2,368 MiB. Reserve separately 1 GiB for counting/sorting, 1 GiB for document and splitter scratch, 512 MiB for spellings, JSON and verification. Total managed allowance 4,928 MiB. Bound buffers before allocation, stream scanner spans, and drop counting state before reload. Budget D1 in-flight bytes, including pending results. Never split at an arbitrary offset. Check actual layouts and peak RSS. This excludes the caller and OS. On 32 GiB double arena capacities if necessary. Reject over-cap input with observed counts, never silently discard words or cut a document.

Planning scenario only. The probe fit used 3,959,269 bytes, U=241,383, D=29,782 and 169,724 distinct-piece splices through 8K. Scaling that work linearly to 719.1 MB gives (211,601 + 5×169,724) × 719.1/3.959269 ≈ 193M edge edits at most under that assumption. Assume 20 MB/s scan and count, then 1–5M edits/s inclusive of indexing, ordering and splices. That gives 36 + (39 to 193) ≈ 75–229 seconds before file validation. These rates are assumptions. Measure a train-only pilot and record phase times, U,D,P,M and RSS before extrapolating. Distinctness can vary sharply.

## Independent acceptance

- [Sennrich et al., arXiv:1508.07909v5](https://arxiv.org/abs/1508.07909), §3.2, Algorithm 1. Test-only end marker (written # here, distinct from the byte) has ID 260, learned IDs start at 261. For low×5, lower×2, newest×6, widest×3 the specified numeric tie rule gives (e,s)9 (t,#)9 (es,t#)9 (l,o)7 (lo,w)7 (e,w)6 (n,ew)6 (new,est#)6 (low,#)5 (d,est#)3. Compare every step with a full recount on this and generated overlap/tie fixtures. Figure 1 uses low, lowest, newer, wider. Replay its supplied ranks (r,#), (l,o), (lo,w), (e,r#) and require lower → [low, er#]. No marker in production.
- Fit twice with reversed ingestion and independent map seeds. Compare complete bytes, digest and IDs against an uncached lowest-rank/leftmost replay before and after `BpeTokenizer::from_tokenizer_json_str`. Test empty text, leading spaces, CRLF, tabs, NUL, quotes, backslash, NFC/NFD, bidi controls, U+FFFD, U+FFFF, U+10FFFF, emoji ZWJ, CJK, mixed digits, all literal markers, adjacent markers and runs beyond 4,096 IDs. Require zero controls, exact concatenated bytes and exact whole-string decode. Check all 256 singleton mappings and arbitrary invalid byte sequences via raw bytes only. Reject malformed UTF-8 at corpus ingress.
- On the research probe match the listed file digest and Alice counts. Candidate 8K fixtures include `the` → [266], `e\u{301}` → [105,208,133], é → [606], literal EOT → [64,128,630,605,5574,128,66] and 5,000 ASCII nines → 5,000 copies of 61 (4+57). Verify control lookup and disabled UNK. Change validation alone and require unchanged fit.
- Reject missing bytes, duplicate IDs or pairs, non-array pairs, reused outputs, future parents, overlong symbols, injected normalization, prefix-space changes, bad special flags, stale hashes and premature exhaustion. Verify file-to-shard-to-fresh-prompt ID equality before training.

## Acceptance commands

- `cargo test -p lattice-tokenizer --lib` — NOT RUN
- `cargo test -p lattice-tokenizer --lib --no-default-features` — NOT RUN
- `cargo test -p lattice-tokenizer --release --lib bpe_train::tests::public_prose -- --ignored --exact` — proposed offline fixture test, NOT RUN. Stage the pinned texts separately. No downloads during tests.
- `cargo fmt --all -- --check` — NOT RUN
