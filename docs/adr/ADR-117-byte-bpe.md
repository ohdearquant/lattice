# ADR-117: Deterministic byte BPE for the first decoder

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tokenizer

## Context

D7 requires a train-only Rust fit that inference can reload. The [pretraining plan](INDEX.md#pretraining-plan-labels) budgets 8,192 tied rows. The ordinary text must survive literal markers, decomposed Unicode and books longer than the model context. The existing generic path matches specials and can truncate at 4,096 IDs. Decoding skips special IDs [A]. A JSON file alone cannot guarantee this contract.

## Decision

Adopt `lattice-byte-bpe-v1`. Ship the tokenizer with its exact SHA-256 and policy in the split and checkpoint manifests. Refit on a changed train split. Rebuild shards and invalidate cursors on any artifact or policy change. Keep the Rust implementation open source with the project. No added dependency [B].

### Key Design Choices

**Text boundary.** Share the exact Qwen3.5 splitter [C] between training and serving. The logical regex before JSON escaping is

    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+

Pin the toolchain and Unicode tables. The Rust scanner defines behavior. It groups combining marks with letters, isolates each numeric scalar to avoid spending rows on digit strings, and allows a leading separator to join a word. Preserve indentation, newlines, unmatched scalars and case. Never trim, insert a space, normalize or cross a piece/document boundary. This avoids whitespace loss and NFC/NFKC collisions. D1’s recorded line-ending conversion precedes the tokenizer. Round-trip identity starts at the supplied `&str`.

**IDs.** Put the same four entries in both vocabulary and added tokens [D].

| ID | Content           | Rule                                                                                 |
| -: | ----------------- | ------------------------------------------------------------------------------------ |
|  0 | `<pad>`           | Reserved for padding. D2 masks by position.                                          |
|  1 | `<bos>`           | Reserved for explicit starts. No automatic starts in the stream.                     |
|  2 | `<\|endoftext\|>` | EOS and EOT are one ID. D1 appends once per accepted document. Stop generation on 2. |
|  3 | `<unk>`           | Reserved, fallback disabled. Missing bytes are errors.                               |

The exact EOS spelling is `<|endoftext|>`. Set `config.eos_token_id=2`. Suppress 0, 1 and 3 only during sampling. Score all 8,192 logits during training and evaluation. For byte b use ID 4+b and the scalar at index b of `bytes_to_unicode()` [E]. Keep 33–126, 161–172 and 174–255 unchanged. Map all other bytes in ascending order to successive scalars starting at U+0100. Space is Ġ, LF is Ċ. Start with all 256. Each of 8,192 − 260 = 7,932 ordered merges gets ID 260+rank and the concatenated spelling of its parents.

**Exact file recipe.** These are writer requirements. The typed loader needs `model.type="BPE"`, a vocab object and a merges array [F]. Write compact UTF-8, no BOM, one final LF, fields in the order below. Use double-quoted JSON keys and strings, decimal IDs, escape quote and backslash, emit U+0000–001F as lowercase `\u00xx` and leave other scalars literal. Names on the right below denote substitutions.

    {
      "version":"1.0","truncation":null,"padding":null,
      "added_tokens":[A0,A1,A2,A3],"normalizer":null,
      "pre_tokenizer":{"type":"Sequence","pretokenizers":[
        {"type":"Split","pattern":{"Regex":R},"behavior":"Isolated","invert":false},B]},
      "post_processor":null,"decoder":B,
      "model":{"type":"BPE","dropout":null,"unk_token":null,
        "continuing_subword_prefix":null,"end_of_word_suffix":null,
        "fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
        "vocab":V,"merges":M}
    }

- Ai is `{"id":i,"content":name,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}` with literal ID and quoted control name. R is the JSON-escaped regex above.
- B is `{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}`. Split comes first. Do not apply another regex.
- V maps every spelling to its unique ID, emitted in increasing ID order. M lists two-string arrays of parent spellings in rank order. Every operand must be an earlier ordinary entry. Reject repeated pairs, reused outputs, collisions and missing bytes. Require canonical bytes on read-back. A permissive loader can retain a duplicate’s first rank [F].
- Explicit null clears inferred UNK. Complete byte coverage provides fallback. The loader rejects `byte_fallback:true` [D,F].

**Ordinary encoding.** Expose `BpeTokenizer::encode_ordinary` over the existing uncapped, no-added-token path [G]. Use it for D1 and plain prompts. Add a checked v1 route to the crate-private ID driver [H]. Reject over-context prompts and preserve other profiles. Never send these strings through generic marker recognition. For valid v1 files splitting partitions the input, the byte alphabet is bijective, and each merge preserves concatenated bytes by construction. No control is reachable by an ordinary merge. Decode joins bytes before UTF-8 conversion [A]. Therefore `Tokenizer::decode(&tok, &tok.encode_ordinary(s)?) == Some(s.to_owned())` for every UTF-8 input on successful allocation. Invalid UTF-8 belongs to byte tests. Validate bytes and IDs before publishing. D2 should cache the byte table [G] and count only scored ordinary spans for text bits/byte.

### Alternatives Considered

| Alternative             | Pros                       | Cons                                             | Why Not                                       |
| ----------------------- | -------------------------- | ------------------------------------------------ | --------------------------------------------- |
| Plain bytes             | Simple, complete           | One position per byte                            | Short text context                            |
| SentencePiece unigram   | Probabilistic segmentation | Different scores and normalization               | Separate training and parity work             |
| Shortest path           | Fewer positions            | Different encoder                                | Only 261 saved IDs on Alice (41,798 − 41,537) |
| Different splits or NFC | Potential compression      | Different boundaries or irreversible composition | Breaks parity or identity                     |

## Consequences

### Positive

- One frozen file binds preprocessing, training, resumption and inference. No hidden dependency on tokenizer training state.

### Negative

- The tied table takes 2,097,152 / 10,131,968 = 20.70% of the first model. Single digits and rare scripts may require more positions.

### Risks

- A marker-aware prompt path or an updated splitter can change IDs silently. Gate publication on T1 and fresh-process prompt parity. Refuse capacity or vocabulary shortfalls explicitly.

## References

All paths at `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`. Below, bpe.rs, lib.rs and common.rs are relative to `crates/tokenizer/src/`.

- [A] bpe.rs:26–27,931–999,1092–1102 (limit, tokenize_to_ids_into, match_special), :763–802,1219–1226 (append_token_bytes, decode).
- [B] crates/tokenizer/Cargo.toml:20–30 (includes sha2, no serde_json).
- [C] bpe.rs:35–38,1411–1475,1486–1493,1674–1716,1752–1795,1911–1989 (QWEN35_SPLIT_PATTERN, dispatch, normalizer, split_words).
- [D] bpe.rs:295–307,389–406,450–492 (unknown and special mapping), common.rs:1267–1284,1297–1311 (render and postprocessing).
- [E] bpe.rs:1104–1144,1333–1355 (encode_piece_to_ids, byte_encode, bytes_to_unicode).
- [F] bpe.rs:253–293,1241–1273,1291–1326 (from_json, field checks, parse_merges_json), crates/tokenizer/src/bpe/merge.rs:6–12,33–40 (build_ranks, ordering).
- [G] bpe.rs:691–730,865–874,1058–1089 (vocab_bytes, token_bytes_for_id, encode_text_without_added_tokens), lib.rs:30–35,54–57 (internal bridge).
- [H] crates/models/qwen35/src/model/qwen35/generation.rs:124–144,161–176 (generate_via_driver tokenizes the prompt, generate_ids_via_driver accepts IDs and uses the configured EOS).
- D7, tokenizer research and T1. [Sennrich et al., arXiv:1508.07909](https://arxiv.org/abs/1508.07909), §3.2 Algorithm 1 and Figure 1.
