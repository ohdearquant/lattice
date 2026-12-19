# ADR-116: Held-out evaluation and the first model’s stopping rule

**Status**: Proposed
**Date**: 2026-12-19
**Crate**: lattice-tune

## Context

> “I would like that to remain open source.” — project owner

A falling batch loss cannot establish that a model learned held-out prose, survives restart or serves through the Mac loader. Freeze the evaluation plan, reference models and data identities before the first update.

## Decision

Require both a working export and a sealed quality result. Keep validation for model selection and unlock test once for the frozen candidate and baselines.

### Key Design Choices

**E1v.** `pretrain/eval.rs::heldout_perplexity(model_step,shard)` takes a logical split iterator spanning physical shards. Return natural-log NLL sum, valid count and exp(sum/count). Fold f64 partials in global window then row order. Use ADR-110 `source_window(q)` and target index P[q]×S+row+1 to assign each scored label to its document and family. Keep per-family text NLL and byte sums even across EOT. Use eval mode without changing training RNG or cursor. Reject zero coverage, missing byte spans or nonfinite metrics.

Use the same masks, context and EOT scoring as training. For text bits per byte (BPB), exclude controls from both totals. Divide scored text NLL by ln(2) times matching canonical UTF-8 byte count from ADR-111 byte ends. Keep EOT in context. Omit each unpredicted first ID and all masked suffixes. Never decode fragments independently.

**Selection and stop.** The [pretraining plan](INDEX.md#pretraining-plan-labels) budgets are assumptions. Require cleared, disjoint families and enough windows before renting. Each 2M split needs ceil(2,000,000/1023)=1,956 windows, 2,002,944 input IDs and 35 valid labels in the final window. Freeze epoch-zero order. Propose validation at initialization and the first committed step reaching each 20M valid labels (ten intervals), including the last. Save each candidate. Choose lowest validation token NLL, earliest on ties. Stop at exactly 200M valid training labels. Abort on nonfinite state, leakage, failed parity or recovery, or budget breach. Do not promote an incomplete run or open test to tune a threshold.

**Engineering gate.** Before rental, S0 must initialize the actual shape, check tensor names and ties, and match trainer and inference logits on identical IDs before and after an update. Perturb one tied row and require both the lookup and output score to respond. Require A1, C1 and ADR-115 qualification before the full run. On rental force a restart. In a fresh Mac process load the selected f32 masters, config and exact tokenizer. Use `lattice-byte-bpe-v1` with PAD/BOS/EOT/disabled UNK at 0/1/2/3 (ADR-117). The CPU string path invokes generic tokenization. Route `encode_ordinary` IDs through a checked ID entry without re-tokenizing. Reject over-context prompts. Check literal `<|endoftext|>` as ordinary text, exact prompt IDs, per-position logits within the recorded precision bounds, greedy fixture output and explicit stop ID 2. Suppress IDs 0, 1 and 3 for generation only. Score all 8,192 logits in evaluation. Publish authorized artifacts, data recipe, hashes, metrics, spend, copied-span audit and blind samples including failures.

**Learning gate.** Freeze a train-only add-one unigram and add-one token trigram, backing off to the available prefix order at window start. Use `(count(context,id)+1)/(count(context)+V)` on identical window boundaries. Fit counts only on the same valid training targets. Compare sealed text BPB to initialization and both baselines. For each paired resample compute best baseline BPB minus model BPB. Require a positive lower bound.

Also score true next paragraphs against same-work, length-matched decoys by conditional text log probability per byte. Propose one deterministic decoy within 5% of true byte length per eligible paragraph. Require both alternatives to fit the same preceding context within 1,024 IDs. Split after the complete paragraph separator. For true and decoy continuations x under both original and shuffled contexts c require `encode_ordinary(c‖x) == encode_ordinary(c)‖encode_ordinary(x)`, where ‖ means concatenation. Exclude the whole pair on mismatch and report exclusions. Freeze eligible IDs, shuffles, tie credit ½ and seed before training. Require lower bounds above ½ for accuracy and above zero for accuracy minus shuffled-context accuracy. Propose 10,000 paired bootstrap draws of whole held-out work families with replacement and the 2.5th percentile as lower end of each 95% interval. Missing coverage or an inconclusive result blocks scaling.

### Alternatives Considered

| Alternative           | Pros          | Cons                 | Why Not                 |
| --------------------- | ------------- | -------------------- | ----------------------- |
| Mean shard perplexity | Simple        | Nonlinear and uneven | Wrong population metric |
| Select on test        | More feedback | Leaks holdout        | Invalid comparison      |

## Consequences

### Positive

- Engineering success remains reportable if the quality test fails.

### Negative

- Repeated full validation and baselines consume compute. Include them in the rental rehearsal.

### Risks

- Family overlap or easier decoys can inflate scores. Audit splits, exact matches and near copies before unsealing.

### Checks

- Uniform logits give NLL ln(8192)=13 ln 2 and perplexity 8,192 within rounding. One label at ln 2 and three at ln 4 give 2^(7/4). Reshard a window crossing two families. Require identical totals and per-family sums. The first target after EOT belongs to the second family.
- Split a UTF-8 scalar across IDs. Verify byte counts, EOT exclusion in BPB, inclusion in NLL and final masks. Compare logits and row NLL by source index and target ID. Swapping unequal losses must fail the NLL check even if the sum and logits agree.
- Test boundaries inside a merged space-plus-word and inside a merged newline run. Both must be excluded.
- Assert that only sealed preprocessing reads test contents before selection. Check access logs, no training-state mutation during validation, earliest-tie selection and no promotion on a failed gate.

## References

- The [pretraining plan](INDEX.md#pretraining-plan-labels) §2a, E1v, success criteria. Baseline details, cadence and resampling counts are D2 proposals.
- At `d84d5c2ee9d45dee99455ad2ff6d5c8115a01be5`, `crates/tokenizer/src/bpe.rs:931–974,1219–1225,1911–1925,1953–1963` (tokenize_to_ids_into, decode, try_prefix_letters, try_newline_run), `crates/models/qwen35/src/model/qwen35/generation.rs:124–139,161–176` (generate_via_driver, generate_ids_via_driver), `crates/models/qwen35/src/model/qwen35/loading.rs:408–435,444–490,645–698` (load_dense_ffn_weights, load_full_attention_weights, load_weights_in_store).
