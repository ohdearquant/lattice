---
id: GEN0001
title: Token sampling
status: accepted
date: 2026-12-28
accepted: 2026-12-29
depends_on: []
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: ADR-011
---

# GEN0001: Token sampling

## Instruction

Turn the scores a decoder gives for one position into one token id. Offer the usual controls: temperature,
top-k, top-p, min-p and a repetition penalty. The same scores, settings, earlier words and random state give
the same token on every path, and the choice takes as little of a token's time as the settings allow.

This record was changed on 2027-01-02. What changed:

- D10: the seed is mixed before the first draw, and one function does it for every path. A seed gives another text than
  before.
- D1, D7, D8 and D12 name the result that has to hold, not the one way to reach it. Another way is allowed when a test or a
  measurement shows that result.
- Every decision says where it comes from.

## Context

A decoder gives one score per word of its vocabulary, 248,320 of them for Qwen3.5. On an Apple M5 Pro a
4-bit Qwen3.5 0.8B takes about 3.1 ms per token when the sampler keeps the 50 best scores. With top-k off,
a sampler that sorts all of them raised that to more than 19 ms per token, so choosing the word took about
five times as long as everything else ([appendix 04](appendix/04-sort-only-the-likely-words.md)).

A mistake in the sampler is also hard to see. The text still reads well, it is only not what the settings
asked for. So every shortcut below is held to the result of the plain method, bit for bit.

## Assumptions

| id | statement                                                                                                           | where it was read                                           | fails with it                       |
| -- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ----------------------------------- |
| A1 | Choosing from one row is faster on the CPU than on the GPU.                                                         | [appendix 03](appendix/03-selection-on-the-gpu.md)          | D12                                 |
| A2 | In ordinary text few words carry the weight: 7 to 19,742 of 248,320 on 256 recorded rows, half of them below 2,080. | [appendix 05](appendix/05-collect-only-the-likely-words.md) | the speed of D8, not its result     |
| A3 | No score of a trained decoder is larger than 10,000 in size.                                                        | `MAX_PLAUSIBLE_ABS_LOGIT` in `crates/arch/src/sampling.rs`  | the smallest temperature D5 accepts |

## Decisions

### D1: One sampler for a complete row

Every decoder that holds a complete row of scores chooses its token with the one sampler in
`crates/arch/src/sampling.rs`. It has two entries: `Sampler`, which keeps its own history and random
state, and `sample_full_logits`, which takes both from the caller. A row the GPU has already cut down to
its best scores goes through the same later steps. Speculative decoding compares two distributions and has
arithmetic of its own, which is not decided here. Another way to choose from a complete row, on the GPU for example, is
allowed when a test holds its tokens and its random state to those of this sampler.

Comes from: defects. While two samplers existed, they disagreed on a damaged row ([pull request 335](https://github.com/ohdearquant/lattice/pull/335)) and
on which earlier words the penalty counts ([issue 387](https://github.com/ohdearquant/lattice/issues/387)).

Violated when: a model crate carries its own top-k, min-p, top-p or draw for a complete row, and no test holds it to this
sampler.

### D2: The order of the steps

The sampler applies its steps in this order: repetition penalty, temperature, top-k, min-p, top-p, draw.
Each step sees only what the step before it left. Min-p and top-p each rescale what they keep to a sum of
one, so top-p is a share of what min-p left. A library caller can also cut scores by their distance from
the best one in standard deviations (`with_top_n_sigma`). That cut runs after the penalty and before the
temperature, and no request field reaches it.

Comes from: a choice of this record, and the tests hold it. Another order gives another text for the same seed.

Violated when: a step acts on scores that a later step of this list has already changed.

### D3: Settings, defaults and what turns a step off

The sampler takes five settings with these defaults, and a value outside a setting's range turns the step
off or moves to the nearest end of the range. A server may refuse such a value earlier.

| setting              | default | off at                     | other values                                                       |
| -------------------- | ------- | -------------------------- | ------------------------------------------------------------------ |
| `temperature`        | 0.7     |                            | zero, negative, not finite or too small to scale with: greedy (D5) |
| `top_k`              | 50      | 0                          | 1: greedy (D5); more than the vocabulary: keeps every word         |
| `top_p`              | 0.9     | 1, NaN                     | moved into 0 to 1; 0 keeps the most likely word                    |
| `min_p`              | 0       | 0, NaN                     | moved into 0 to 1; 1 keeps only words as likely as the best        |
| `repetition_penalty` | 1.1     | 1, 0, negative, not finite | below 1: words already used become more likely                     |

Top-p keeps the most likely words until their probabilities add up to at least `top_p`, so it always keeps
one.

Comes from: the defaults for temperature, top-k, top-p and the penalty are those of release 0.3.0. The values that turn a
step off are from a defect: a `top_k` of 0, documented as off, gave token 0 for every row
([pull request 225](https://github.com/ohdearquant/lattice/pull/225)).

Violated when: a value from the "off" column changes a token.

### D4: The repetition penalty

The sampler penalises each word that occurs in the prompt or in the text so far, once, however often it
occurs. It starts from the word's original score: a positive score is divided by the penalty, any other
score is multiplied by it, so a penalty above one lowers both. The whole history counts, without a window.
Because each word is computed from its original score, a repeated word needs no list of words already handled
([appendix 01](appendix/01-drop-the-set-of-used-words.md)).

Comes from: defects. The penalty grew with every repetition of a word, where the common reference applies it once
([pull request 313](https://github.com/ohdearquant/lattice/pull/313)), and it forgot the prompt and every word more than 64 back ([issue 387](https://github.com/ohdearquant/lattice/issues/387)).

Violated when: a word that occurs twice is penalised twice, or a word far back in the prompt is not
penalised.

### D5: Greedy choice

With `top_k` 1, or a temperature that cannot scale the scores, the sampler returns the word with the highest
score after the penalty, the lowest id among equals, and draws no random number. A temperature cannot scale
the scores when it is zero, negative or not finite, or when a score of 10,000 divided by it would
overflow. For every word after the first, the direct entry of the Metal decoder of Qwen3.5 runs the same search
over the GPU's buffer without calling the sampler. It does so when the temperature is zero or below, `top_k` is
0 or 1, the penalty is 1 and there is no grammar.

Comes from: defects. Of two equal scores one path took the last and the others the first
([issue 280](https://github.com/ohdearquant/lattice/issues/280)), and a temperature that is not finite or is too small gave token 0
([pull request 297](https://github.com/ohdearquant/lattice/pull/297), [pull request 317](https://github.com/ohdearquant/lattice/pull/317)).

Violated when: a greedy request returns anything but the first highest score, or moves the random state.

### D6: Damaged scores

When a row holds a NaN, or its highest score is not finite, the sampler returns the word with the highest score,
NaN left out, and draws no random number. One NaN would otherwise spread through the sum into every probability and the
word would be arbitrary. A row with nothing above minus infinity gives id 0.

The short list the GPU returns is checked in the same way before its draw.

Comes from: defects. A NaN or an infinite score gave the last word or the first one instead of the best
([pull request 225](https://github.com/ohdearquant/lattice/pull/225), [pull request 327](https://github.com/ohdearquant/lattice/pull/327),
[pull request 335](https://github.com/ohdearquant/lattice/pull/335)), and the short list drew before it looked
([issue 4216](https://github.com/ohdearquant/lattice/issues/4216)).

Violated when: a row with a NaN leads to a random choice, or moves the random state.

### D7: Top-k is exact

Top-k keeps exactly the k highest scores, the lower id first among equals. Any method that keeps the same words is
allowed. Today one pass over the row holds the
best k in a heap. On Arm processors the pass compares four scores at once with the weakest one kept and
looks closer only when one of them beats it. That comparison is a shortcut, not an estimate.

Comes from: a choice of this record, and the tests hold it. A selection that is only nearly right could give a seed another
text on each device.

Violated when: the kept words differ from the first k of a complete sort.

### D8: Without top-k and min-p, collect and sort only the likely words

With `top_k` 0 and `min_p` 0, the sampler collects only the words whose scaled score lies within 18.25 of the
best, and sorts and draws from those. A word further down has a weight below e^-18.25. That is less than
half a step of the running sum, which starts at one, so the sum is the same without it.

The sampler goes back to the complete row, with the same random number, when the collected words do not
reach `top_p` or the drawn number, when two words share the best score, and when the best score is minus
zero. The token is therefore the one a complete sort gives. A `min_p` that is NaN or below zero turns that step
off as well, but such a request sorts the complete row. Another shortcut may take the place of this one when it gives the
same token and the same random state.

Comes from: measurements, [appendix 04](appendix/04-sort-only-the-likely-words.md) and
[appendix 05](appendix/05-collect-only-the-likely-words.md).

Violated when: a row, a seed and settings give another token than a complete sort does.

### D9: Min-p drops the tail before the sort

With min-p on, the sampler first drops the words that are clearly below the limit, comparing scores instead
of weights, then sorts the rest and applies the exact limit. The first cut sits below the limit by a margin
for rounding, which grows with the best score and with the logarithm of min-p, so it cannot drop a word the
exact limit would keep. A min-p below the smallest normal float has weights that round too coarsely for that
margin, so it skips the first cut ([appendix 07](appendix/07-min-p-before-the-sort.md)).

Comes from: a measurement ([pull request 1750](https://github.com/ohdearquant/lattice/pull/1750)), and a defect it brought, where the first cut lost the
last valid word (appendix 07).

Violated when: the first cut removes a word that the exact limit keeps.

### D10: Random numbers and seeds

The sampler draws one number for each token it does not choose greedily, from the xorshift64 generator with
the shifts 13, 7 and 17, and uses its upper 24 bits as a number from 0 up to but not including 1. The
generator is small and fast, and it must not be used for secrets.

The first state of the generator is the seed of the request after one step of SplitMix64. Without that step every seed
from 1 to 1,023 began with a draw of exactly 0, which is the most likely word at any temperature, because xorshift64
moves the few set bits of a small number only a little. The function `seeded_state` makes the state for both entries of
D1 and for every decoder, on the CPU and on the GPU. Seed 0 is a seed like any other. One seed in 2^64 mixes to zero,
which the generator never leaves, and takes the state 1 instead. A request without a seed takes the clock as its seed.
Checking a sampled draft has a random stream of its own ([GEN0002](../0002-speculative-decoding/ADR.md), D5).

Comes from: the generator and its 24 bits are from release 0.3.0, which gave both entries the same ones. The mixing is
from a defect, [issue 4221](https://github.com/ohdearquant/lattice/issues/4221).

Violated when: a run with a seed cannot be repeated, neighbouring seeds begin with nearly the same draw, or two paths
draw a different count of numbers for the same rows.

### D11: The row is copied only when it has to change

The sampler reads the caller's scores in place and copies them only when a repetition penalty with a history,
or the cut by standard deviations, may change them. Its work buffers are kept from one token to the next. In a
chat reply with a random choice and no grammar, the Metal decoder of Qwen3.5 lets it read the GPU's buffer
itself ([appendix 06](appendix/06-read-the-row-in-place.md)).

Comes from: a measurement, appendix 06.

Violated when: the sampler copies a row that neither a penalty nor the cut can change.

### D12: Selecting on the GPU is opt-in until it is faster

The Metal decoder of Qwen3.5 chooses from the complete row on the CPU unless `LATTICE_COMPACT_TOPK` is set. With
it the GPU returns the best 1, 8, 16, 40 or 64 scores, for the matching `top_k`, and for a `top_p` below 1 only
if `LATTICE_COMPACT_TOPP_APPROX` is set too. For `top_k` 50 the second switch is `LATTICE_COMPACT_TOPK_SELECT`,
whatever `top_p` is. A request with a grammar, with token log probabilities, or with a penalty and a history
always reads the complete row.

The scores the GPU returns go through the later steps of D2. With `top_k` 1 the GPU returns one score. Its word
is the token, and no random number is drawn, as in D5.

The GPU becomes the default for a device and a setting once a measurement there shows it faster with the same tokens and
the same random state. A selection that only comes near the exact one stays opt-in.

Comes from: a measurement, [appendix 03](appendix/03-selection-on-the-gpu.md).

Violated when: a request without these switches chooses from a row the GPU has cut, with no such measurement, or the GPU's one score for
`top_k` 1 moves the random state.

## Alternatives

- **Sort the complete row for every token.** This is the plain method and the tests hold the sampler to it. It
  loses on time: about 20.1 ms per token against 4.1 in the same run
  ([appendix 05](appendix/05-collect-only-the-likely-words.md)). It stays as the way back in D8.
- **Select on the GPU by default.** The GPU took 2.5 to 3 times as long as the CPU
  ([appendix 03](appendix/03-selection-on-the-gpu.md)).
- **Skip only the exponential of rejected words.** The time did not change, because the sort came first
  ([appendix 02](appendix/02-skip-the-exponential.md)). It led to D9.
- **Always apply a top-k before top-p.** It bounds the work, and it changes the text of a caller who turned
  top-k off. D8 bounds the work without changing the text.
- **A window of recent words for the penalty.** It bounds the work per token, and it stops penalising a word
  that the prompt repeats further back.
- **A cryptographic random generator.** Nothing here protects a secret, and a run with a seed has to be
  repeatable. Its cost was not measured.

## Consequences

- With top-k off and top-p 0.9, a token of Qwen3.5 0.8B takes 4.06 ms on an M5 Pro, against 3.14 with top-k 50
  ([appendix 09](appendix/09-processes.csv)). The timings of the sampler alone are in
  [appendix 10](appendix/10-benches.csv), [appendix 11](appendix/11-steps-m5.csv) and
  [appendix 12](appendix/12-steps-m6.csv).
- One and the same program decodes at one of two speeds on an M5 Pro, about a quarter apart. A timing of the
  sampler has to allow for that ([appendix 08](appendix/08-two-decode-speeds.md),
  [appendix 13](appendix/13-two-speeds.csv)). With top-k off, the processes measured there ran at the slow one.
- A row whose scores lie close together gains little, because nearly every word is likely
  ([appendix 05](appendix/05-collect-only-the-likely-words.md)).
- D2 to D7 and D10 define which text a seed gives. A change to one of them changes the text of saved seeds and
  belongs in the release notes. D8, D9 and D11 change only time and memory, and each can be taken out alone.
- On rows where most words are likely, the sampler keeps a list of the whole vocabulary, 8 bytes per word,
  about 2 MB per thread for Qwen3.5.
- The callers include the CPU and Metal decoders of Qwen3.5, Gemma 4 and Inkling 2.

## Evidence

- D1 test `crates/models/qwen35/src/model/qwen35/sampling/tests.rs::cross_path_parity_sampler_vs_sample_token`
- D1 test `crates/models/qwen35/src/model/qwen35/sampling/tests.rs::cross_path_parity_with_logit_ties`
- D2 test `crates/arch/src/sampling/tests.rs::min_p_runs_before_top_p_and_renormalizes_survivors`
- D2 test `crates/arch/src/sampling/tests.rs::min_p_interacts_with_penalty_temperature_top_k_and_top_p`
- D2 test `crates/arch/src/sampling/tests.rs::top_n_sigma_runs_after_repetition_penalty`
- D3 test `crates/arch/src/sampling/tests.rs::test_sample_top_p_invalid_top_p_normalized`
- D3 test `crates/arch/src/sampling/tests.rs::test_top_k_zero_is_no_filtering_not_token_zero`
- D3 test `crates/arch/src/sampling/tests.rs::test_penalized_logit_invalid_penalty_is_noop`
- D4 test `crates/arch/src/sampling/tests.rs::test_penalty_applied_exactly_once_for_repeated_history_token`
- D4 test `crates/arch/src/sampling/tests.rs::test_uncapped_history_penalizes_tokens_beyond_64`
- D4 appendix 01
- D5 test `crates/arch/src/sampling/tests.rs::test_temperature_degenerate_predicate`
- D5 test `crates/models/qwen35/src/model/qwen35/sampling/tests.rs::test_greedy_tie_break_is_first_wins`
- D5 test `crates/models/qwen35/src/forward/metal_qwen35/inner/min_p_compact_sampling_tests.rs::compact_top_one_preserves_rng`
- D6 test `crates/arch/src/sampling/tests.rs::test_sampler_nan_fails_closed_to_argmax`
- D6 test `crates/arch/src/sampling/tests/dense_top_p.rs::dense_poison_never_consumes_a_draw`
- D6 test `crates/models/qwen35/src/forward/metal_qwen35/inner/min_p_compact_sampling_tests.rs::compact_and_complete_rows_leave_the_same_random_state`
- D7 test `crates/arch/src/sampling/tests.rs::test_select_top_k_full_vocab_parity`
- D7 test `crates/arch/src/sampling/tests.rs::test_select_top_k_tie_breaking`
- D8 test `crates/arch/src/sampling/tests/dense_top_p.rs::dense_first_sum_keeps_a_weight_above_half_an_ulp`
- D8 test `crates/arch/src/sampling/tests/dense_top_p.rs::dense_tail_stays_available_to_both_cdf_passes`
- D8 test `crates/arch/src/sampling/tests/dense_top_p.rs::dense_exceptional_maxima_use_the_original_path`
- D8 test `crates/arch/src/sampling/tests/dense_top_p.rs::dense_collection_respects_top_k_and_min_p`
- D8 appendix 04
- D8 appendix 05
- D9 test `crates/arch/src/sampling/tests.rs::min_p_prefilter_sort_matches_full_sort_prefix`
- D9 test `crates/arch/src/sampling/tests/dense_top_p.rs::min_p_subnormal_threshold_preserves_the_last_positive_weight`
- D9 bench `crates/inference/benches/inference_perf.rs`
- D9 appendix 07
- D10 test `crates/arch/src/sampling/tests.rs::uniform_f32_from_u64_is_always_in_unit_interval`
- D10 test `crates/arch/src/sampling/tests.rs::dense_sampling_draws_only_when_it_has_to_choose`
- D10 test `crates/arch/src/sampling/tests.rs::first_draws_of_small_seeds_are_spread_evenly`
- D10 test `crates/arch/src/generation_helpers_tests.rs::a_request_and_a_sampler_start_from_the_same_mixed_seed`
- D10 test `crates/models/qwen35/src/model/qwen35/sampling/tests.rs::canonical_rng_streams_match_across_sampling_paths`
- D10 test `crates/models/qwen35/src/forward/metal_qwen35/inner/min_p_compact_sampling_tests.rs::compact_top_one_preserves_rng`
- D11 test `crates/arch/src/sampling/tests.rs::dense_sampling_matches_reference_and_borrows_clean_rows`
- D11 test `crates/models/qwen35/src/decoder/qwen_metal.rs::sampled_prefix_decode_matches_owned_rows_without_copying_each_step`
- D11 appendix 06
- D12 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/decode_attention.rs::sampling_route_block_helper_gate`
- D12 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/decode_attention.rs::sampling_route_plan_composes_block_first_then_legacy_fallback`
- D12 test `crates/models/qwen35/src/forward/metal_qwen35/inner/min_p_compact_sampling_tests.rs::compact_top_one_preserves_rng`
- D12 appendix 03

## Open

- D11: the Metal decoder still copies the row out of the GPU's buffer for the first word of a reply, for greedy
  chat replies, for requests with a grammar, and in its other entries except for direct greedy decoding.
  `lattice-model-qwen35`.
- D8: for scores that lie close together, today's sampler was never timed against a complete sort on one
  machine. `lattice-arch`.
- D12: the extra switch for `top_p` below 1 may not be needed, because D2 applies top-p to what top-k left on
  the CPU as well. No test compares the two. `lattice-model-qwen35`.
- D12: the measurement behind A1 is from an M2 Max and its raw log is not in the repository. It has not been
  repeated on a newer GPU. `lattice-model-qwen35`.

## References

| No. | File                                                                                | Kind     | What it is                                                                |
| --- | ----------------------------------------------------------------------------------- | -------- | ------------------------------------------------------------------------- |
| 01  | [01-drop-the-set-of-used-words.md](appendix/01-drop-the-set-of-used-words.md)       | evidence | A simpler penalty, no gain in time                                        |
| 02  | [02-skip-the-exponential.md](appendix/02-skip-the-exponential.md)                   | evidence | Skipping work after the sort, no gain                                     |
| 03  | [03-selection-on-the-gpu.md](appendix/03-selection-on-the-gpu.md)                   | evidence | Choosing on the GPU, slower than the CPU                                  |
| 04  | [04-sort-only-the-likely-words.md](appendix/04-sort-only-the-likely-words.md)       | evidence | 19.4 to 5.6 ms per token, slower on three made-up rows                    |
| 05  | [05-collect-only-the-likely-words.md](appendix/05-collect-only-the-likely-words.md) | evidence | 5.7 to 4.1 ms per token, one limit missed                                 |
| 06  | [06-read-the-row-in-place.md](appendix/06-read-the-row-in-place.md)                 | evidence | No copy of the row, about 1% with top-k 50                                |
| 07  | [07-min-p-before-the-sort.md](appendix/07-min-p-before-the-sort.md)                 | evidence | Min-p before the sort, and the error it brought                           |
| 08  | [08-two-decode-speeds.md](appendix/08-two-decode-speeds.md)                         | evidence | One program decodes at two speeds, and how the timings allow for it       |
| 09  | [09-processes.csv](appendix/09-processes.csv)                                       | evidence | 552 timed processes, for 01, 04, 05, 06 and 08                            |
| 10  | [10-benches.csv](appendix/10-benches.csv)                                           | evidence | The existing sampler benches before and after 04, 05 and the repair in 07 |
| 11  | [11-steps-m5.csv](appendix/11-steps-m5.csv)                                         | evidence | The sampling step alone on an M5 Pro, for 05                              |
| 12  | [12-steps-m6.csv](appendix/12-steps-m6.csv)                                         | evidence | The sampling step alone on an M6, for 04                                  |
| 13  | [13-two-speeds.csv](appendix/13-two-speeds.csv)                                     | evidence | 104 processes that look for the cause in 08                               |

- Nucleus sampling: Holtzman et al., 2019, <https://arxiv.org/abs/1904.09751>
- Min-p: Nguyen et al., 2024, <https://arxiv.org/abs/2407.01082>
- The cut by standard deviations: Tang et al., 2025, <https://aclanthology.org/2025.acl-long.528/>
- Xorshift generators: Marsaglia, 2003, Journal of Statistical Software
