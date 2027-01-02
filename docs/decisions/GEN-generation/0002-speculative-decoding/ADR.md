---
id: GEN0002
title: Speculative decoding
status: accepted
date: 2026-12-30
accepted: 2026-12-30
depends_on: []
amends: []
supersedes: []
amended_by: []
superseded_by: []
was: [ADR-006, ADR-050, ADR-051, ADR-052, ADR-074]
---

# GEN0002 · Speculative decoding

## Instruction

Let a decoder propose words ahead of the main model. Keep the main model in charge of what reaches
the caller. Say how far each cache has advanced, including on the last round. Use ordinary generation
by default.

This record was changed on 2027-01-02. No rule is different. What changed:

- Each decision now says where it comes from and when it is violated.
- The table of D6 and the way a converter stores the original scale are in
  [appendix 13](appendix/13-the-scale-of-a-rotated-checkpoint.md).

## Context

A target model has just chosen a token, for example `the`. It has yet to read that token. Call the
token **pending**. A second calculation can already guess `cat`. The target can read `the` and
`cat` together. If it would have chosen `dog` after `the`, keep the state after `the`, throw away
the work after it and make `dog` pending. If it agrees, the second row also tells us what comes
after `cat`. Either way we still owe the caller a check for the token limit and for a stop.

The gain depends on the cost of that extra work. On one 9B target, checking five rows together took
310.448 ms against 50.327 ms for a single ordinary step ([appendix 01](appendix/01-five-row-verification.md)).
Even five useful tokens would lose time. On another target, skipping a row when the draft was wrong
helped on every recorded comparison, but ordinary generation still won
([appendix 04](appendix/04-skip-a-rejected-row.md)).

## Assumptions

| id | statement                                                                                                          | where it was read                                                | fails with it |
| -- | ------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------- | ------------- |
| A1 | The same target inputs and state give the same greedy choice, including at a tie.                                  | Greedy replay tests in Evidence                                  | D1, D4        |
| A2 | In a sampled round the recorded draft scores describe the distribution that proposed each token at its own prefix. | The draft and verification steps in `mtp_verify_draft_with_seed` | D5            |
| A3 | The preserved scale belongs to this checkpoint and precedes fusion.                                                | The QuaRot writer and the load checks in D6                      | D6            |
| A4 | Returning only the agreed tokens can leave internal state ahead of the reply.                                      | [Appendix 05](appendix/05-two-ways-to-count-a-round.md)          | D8            |
| A5 | The cost of checking the draft can outweigh the saved work even when many guesses are right.                       | [Appendix 03](appendix/03-two-metal-verifiers.md)                | D9            |

## Decisions

### D1 · What a draft can change

A guess can change which rows the target computes together. For greedy decoding, accept the longest
prefix of guesses that match the target's first maximum at each step. On disagreement, take the
target's choice at the first mismatch. On full agreement, the last target row supplies the next
choice. Check a sampled draft by D5. A guess alone can neither end a reply nor authorize a token.

Keep the token count the caller sees separate from the number of proposals, verifier calls and
rows processed. Verify a change against the ordinary path with the same weights, settings, input
and stopping rules.

Comes from: two defects. The check of a greedy draft drew random numbers, so a greedy reply changed from run to run ([#286](https://github.com/ohdearquant/lattice/pull/286)).
The first guess of a prompt lookup was never checked ([#243](https://github.com/ohdearquant/lattice/issues/243)).

Violated when: a greedy reply with a draft differs from the ordinary reply, or a guess nobody checked reaches the caller.

### D2 · Which requests can speculate

Prompt lookup has its own explicit calls (D3). The following switches apply to direct Qwen3.5
Metal generation through `MetalQwen35State::generate`. Both automatic choices require temperature
at most zero, top-k at most one, repetition penalty one, dense scores, and no grammar, stop strings,
reasoning budget or log probabilities. A list of stop token ids is allowed.

| Choice in order              | Further requirements                                                                      | Work done                                                                  |
| ---------------------------- | ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Multi-token prediction (MTP) | A loaded head and an enabled request                                                      | The head predicts one token. The target normally checks rows in sequence.  |
| Self-speculation             | `LATTICE_SELF_SPEC`, recurrent checkpoints and at least one active linear attention layer | Draft with the Gated DeltaNet (GDN) path, then check with the full target. |
| Ordinary generation          | Neither choice applies                                                                    | Use the ordinary session.                                                  |

An explicit `enable_mtp` decides the MTP request. If unset, use `LATTICE_MTP`. A missing switch,
an empty value, `0`, `no`, `false` or `off` disables an environment switch after trimming whitespace
and ignoring ASCII case. Other values enable it. Turning MTP off still leaves the second choice
available. Set the session's MTP flag before target prefill. Clear it if that prefill fails. Before
the first proposal, build the prediction head's own keys and values from the prompt.

With MTP selected, `LATTICE_MTP_BATCH` selects a separate two-row matrix verifier only when no
LoRA adapter is loaded. That verifier uses base projections and requires dense feed-forward layers.
Its mixture-of-experts arm panics. Keep it experimental. Report the selected route even when
comparing it with the default verifier. The [shared decoder decision, D6](../../../adr/ADR-090-shared-decoder-generation.md#d6-mtp-has-a-bounded-compatibility-exclusion-not-a-universal-driver-capability)
sets the boundary between the shared speculative loop and this separate verifier.

The ordinary direct session refuses a request assigned to either speculative route. Ordinary
streaming runs its own ordinary loop. Cross-turn prefix streaming checks log probabilities and
then rejects an enabled MTP request **before tokenization**, even when the checkpoint or sampling
settings would prevent direct MTP. Setting the self-speculation switch alone does not trigger that
refusal or enable a speculative loop on the prefix path. Trace the entry actually called before
attributing any of these timings to a server.

Comes from: the switches and limits that the routes had when they moved onto one shared loop ([#1859](https://github.com/ohdearquant/lattice/pull/1859)). The limit on adapters is
from a defect: the matrix verifier checked against the base model while drafting used the adapter.

Violated when: a request that fails one of the requirements above is drafted for, or a request that does not ask for a draft gets one
without its switch.

### D3 · Where the first score comes from

Look for a suffix of the history in the original prompt, longest first down to two ids. Cap the
search length at 64 and at the configured maximum. At each length use the first occurrence. Copy
up to the requested number of tokens that follow it, trying a shorter match if there is no
continuation. The history grows, the source prompt stays fixed.

- The free function `generate_with_speculation` requires a nonempty prompt. The first callback
  receives the final prompt token at position `prompt.len()`. Reserve one position for the target
  choice after the accepted prefix. With `r` places left, verify at most `r - 1` guesses. The
  callback runs for the round before the caller filters out the end-of-sequence token (EOS), so
  it can see tokens beyond the visible reply.
- The Metal method checks the prompt and vocabulary even at zero allowance. Zero then returns
  without resetting the session. Otherwise check context capacity, reset and prefill through the
  fallible target entry. The first decision uses the prefill scores. Process every emitted
  non-EOS token once at its own position, including the last allowed token. Return a prefill or
  step error to the caller.

Comes from: the loop of release 0.4.0 that made prompt lookup give the greedy reply
([#258](https://github.com/ohdearquant/lattice/pull/258)). The limit of `r - 1` guesses is from a defect: one word asked for cost five calls of
the target ([#2491](https://github.com/ohdearquant/lattice/pull/2491)).

Violated when: the callback gets a position beyond the prompt and the allowance, or the first word is chosen from anything but the
scores after the prompt.

### D4 · Where to stop

In the shared speculative loop take the smaller of the output allowance and any total cap. A
zero cap returns a length stop without reading the first candidate. EOS or a configured stop id
as the first candidate gives an empty reply. Check cancellation before each round. Offer the
committed ids in order. A stop beyond the limit cannot change a length stop into EOS. If the
round reports a full cache, that takes precedence over an exactly filled length limit.

- **Serial MTP.** Draft from the pending token. Advance the target on that token and compare
  its choice with the proposal, including a proposed stop. Only on agreement advance the target
  again and append the accepted row to the prediction cache using the pending token's hidden
  state. On a miss there is no rejected target row to undo. Clip the reply after these steps.
- **Batch MTP.** Check both rows in one call. On rejection recover the state after the pending
  token (D7). This loop applies the effective cap itself.
- **GDN draft.** Save the recurrent state before drafting. Exclude the first proposed stop and
  everything after it. This applies even to a stop at the first guess. Truncate the remaining
  draft to at most `r - 1` **before verification**. The drafting work itself can go farther.
  Restore the starting state and check the pending token followed by the retained guesses.
  On a miss keep the pending token and the accepted prefix. The target decides whether to stop.

A route that lacks space for its verification window can return the pending id and report a full
cache without processing that id. There is no rule that a returned token always occupied a row.

Comes from: two defects. A round with little room left kept words past the allowance ([#2495](https://github.com/ohdearquant/lattice/pull/2495)), and a guessed stop stayed in the
state ([appendix 09](appendix/09-verification-boundaries.md)).

Violated when: a GDN round checks a guess beyond the room that is left, or a stop behind the limit turns a length stop into EOS.

### D5 · How to check a sampled draft

The generic verifier has a different interface from direct greedy MTP. At a configured draft length
below two, `mtp_verify_draft_with_seed` returns the first maximum of the supplied target scores and
does no forward work. Otherwise it needs finite positive temperature with a finite reciprocal.
Use one SplitMix64 stream for drafting and verification. Zero and an omitted seed both select
the fixed default. The shorter call `mtp_verify_draft` omits the seed.

For a draft of length `n`, supply the initial target scores and one target row **after** each
proposed token. Compare the first proposal to the initial scores and proposal `i` to the preceding
target row thereafter. Reserve the last row for a bonus on full acceptance. Use the same nonempty
vocabulary throughout. For sampling, also supply one draft row per proposal. Scores may be finite
or negative infinity with at least one finite score per row. When the reciprocal temperature exceeds
one, subtract the maximum first to avoid overflowing the largest score during scaling.

1. Let `p` be the target probabilities at this position and `q` the probabilities used to propose
   token `x`, at the same temperature. Accept when a fresh uniform draw is below
   `min(1, p[x] / q[x])`. A nonpositive `q[x]` gives zero acceptance.
2. At the first rejection, draw once from the positive part of `p - q` normalized to sum to one.
   Use the target maximum if the remaining mass is zero. Return the correction and discard the suffix.
3. On full acceptance draw the bonus from the last target row. The generic MTP result keeps an
   accepted EOS through that position and suppresses the bonus or correction after it. The output
   policy separately decides what the caller sees.

The stand-alone `rejection_sample_draft` accepts a `greedy` flag. In that mode it uses D1, ignores
the draft scores and draws nothing. With sampling and no seed it uses the clock. A correctly shaped
empty draft returns no bonus. Passing zero temperature to the generic multi-token call does not
select this greedy helper.

Comes from: the published method of speculative sampling (Leviathan et al., 2022, <https://arxiv.org/abs/2211.17192>) for the steps
1 to 3. The common temperature is from a defect ([#388](https://github.com/ohdearquant/lattice/issues/388)), and the mixed seed from
[appendix 10](appendix/10-the-first-draw.md).

Violated when: over many seeds the words of a sampled reply do not follow the distribution of the target, or `q` is not the
distribution the guess was drawn from.

### D6 · Which hidden state belongs to a token

The prediction head reads a token and the hidden state that predicted it. The embedding and hidden
state must be in the basis of the head. A per-channel scale generally changes meaning under a rotation.

For a rotated Metal checkpoint, undo the residual rotation on both inputs. Apply the target's final
normalization when its original scale is available, then use the head's separate embedding and hidden
normalizations with the shifted gain `1 + g`. Concatenate embedding first. Use the text position for
the head's partial rotary embedding. Rotate its normalized output back before using the shared output
projection. Use the same input convention for prompt rows and accepted rows. Which scale a checkpoint offers,
and how a converter keeps it, is in [appendix 13](appendix/13-the-scale-of-a-rotated-checkpoint.md).

Use `quarot_seed` from `quantize_index.json` with `quarot_rotation_seed` from the config as fallback.
A bare array supplies no seed. An object without a seed in either place is an error. This runtime
also refuses artifacts requiring online R3/R4 rotations.

The generic verifier has its own row contract. The caller supplies the predictor for the current
input. Read the target's last hidden state **before** verification for the first accepted proposal.
For accepted proposal `k` numbered from one, use verification row `k - 2` when `k > 1`. If both
the last state and the rows are available, retain the current input row and rebuild accepted rows
up to cache and position capacity. Otherwise keep the drafted cache up to its starting cursor plus
the accepted count. The rotated Metal target supplies no hidden rows through this generic interface.

Comes from: two comparisons. Taking the row after the right one failed at position 7
([appendix 11](appendix/11-the-predicting-row.md)), and the input after the final normalization had more guesses accepted
([appendix 12](appendix/12-before-or-after-normalization.md)).

Violated when: a token is paired with a hidden state that already includes it, or a scale for each channel is applied to a rotated
state.

### D7 · What to restore after a mismatch

An attention cursor alone cannot restore a recurrent decoder. The key and value (KV) positions,
GDN matrices, convolution history and any prediction cache must describe the same retained work.

| Verification            | State to retain                                                                                                                                                                                                  |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Serial single-token MTP | The pending row on rejection. Only an agreed proposal gets a second target step.                                                                                                                                 |
| GDN draft               | Slot zero holds the initial recurrent state. Slot `j` holds the state after `j` full target steps. After `a` accepted proposals restore slot `1 + a`, including the pending token.                               |
| Two-row batch MTP       | Save the starting slot and remember the pending id and position. On rejection restore the starting slot, replay the pending token and set the prediction cursor from its **pre-draft** value plus one.           |
| Generic MTP             | Roll the target back to its starting position plus the accepted count. Its starting position already accounts for the current token. Keep the accepted recurrent prefix there. Apply D6 to the prediction cache. |

Do not overwrite a partially accepted prefix with the entire starting snapshot. During generic error
recovery after the target advances, restore the old recurrent snapshot only if rollback succeeded
and the target reports the starting position. Recovery can itself fail. Discard and rebuild an
uncertain context after an error.

Comes from: two defects. An error after the target had advanced left its caches ahead ([#282](https://github.com/ohdearquant/lattice/issues/282)), and after a rejected guess the
cursor of the prediction cache stood in the wrong place (release 0.9.0).

Violated when: after a rejected guess or an error the next scores differ from a fresh run over the words that were kept.

### D8 · Which state may be used again

Keep speculative state local to the generation. In a fixture starting at zero, a one-token
allowance and an accepted stop id each yielded one visible token while **both** cursors ended at
two ([appendix 05](appendix/05-two-ways-to-count-a-round.md)). At a full cache D4 allows the
opposite discrepancy. The shared loop marks a successful, uninterrupted finish as reusable.
The Metal speculative session finishes its metrics regardless of that flag. It does not reconstruct
the visible prefix. These examples do not show an error in cross-turn service, whose entry follows D2.

Comes from: [appendix 05](appendix/05-two-ways-to-count-a-round.md), where two short replies left the state ahead of the text.

Violated when: a later request starts from a speculative state as if it held exactly the words of the reply.

### D9 · What would justify a new default

First check the weights and the actual route. Use `LATTICE_MTP_VERBOSE` or
`LATTICE_SELF_SPEC_VERBOSE` to see the route marker and counters. For a greedy run compare every output id, stop
reason and the continuation from retained state. For sampling check the distribution conditional
on the same prefix and the seed contract. Then measure elapsed time per delivered token on
paired prompts with the same model, cache settings and machine. Keep prompt processing, first
token, generation and total time separate. Count draft steps, verified rows, corrections, retries
and accepted tokens. The generic `target_forwards` counts one verification call even when the
target executes several forwards inside it.

Ordinary generation stays the default. Both one-token verifiers lost on both recorded prompts
([appendix 03](appendix/03-two-metal-verifiers.md)). Reopen deeper or branching prediction only
after checking the input convention on the intended weights and finding a repeatable gain at one
proposal on a named workload. Measure the recurrent draft independently.

Comes from: [appendix 03](appendix/03-two-metal-verifiers.md) and [appendix 04](appendix/04-skip-a-rejected-row.md), where
ordinary generation was faster on every prompt recorded there.

Violated when: a speculative route becomes the default without a paired time per delivered token on a named workload.

## Alternatives

**Use prompt hits as the speed estimate.** By inspection, the Metal prompt lookup loop still
advances the target once for every emitted non-EOS token, even on a perfect match. A hit alone
saves no such step. This is a count from the loop, with no timing run.

**Increase the batch size or change the matrix kernel first.** The small batches tested in
[appendix 02](appendix/02-small-batches.md) missed their cost target. A new kernel can reopen
this choice if the measured time with all rows and repairs included clears D9.

**Restore the starting snapshot on every miss.** This loses any agreed prefix. Saving only
per-row factors also requires a base state, and replay can round differently. The storage and
replay estimates in [appendix 08](appendix/08-replay-cost.md) are calculations.

**Promote a head on its acceptance rate.** Changing the normalization point helped in aggregate
([appendix 12](appendix/12-before-or-after-normalization.md)), while one draft kept repeating
a newline ([appendix 06](appendix/06-a-repeat-prompt.md)). Neither outcome measures what a caller
pays per token.

## Consequences

Keeping a separate prediction cache costs memory even on a hit. Restoring recurrent layers can
cost a full target step. A shorter verification window protects the final state where it applies.
The available boundary timings could not resolve a speed difference
([appendix 07](appendix/07-timing-the-boundaries.md)). Budget the storage, the first token
and the rest of the reply separately when choosing a route.

## Evidence

- D1 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::speculative_route_default_mtp_matches_ordinary_and_is_marked`
- D1 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::speculative_route_self_spec_matches_ordinary_and_is_marked`
- D2 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::speculative_route_batch_gemm_loop_is_marked_excluded_and_never_shared`
- D2 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::rejected_mtp_prefill_clears_the_request_flag`
- D2 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/mtp_hidden_tap.rs::mtp_prefill_builds_kv_cache_from_prompt_prefix`
- D2 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/grammar.rs::generate_streaming_with_prefix_cache_rejects_active_mtp_request`
- D2 test `crates/models/qwen35/src/forward/metal_qwen35/route_predicate_tests.rs::batch_gemm_verifier_not_selected_when_adapter_loaded`
- D2 test `crates/models/qwen35/src/model/qwen35/generation_setup/tests.rs::metal_prefix_cache_streaming_contract_rejects_logprobs_before_mtp`
- D3 test `crates/models/qwen35/src/speculative/tests.rs::speculate_prefers_longest_match`
- D3 test `crates/models/qwen35/src/speculative/tests.rs::generate_with_speculation_bounds_callbacks_to_remaining_budget`
- D3 test `crates/models/qwen35/src/speculative/tests.rs::stateful_speculation_starts_from_prefill_and_forwards_final_budget_token`
- D3 test `crates/models/qwen35/src/speculative/tests.rs::stateful_speculation_stops_before_forwarding_eos_and_propagates_step_errors`
- D4 test `crates/arch/src/decoder/speculative/tests.rs::a_stop_the_limit_cannot_reach_is_a_length_stop`
- D4 test `crates/arch/src/decoder/speculative/tests.rs::a_full_cache_outranks_the_length_limit`
- D4 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::speculative_route_batch_gemm_loop_keeps_to_the_number_of_tokens_asked_for`
- D4 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/self_spec.rs::self_spec_accepted_stop_restores_committed_kv_and_gdn_state`
- D4 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::sequential_mtp_forwards_only_agreed_rows_without_checkpoints`
- D4 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/self_spec.rs::self_spec_round_respects_room_and_returns_next_at_committed_boundary`
- D4 appendix 09
- D5 test `crates/models/qwen35/src/speculative/tests.rs::rejection_probabilistic_rejects_nonfinite_logits`
- D5 test `crates/models/qwen35/src/speculative/tests.rs::spec_sampling_small_seeds_cover_both_halves_on_the_first_draw`
- D5 test `crates/models/qwen35/src/speculative/tests.rs::zero_temperature_verification_keeps_first_wins_and_greedy_prefixes`
- D5 test `crates/models/qwen35/src/speculative/tests/mtp_rejection.rs::mtp_verify_draft_with_seed_threads_temperature`
- D5 appendix 10
- D6 test `crates/quant/src/quarot/convert/tests.rs::original_final_norm_conversion_preserves_source_half_bits_and_index`
- D6 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/mtp_weight_load.rs::original_final_norm_present_selects_post_final_norm`
- D6 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/mtp_weight_load.rs::original_final_norm_absent_keeps_legacy_tap`
- D6 test `crates/models/qwen35/src/speculative/tests/mtp_rejection.rs::mtp_verify_draft_target_hidden_first_draft_row_uses_last_hidden`
- D6 test `crates/models/qwen35/src/speculative/tests/mtp_rejection.rs::mtp_verify_draft_target_hidden_partial_accept_rewrites_prefix_rows`
- D6 appendices 11, 12
- D7 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::speculative_route_rejection_restores_state_and_next_tokens_equal_ordinary`
- D7 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/mtp_hidden_tap.rs::rollback_speculative_state_to_preserves_mtp_cursor_after_k1_reject`
- D7 test `crates/models/qwen35/src/speculative/tests/mtp_rejection.rs::mtp_rejection_sampling_partial_acceptance_rolls_back_gdn_to_accepted_prefix`
- D7 test `crates/models/qwen35/src/speculative/tests.rs::mtp_verify_error_restores_target_cache`
- D7 appendix 08
- D8 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::speculative_route_stop_and_length_inside_a_verified_block`
- D8 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::speculative_route_forced_candidates_characterization`
- D8 appendix 05
- D9 test `crates/models/qwen35/src/forward/metal_qwen35/inner/tests/speculative_route.rs::real_sequential_mtp_matches_greedy_replay`
- D9 appendices 01, 02, 03, 04, 06, 07

## Conditions before multiple requests can share speculative state

1. Leave one output position. Force agreement, clip the reply and compare the state chosen for
   reuse with a fresh replay of exactly the visible prefix.
2. Force an accepted stop id. Check the reported stop, the absence of that id from the reply
   and the next scores after restoring the reusable prefix.
3. Leave too little KV space for the verification window. Check which pending id was returned,
   which rows were written, and the stop reason when the length limit also binds.
4. Interleave independent requests with agreement, rejection at different positions and
   cancellation. Compare each target and prediction cursor, recurrent matrix, convolution
   history, next scores and continued ids with a separate clean replay. Rewinding one request
   must leave every other request unchanged.

## Open

- How much can the GDN draft save on a repeated prompt once all repairs and prompt costs count?
  Measure this separately in `lattice-model-qwen35`.
- Can the Metal batch verifier return a typed error for an unsupported layer and propagate an
  invalid score layout without carrying an unchecked proposal forward? Keep these cases outside
  the supported batch configurations in `lattice-model-qwen35`.
- Can the generic verifier expose original-basis hidden rows for a rotated checkpoint with a
  preserved scale? Check D6 against a clean replay in `lattice-model-qwen35`.
- What storage and latency would the four continuation checks permit when requests share a
  device? The estimate in appendix 08 needs measurements on real mixtures of requests.

## References

| id | file                                                                                        | kind          | contents                                                                                   |
| -- | ------------------------------------------------------------------------------------------- | ------------- | ------------------------------------------------------------------------------------------ |
| 01 | [01-five-row-verification.md](appendix/01-five-row-verification.md)                         | evidence      | The verification step alone took longer than five ordinary steps.                          |
| 02 | [02-small-batches.md](appendix/02-small-batches.md)                                         | evidence      | Changing the kernel and the row group did not hit the cost target.                         |
| 03 | [03-two-metal-verifiers.md](appendix/03-two-metal-verifiers.md)                             | evidence      | Both lost every paired block on the two recorded prompts.                                  |
| 04 | [04-skip-a-rejected-row.md](appendix/04-skip-a-rejected-row.md)                             | evidence      | Serial prediction improved in all six comparisons and still lost to ordinary generation.   |
| 05 | [05-two-ways-to-count-a-round.md](appendix/05-two-ways-to-count-a-round.md)                 | evidence      | Two short requests show why a cursor alone cannot certify a reusable prefix.               |
| 06 | [06-a-repeat-prompt.md](appendix/06-a-repeat-prompt.md)                                     | evidence      | Changing the input normalization and the projection precision left the repeated proposals. |
| 07 | [07-timing-the-boundaries.md](appendix/07-timing-the-boundaries.md)                         | evidence      | The measurements did not resolve a difference for either fix.                              |
| 08 | [08-replay-cost.md](appendix/08-replay-cost.md)                                             | evidence      | A snapshot still costs space and a replay can change a rounded value.                      |
| 09 | [09-verification-boundaries.md](appendix/09-verification-boundaries.md)                     | evidence      | Two failing examples locate the boundary just before verification.                         |
| 10 | [10-the-first-draw.md](appendix/10-the-first-draw.md)                                       | evidence      | A small seed sweep exposed a biased first choice.                                          |
| 11 | [11-the-predicting-row.md](appendix/11-the-predicting-row.md)                               | evidence      | Moving the predictor one row later failed the position check.                              |
| 12 | [12-before-or-after-normalization.md](appendix/12-before-or-after-normalization.md)         | evidence      | After normalization, two configurations accepted more proposals in aggregate.              |
| 13 | [13-the-scale-of-a-rotated-checkpoint.md](appendix/13-the-scale-of-a-rotated-checkpoint.md) | specification | Which input the prediction head gets, and how a converter keeps the original scale.        |
