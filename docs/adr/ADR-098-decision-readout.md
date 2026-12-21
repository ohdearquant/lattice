# ADR-098: A multi-slot decision read-out and a `/v1/systemone` endpoint

**Status**: Accepted (2026-11-25)\
**Date**: 2026-10-10\
**Amended**: 2026-10-12 (decision 6 names the checkpoint's `decider_config.json`; the letter table in decision 3 and
the served prompt layout in the context corrected); 2026-11-16 (decision 7 names the reference scorer. This was
written after the first 300-request comparison had run: 2 of 300 rows differed, and both differences came from the
reference server's shared-prefix path. Decision 7 also records the repeat of the re-scored reference answers and
the comparison's result against them); 2026-11-18 (decision 2 and the Consequences record the path the `/v1/systemone`
route ships with); 2026-11-18 (decision 2 records the paired measurement of the CPU host's shared-state prefill against
per-row scoring); 2026-11-25 (accepted: decision 7 records the 2,000-request sample result and the precision of each
reference answer set, and decision 8 points at the latency table); 2026-12-16 (decision 7 records the comparison the
Metal worker's Q8_0 read-out is held to)\
**Extends**: ADR-097\
**Crate**: lattice-inference

<!-- deno-fmt-ignore-start -->

## Context

This record serves an instruction from the maintainer, at the console, 2026-10-10 15:09 and 15:27 (UTC-4):

> on mac, the metal prefill is still slow, we will need to do a lot of work over there, I do wanna support those inside lattice, dig into these, do some research, you keep on playing with these then, lmk when you have a proper bench of various 'system one' models from hugging face first

> plan stuff out, and make very detailed items, ［…］ and write down the plan, ［…］ maybe write some adr as well

［…］ marks two elided clauses concerning internal work assignment. The complete instruction is held in the
maintainer's internal record.

<!-- deno-fmt-ignore-end -->

This ADR serves the "support those inside lattice" part: how a decision model of this class is asked a question
through lattice. The benchmark of public checkpoints that the instruction asks for first is measurement work, not a
design decision, and is not recorded here.

A class of small models answers typed questions about a state (choose one of N options, yes/no, a score on an
ordered scale) with one forward pass and no decoding: the answer is a probability over the options read off the
model at a known position. Publicly: Mapika `decider-{0.8b,2b,4b}` (full fine-tunes of Qwen3.5-Base; decider-0.8b
and decider-2b as served by their published configs put the state first and ask one question per prompt, ending in an
`Answer: (` slot; the read-out at the slot is the `lm_head` rows of the option-letter tokens, A-Z then two-letter
tokens up to 255 options, softmax at a fitted temperature),
autotrust `JEV-9B` / `JEV-27B` (frozen base + LoRA r=16 + a 24-slot fp32 head read at the last token of a bare
template, per-kind temperatures), and a public benchmark (the Decision Index: 110,201 requests over 37-42
benchmarks, chance-corrected skill, an HTTP wire format `POST /v1/systemone` with `{model, state, questions}` and
per-option probabilities in the answer). About 116 models have been submitted; the strongest open ones at 0.8B-2B
sit on Qwen3.5 backbones lattice already runs. The decider reference server's `independent: false` setting
packs every question into one prompt with one `Answer k: (` slot per question; that is the multi-slot form
decisions 1 and 2 serve, and lattice's request layer refuses it until it has a reference golden.

When this proposal was written, at `80d45e0184f48f24b630f0e06471085cd5268529`:

- ADR-097 already provides the one-question case: `score_option_letters(prompt_ids, letter_ids)` on the CPU
  (`model/qwen35/eval.rs:161`) and on Metal (`forward/metal_qwen35.rs:7892`) resets the state, runs one prefill and
  reads the last-position logits at the given letter ids, returning `OptionScores { logits, probs, label_mass }`.
  Letters resolve through `option_scoring::resolve_option_letters`, which accepts `A..Z` and refuses any letter
  that is not exactly one token. Scores are uncalibrated by contract (ADR-097 decision 6), and ADR-097 leaves
  sharing one prefill across several questions out of scope.
- Metal also has a prefill that returns the final hidden states (`forward/metal_qwen35.rs:7941
  forward_prefill_with_hidden`) and an all-position logits prefill (`:8025 forward_prefill_all_logits`, which refuses
  a multi-token prompt while a LoRA adapter is active).
- Serving exposes `/v1/chat/completions` with `logprobs`/`top_logprobs` (at most 20, next-token only, through the chat
  template: `serve/contract.rs normalize_logprobs`, `serve/mod.rs format_normalized_chat_template`),
  `/v1/embeddings` and `/v1/lora*`. There is no template-free token-id entry on the serving path, no read-out at
  positions other than the last, no letter table past `Z`, no decision-head loader and no `/v1/systemone`.

So a decider checkpoint loads (it is a plain `Qwen3_5ForCausalLM`; to be verified) and can be asked one question per
prefill through a library call, but not the several questions its prompt layout carries, and not over HTTP. The cost
of this class is the prefill (the output is a fixed handful of numbers), so serving it well on Apple silicon is a
Metal prefill problem, and the public benchmark measures exactly that.

## Decision

1. **Generalize ADR-097's scorer from the last position to N slot positions.** One primitive below the serving
   layer, `prefill_readout(input: PrefillInput, slots: &[usize], rows: &[u32]) -> Vec<Vec<f32>>`: one prefill, the
   final (post-norm) hidden state gathered at each slot position, and one logit vector per slot over the `lm_head`
   rows named in `rows`. On the CPU path each slot's values are read out of the full-vocabulary projection, computed
   with the same call `forward_step` makes, because the CPU kernels round each element differently depending on the
   number of rows in the product: measured at the first implementation, a rows-only product differed from the full
   one by 2 ULP on macOS (Accelerate, at fixture size) and by up to 1344 ULP on aarch64 Linux (tiled full product,
   direct restricted one), so it could not reproduce `score_option_letters` bitwise, which is this decision's own
   control. The Metal path projects onto `rows` only. `PrefillInput` is raw token ids, and also the multimodal
   sequence the vision runtime already builds (image tokens and M-RoPE positions) when a state carries an image, so
   that image states are an input change later rather than a second primitive. Metal and CPU implement the same
   signature. `score_option_letters` stays as it is, with its callers and its bitwise tests; it is the case
   `slots = [last]`, `rows = letter_ids`, and those tests are the control that the general path reproduces it.
2. **`rows` is per request, not per question.** A request names one row list shared by every slot, at most 255
   distinct token ids, never the full vocabulary; the result is slots x rows, computed one slot at a time so that each
   slot equals the single-position scorer at that position. Each question reads its own subset of those logits (for
   the decider layout, the first n entries of the letter table for an n-option question), so a single question has at
   most 255 options and a request with many questions still reads at most 255 rows.

   A worker scoring failure answers 500 with code `internal_error` and message `scoring failed`. The response omits
   the worker's diagnostic. The server writes the diagnostic to standard error.

   As shipped, the `/v1/systemone` route does not call `prefill_readout`. The decider-0.8b prompt layout gives each
   question its own prompt (the state followed by that question), so the route submits one option-scoring row per
   question and reads the last position of each. On the CPU host a row is scored by `score_option_letters_batched`,
   or by `score_option_letters_after_prefix` from the state prefilled once when the request's rows share it.
   On the Metal worker the first row supplies the common prefix. The worker rounds it down to the model's scoring
   alignment and shortens it until no suffix is one token long. With more than one row and a nonempty kept prefix it
   prefills once, retains the recurrent state and KV rows, and scores each continuing suffix from that state. If there
   is no usable prefix, or the prefill reports an unsupported model, it scores whole rows. Scoring restores the base
   model before the request. Each row reads only its own question's letter rows. The acceptance runs of decision 7
   used the route as it stood at the time of the run.
   `prefill_readout` is the primitive for a layout with several slots in one sequence and for a decision head
   (decision 4); no served route uses it yet.

   The CPU host's shared-state prefill was measured against per-row scoring after it shipped, on the scoring calls the
   CPU host makes (the HTTP layer and the worker queue were not in the timed region), on a 16-core Linux x86_64 host
   with 8 threads and the decider-0.8b checkpoint. Each request ran three arms back to back in rotating order (the
   shared path, per-row scoring, and per-row scoring again as the A/A control), three measured rounds after a warmup
   round. On the first three requests with more than one row in a 2,000-request sample, the shared path took 0.562 and
   0.563 of the per-row time on two 2-row requests sharing about 2,020 of about 4,500 row tokens, and 0.875 on a 32-row
   request sharing 40 of 9,262; pooled over the three it took 0.709, with the A/A arm at 1.001. Each ratio is within
   0.012 of the share of row tokens left once the shared prefix is counted a single time, so the saving is the prefix
   computation that is no longer repeated. On every path, four runs of the same request gave bit-identical logits; the
   shared path differed from per-row scoring by at most 6.7e-6 and changed no row's highest-scoring option. Load from
   other processes stayed at or below 2% while the arms ran, apart from one end-of-run sample that counted the
   finishing benchmark's own last seconds. At the time of the run, the Metal worker scored each row from a reset
   state. The measurement covered only the CPU host.
3. **The letter table extends ADR-097's resolution rule, it does not relax it.** A checkpoint's table (decider: `A`-`Z`,
   then the two-letter strings `AA`, `AB`, ... that encode to one token, in that order, until the table holds 255
   entries; on the decider-0.8b tokenizer that is 26 single letters and 229 two-letter tokens, the last `JT`) is
   resolved through the loaded tokenizer, and every entry must encode to exactly one token with no duplicate ids, as
   in ADR-097 decision 3. A table that fails the check refuses at load, not at the
   first request.
4. **A decision head is a second source for the projection.** `rows` selects `lm_head` rows; a loaded
   `[n_slots, hidden]` fp32 head (`head.safetensors`) is the other way to build the same per-slot logits. LoRA applies
   as on the generation path; the read-out has no "unload the adapter" requirement, since the head class needs one.
5. **Calibration stays above the primitive.** The primitive returns raw logits, as ADR-097's scorer does. The serving
   layer applies the temperature the checkpoint publishes (one value, or one per question kind) before the softmax
   and reports the value it used. This is the checkpoint's own calibration, not a lattice-fitted one; ADR-097
   decision 6 (no content-free prior division) is unchanged.
   After the letter table resolves, the server logs the temperature and its source file to stderr once per load.
6. **The wire layer is `/v1/systemone`, format-compatible with the public benchmark.** Request `{model, state,
   questions}` with kinds `choice` (2-255 options, each with criteria text), `noul` (yes/no), `score` (2-10 ordered
   levels); response `answers{key:{type, choice, probabilities}}` and `usage.input_tokens`. The prompt rendering for
   a checkpoint is a byte-exact port of that checkpoint's published prompt code, selected by the checkpoint's own
   `decider_config.json`, which is the one source of truth for it: a port names the `version` values it implements
   (decider-0.8b: `0.8b-v1`) and the fields that version carries, refuses any other version or any field it does not
   know with a message naming it, and checks the values it depends on (for decider-0.8b: `schema_first` false,
   `max_options` 255, `neutralize_none` false) instead of assuming them. The chat template is never involved.
7. **Acceptance is differential, before any number is reported.** For a checkpoint with a public reference engine:
   first, on a single prompt, the hidden state at a slot agrees with the reference framework's last-layer post-norm
   hidden state to < 1e-3 in f32; then, on 300 benchmark requests, max |delta p| <= 1e-3 per option and identical
   argmax on 300 of 300 against the reference engine's answers; then a 2,000-request sample scores within 0.5 points
   of the reference engine on the same sample. The reference answers come from the reference engine scoring each
   question's full prompt, never through a shared prefix. Decider's published server (`Mapika/decider-0.8b` at revision
   `a0a01d6f8135298f400a8c856b355793012ae971`) scores a request whose questions share a long state through a
   shared-prefix path, and that path returned different answers for the same request in repeated runs on Apple MPS at
   float32, so an answer from that path is not a reference value until it is re-scored this way. For the 300-request
   comparison, the 31 requests that server had sent through its shared-prefix path were re-scored with each
   question's full prompt in its own call, twice in separate runs, and the two runs gave identical answers at the
   server's four-decimal output; the other 269 requests keep the server's answers, which it computed from each
   question's full prompt through its batcher. Against these answers the comparison passed: identical argmax on 300 of
   300 and max |delta p| 1e-4. Both answer sets in that comparison were computed at float32.

   The 2,000-request sample ([`bench/decision-index/README.md`](../../bench/decision-index/README.md)) ran through the
   `/v1/systemone` route on the CPU host, which holds the weights and computes in float32, and was scored by the
   benchmark's own scorer with every row answered on both sides. The reference is the server's run on the same host at
   the engine's default bfloat16, with the 198 rows it had sent through its shared-prefix path and the 6 other rows it
   left unanswered re-scored in process, one question per call from its full prompt. The route scored 22.32 against 22.48
   for that reference with the 204 rows re-scored at bfloat16, and against 22.46 with them re-scored at float32. Both
   differences are within 0.5 points; the bootstrap standard error is 1.37, so the bound holds but is below what the
   sample can resolve. On the 204 re-scored rows, lattice and the float32 re-score agree on all 2,173 questions with a
   choice, max |delta p| 1e-4.

   The Metal worker holds this checkpoint's weights as Q8_0. Compared on one Apple M4 host with the CPU host's float32
   read-out of the same prompts, it chose the same option on a ten-option question but differed by up to 2.8e-3 in
   probability, six of the ten options over 1e-3, and on a one-option slot its logit differed by 0.160. A CPU model
   built from the exact Q8_0 values the Metal worker holds, dequantized to float32, agreed with the Metal worker on
   the same two slots to 1.3e-4 in probability and 2.2e-3 in logit (1.3e-4 is the largest of the ten options on one
   run, against a bound of 1e-3 in probability), and differed from the float32 CPU model by as much as the Metal worker
   did (2.75e-3 in probability, 0.160 in logit). On this run the difference followed the weights: it stayed when only
   the weights changed to Q8_0 on the CPU, and it was absent between the CPU and the Metal worker once both held the
   same Q8_0 values. The Metal worker's agreement check therefore compares it with the CPU model built from the same
   dequantized Q8_0 weights, at this decision's 1e-3 bound. The distance between the Q8_0 and float32 read-outs is
   reported beside it as a measured property of the quantized weights, never as a pass. The attribution rests on one
   run of two slots; the other prefix cases of that comparison have not been run on the Q8_0-dequantized CPU model.
8. **Latency is reported per request beside the reference on the same host class**, binned by input tokens, and a
   serving bench target covers the path so later prefill work has a paired A/B. No throughput claim without it.
   ADR-097 decision 8 applies: the question and option text are part of the prefill and part of the quoted length.
   For decider-0.8b the table is in [`bench/decision-index/README.md`](../../bench/decision-index/README.md): lattice
   on the CPU host beside the reference server on MPS, one Apple M4 host, binned by input tokens. The bench target
   for the path is `bench_systemone_scoring` (an example in lattice-serve), which times the CPU host's scoring calls
   and not the Metal worker's.

## Amendment on installing decider-0.8b (2026-12-12)

**Proposed extension to decision 6 and the ADR-103 pinned directory snapshots catalog (#2895).**
Land the five-entry installer first. Then extend its private manifest with a sixth, download-only slug,
`decider-0.8b`. Reuse the same `ensure_pinned_snapshot` implementation and `download_done` receipt.

1. Pin [Mapika/decider-0.8b](https://huggingface.co/Mapika/decider-0.8b/tree/a0a01d6f8135298f400a8c856b355793012ae971)
   at the exact revision in decision 7. Require `config.json`, `tokenizer.json`, `model.safetensors` and
   `decider_config.json` from that revision, each with its own length and SHA-256. The last file selects
   the prompt and scoring rules. A missing or altered file fails verification, including on offline hits.
   Keep the five-entry installer's origin, redirect, lock, staging and publication rules unchanged.
2. Document these commands in the serve README. Here `LATTICE_MODEL_CACHE` names the cache root for both steps.

   ```sh
   export LATTICE_MODEL_CACHE="$HOME/.lattice/models"
   embed --model decider-0.8b --download-only --json &&
     lattice serve --model "$LATTICE_MODEL_CACHE/decider-0.8b"
   ```

3. Only installation contacts Hugging Face. The server opens the local directory through its existing
   decider loader, validates the version and the letter table, and serves `/v1/systemone`. Keep the
   ordinary embedding catalog, server arguments, scoring contracts and request error statuses unchanged.
4. Prove the sixth entry with the other five installers' network metadata checks, a corrupted decider
   config in an offline fixture and an install-to-serve check from a fresh cache. Confirm that a repeat
   offline install succeeds and that the served model and token usage agree with the local checkpoint.

## Alternatives considered

- **Amend ADR-097 instead of a new record.** Not chosen: ADR-097 is a library scorer with a deliberately narrow
  contract (one question, last position, uncalibrated, caller-rendered prompt). This record adds positions, a head,
  a calibration step and an HTTP surface; folding those into ADR-097 would change the contract its implementation
  and tests already pin.
- **Call `score_option_letters` once per question.** Rejected: the decider layout reads every question's slot from
  one prefill, and a per-question prefill multiplies the cost by the question count and changes what each slot sees.
- **Expose full-vocabulary logits at every position** (`forward_prefill_all_logits` exists). Rejected for serving:
  248,320 x N floats per request for a question with at most 255 options, and it refuses a multi-token prompt while an
  adapter is active.
- **Drive the read-out through `/v1/chat/completions` with `top_logprobs`.** Rejected: at most 20, next-token only,
  and the chat template changes the prompt bytes the checkpoints were trained on.
- **Decode one token greedily and treat the letter as the answer.** Rejected: loses the probability vector (the
  benchmark and the routers consume probabilities, and calibration is scored), and it costs a decode step.
- **Only the head, not the letter-slot read-out.** Rejected: the open 0.8B-4B checkpoints on the public board are
  letter-slot models; the head is a second projection source on the same primitive (decision 4), not a separate path.

## Consequences

- New surface: one primitive in `forward/` (Metal and CPU), one letter-table resolver beside
  `resolve_option_letters`, one head loader, one endpoint in the serving layer, and an allowlisted reader of the checkpoint's
  `decider_config.json`. No new crate, no new dependency.
- The benchmark kit's HTTP engine becomes a standing differential test for the serving path.
- Metal prefill throughput on 500-5,000-token prompts becomes a first-class measured number. The levers (batched
  prefill of N requests sharing a schema prefix, prefix reuse, KV precision, chunk size) each get their own ADR with
  an A/B, after the measurement exists. One of them shipped before that order: the CPU host's shared-state prefill
  (#2867, #2871) reuses a request's common prefix across its rows. Its correctness is tested against per-row scoring;
  its speed has a screening run only, no paired A/B and no ADR of its own. The paired A/B has since run and decision 2
  records it.
- Out of scope here: 27B dense and MoE backbones, encoder-only decision models, adaptive thinking (a second, thinking
  pass on low-confidence answers). Image state is a follow-on over the same primitive (decision 1).

## Verification plan (pre-registered)

The checkpoint loads unchanged (perplexity on 20 lines finite and within 2x of the base checkpoint's); the general
path reproduces `score_option_letters` bitwise on its existing fixtures; the hidden-state differential < 1e-3; 300 of
300 argmax and max |delta p| <= 1e-3 against the reference engine; sample score within 0.5 points; latency table beside
the reference.
