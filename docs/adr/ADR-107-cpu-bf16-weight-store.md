# ADR-107: An opt-in bf16 weight store for the Qwen3.5 CPU path

**Status**: Proposed\
**Date**: 2026-11-26\
**Crates**: lattice-compute, lattice-model-qwen35, lattice-serve, lattice-model-qwen3-embedding (Amendments 1 and 2),
lattice-metal-runtime (Amendment 2)\
**Depends on**: ADR-098

## Context

The Qwen3.5 CPU path holds every weight as f32. When a checkpoint stores its matrices as BF16, the loader widens each
one at load, and the resident matrices take twice their on-disk bytes. The CPU host that serves `/v1/systemone`
(ADR-098) then holds twice the bytes those matrices take on disk.

A bf16 value widens to f32 exactly: its 16 bits become the top half of the f32 word. A matrix can therefore be held as
its on-disk bits and widened when it is used, without changing a single value the f32 path computes with. What it
costs is the widening work on every product, and that cost has to be measured before anyone is asked to pay it.

## Decision

1. **The store is a load option, and the default is f32.** `CpuWeightStore { F32, Bf16 }` is passed through
   `Qwen35LoadOptions::with_cpu_weight_store`. `Qwen35Model::from_safetensors` and every existing constructor load
   with `F32`, so no existing caller changes behaviour. The serving host exposes the choice as
   `--cpu-weight-store f32|bf16`.
2. **`Bf16` holds a matrix as bf16 only when the checkpoint stores it as BF16.** The covered matrices are the token
   embedding, the untied output head, the full-attention q/k/v/o projections, the GatedDeltaNet `in_proj_qkv`,
   `in_proj_z` and `out_proj` projections, and the dense FFN gate/up/down projections. A matrix stored as F32 or F16,
   and every other tensor (the norms, and the GatedDeltaNet `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias` and
   convolution tensors), is loaded as f32 as before. A checkpoint with no BF16 matrix loads
   entirely as f32 under `Bf16`, and the load report says so.
3. **A product with a bf16 matrix widens it in tiles of 1,024 rows into reused f32 scratch and runs the existing f32
   product on each tile.** The tile size is the one constant `BF16_TILE_ROWS`. The scratch is owned by the caller's
   forward scratch, so steady-state scoring allocates nothing for it. There is no separate bf16 arithmetic: every
   multiply-add is the f32 path's.
4. **Mixture-of-experts checkpoints refuse `Bf16`.** The expert path has not been measured with this store, so the
   load fails with an error that names the f32 store instead of loading something unmeasured.
5. **The load reports what it held.** `Qwen35Model::weight_load_report` counts the tensors read by on-disk dtype and
   by the form they are held in, as one line of the form
   `cpu weight store bf16: <n> BF16 held as f32, <m> BF16 held as bf16`. The serving host prints this line at
   startup, so a run's memory figure can be traced to the store that produced it.
6. **Training needs the f32 store.** The training accessors return `None` for a layer whose matrices are held as
   bf16, and the LoRA and full-depth drivers refuse such a layer with an error that names the f32 store.
7. **Acceptance is the ADR-098 decision 7 bound, not bit identity.** Before the serving flag merges, decider-0.8b is
   scored through `/v1/systemone` with `--cpu-weight-store bf16` on the benchmark host and must meet the same bounds
   the f32 store met. The unit tests assert a tolerance between the two stores on the same values and print whether
   the outputs were bit-identical as an observation; identity depends on the matrix library's blocking for a given
   shape and is not promised.
8. **The time cost is reported from a paired measurement.** `bench_systemone_scoring` runs with both stores on the
   same host in base, head, head, base order, and the figures are quoted beside the memory figure. A prototype on one
   Apple silicon host measured the bf16 store at 1.05 to 1.6 times the f32 matmul time for 512-row prefill products
   and about 2 times for the full-vocabulary output product; that prototype is not a paired run and is not the
   number this ADR rests on.

## Alternatives considered

- **Make bf16 the default.** Rejected until decision 7 has passed and decision 8 has been measured: the default
  should not trade time for memory on a user's behalf before the trade is known.
- **Hold the matrices as f16.** f16 cannot represent the bf16 exponent range, so values would change. bf16 bits
  widen exactly.
- **Widen the whole matrix for each product.** This keeps the f32 product but needs a full-size f32 buffer as large
  as the largest matrix, which gives that matrix's saving back on every call.
- **A native bf16 product kernel.** Possible later. A new kernel needs its own parity and bench work, while the tile
  widening keeps the existing f32 product as the only arithmetic.

## Consequences

- The covered matrices of a BF16 checkpoint take half their f32 memory under `Bf16`. Memory estimates for the CPU
  path must count a BF16 matrix at two bytes per value under `Bf16` and four under `F32`; the serving host's preflight
  estimate takes the store into account.
- Every product with a bf16 matrix pays the widening work. Decision 8 records how much.
- The other backends built from a model loaded under `Bf16` read each matrix through `to_f32()`: the Metal engine's
  packers and the Q8 and NEON quantizers. They keep working, widen each bf16 matrix once when they pack it, and hold the
  packed copy beside the model's bf16 matrices. The memory saving is the f32 CPU forward's alone.
- `WeightMatrix` replaces `Vec<f32>` as the field type of the matrices it covers. Callers that read a matrix as a
  slice use `as_f32()` (f32 store only) or `to_f32()` (either store).

## Amendment 1 (2026-12-17): the Qwen3-Embedding CPU path

Qwen3-Embedding-0.6B's published checkpoint stores its matrices as BF16. The CPU loader widens the projection matrices
into one f32 owner, and resident memory after load is about 2,420,356 KiB, or 2.3 GiB (#2796), close to four bytes
per parameter. The token table is already held as its bf16 bits and widened one row per token.

1. `CpuWeightStore` becomes a load option of `QwenModel` (lattice-model-qwen3-embedding). The default is `F32`;
   `from_directory` and every existing constructor keep it. The option is selected in the model crate only: nothing in
   lattice-embed or a service configuration selects `Bf16` in this change. Exposing it there is a later change, made
   after the numbers in point 5, with its own amendment line.
2. Under `Bf16`, the four projection matrices of each layer that the CPU forward multiplies (fused Q/K/V, output, fused
   gate/up, down) are held as bf16 bits when the checkpoint stores them as BF16, and their products run through
   `matmul_bt_bf16` with scratch owned by the forward buffers. Norms stay f32. The token table keeps its current
   handling under both stores.
3. `Bf16` is a CPU-only store. A load under `Bf16` that would build the Metal forward pass refuses with an error that
   names the f32 store and `LATTICE_NO_GPU`, and a WGPU forward built from such a model refuses the same way. On a Mac
   this means a build with Metal support refuses `Bf16` unless `LATTICE_NO_GPU` is set, because that build otherwise
   runs the layers on Metal; set `LATTICE_NO_GPU=1` or use a build without Metal support to load `Bf16`. Neither
   backend is skipped silently or fed weights widened at upload; widening at upload needs its own amendment and
   measurements.
4. The load reports what it held, in the line form of decision 5.
5. These thresholds were registered before any measurement. The shape microbench (`bench_bf16_projection_shapes`) on
   the benchmark host continues the work only if the bf16 sum over the four products is at most 1.5 times the f32 sum
   at 32 rows. Before the option merges: resident memory after load, in fresh processes in interleaved order on the
   published 0.6B checkpoint, at least 40% lower under `Bf16` than under `F32`; embeddings within the bound the
   existing Qwen3-Embedding parity tests use (bit identity is observed, not promised, as in decision 7); and the encode
   time from a paired run quoted beside the memory figure. The raw rows of each of these measurements are committed
   under `docs/bench_results/adr-107-qwen3-embedding/`, with the change that cites them.

**Measured (2026-12-17).** These figures are from an Apple M4 with the published Qwen3-Embedding-0.6B checkpoint; the
method and raw records are in `docs/bench_results/adr-107-qwen3-embedding/`. The shape microbench put the bf16 sum at
32 rows at 1.387 to 1.407 times the f32 sum over three runs, inside the 1.5 limit. Over six interleaved pairs in fresh
processes:

- Resident memory after load was 40.6% lower under `Bf16` than under `F32`. The median reduction was 0.40577 against
  the registered 0.40, a margin of 0.006.
- The embeddings were bit-identical to those of the `F32` store.
- Encoding was 22% slower (median ratio 1.220).
- The load peak fell by 26%, from 3.36 GB to 2.48 GB. Under both stores it stayed 1.19 GB above the settled figure.

A caller choosing `Bf16` gives up about a fifth of CPU encode throughput for about two fifths of the settled weight
memory. The 40% threshold passes with little room, so a later change that adds resident f32 state under `Bf16` has to
measure against it again.

## Amendment 2 (2026-12-20): the Qwen3-Embedding Metal projections at short inputs

The Metal forward multiplies each layer's seven projections with `gemm_f32_sg` (#3547), which computes its output in
tiles of 64 rows. A 3-token input fills 3 rows of one tile, and the simdgroups still run every multiply-accumulate for
the other 61. On an Apple M4 the seven projections take about 1.03 ms per layer at 3 rows when timed alone, about 29 ms
over 28 layers, against 31.0 ms for a whole 3-token encode.

1. **A second kernel, `gemm_f32_sg_live`, skips padding rows.** It is `gemm_f32_sg` with each simdgroup skipping the
   operand loads and multiply-accumulates of any 8-row block whose first row is at or past the row count. The staging
   of operands into threadgroup memory, the order of the k steps and the order of the multiply-accumulates into each
   accumulator are those of `gemm_f32_sg`, so every output element of a real row is computed from the same operands in
   the same order, and only rows that are never written are skipped. The two kernels are therefore equal bit for bit at
   every row count by construction; the test in point 3 checks that property, it does not establish it.
2. **One dispatch function chooses between them by row count.** The projections dispatch `gemm_f32_sg_live` when the
   row count is below the row tile and `gemm_f32_sg` otherwise. The threshold is a named constant equal to the row tile
   size (64), defined beside the tile constants it follows, and no call site carries its own condition. Because the two
   kernels are equal, the choice cannot change any output, so packed batching (#3529) keeps its bit identity with
   per-text encoding whichever kernel a pack reaches.
3. **Equality is tested across the switch.** A test asserts 0 differing output elements between the two kernels for
   every row count from 1 through 65 and for 127, 128, 129 and 532, on at least two of the projection K/N shapes, beside
   the packed-batch identity test. A mutant that changes the accumulation order of one block in `gemm_f32_sg_live` must
   fail it.
4. **These thresholds were registered before measuring.** On the benchmark host, `bench_metal` paired against #3547's
   head: the 3-token row at least 10% faster; the 39-, 137- and 532-token rows no more than 2% slower (39 tokens runs
   the new kernel, so its row is a measured arm, not a control); cosine 1.000000 against the current path. A miss on any
   of them stops the change.

**Measured before this amendment (2026-12-20).** A paired microbench on an Apple M4, 3 rounds of 50 repetitions with
the kernels interleaved on the same inputs, put the seven-projection sum at 3 rows at 0.776, 0.782 and 0.791 of
`gemm_f32_sg`'s, with 0 differing elements at every shape measured. At 532 rows the same kernel was 1.23 to 1.24 times
slower, which is why it is chosen only below one row tile. Three other attempts at the 3-row cost missed their
registered thresholds and were not adopted: holding the weights as bf16 on Metal (0.97 to 0.98 of the f32 sum, against
a 0.75 threshold), loading the weight tile straight from device memory (0.99, against 0.80), and a single kernel that
skips padding rows at every row count, which missed the 2% limit at 532 rows with or without a separate loop for full
tiles.

**Measured against point 4 (2026-12-20).** `bench_metal` on an Apple M4, 3 rounds, ran the change on top of #3547
against main; main's rows came within 1% of the figures #3547 was measured against. The 3-token row went from 31.0 to
23.8 ms (23% faster), the 137- and 532-token rows stayed within 2% (88.6 and 312.6 ms against 90 and 313), and cosine
stayed 1.000000 on every row. The 39-token row went from 35.4 to 41.6 ms, 17.6% slower against the 2% limit, so the
change stopped: it was reverted on #3547, `gemm_f32_sg` alone multiplies the projections, and `gemm_f32_sg_live` is not
in the code. Points 1 and 3 still state what a variant must satisfy. A variant may set the threshold of point 2 below
the row tile, at a row count chosen from a paired sweep over row counts with a stated margin below the crossover; it
keeps the equality test of point 3 for every row count up to its threshold and for 127, 128, 129 and 532, and the
thresholds of point 4. If the sweep shows no row range where the short kernel is faster by more than the run-to-run
spread on every projection shape, no variant is adopted, and this amendment records that.

**Adopted for 1 to 8 rows (2026-12-31).** A sweep on an Apple M4 timed the two kernels next to each other on the five
projection shapes, 3 rounds of 50 repetitions. The short kernel was faster on every shape at each swept row count up to
16, and slower on four of the five from 18. The threshold is 8, the largest swept count at which every shape gained at
least 5% in every round. `SHORT_MATRIX_KERNEL_MAX_ROWS` holds it, in place of the 64 of point 2. Longer inputs run
`gemm_f32_sg` as before. The test of point 3 passes and fails for a short kernel with its k steps reversed.

`bench_metal` ran three times against the limits of point 4. The figures are new time divided by old:

| Run                 | 3 tokens | 39 tokens | 137 tokens | 532 tokens | Result |
| ------------------- | -------- | --------- | ---------- | ---------- | ------ |
| Limit               | 0.90     | 1.02      | 1.02       | 1.02       |        |
| Apple M4            | 0.762    | 1.000     | 0.993      | 0.996      | passed |
| Apple M5 Pro, first | 0.810    | 1.024     | 0.997      | 1.000      | missed |
| Apple M5 Pro, again | 0.811    | 1.001     | 1.002      | 1.000      | passed |

Point 4 says that a miss stops the change, and the first M5 Pro run stopped it. Its 39-token input runs the same kernel
in both builds, and that run had 5 timed calls a process at that length and no control. The next run was registered
before it started, with the same limits, 64 calls a process at that length and a copy of the old program as control,
which had to stay within 2% and did. The change is adopted on that run. Cosine was 1.000000 on every row.

Point 4 now has this rule for a miss. A row whose kernel is the same in both builds may be measured once more. The second
run is registered before it starts, keeps the limits, has more calls, and times a copy of the old program that must stay
within the same limit. Every run stays in the table. A miss on a row whose kernel changed, here 8 rows and fewer, stops
the change with no second run. A second miss stops it on any row.

A limit written before a timing run says which kind it is. A harm bound says how much slower a row may get, and a miss
stops the change. A gain forecast says how much faster a row should get. Its miss is stated as a miss, and the change
then needs another reason that holds without the forecast, such as fewer operations with equal bits, less code or less
memory. Two weight stores need two limits. The limits of point 4 keep their own rule: a miss on any of them stops the
change.

Two things are open. Inputs of 10 to 14 tokens run the same kernel in both builds, yet took 0.986 to 0.999 of the old
time in the first M5 Pro run and 1.008 to 1.022 in the second, for a reason that is not known. A load builds one more
pipeline, and its cost was not measured.

## Amendment 3 (2026-12-24): `bf16` for a decider checkpoint when `--cpu-weight-store` is omitted

**The trade.** On current main, on an Apple M4 with decider-0.8b, the bf16 store makes every arm of `bench_systemone_scoring` (a two-row request) 8 to 12% slower and lowers its peak memory footprint from 3.27 to 2.35 GB. Through `/v1/systemone` on the CPU host, a one-row request's warm time goes from 122.1 to 132.8 ms (1.087 times) and the host's peak footprint from 3.23 to 1.74 GB. The alternative "make bf16 the default" was rejected until this trade was known, and it is known now. The default is for a host that serves a decider checkpoint beside other work, such as a 16 GB machine, where it frees about 1.5 GB. `--cpu-weight-store f32` keeps the f32 speed with one flag. Each figure is the median over six fresh processes per store, run in f32, bf16, bf16, f32 order. Load time fell from 451 to 369 ms through the route and from 506 to 423 ms in the bench, and the route's replies were byte-identical across the stores at the four decimals it returns.

**Bit identity.** When the store was added (#2986), the two stores gave bit-identical logits on the four requests measured. Two changes to the bf16 product landed after it: #3492 (one dot product per output when the product has a few rows) and #3726 (wide panel products written into the final rows on macOS). On current main the shared-prefix and per-row arms of `bench_systemone_scoring` give logits that differ from f32 in their low bits; which of the two changes moves them on that request was not isolated. The packed arm, which scores the way the CPU host does, matched f32 bit for bit on that request. That is an observation, as decision 7 says of identity, and nothing in this amendment rests on it.

1. **An omitted flag resolves per checkpoint.** `lattice serve` and `lattice doctor` give `--cpu-weight-store` no parser default. One function resolves an omitted flag, and both commands call it before any matrix is loaded or counted, so `lattice doctor` estimates the store `lattice serve` loads.

| Checkpoint                                                                               | Flag                      | Store                                                                                  | Startup line                                                                       |
| ---------------------------------------------------------------------------------------- | ------------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Qwen3.5 safetensors, dense, with `decider_config.json`                                   | omitted                   | `Bf16`                                                                                 | the decision 5 line, then `(default for a decider checkpoint)`                     |
| the same                                                                                 | `--cpu-weight-store bf16` | `Bf16`                                                                                 | the decision 5 line, then `(from --cpu-weight-store)`                              |
| the same                                                                                 | `--cpu-weight-store f32`  | `F32`                                                                                  | the decision 5 line, then `(from --cpu-weight-store)`                              |
| the same, with no matrix stored as BF16                                                  | omitted                   | `Bf16`, every tensor held as f32 (decision 2)                                          | the decision 5 line with 0 held as bf16, then `(default for a decider checkpoint)` |
| Qwen3.5 safetensors, mixture-of-experts                                                  | omitted                   | `F32`                                                                                  | the decision 5 line, then `(default)`                                              |
| the same                                                                                 | `--cpu-weight-store bf16` | refused, as decision 4 says                                                            | the load error, as today                                                           |
| Qwen3.5 safetensors, dense, without `decider_config.json`                                | omitted                   | `F32`: its full-vocabulary output product is not measured under `Bf16` on current main | the decision 5 line, then `(default)`                                              |
| a Q4 directory, Gemma, Inkling2, Qwen3-Embedding                                         | any                       | the flag is ignored, as today                                                          | unchanged                                                                          |
| `Qwen35Model::from_safetensors`, `Qwen35LoadOptions`, the training drivers of decision 6 | none                      | `F32`                                                                                  | none                                                                               |

For decider-0.8b the load holds 169 BF16 tensors as f32 and 151 as bf16 under `Bf16`, and all 320 as f32 under `F32`.

2. **An explicit flag keeps its current meaning.** Nothing resolves `--cpu-weight-store f32` or `--cpu-weight-store bf16` differently from today.
3. **The library default stays `F32`.** Only the serving commands' omitted flag changes.
4. **Acceptance comes before the change merges.** ADR-098 decision 7 runs at the commit under review on the benchmark host with `--cpu-weight-store bf16`, and with `--cpu-weight-store f32` on the same host at the same commit as the control. The change merges only if `Bf16` meets all three bounds: the last-layer post-norm hidden state at the decision slot differs from the reference framework's by < 1e-3 in f32, measured as the largest absolute difference over its elements, on two prompts, the first question of row 0 (`BFCL-tool-selection:simple:simple_219`, 255 tokens) and of row 233 (`BRIGHT-retrieval:robotics:7:chunk0`, 2,169 tokens) of the 2,000-request sample, counting rows from 0; on 300 requests (the first 300 rows of the 2,000-request sample, against the reference answers of ADR-098 decision 7), max |delta p| <= 1e-3 per option and the same argmax on 300 of 300; and the 2,000-request sample within 0.5 points of the reference engine. If the f32 control no longer meets the bounds, the run stops: that is a finding about main, not about the store. The figures are added to this amendment by the change that cites them.

**Measured (2026-12-24).** Decision 7 ran at commit `1567dbf37a41f7b006bc6b22383a7f1ce6522b19` on an Apple M4 with decider-0.8b and rustc 1.94.1. The `lattice` binary and the `decision_hidden` example were built once at that commit and checked by hash before and after each store. The f32 control and `Bf16` both meet the three bounds. The hidden state at the decision slot differs from the reference by at most 3.43322754e-05 on row 0 and 3.6239624e-05 on row 233 under `F32`, and by 2.67028809e-05 and 3.43322754e-05 under `Bf16`. On the 300 requests both stores give max |delta p| 0.0001 and the same argmax on 300 of 300, over 2,194 questions with no refusal. On the 2,000-request sample both stores give an index of 22.32, the reference engine's 22.32, with no refusal. With the flag omitted, `lattice serve` prints the decision 5 line with 169 held as f32 and 151 held as bf16 and then `(default for a decider checkpoint)`, `lattice doctor` estimates 1,506,962,688 bytes, as it does with `--cpu-weight-store bf16`, and the reply to the same request is byte-identical to the one given with the flag.

A default of `bf16` for every checkpoint was not chosen: a mixture-of-experts checkpoint would refuse to load unless the flag were given, and the generation path would pay a cost nobody has measured.
