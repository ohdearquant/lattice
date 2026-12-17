# ADR-107 Amendment 1: Qwen3-Embedding bf16 CPU weight store measurements

Raw records for the thresholds ADR-107 Amendment 1 registers for `CpuWeightStore::Bf16` on
Qwen3-Embedding-0.6B. Both measurements ran on an Apple M4 under `scripts/bench-command.sh --durable`.
The decision rules were written before either run.

One path was removed from the records: the cargo target directory printed on the first line of
`store/wrapper-stdout.txt` and of each `microbench/*.stdout` is replaced with `<redacted>`. Nothing
else was edited.

## Summary

Under the bf16 store, resident memory after load is 40.6% lower than under the f32 store. The
embeddings are bit-identical. Encoding is 22% slower on this machine. The load peak (maximum resident
set size) falls by 26%, from 3.36 GB to 2.48 GB, but under both stores it is the same 1.19 GB above
the settled figure.

## Projection-shape microbench (`microbench/`)

`bench_bf16_projection_shapes` times the four projection products of one 0.6B layer (fused Q/K/V,
output, fused gate/up, down) through `matmul_bt` and `matmul_bt_bf16`. It was run three times with
`--m 8 --m 32 --m 128 --m 512 --reps 30 --warmup 5`, from a release build of the example as it is in
this change.

Rule: continue only if the bf16 sum over the four products is at most 1.5 times the f32 sum at 32
rows. Result: 1.4068, 1.3872 and 1.3868 (the `@@sum m=32` lines), so the rule passes. Every `@@check`
line reports `max_abs_diff=0e0`. The sum ratio is 1.33 at 8 rows, 1.31 at 128 and 1.35 at 512. Two
products are above 1.5 on their own: the output projection at 8 rows (1.52 to 1.53) and fused gate/up
at 512 rows (1.56 to 1.57).

## Store A/B (`store/`)

The example `load_rss` was built with
`cargo build --release --locked -p lattice-inference --example load_rss`, without `metal-gpu`, so both
stores run the CPU forward; every `ENCODE_ROUND` line reports `backend=Some(Cpu)`. The checkpoint is
the published Qwen3-Embedding-0.6B: one `model.safetensors` of 1,191,586,416 bytes, stored as BF16.

There were six pairs in alternating order (f32 first in odd pairs, bf16 first in even pairs), each run
a fresh process under `/usr/bin/time -l`, in one loop:

```sh
for i in 1 2 3 4 5 6; do
  if [ $((i % 2)) -eq 1 ]; then order="f32 bf16"; else order="bf16 f32"; fi
  for s in $order; do
    /usr/bin/time -l "$BIN" "$MODEL" $s 20 adr107/dump-$s-$i.txt > adr107/run-$s-$i.txt 2>&1
    echo "exit=$? store=$s pair=$i" >> adr107/run-$s-$i.txt
  done
done
```

Each `run-<store>-<pair>.txt` holds:

- `LOAD_RSS`: resident set size before the load, after it and after one encode
- `CPU_STORE`: how each tensor is held
- 20 `ENCODE_ROUND` lines: one uncached encode of three fixed texts each
- `ROUNDS_RSS`, `DUMP`, the `/usr/bin/time -l` block and the exit line

Each `dump-<store>-<pair>.txt` holds the three embeddings, one per line. `wrapper-stdout.txt` holds
the run conditions and the idle checks before and after: 94.8% and 93.3% idle against a 70% floor.
The wrapper wrote nothing to standard error.

| pair | order     | f32 after load (bytes) | bf16 after load (bytes) | reduction | f32 encode median (ns) | bf16 encode median (ns) | bf16/f32 encode | f32 max RSS | bf16 max RSS | f32 load ms | bf16 load ms |
| ---- | --------- | ---------------------- | ----------------------- | --------- | ---------------------- | ----------------------- | --------------- | ----------- | ------------ | ----------- | ------------ |
| 1    | f32, bf16 | 2165440512             | 1286799360              | 0.40576   | 244224750              | 297633417               | 1.2187          | 3356966912  | 2478358528   | 446         | 487          |
| 2    | bf16, f32 | 2165407744             | 1286782976              | 0.40575   | 243975354              | 297726542               | 1.2203          | 3356966912  | 2478342144   | 403         | 484          |
| 3    | f32, bf16 | 2165489664             | 1286684672              | 0.40582   | 243195833              | 298239541               | 1.2263          | 3357016064  | 2478243840   | 391         | 482          |
| 4    | bf16, f32 | 2165456896             | 1286782976              | 0.40577   | 243375750              | 297252583               | 1.2214          | 3356983296  | 2478342144   | 392         | 491          |
| 5    | f32, bf16 | 2165506048             | 1286684672              | 0.40583   | 243736042              | 297347583               | 1.2200          | 3357032448  | 2478243840   | 392         | 485          |
| 6    | bf16, f32 | 2165407744             | 1286766592              | 0.40576   | 244714979              | 297810542               | 1.2170          | 3356950528  | 2478325760   | 393         | 489          |

Rules and outcomes:

- **Memory.** The rule takes resident set size after load (`after_load_bytes`) and, per pair,
  computes 1 - bf16/f32. The median over the six pairs must be at least 0.40. The median is 0.40577,
  so the rule passes, by a margin of 0.006.
- **Parity.** For each pair and text, the bf16 embedding is compared with the f32 embedding at the
  bound the Qwen3 parity test uses (`crates/embed/tests/embed_parity_vs_hf.rs`): cosine at least
  0.9950, maximum absolute difference at most 5e-3. All 18 comparisons pass with difference 0; all
  twelve dump files are byte-identical.
- **Encode time.** The bf16/f32 ratio of median encode time is 1.217 to 1.226 per pair, median 1.220.
  No threshold was set; the ratio is quoted beside the memory figure.

Reported only:

- **Maximum resident set size.** f32 about 3.357 GB, bf16 about 2.478 GB. Under both stores it is
  1.19 GB above the settled after-load figure, about the size of the checkpoint file.
- **Peak memory footprint (`/usr/bin/time -l`).** f32 about 2.159 GB, bf16 about 1.292 GB.
- **`CPU_STORE`.** Under f32: 309 BF16 tensors held as f32 and 1 as bf16 (the token table). Under bf16:
  113 held as f32 (the norms) and 197 as bf16 (the 196 projection parts and the token table).
