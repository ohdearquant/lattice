---
adr: GEN0002
appendix: 01
kind: evidence
date: 2026-11-09
commit: 86284e7a32fbd00c3de10cbf236e4c7b44eed6f2
machine: Mac mini, Metal, idle conditions unverified
command: Greedy and batched continuation harness, exact invocation unavailable
---

# What five target rows cost

## Question

Can the target verify a pending token and four proposals in less time than it takes to generate
five tokens normally?

## Method

A Qwen3.5 9B target and a separate Qwen3.5 0.8B draft stayed resident. Both used Q4 weights. The
attention cache and recurrent state used f32. Each operation began after **512 copies of token 42**
in a cache with 1,024 positions. The continuation starting at token 43 was supplied to the verifier
to isolate verification cost.

For each of the 15 series, four warmup blocks preceded 20 measured blocks. Each block held two
observations per arm. The checks covered all 1,440 observations, including operation, model, cursor,
number of rows and the output validation flag. The ratio uses the 40 measured times on each side.
The opening and closing controls ran ordinary generation on both sides.

## Numbers

| Comparison                   | Ordinary mean, ms | Other mean, ms | Other time / ordinary time |
| ---------------------------- | ----------------: | -------------: | -------------------------: |
| Opening control              |            48.930 |         49.122 |                      1.004 |
| Two target rows in a batch   |            50.581 |        306.903 |                      6.068 |
| Five target rows in a batch  |            50.327 |        310.448 |                      6.169 |
| Five target rows in sequence |            50.693 |        221.914 |                      4.378 |
| Closing control              |            50.766 |         50.584 |                      0.996 |

The five-row batched arm took 12,417,912,296 ns against 2,013,087,047 ns. The ratio of sums was
6.168592, above the planned ceiling of three ordinary steps. Even with free proposals and five
useful tokens every round, the best rate at these costs is 5 / 6.168592, or 0.811 times ordinary
generation.

## Outcome

Stop work on deeper drafts with this verifier and this model pair. Even perfect agreement cannot
pay for this batch.

## Cause

Two rows already took nearly as long as five. [The matrix measurements](02-small-batches.md)
examine that pattern separately.

## Not measured

The machine's idle state throughout the run was unverified. The comparison does not measure
acceptance on natural prompts or apply to other model pairs.

## When to try again

Repeat the paired measurement after reducing the cost of a small batch. Include the cost of
proposals in any subsequent generation comparison.
