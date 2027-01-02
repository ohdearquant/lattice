---
adr: KRN0004
appendix: 03
kind: evidence
date: 2026-11-10
copied_from: the notes of the runs, <https://github.com/ohdearquant/lattice/issues/2742>, <https://github.com/ohdearquant/lattice/pull/2743>, <https://github.com/ohdearquant/lattice/issues/2744>, <https://github.com/ohdearquant/lattice/pull/2757>, <https://github.com/ohdearquant/lattice/issues/2758> and <https://github.com/ohdearquant/lattice/pull/2765>
---

# The mean of a row

## Question

A layer norm gets a row of equal numbers. Subtracting the mean leaves zeros, so the result should be the offset of the
layer. Ours gave 0.4777 where the offset was 0.5. Why, and what does it cost to get it right?

## Change

Four ways were looked at.

| name | idea                                                                   |
| ---- | ---------------------------------------------------------------------- |
| C    | add up in 32 bits, then go over the row again and add up what is left  |
| D    | add up in 64 bits                                                      |
| E    | correct the 32-bit mean while the spread is added up, in the same pass |
| F    | subtract the first number of the row from all others before adding up  |

Later a second step was added to D: what is lost when the mean is rounded to 32 bits is kept and taken out as well.

## Method

E and F were checked on paper, with rows made to break them. C and D were timed on a Ryzen with Zen 4. D was then timed
with a whole encoding by `bge-small-en-v1.5`, and alone on an Apple M6. The kernel that also does the addition before
the norm was timed with rows of 384 and 768 numbers, as encoders use it.

## Numbers

**What failed on paper.** With E, the spread of a test row came out as 0.03569 in place of 0.03571. That is 0.07 percent
too little. Half of it reaches the finished numbers, and there the test allows 0.01 percent. With F it is enough that
the first number is far away from the rest: numbers that should become 0 became −0.00002.

**What was timed.**

| change | processor |   896 numbers |                     4,096 numbers |
| ------ | --------- | ------------: | --------------------------------: |
| C      | Zen 4     | +32.0 percent |                     +19.7 percent |
| D      | Zen 4     | +31.3 percent | +20.7 percent, with a wide spread |
| D      | Apple M6  | +10.1 percent |                     +12.6 percent |

| D, with the addition before |   384 numbers |   768 numbers |
| --------------------------- | ------------: | ------------: |
| Zen 4                       | +24.8 percent | +22.6 percent |
| Apple M6                    | +11.8 percent |  +9.7 percent |

The plain form, which runs where there is no kernel for the processor, became 5.8 to 6.8 percent slower, and 3.2 to 4.2
percent with the addition. It was measured as WebAssembly.

In a whole encoding D cost at most 0.75 percent, less than the 1.26 percent by which the program differed from itself.

**Why D alone was not enough.** A row of 896 numbers alternates between 33,554,448 and 33,554,452. The mean is
33,554,450, and no 32-bit number has that value, so it becomes 33,554,448. The spread came out as 8 in place of 4, and
the result as 0 and 1.414 in place of −1 and 1. The second step repairs this. On the M6 it cost 1.8 percent more for a
row of 896 numbers, and up to 4 percent with the addition. On Zen 4 two runs gave no clear answer, because the same
program differed from itself by as much.

## Outcome

D with the second step, in all forms of the layer norm. One test of a model had passed only because of the old error,
and was corrected.

## Cause

A 32-bit number has 24 bits for its digits. When 896 numbers are added, the last bits of the sum are lost, and dividing
does not bring them back.

## Not measured

Whether any real text ever gave such a row. The rows here were made for the test. A whole encoding was not timed on
arm64, and not with the second step alone.

## When to try again

If a layer norm becomes a visible part of an encoding. C costs the same as D on Zen 4, and adding up in 32 bits can lose
the same part a second time, so it is no way out.
