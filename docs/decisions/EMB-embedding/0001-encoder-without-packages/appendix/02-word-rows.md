---
adr: EMB0001
appendix: 02
kind: evidence
date: 2026-12-28
commit: bf870803143ad46211c27254936dba1be4fa3d0b
machine: Linux 6.18 on arm64, a virtual machine with 8 processors on an Apple M5 Pro; Apple M6, 16 GB, macOS 27.2
command: a small program that reads random rows of the word table with read_exact_at
---

# What reading word rows from the file costs

## Question

The word table is four fifths of the model, and a text needs a few rows of it. What does it cost to leave the table in
the file and to read the rows of each text, when they come from the disk and when the system still has them in memory?

## Change

None. The encoder of [EMB0001](../ADR.md) reads its rows in this way.

## Method

The program opens `model.safetensors` of multilingual-e5-small and reads random rows of 1,536 bytes from the word table,
each with one call. It reads 17 rows, as for a short question, or 293, as for a long document. Each number is the median
of 21 readings with new rows. The same rows are then read again.

On Linux the program asks the system to drop the pages of the file before each first reading and takes the bytes that
really came from the disk from `/proc/self/io`. On macOS it could not drop them. There the first reading is of rows that
the program had not touched, and whether the system still had some of them in memory is not known.

The rule was set before the run: if 17 rows from the disk took more than 1 ms on Linux, the crate would get a stated way
to read the table ahead.

## Numbers

Microseconds, median and range of the first reading, median and highest value of the second.

| system         | rows | first reading | range                 | from the disk | second reading | highest |
| -------------- | ---- | ------------- | --------------------- | ------------- | -------------- | ------- |
| Linux on arm64 | 17   | 428.3         | 406.5 to 537.3        | 92 KiB        | 4.5            | 6.2     |
| Linux on arm64 | 293  | 5,532.2       | 5,344.0 to 7,598.7    | 1,608 KiB     | 89.8           | 108.9   |
| macOS, M6      | 17   | 4,388.2       | 3,838.6 to 7,311.5    | not known     | 6.9            | 103.5   |
| macOS, M6      | 293  | 72,128.8      | 58,882.6 to 258,114.2 | not known     | 294.2          | 714.9   |

The whole table, read once in order, took 73.8 ms on Linux from the disk and 52.3 ms again. On macOS it took 246.1 and
28.3 ms.

## Outcome

It helps. A question pays 0.43 ms on Linux when none of its rows is in memory, and a few microseconds later on. The rule
asked for no function that reads the table ahead, so the crate has none.

## Cause

Each row is a read of its own. From the disk a row costs about 25 microseconds on Linux and about 250 on the M6. Why the
M6 takes longer was not looked for.

## Not measured

Rows of 768 bytes, which the converted file has. A Linux machine that is not virtual, a slow disk, and several texts at
once.

## When to try again

When the first question after a start is too slow somewhere. Reading the file once in order, as a digest does, puts the
whole table into memory.
