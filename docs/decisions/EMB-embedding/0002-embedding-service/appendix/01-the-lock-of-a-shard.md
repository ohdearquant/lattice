---
adr: EMB0002
appendix: 01
kind: evidence
date: 2026-12-29
copied_from: the raw output of both series, kept in full in 04-lock-timings.csv
---

# The lock of one part of the cache

## Question

The 16 parts of the cache used `parking_lot::RwLock`. Can a lock of the standard library take its place, so that the
package goes? And is a plain `Mutex` better, since a lookup always writes?

## Change

Three builds of the cache at 0.22 that differ in the type of the lock: `parking_lot::RwLock`, `std::sync::RwLock` and
`std::sync::Mutex`.

## Method

An Apple silicon computer that had other work, with a load average between 5 and 6. Each process ran all five cases and
printed one number for each. Two series:

- Series 1: `parking_lot` and `std::sync::RwLock`, 10 processes each, in the order A B B A.
- Series 2, one minute later: all three locks, 9 processes each, in an order that changes.

The keys were computed before the clock started.

## Numbers

Median nanoseconds for one call. Compare within a series only.

| case                                | series 1 `parking_lot` | series 1 `RwLock` | series 2 `parking_lot` | series 2 `RwLock` | series 2 `Mutex` |
| ----------------------------------- | ---------------------: | ----------------: | ---------------------: | ----------------: | ---------------: |
| hit, 1 thread                       |                   13.4 |              13.6 |                   13.4 |              14.1 |             15.7 |
| hit, 4 threads                      |                  115.3 |             116.9 |                  118.1 |             116.8 |            216.0 |
| hit, 8 threads                      |                  294.3 |             309.6 |                  337.7 |             340.5 |            667.4 |
| hit, 4 threads that want one part   |                  151.2 |             230.6 |                  136.6 |             173.5 |            338.1 |
| insert that drops another, 1 thread |                  101.1 |             100.7 |                  107.7 |             107.5 |            114.3 |

## Outcome

`Mutex` lost. With four and with eight threads it took 1.8 to 2.0 times as long as `std::sync::RwLock`, and each of its
processes was slower than every process of the other. For one thread and for the insert the ranges overlap, so
those two rows say little.

`std::sync::RwLock` went in. It is as fast as `parking_lot` in four of the five cases. When four threads want the same
part it was slower in series 1, where every one of its processes was slower than every process of `parking_lot`. In
series 2 the ranges overlap.

The record before this one gave 112 ns for the insert with `Mutex`. The raw numbers give 114.3.

## Cause

Not measured.

## Not measured

A computer without other work. Linux, and any processor that is not from Apple. The time of computing a key.

## When to try again

When a program spends visible time in the cache. That needs many threads that ask for the same few texts. A cache whose
lookup does not write would help there more than another lock.
