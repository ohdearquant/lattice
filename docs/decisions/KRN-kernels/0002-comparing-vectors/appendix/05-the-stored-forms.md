---
adr: KRN0002
appendix: 05
kind: specification
date: 2026-12-31
copied_from: ADR-018 and ADR-085 before they moved here, and the code in `crates/simd/src` of 2026-12-31
---

# The stored forms

## For all compressed forms

- A number that is not finite counts as 0, in the stored numbers and in the length.
- `norm` is the length of the source vector: the squares are added one after the other, in the order of the vector and
  in 32-bit floating point, and the root is taken at the end. A kernel may not change that order.
- To round means to the nearest whole number, and a half goes away from zero.
- For eight and four bits the cosine is 0 if the product of both lengths is zero or not finite. It is cut to the range
  from −1 to 1, because a compressed product can be slightly larger than the product of the lengths. One bit does not
  look at the lengths: two vectors of zeros have the same bits and count as equal.

## Int8

```text
largest = the largest absolute value in the vector
scale   = 127 / largest      if largest > 1e-10
          1                  otherwise
q[i]    = round(v[i] * scale), cut to -127 .. 127
v[i]    ≈ q[i] / scale
```

The structure also has the fields `zero_point`, `min_val` and `max_val`. `zero_point` is always 0. If the smallest or
the largest number is a zero, it gets a defined sign: the smallest is −0 if the vector contains a −0, and the largest is
+0 if it contains a +0. Without this rule the kernels wrote different bits into these two fields.

```text
product = sum(qa[i] * qb[i]) / (scale_a * scale_b)
cosine  = product / (norm_a * norm_b)
```

## Int4

```text
largest = the largest absolute value in the vector
scale   = 7.5 / largest      if largest > 1e-10
          1                  otherwise
q[i]    = round((v[i] + largest) * scale), cut to 0 .. 15
v[i]    ≈ q[i] / scale - largest
```

Two numbers share a byte. The one with the even index is in the upper four bits. With an odd number of dimensions the
lower four bits of the last byte are 0 and take no part in anything.

If `largest` is more than half of the largest 32-bit number, the sum `v[i] + largest` could overflow. Then both are
halved before they are added, and the scale is doubled.

The stored numbers are shifted by `largest`, so the product needs three sums and a correction:

```text
product = sum(qa[i] * qb[i]) / (scale_a * scale_b)
          - largest_b * sum(qa[i]) / scale_a
          - largest_a * sum(qb[i]) / scale_b
          + dimensions * largest_a * largest_b
cosine  = product / (norm_a * norm_b)
```

## Binary

```text
bit[i] = 1 if v[i] >= 0, otherwise 0
```

Eight bits share a byte, and the first dimension is in the highest bit. If the number of dimensions is not a multiple of
eight, the lowest bits of the last byte stay free. They are left out of the count, whatever they hold. Another limit
than 0 can be given. Going back to numbers gives 1 for a set bit and −1 for the others.

```text
cosine   ≈ 1 - 2 * different_bits / dimensions
distance ≈     2 * different_bits / dimensions
```

There is no product for this form. A prepared question that asks for one gets an error.

## Bytes for the numbers

| form     | bytes                      |
| -------- | -------------------------- |
| `Full`   | 4 × dimensions             |
| `Int8`   | dimensions                 |
| `Int4`   | dimensions / 2, rounded up |
| `Binary` | dimensions / 8, rounded up |
