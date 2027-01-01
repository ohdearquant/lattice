//! Projection weights held in the layout this platform's matrix multiply reads fastest.
#[cfg(not(target_vendor = "apple"))]
use super::matmul::matmul_bt;
#[cfg(target_vendor = "apple")]
use super::matmul::matmul_into;

/// **Unstable**: one `[n, k]` projection weight applied as `C = A · Wᵀ`, stored in the layout this
/// platform's matrix multiply reads fastest.
///
/// It is built from the row-major `[n, k]` rows that [`matmul_bt`](super::matmul_bt) takes (`n`
/// output features, `k` input features), and [`matmul`](Self::matmul) computes the same product.
/// On Apple systems the rows are stored transposed, as `[k, n]`, and multiplied with Accelerate's
/// untransposed product. For the few rows of a short text that call is several times faster than
/// the transposed-operand call `matmul_bt` makes (3.6x to 4.8x at 2 to 16 rows on a 384-wide
/// encoder's projections, about 1.2x at 128 rows), and for two or more rows it returns the same
/// bits in the shapes measured. Other platforms keep the rows as given and call `matmul_bt`.
/// Either layout holds `n * k` floats.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionWeight {
    data: Vec<f32>,
    out_features: usize,
    in_features: usize,
}

impl ProjectionWeight {
    /// Take ownership of row-major `[out_features, in_features]` rows.
    ///
    /// # Panics
    ///
    /// Panics when `out_features * in_features` overflows or differs from `rows.len()`.
    pub fn from_rows(rows: Vec<f32>, out_features: usize, in_features: usize) -> Self {
        assert_eq!(
            out_features.checked_mul(in_features),
            Some(rows.len()),
            "ProjectionWeight: rows.len() must equal out_features * in_features"
        );
        #[cfg(target_vendor = "apple")]
        let data = transpose(&rows, out_features, in_features);
        #[cfg(not(target_vendor = "apple"))]
        let data = rows;
        Self {
            data,
            out_features,
            in_features,
        }
    }

    /// Number of output features (`n`).
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Number of input features (`k`).
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// `c = a · Wᵀ` for `m` rows of `a` (`[m, in_features]`) into `c` (`[m, out_features]`).
    ///
    /// Matches `matmul_bt(a, rows, c, m, in_features, out_features)` with the rows this weight was
    /// built from. On Apple systems a single row may differ from `matmul_bt` in the last bits, and so may
    /// a product that `matmul_bt` runs as dot products (a few rows of a large weight);
    /// [`matmul_or_rows`](Self::matmul_or_rows) keeps the bits there. Pass `c` of exactly
    /// `m * out_features` elements: a longer slice may have its tail overwritten.
    ///
    /// # Panics
    ///
    /// Panics when `a` or `c` is shorter than the product needs, as `matmul_bt` does.
    pub fn matmul(&self, a: &[f32], c: &mut [f32], m: usize) {
        #[cfg(target_vendor = "apple")]
        matmul_into(a, &self.data, c, m, self.in_features, self.out_features);
        #[cfg(not(target_vendor = "apple"))]
        matmul_bt(a, &self.data, c, m, self.in_features, self.out_features);
    }

    /// `c = a · Wᵀ` as [`matmul`](Self::matmul), except for a product that `matmul_bt` runs as
    /// dot products: that one multiplies `rows`, the row-major `[out_features, in_features]` rows
    /// this weight was built from, with `matmul_bt`. From two rows of `a` the result then has the
    /// same bits as `matmul_bt(a, rows, c, m, in_features, out_features)` on every shape.
    ///
    /// # Panics
    ///
    /// Panics as [`matmul`](Self::matmul) does, and when `rows` is shorter than the weight.
    /// Release builds check only the length of `rows`; debug builds also compare the four
    /// corner elements with this weight and panic when one differs.
    pub fn matmul_or_rows(&self, rows: &[f32], a: &[f32], c: &mut [f32], m: usize) {
        assert!(
            rows.len() >= self.out_features * self.in_features,
            "ProjectionWeight::matmul_or_rows: rows shorter than the weight"
        );
        debug_assert!(
            self.corners_match(rows),
            "ProjectionWeight::matmul_or_rows: rows differ from the weight"
        );
        #[cfg(target_vendor = "apple")]
        if super::matmul::dot_path_applies(m, self.in_features, self.out_features) {
            super::matmul::matmul_bt(a, rows, c, m, self.in_features, self.out_features);
            return;
        }
        self.matmul(a, c, m);
    }

    /// Whether the four corner elements of row-major `rows` have the bits this weight stores.
    fn corners_match(&self, rows: &[f32]) -> bool {
        let (n, k) = (self.out_features, self.in_features);
        if n == 0 || k == 0 {
            return true;
        }
        [(0, 0), (0, k - 1), (n - 1, 0), (n - 1, k - 1)]
            .into_iter()
            .all(|(i, j)| {
                #[cfg(target_vendor = "apple")]
                let stored = self.data[j * n + i];
                #[cfg(not(target_vendor = "apple"))]
                let stored = self.data[i * k + j];
                rows[i * k + j].to_bits() == stored.to_bits()
            })
    }
}

#[cfg(target_vendor = "apple")]
fn transpose(rows: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows.len()];
    if k == 0 {
        return out;
    }
    for (i, row) in rows.chunks_exact(k).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            out[j * n + i] = value;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::ProjectionWeight;
    use crate::forward::cpu::matmul_bt;

    fn values(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 37 + seed) % 101) as f32 / 64.0 - 0.78)
            .collect()
    }

    fn reference(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        matmul_bt(a, w, &mut c, m, k, n);
        c
    }

    #[test]
    fn matches_matmul_bt_bits_from_two_rows() {
        // Fused Q/K/V, attention output and both feed-forward shapes of a 384-wide encoder.
        for (n, k) in [(1152, 384), (384, 384), (1536, 384), (384, 1536)] {
            let w = values(n * k, 3);
            let projection = ProjectionWeight::from_rows(w.clone(), n, k);
            for m in [2usize, 3, 16, 37, 128, 512] {
                let a = values(m * k, 11);
                let want = reference(&a, &w, m, k, n);
                let mut got = vec![0.0f32; m * n];
                projection.matmul(&a, &mut got, m);
                let mismatches = want
                    .iter()
                    .zip(&got)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert_eq!(mismatches, 0, "n={n} k={k} m={m}");
            }
        }
    }

    #[test]
    fn one_row_stays_within_rounding_of_matmul_bt() {
        let (n, k) = (1152, 384);
        let w = values(n * k, 5);
        let a = values(k, 7);
        let want = reference(&a, &w, 1, k, n);
        let mut got = vec![0.0f32; n];
        ProjectionWeight::from_rows(w, n, k).matmul(&a, &mut got, 1);
        for (x, y) in want.iter().zip(&got) {
            assert!((x - y).abs() <= 1e-4 * x.abs().max(1.0), "{x} vs {y}");
        }
    }

    #[test]
    fn small_and_empty_shapes_match_matmul_bt() {
        for (m, n, k) in [
            (2, 7, 5),
            (4, 1, 3),
            (3, 5, 1),
            (0, 4, 4),
            (2, 0, 3),
            (2, 3, 0),
        ] {
            let w = values(n * k, 1);
            let a = values(m * k, 2);
            let want = reference(&a, &w, m, k, n);
            let mut got = vec![0.0f32; m * n];
            let projection = ProjectionWeight::from_rows(w, n, k);
            assert_eq!(
                (projection.out_features(), projection.in_features()),
                (n, k)
            );
            projection.matmul(&a, &mut got, m);
            for (x, y) in want.iter().zip(&got) {
                assert!((x - y).abs() <= 1e-5, "m={m} n={n} k={k}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn matmul_or_rows_matches_matmul_bt_bits_where_it_takes_dot_products() {
        // A 768-wide encoder's feed-forward shapes, which `matmul_bt` runs as dot products at
        // two to four rows on Apple systems, and a 384-wide shape it never does.
        for (n, k) in [(3072, 768), (768, 3072), (1536, 384)] {
            let w = values(n * k, 9);
            let projection = ProjectionWeight::from_rows(w.clone(), n, k);
            for m in [2usize, 3, 4, 8, 16] {
                let a = values(m * k, 13);
                let want = reference(&a, &w, m, k, n);
                let mut got = vec![0.0f32; m * n];
                projection.matmul_or_rows(&w, &a, &mut got, m);
                let mismatches = want
                    .iter()
                    .zip(&got)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert_eq!(mismatches, 0, "n={n} k={k} m={m}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "rows shorter than the weight")]
    fn matmul_or_rows_refuses_short_rows() {
        let projection = ProjectionWeight::from_rows(vec![0.0; 12], 3, 4);
        let mut c = vec![0.0f32; 6];
        projection.matmul_or_rows(&[0.0; 11], &[0.0; 8], &mut c, 2);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "rows differ from the weight")]
    fn matmul_or_rows_refuses_other_rows_in_debug_builds() {
        let w = values(12, 1);
        let projection = ProjectionWeight::from_rows(w.clone(), 3, 4);
        let mut other = w;
        // Row 2, column 0: a corner whose stored position differs between the two layouts.
        other[8] += 1.0;
        let mut c = vec![0.0f32; 6];
        projection.matmul_or_rows(&other, &[0.0; 8], &mut c, 2);
    }

    #[test]
    #[should_panic(expected = "rows.len() must equal out_features * in_features")]
    fn refuses_rows_that_do_not_fill_the_shape() {
        let _ = ProjectionWeight::from_rows(vec![0.0; 11], 3, 4);
    }
}
