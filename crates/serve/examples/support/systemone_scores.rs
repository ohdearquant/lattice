pub(super) type Logits = Vec<Vec<f32>>;

pub(super) fn exact_rows<T>(rows: Vec<T>, expected: usize) -> Result<Vec<T>, String> {
    let got = rows.len();
    if got != expected {
        let i = got.min(expected);
        return Err(format!(
            "returned {got} rows for {expected}, first unmatched row {i}"
        ));
    }
    Ok(rows)
}

pub(super) fn record<const N: usize>(
    first: &mut [Option<Logits>; N],
    identical: &mut [bool; N],
    slot: usize,
    logits: Logits,
    widths: impl ExactSizeIterator<Item = usize>,
) -> Result<(), String> {
    let logits = exact_rows(logits, widths.len())?;
    if logits.is_empty() {
        return Err("empty scoring request".into());
    }
    for (i, (row, width)) in logits.iter().zip(widths).enumerate() {
        if width == 0 || row.len() != width {
            return Err(format!(
                "row {i} returned {} logits for {width} labels: {row:?}",
                row.len()
            ));
        }
        if let Some(j) = row.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "row {i} label {j} has non-finite bits {:08x} in {row:?}",
                row[j].to_bits()
            ));
        }
    }

    // Rotation can run the second full-prompt control before the first.
    let full_prompt = matches!(slot, 1 | 2);
    let previous = if full_prompt {
        first[1].as_ref().or(first[2].as_ref())
    } else {
        first[slot].as_ref()
    };
    if let Some(previous) = previous {
        let changed = |(x, y): (&f32, &f32)| x.to_bits() != y.to_bits();
        for (i, (a, b)) in previous.iter().zip(&logits).enumerate() {
            if let Some(j) = a.iter().zip(b).position(changed) {
                if full_prompt {
                    return Err(format!(
                        "full-prompt drift at row {i} label {j}: {:08x} vs {:08x} in {a:?} vs {b:?}",
                        a[j].to_bits(),
                        b[j].to_bits()
                    ));
                }
                identical[slot] = false;
                break;
            }
        }
    }
    if first[slot].is_none() {
        first[slot] = Some(logits);
    }
    Ok(())
}

pub(super) fn perrow_digest(logits: &[Vec<f32>]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for value in logits.iter().flatten() {
        hash.update(value.to_bits().to_le_bytes());
    }
    lattice_inference_core::hex_lower(&hash.finalize())
}

pub(super) fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    let bits = |v: &f32| v.to_bits();
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.iter().map(bits).eq(y.iter().map(bits)))
}

fn first_max(row: &[f32]) -> usize {
    (1..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

// Both arms have passed the same request's row and label checks.
pub(super) fn compare(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f64, usize) {
    let mut largest = 0.0_f64;
    let mut disagree = 0;
    for (x, y) in a.iter().zip(b) {
        disagree += usize::from(first_max(x) != first_max(y));
        for (&p, &q) in x.iter().zip(y) {
            largest = largest.max((f64::from(p) - f64::from(q)).abs());
        }
    }
    (largest, disagree)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cardinality_before_single_or_packed_extraction() {
        assert!(exact_rows(Vec::<u8>::new(), 0).is_ok());
        for n in [1, 3] {
            assert!(exact_rows(vec![0; n - 1], n).is_err());
            assert!(exact_rows(vec![0; n + 1], n).is_err());
            let rows: Vec<_> = (0..n).collect();
            assert_eq!(exact_rows(rows.clone(), n).unwrap(), rows);
        }
    }

    #[test]
    fn rejects_malformed_warmups_and_repeats_against_the_request() {
        let valid = vec![vec![2.0, 1.0], vec![3.0]];
        let mut first = [None, None, None];
        let mut identical = [true; 3];
        let mut check = |rows| record(&mut first, &mut identical, 2, rows, [2, 1].into_iter());
        for _ in 0..2 {
            assert!(check(vec![vec![2.0, 1.0]]).is_err());
            assert!(check(vec![vec![2.0, 1.0], vec![3.0], vec![4.0]]).is_err());
            assert!(check(vec![vec![2.0], vec![1.0, 3.0]]).is_err());
            assert!(check(vec![vec![2.0, 1.0], vec![]]).is_err());
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(check(vec![vec![2.0, 1.0], vec![bad]]).is_err());
            }
            check(valid.clone()).unwrap();
        }
        assert!(identical[2]);
        assert_eq!(first[2].as_ref(), Some(&valid));
    }

    #[test]
    fn empty_requests_and_empty_label_sets_have_no_winner() {
        let mut first = [None, None, None];
        assert!(record(&mut first, &mut [true; 3], 0, vec![], std::iter::empty()).is_err());
        assert!(record(&mut first, &mut [true; 3], 0, vec![vec![]], [0].into_iter()).is_err());
    }

    #[test]
    fn bit_drift_is_sticky_even_if_the_winner_stays_the_same() {
        let mut first = [None, None, None, None];
        let mut identical = [true; 4];
        for arm in [0, 3] {
            for v in [-0.0, 0.0, -0.0] {
                let logits = vec![vec![v]];
                record(&mut first, &mut identical, arm, logits, [1].into_iter()).unwrap();
            }
            assert!(!identical[arm]);
            assert!(same_bits(first[arm].as_ref().unwrap(), &[vec![-0.0]]));
        }
    }

    #[test]
    fn full_prompt_drift_fails_within_and_between_controls_in_either_order() {
        for slot in [1, 2] {
            let mut first = [None, None, None];
            let mut identical = [true; 3];
            let mut feed = |arm, v| {
                let logits = vec![vec![3.0], vec![2.0, v]];
                record(&mut first, &mut identical, arm, logits, [1, 2].into_iter())
            };
            feed(0, 1.0).unwrap();
            feed(slot, -0.0).unwrap();
            for arm in [slot, 3 - slot] {
                let err = feed(arm, 0.0).unwrap_err();
                assert!(err.contains("row 1 label 1: 80000000 vs 00000000"));
            }
            feed(3 - slot, -0.0).unwrap();
            assert!(feed(3 - slot, 0.0).is_err());
            assert!(same_bits(
                first[1].as_ref().unwrap(),
                first[2].as_ref().unwrap()
            ));
        }
    }

    #[test]
    fn digest_preserves_order_signed_zero_and_subnormal_bits() {
        let mut scores = [vec![1.0, -0.0], vec![0.0, -3.5, f32::from_bits(1)]];
        assert_eq!(
            perrow_digest(&scores),
            "5383fde83f78c3411f97cd192b6647d3904d0f8b9882fc880400fbc152d8a441"
        );
        scores[0][1] = 0.0;
        assert_eq!(
            perrow_digest(&scores),
            "96ca873800de87af78d3656f08be0a09b925ede2a3ba343928528621dea64b5b"
        );
    }

    #[test]
    fn first_maximum_is_independent_of_bit_identity() {
        let a = [vec![1.0, 1.0], vec![-0.0, 0.0], vec![0.0, 2.0, 2.0]];
        let b = [
            vec![1.0, 1.0 + f32::EPSILON],
            vec![0.0, -0.0],
            vec![0.0, 2.0, 2.0],
        ];
        assert_eq!(first_max(&a[2]), 1);
        assert_eq!(compare(&a, &b), (f64::from(f32::EPSILON), 1));
        assert_eq!(first_max(&a[1]), 0);
        assert!(!same_bits(&a[1..2], &b[1..2]));
        assert_eq!(
            compare(&[vec![-f32::MAX]], &[vec![f32::MAX]]),
            (2.0 * f64::from(f32::MAX), 0)
        );
    }
}
