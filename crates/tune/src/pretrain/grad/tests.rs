use super::*;

fn mean(adds: &[(u64, &[f32], f32, u64)], len: usize) -> Result<MeanGrad, GradError> {
    let mut acc = GradAccumulator::new(len);
    for &(ordinal, grad, loss, valid) in adds {
        acc.add(ordinal, grad, loss, valid)?;
    }
    acc.finish()
}

#[test]
fn the_update_takes_one_token_mean() {
    let token_mean = mean(&[(0, &[1.0], 1.0, 1), (1, &[-1.5], 3.0, 3)], 1).expect("mean");
    assert_eq!(token_mean.grad, vec![-0.125]);
    assert_eq!(token_mean.loss, 1.0);
    assert_eq!(token_mean.valid, 4);
    let mean_of_means = (1.0f32 + (-1.5 / 3.0)) / 2.0;
    assert_eq!(mean_of_means, 0.25);
    assert_ne!(token_mean.grad[0], mean_of_means);

    // One target of gradient 1 and three of -1/2, -1/2 and 0 cancel exactly.
    let cancel = mean(&[(0, &[1.0], 0.0, 1), (1, &[-0.5 + -0.5 + 0.0], 0.0, 3)], 1).expect("mean");
    assert_eq!(cancel.grad, vec![0.0]);
}

#[test]
fn partials_fold_in_ordinal_order_whatever_the_arrival_order() {
    let parts: [(u64, [f32; 2]); 3] = [(0, [1e8, 3.0]), (1, [-1e8, 0.0]), (2, [1.0, -3.0])];
    let orders = [[0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]];
    let mut results = Vec::new();
    for order in orders {
        let mut acc = GradAccumulator::new(2);
        for index in order {
            let (ordinal, grad) = parts[index];
            acc.add(ordinal, &grad, 0.5, 2).expect("add");
        }
        results.push(acc.finish().expect("finish"));
    }
    let bits = |m: &MeanGrad| m.grad.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for result in &results {
        assert_eq!(bits(result), bits(&results[0]));
    }
    // In ordinal order 1e8 - 1e8 + 1 keeps the 1; arriving with 1 first would lose it.
    assert_eq!(results[0].grad, vec![1.0 / 6.0, 0.0]);
    assert_eq!((1.0f32 + 1e8) - 1e8, 0.0);
}

#[test]
fn empty_zero_and_refused_contributions() {
    let mut acc = GradAccumulator::new(2);
    acc.add(0, &[5.0, 5.0], 9.0, 0).expect("empty is skipped");
    assert_eq!(acc.valid(), Ok(0));
    acc.add(0, &[0.0, 0.0], 0.0, 2).expect("zero counts");
    assert_eq!(acc.valid(), Ok(2));

    let before = acc.valid();
    assert_eq!(
        acc.add(1, &[f32::NAN, 0.0], 0.0, 1),
        Err(GradError::NonFinite("a gradient"))
    );
    assert_eq!(
        acc.add(1, &[0.0, 0.0], f32::INFINITY, 1),
        Err(GradError::NonFinite("a loss"))
    );
    assert_eq!(
        acc.add(1, &[0.0], 0.0, 1),
        Err(GradError::Length {
            expected: 2,
            found: 1
        })
    );
    assert_eq!(
        acc.add(0, &[1.0, 1.0], 0.0, 1),
        Err(GradError::DuplicateOrdinal(0))
    );
    assert_eq!(
        acc.add(1, &[1.0, 1.0], 0.0, u64::MAX),
        Err(GradError::Overflow)
    );
    assert_eq!(acc.valid(), before);
    assert_eq!(
        acc.finish(),
        Ok(MeanGrad {
            grad: vec![0.0, 0.0],
            loss: 0.0,
            valid: 2
        })
    );

    assert_eq!(GradAccumulator::new(1).finish(), Err(GradError::NoTargets));
    assert_eq!(mean(&[(0, &[5.0], 1.0, 0)], 1), Err(GradError::NoTargets));
    assert_eq!(
        mean(&[(0, &[f32::MAX], 0.0, 1), (1, &[f32::MAX], 0.0, 1)], 1),
        Err(GradError::NonFinite("the summed gradient"))
    );
}
