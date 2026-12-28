use super::*;

#[test]
fn the_small_schedule_gives_the_specified_rates() {
    let rate = |t| lr_at(t, 2, 6, 1.0, 0.25).expect("rate");
    assert_eq!(rate(1), 0.5);
    assert_eq!(rate(2), 1.0);
    assert_eq!(rate(4), 0.625);
    assert_eq!(rate(6), 0.25);
    let cosine = |t: u64| {
        let progress = (t - 2) as f64 / 4.0;
        (0.25 + 0.75 * (1.0 + (PI * progress).cos()) / 2.0) as f32
    };
    assert_eq!(rate(3), cosine(3));
    assert_eq!(rate(5), cosine(5));
    assert!((f64::from(rate(3)) - (0.25 + 0.375 * (1.0 + 0.5f64.sqrt()))).abs() < 1e-7);
}

#[test]
fn the_rate_rises_then_falls_and_hits_both_endpoints() {
    let (warmup, total, peak, floor) = (245, 12_219, 3e-4f32, 3e-5f32);
    let rates: Vec<f32> = (1..=total)
        .map(|t| lr_at(t, warmup, total, peak, floor).expect("rate"))
        .collect();
    let w = warmup as usize;
    assert!(rates[..w].windows(2).all(|pair| pair[0] < pair[1]));
    assert!(rates[w - 1..].windows(2).all(|pair| pair[0] >= pair[1]));
    assert_eq!(rates[w - 1], peak);
    assert_eq!(rates[rates.len() - 1], floor);
    assert!(rates.iter().all(|&rate| rate > 0.0 && rate <= peak));

    // A run resumed after k completed updates uses the rate of update k + 1.
    for completed in [0, 1, 244, 245, 6_000, 12_218] {
        let resumed = lr_at(completed + 1, warmup, total, peak, floor).expect("rate");
        assert_eq!(resumed, rates[completed as usize]);
    }
}

#[test]
fn invalid_inputs_are_refused() {
    assert_eq!(
        lr_at(1, 0, 6, 1.0, 0.25),
        Err(ScheduleError::BadWarmup {
            warmup: 0,
            total: 6
        })
    );
    assert_eq!(
        lr_at(1, 6, 6, 1.0, 0.25),
        Err(ScheduleError::BadWarmup {
            warmup: 6,
            total: 6
        })
    );
    assert_eq!(
        lr_at(0, 2, 6, 1.0, 0.25),
        Err(ScheduleError::OutOfRange {
            update: 0,
            total: 6
        })
    );
    assert_eq!(
        lr_at(7, 2, 6, 1.0, 0.25),
        Err(ScheduleError::OutOfRange {
            update: 7,
            total: 6
        })
    );
    for (peak, floor) in [
        (0.25, 1.0),
        (1.0, -0.1),
        (f32::NAN, 0.0),
        (f32::INFINITY, 0.0),
        (1.0, f32::NAN),
    ] {
        assert_eq!(
            lr_at(3, 2, 6, peak, floor),
            Err(ScheduleError::BadRates),
            "{peak} {floor}"
        );
    }
    assert_eq!(lr_at(4, 2, 6, 0.5, 0.5), Ok(0.5));
}

#[test]
fn the_proposed_budget_gives_the_specified_update_counts() {
    assert_eq!(16 * 1023, 16_368);
    assert_eq!(12_218u64 * 16_368 + 15_776, 200_000_000);
    assert_eq!(updates_for_budget(200_000_000, 16, 1024), Ok(12_219));
    assert_eq!(default_warmup(12_219), 245);
    assert_eq!(updates_for_budget(95 * 127 + 1, 16, 128), Ok(6));
    assert_eq!(updates_for_budget(16_368, 16, 1024), Ok(1));
    assert!(updates_for_budget(0, 16, 1024).is_err());
    assert!(updates_for_budget(10, 0, 1024).is_err());
    assert!(updates_for_budget(10, 16, 1).is_err());
    assert!(updates_for_budget(10, u64::MAX, 3).is_err());
}
