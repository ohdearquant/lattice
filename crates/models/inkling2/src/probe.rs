//! What the CPU decoder does inside a step, for the tests that compare another decoder with it.
//! Each thread has its own record.

use std::cell::RefCell;
use std::collections::VecDeque;

use lattice_weights::half_bits::{f16_bits_to_f32, f32_to_f16_bits};

thread_local! {
    static EXPERTS: RefCell<Vec<Vec<usize>>> = const { RefCell::new(Vec::new()) };
    static HALF_HISTORY: RefCell<VecDeque<Vec<f32>>> = const { RefCell::new(VecDeque::new()) };
}

/// Note the experts that one token was routed to.
pub(crate) fn record_experts(chosen: &[(usize, f32)]) {
    let ids = chosen.iter().map(|&(id, _)| id).collect();
    EXPERTS.with_borrow_mut(|experts| experts.push(ids));
}

/// The experts noted since the last call, in the order the layers ran.
pub(crate) fn take_experts() -> Vec<Vec<usize>> {
    EXPERTS.take()
}

/// The new keys and values that the other decoder rounded to 16 bits, those of the layer that runs
/// first in front. The CPU decoder goes on with them instead of its own.
pub(crate) fn set_half_history(kept: impl IntoIterator<Item = Vec<f32>>) {
    HALF_HISTORY.set(kept.into_iter().collect());
}

/// How many of the given keys and values no layer has taken yet.
pub(crate) fn half_history_left() -> usize {
    HALF_HISTORY.with_borrow(VecDeque::len)
}

/// Go on with the values that the other decoder kept, if there are any. A value near the middle of
/// two 16-bit ones may go either way, and the step between them is much more than the decoders
/// differ by. So each must be what a value within 1e-5 of the largest from that of the CPU rounds
/// to. Where the step is more than 2e-5 of the largest, only the two 16-bit values next to that of
/// the CPU can be. Small values have finer steps, and more of them pass.
pub(crate) fn round_history(values: &mut [f32]) {
    let Some(kept) = HALF_HISTORY.with_borrow_mut(VecDeque::pop_front) else {
        return;
    };
    assert_eq!(kept.len(), values.len());
    let largest = values.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    let near = 1e-5 * largest;
    let round = |value: f32| f16_bits_to_f32(f32_to_f16_bits(value));
    for (index, (value, kept)) in values.iter_mut().zip(kept).enumerate() {
        assert!(
            (round(*value - near)..=round(*value + near)).contains(&kept),
            "value {index}: {value} is not kept as {kept}"
        );
        *value = kept;
    }
}
