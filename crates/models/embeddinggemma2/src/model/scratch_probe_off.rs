//! The CPU layer scratch probes outside test builds: each one does nothing.
//!
//! `scratch_probe.rs` holds the recording versions with the same signatures.

#[inline(always)]
pub(super) fn scratch_fresh_requested() -> bool {
    false
}

#[inline(always)]
pub(super) fn scratch_record_construction() {}

#[inline(always)]
pub(super) fn scratch_record_layer(_layer: usize) {}

#[inline(always)]
pub(super) fn scratch_record_placement(
    _layer: usize,
    _stage: &'static str,
    _arena: usize,
    _extent: usize,
    _leaves: &[(&'static str, &[f32])],
) {
}

#[inline(always)]
pub(super) fn scratch_poison(_storage: &mut [f32], _active: usize) {}

#[inline(always)]
pub(super) fn scratch_check_tail(_storage: &[f32], _active: usize) {}
