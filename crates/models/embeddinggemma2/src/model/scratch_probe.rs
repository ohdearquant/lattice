//! Test-only probes for the CPU layer scratch path.
//!
//! The forward pass reports scratch growth, layer completion and slot placement here, and
//! fills or checks scratch regions with known patterns, all under the mode a test sets in
//! [`SCRATCH_TEST`]. With no mode set every probe does nothing. Builds without `cfg(test)`
//! compile `scratch_probe_off.rs` in its place, whose probes are empty functions, so the
//! forward pass calls them without `cfg` attributes of its own.

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum ScratchTestMode {
    #[default]
    Normal,
    Fresh,
    Active,
    TailA,
    TailB,
    Placement,
}

pub(super) struct ScratchPlacement {
    pub(super) layer: usize,
    pub(super) stage: &'static str,
    pub(super) arena: usize,
    pub(super) extent: usize,
    pub(super) leaves: Vec<(&'static str, usize, usize)>,
}

#[derive(Default)]
pub(super) struct ScratchTestEvents {
    pub(super) constructions: usize,
    pub(super) layers: Vec<usize>,
    pub(super) active_poison: usize,
    pub(super) tail_poison: usize,
    pub(super) tail_checks: usize,
    pub(super) placements: Vec<ScratchPlacement>,
}

#[derive(Default)]
pub(super) struct ScratchTestState {
    pub(super) mode: Option<ScratchTestMode>,
    pub(super) events: ScratchTestEvents,
}

thread_local! {
    pub(super) static SCRATCH_TEST: std::cell::RefCell<ScratchTestState> =
        const { std::cell::RefCell::new(ScratchTestState {
            mode: None,
            events: ScratchTestEvents {
                constructions: 0,
                layers: Vec::new(),
                active_poison: 0,
                tail_poison: 0,
                tail_checks: 0,
                placements: Vec::new(),
            },
        }) };
}

pub(super) fn scratch_fresh_requested() -> bool {
    SCRATCH_TEST.with(|state| state.borrow().mode == Some(ScratchTestMode::Fresh))
}

pub(super) fn scratch_record_construction() {
    SCRATCH_TEST.with(|state| {
        let mut state = state.borrow_mut();
        if state.mode.is_some() {
            state.events.constructions += 1;
        }
    });
}

pub(super) fn scratch_record_layer(layer: usize) {
    SCRATCH_TEST.with(|state| {
        let mut state = state.borrow_mut();
        if state.mode.is_some() {
            state.events.layers.push(layer);
        }
    });
}

pub(super) fn scratch_record_placement(
    layer: usize,
    stage: &'static str,
    arena: usize,
    extent: usize,
    leaves: &[(&'static str, &[f32])],
) {
    SCRATCH_TEST.with(|state| {
        let mut state = state.borrow_mut();
        if state.mode == Some(ScratchTestMode::Placement) {
            state.events.placements.push(ScratchPlacement {
                layer,
                stage,
                arena,
                extent,
                leaves: leaves
                    .iter()
                    .map(|(name, values)| (*name, values.as_ptr() as usize, values.len()))
                    .collect(),
            });
        }
    });
}

pub(super) fn scratch_pattern(mode: ScratchTestMode, index: usize) -> f32 {
    let pair = match mode {
        ScratchTestMode::TailA => [123.25, -321.5],
        ScratchTestMode::TailB => [-41.75, 19.5],
        _ => [13.25, -7.75],
    };
    pair[index % 2]
}

pub(super) fn scratch_poison(storage: &mut [f32], active: usize) {
    SCRATCH_TEST.with(|state| {
        let mut state = state.borrow_mut();
        let Some(mode) = state.mode else { return };
        let target = match mode {
            ScratchTestMode::Active => {
                state.events.active_poison += active;
                &mut storage[..active]
            }
            ScratchTestMode::TailA | ScratchTestMode::TailB => {
                state.events.tail_poison += storage.len() - active;
                &mut storage[active..]
            }
            _ => return,
        };
        for (index, value) in target.iter_mut().enumerate() {
            *value = scratch_pattern(mode, index);
        }
        for (index, value) in target.iter().enumerate() {
            assert_eq!(value.to_bits(), scratch_pattern(mode, index).to_bits());
        }
    });
}

pub(super) fn scratch_check_tail(storage: &[f32], active: usize) {
    SCRATCH_TEST.with(|state| {
        let mut state = state.borrow_mut();
        if let Some(mode @ (ScratchTestMode::TailA | ScratchTestMode::TailB)) = state.mode {
            for (index, value) in storage[active..].iter().enumerate() {
                assert_eq!(value.to_bits(), scratch_pattern(mode, index).to_bits());
                state.events.tail_checks += 1;
            }
        }
    });
}
