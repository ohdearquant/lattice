//! Page-aligned projection storage whose release is recorded under test.

use lattice_inference_core::InferenceError;
use lattice_weights::aligned_f32::AlignedF32;
use std::ops::{Deref, DerefMut};

/// One projection matrix in page-aligned storage. Under test its release is
/// recorded in [`drop_log`], so the recorded event is this storage's own drop,
/// wherever the field that holds it is declared.
#[derive(Debug)]
pub(crate) struct ProjectionStorage(AlignedF32);

impl ProjectionStorage {
    /// Allocate `len` zeroed values; see [`AlignedF32::zeroed`].
    pub(crate) fn zeroed(len: usize) -> Result<Self, InferenceError> {
        AlignedF32::zeroed(len).map(Self)
    }
}

impl Deref for ProjectionStorage {
    type Target = AlignedF32;

    fn deref(&self) -> &AlignedF32 {
        &self.0
    }
}

impl DerefMut for ProjectionStorage {
    fn deref_mut(&mut self) -> &mut AlignedF32 {
        &mut self.0
    }
}

#[cfg(test)]
impl Drop for ProjectionStorage {
    fn drop(&mut self) {
        drop_log::record(drop_log::PROJECTION_STORAGE);
    }
}

/// Per-thread record of the order in which weight owners are released.
#[cfg(test)]
pub(crate) mod drop_log {
    use std::cell::RefCell;

    /// Recorded when a [`super::ProjectionStorage`] is released.
    pub(crate) const PROJECTION_STORAGE: &str = "projection storage";
    /// Recorded by [`Probe`]s labelled with this name once a Metal pass has released its buffers.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub(crate) const METAL_PASS: &str = "metal pass";

    std::thread_local! {
        static EVENTS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) fn record(event: &'static str) {
        EVENTS.with(|events| events.borrow_mut().push(event));
    }

    /// Return and clear this thread's events.
    pub(crate) fn take() -> Vec<&'static str> {
        EVENTS.with(|events| std::mem::take(&mut *events.borrow_mut()))
    }

    /// Records its label when dropped.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub(crate) struct Probe(pub(crate) &'static str);

    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    impl Drop for Probe {
        fn drop(&mut self) {
            record(self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn releasing_the_storage_records_its_own_event() {
        drop_log::take();
        let storage = ProjectionStorage::zeroed(1).unwrap();
        assert!(drop_log::take().is_empty());
        drop(storage);
        assert_eq!(drop_log::take(), vec![drop_log::PROJECTION_STORAGE]);
    }
}
