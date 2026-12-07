//! Page-aligned text-tower weight storage, shared by the CPU forward and the Metal state.

use lattice_inference_core::InferenceError;
use lattice_weights::aligned_f32::AlignedF32;
use std::ops::Deref;
use std::sync::Arc;

/// One large text-tower matrix in page-aligned storage. The model and every Metal state built
/// from it hold an `Arc` to it, and the state's buffers wrap these pages in place, so the matrix
/// is resident once. Under test its release is recorded in [`drop_log`], so the recorded event is
/// this storage's own drop, wherever the field that holds it is declared.
#[derive(Debug)]
pub(crate) struct WeightStorage(AlignedF32);

impl WeightStorage {
    /// Move `values` into new page-aligned storage; `values` is released before this returns.
    pub(crate) fn from_vec(values: Vec<f32>) -> Result<Arc<Self>, InferenceError> {
        let mut storage = AlignedF32::zeroed(values.len())?;
        storage.copy_from_slice(&values);
        Ok(Arc::new(Self(storage)))
    }

    /// Bytes owned: whole pages, at least four per value.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub(crate) fn allocation_bytes(&self) -> usize {
        self.0.allocation_bytes()
    }
}

impl Deref for WeightStorage {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        &self.0
    }
}

/// Tests poison a weight in place before any state shares it.
#[cfg(test)]
impl std::ops::DerefMut for WeightStorage {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0
    }
}

#[cfg(test)]
impl Drop for WeightStorage {
    fn drop(&mut self) {
        drop_log::record(drop_log::WEIGHT_STORAGE);
    }
}

/// Per-thread record of the order in which weight owners are released.
#[cfg(test)]
pub(crate) mod drop_log {
    use std::cell::RefCell;

    /// Recorded when a [`super::WeightStorage`] is released.
    pub(crate) const WEIGHT_STORAGE: &str = "weight storage";
    /// Recorded by a [`Probe`] with this label once a Metal state has released its weight buffers.
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    pub(crate) const METAL_BUFFERS: &str = "metal weight buffers";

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
    use lattice_weights::aligned_f32::PAGE_BYTES;

    #[test]
    fn storage_keeps_the_values_on_a_page_and_records_its_last_release() {
        drop_log::take();
        let storage = WeightStorage::from_vec(vec![1.0, -2.0, 3.5]).unwrap();
        assert_eq!(&storage[..], &[1.0, -2.0, 3.5]);
        assert_eq!(storage.as_ptr() as usize % PAGE_BYTES, 0);
        let clone = Arc::clone(&storage);
        drop(storage);
        assert!(drop_log::take().is_empty());
        drop(clone);
        assert_eq!(drop_log::take(), vec![drop_log::WEIGHT_STORAGE]);
    }
}
