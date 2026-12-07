//! Page-aligned f32 storage that a Metal device can wrap without copying it.

use lattice_inference_core::InferenceError;
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

/// Alignment and size granule of every allocation: the 16 KiB page of Apple
/// silicon, which is also a whole number of the 4 KiB pages of Intel Macs.
const PAGE_BYTES: usize = 16 * 1024;

/// A zero-initialised `[f32]` whose allocation starts on a page boundary and
/// spans whole pages, the two conditions `newBufferWithBytesNoCopy` places on
/// the memory it wraps.
pub(crate) struct AlignedF32 {
    ptr: NonNull<f32>,
    len: usize,
    layout: Layout,
}

// SAFETY: `AlignedF32` uniquely owns its allocation, as `Vec<f32>` does.
unsafe impl Send for AlignedF32 {}
// SAFETY: a shared reference only reads the values, through `&[f32]`.
unsafe impl Sync for AlignedF32 {}

impl AlignedF32 {
    /// Allocate `len` zeroed values, rounded up to whole pages and at least one page.
    pub(crate) fn zeroed(len: usize) -> Result<Self, InferenceError> {
        let too_large = || {
            InferenceError::InvalidSafetensors(format!(
                "{len} f32 values do not fit one page-aligned allocation"
            ))
        };
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|bytes| bytes.max(1).checked_next_multiple_of(PAGE_BYTES))
            .ok_or_else(too_large)?;
        let layout = Layout::from_size_align(bytes, PAGE_BYTES).map_err(|_| too_large())?;
        // SAFETY: `layout` has a non-zero size.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw.cast::<f32>()) else {
            handle_alloc_error(layout)
        };
        Ok(Self { ptr, len, layout })
    }

    /// Bytes owned: a whole number of pages, at least `len * 4`.
    #[cfg(any(test, all(target_os = "macos", feature = "metal-gpu")))]
    pub(crate) fn allocation_bytes(&self) -> usize {
        self.layout.size()
    }
}

impl Deref for AlignedF32 {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        // SAFETY: `ptr` addresses `layout.size() >= len * 4` zero-initialised bytes
        // owned by `self`, aligned for f32.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedF32 {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as in `deref`, and `&mut self` makes the access unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedF32 {
    fn drop(&mut self) {
        #[cfg(test)]
        drop_log::record(drop_log::PROJECTION_STORAGE);
        // SAFETY: `ptr` was returned by `alloc_zeroed` for this same `layout`.
        unsafe { dealloc(self.ptr.as_ptr().cast(), self.layout) }
    }
}

impl std::fmt::Debug for AlignedF32 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedF32")
            .field("len", &self.len)
            .field("allocation_bytes", &self.layout.size())
            .finish()
    }
}

/// Per-thread record of the order in which weight owners are released.
#[cfg(test)]
pub(crate) mod drop_log {
    use std::cell::RefCell;

    /// Recorded when an [`super::AlignedF32`] releases its allocation.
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
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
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
    fn allocation_is_page_aligned_whole_pages_and_zeroed() {
        for len in [0, 1, PAGE_BYTES / 4, PAGE_BYTES / 4 + 1, 3 * PAGE_BYTES] {
            let storage = AlignedF32::zeroed(len).unwrap();
            assert_eq!(storage.len(), len);
            assert_eq!(storage.as_ptr() as usize % PAGE_BYTES, 0, "len {len}");
            assert_eq!(storage.allocation_bytes() % PAGE_BYTES, 0, "len {len}");
            assert!(storage.allocation_bytes() >= (len * 4).max(1), "len {len}");
            assert!(storage.iter().all(|&v| v == 0.0), "len {len}");
        }
    }

    #[test]
    fn oversized_request_is_an_error() {
        assert!(matches!(
            AlignedF32::zeroed(usize::MAX),
            Err(InferenceError::InvalidSafetensors(_))
        ));
    }
}
