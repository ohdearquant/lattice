//! Internal reading of the memory Metal has allocated for this process.

use metal::Device;

/// Return the bytes the default device has allocated for this process, or `None` without one.
///
/// It reads a counter and submits no GPU work, so it takes no measurement lock.
#[doc(hidden)]
pub fn device_allocated_bytes() -> Option<u64> {
    Device::system_default().map(|device| device.current_allocated_size())
}

#[cfg(test)]
mod tests {
    use super::device_allocated_bytes;
    use metal::{Device, MTLResourceOptions};

    #[test]
    fn a_shared_buffer_is_counted_while_it_lives() {
        const HELD: u64 = 64 << 20;
        let _gpu = crate::measurement::gpu_test_lock();
        let Some(device) = Device::system_default() else {
            assert_eq!(device_allocated_bytes(), None);
            return;
        };
        let before = device_allocated_bytes().unwrap();
        let held = device.new_buffer(HELD, MTLResourceOptions::StorageModeShared);
        let during = device_allocated_bytes().unwrap();
        drop(held);
        let after = device_allocated_bytes().unwrap();
        assert!(during >= before + HELD, "{before} {during}");
        assert!(after + HELD <= during, "{during} {after}");
    }
}
