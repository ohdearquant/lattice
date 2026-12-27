//! The device, its queue and the buffers of a decoder.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::{BufferPolicy, ZeroLengthPolicy, allocate};
use metal::{
    BlitCommandEncoderRef, Buffer, CommandBuffer, CommandBufferRef, CommandQueue, CommandQueueRef,
    ComputeCommandEncoderRef, Device, MTLCommandBufferStatus, NSRange, foreign_types,
};
use objc::runtime::Sel;

pub(super) fn invalid(message: String) -> InferenceError {
    InferenceError::InvalidInput(message)
}

pub(super) fn runtime(message: String) -> InferenceError {
    InferenceError::Inference(message)
}

/// Upper bound on the number of successive submissions of a block of inputs.
pub(super) const COMMANDS: usize = 4;

/// A single queue orders access to the scratch buffers.
pub(super) struct Context {
    pub(super) device: Device,
    queue: CommandQueue,
    /// For a command that shares no buffer with those of `queue` while both run.
    aside: CommandQueue,
}

/// Ask an object for a new one. Nil is an error.
///
/// # Safety
///
/// `method` must take no arguments and return a nullable, autoreleased object of the class of `T`.
/// The reference must stay inside the current autorelease pool.
unsafe fn create<'a, T>(from: &'a impl objc::Message, method: &str) -> Result<&'a T, InferenceError>
where
    T: foreign_types::ForeignTypeRef,
    T::CType: 'static,
{
    // SAFETY: the caller names a method without arguments that returns such an object.
    let raw: *mut T::CType =
        unsafe { objc::Message::send_message(from, Sel::register(method), ()) }
            .map_err(|error| runtime(format!("{method} failed: {error}")))?;
    if raw.is_null() {
        return Err(runtime(format!("{method} returned nothing")));
    }
    // SAFETY: the object is not nil and lives as long as the pool.
    Ok(unsafe { T::from_ptr(raw) })
}

fn command(queue: &CommandQueueRef) -> Result<&CommandBufferRef, InferenceError> {
    // SAFETY: commandBuffer takes no arguments and returns a nullable, autoreleased
    // MTLCommandBuffer. The callers keep the reference inside their pool.
    unsafe { create(queue, "commandBuffer") }
}

/// A submitted command. The GPU is done with its buffers once this is gone.
#[must_use]
pub(super) struct Touch(CommandBuffer);

impl Touch {
    /// Wait and refuse a command that failed.
    pub(super) fn finish(self) -> Result<(), InferenceError> {
        self.0.wait_until_completed();
        match self.0.status() {
            MTLCommandBufferStatus::Completed => Ok(()),
            status => Err(runtime(format!("command buffer ended with {status:?}"))),
        }
    }
}

impl Drop for Touch {
    fn drop(&mut self) {
        self.0.wait_until_completed();
    }
}

impl Context {
    pub(super) fn new(device: &Device) -> Result<Self, InferenceError> {
        // SAFETY: newCommandQueue takes no arguments and returns a nullable owned MTLCommandQueue.
        // Nil is rejected before its ownership passes to the wrapper.
        let queue = || unsafe {
            let raw: *mut metal::MTLCommandQueue =
                objc::Message::send_message(&**device, Sel::register("newCommandQueue"), ())
                    .map_err(|error| runtime(format!("queue creation failed: {error}")))?;
            if raw.is_null() {
                return Err(runtime("queue allocation failed".into()));
            }
            Ok(<CommandQueue as foreign_types::ForeignType>::from_ptr(raw))
        };
        Ok(Self {
            device: device.clone(),
            queue: queue()?,
            aside: queue()?,
        })
    }

    /// Write zeros to the first four bytes of new buffers, without waiting. The commands of other
    /// calls run beside this one, so they must not use the buffers before it is over.
    pub(super) fn touch(&self, buffers: &[Buffer]) -> Result<Touch, InferenceError> {
        objc::rc::autoreleasepool(|| {
            let command = command(&self.aside)?;
            // SAFETY: blitCommandEncoder takes no arguments and returns a nullable, autoreleased
            // encoder of this command. The reference stays inside this pool.
            let encoder: &BlitCommandEncoderRef = unsafe { create(command, "blitCommandEncoder") }?;
            for buffer in buffers {
                encoder.fill_buffer(buffer, NSRange::new(0, 4), 0);
            }
            encoder.end_encoding();
            command.commit();
            Ok(Touch(command.to_owned()))
        })
    }

    /// Encode into one compute encoder, submit it and wait. If `encode` fails, nothing is submitted.
    pub(super) fn run(
        &self,
        encode: impl FnOnce(&ComputeCommandEncoderRef) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        self.run_parts(std::iter::once(encode), &mut false, |enc, f| f(enc))
    }

    /// Always drain the queue, including when a later encoder refuses a buffer.
    pub(super) fn run_parts<T>(
        &self,
        parts: impl ExactSizeIterator<Item = T>,
        submitted: &mut bool,
        mut encode: impl FnMut(&ComputeCommandEncoderRef, T) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        if !(1..=COMMANDS).contains(&parts.len()) {
            return Err(invalid("invalid command count".into()));
        }
        // Command buffers and encoders are autoreleased, also on threads Rust starts.
        objc::rc::autoreleasepool(|| {
            let mut pending = [None; COMMANDS];
            let mut encoded = parts.enumerate().try_for_each(|(i, part)| {
                let command = command(&self.queue)?;
                // SAFETY: computeCommandEncoder takes no arguments and returns a nullable, autoreleased
                // encoder of this command. The reference stays inside this pool.
                let encoder: &ComputeCommandEncoderRef =
                    unsafe { create(command, "computeCommandEncoder") }?;
                let encoded = encode(encoder, part);
                encoder.end_encoding();
                encoded?;
                pending[i] = Some(command);
                command.commit();
                *submitted = true;
                Ok::<_, InferenceError>(())
            });
            // Wait on the tail. If any earlier buffer still reports a nonterminal
            // status (including after an error), drain it before scratch is reused.
            for (i, command) in pending.into_iter().flatten().rev().enumerate() {
                use MTLCommandBufferStatus::{Completed, Error};
                if i == 0 || !matches!(command.status(), Completed | Error) {
                    command.wait_until_completed();
                }
                let status = command.status();
                if status != Completed {
                    encoded = Err(runtime(format!("command buffer ended with {status:?}")));
                }
            }
            encoded
        })
    }
}

/// A shared buffer with room for the product of `sizes` f32 values.
pub(super) fn floats(
    device: &Device,
    label: &str,
    sizes: &[usize],
) -> Result<Buffer, InferenceError> {
    let count = sizes
        .iter()
        .try_fold(1usize, |product, &size| product.checked_mul(size))
        .ok_or_else(|| invalid(format!("{label}: the size {sizes:?} overflows")))?;
    let policy = BufferPolicy {
        zero_length: ZeroLengthPolicy::MinimumF32,
        invalid,
        runtime,
    };
    allocate(device, count, label, policy)
}

/// Copy `values` at an offset in floats into a buffer from [`floats`]. No submitted command may use it.
pub(super) fn write_at(buffer: &Buffer, offset: usize, values: &[f32]) {
    let capacity = buffer.length() as usize / size_of::<f32>();
    assert!(offset <= capacity && values.len() <= capacity - offset);
    // SAFETY: the checked range lies in shared memory, distinct from the CPU input,
    // and no submitted command is using it.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            buffer.contents().cast::<f32>().add(offset),
            values.len(),
        );
    }
}

/// The first `count` values of a buffer from [`floats`], once the command that writes them is done.
pub(super) fn read(buffer: &Buffer, count: usize) -> Vec<f32> {
    assert!((count * size_of::<f32>()) as u64 <= buffer.length());
    // SAFETY: the buffer is shared memory that holds the values, and no command uses it.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), count) }.to_vec()
}

/// Fill a buffer from [`floats`] with zeros. No submitted command may use it.
pub(super) fn clear(buffer: &Buffer) {
    // SAFETY: the buffer is shared memory of this length, and no command uses it.
    unsafe {
        std::ptr::write_bytes(buffer.contents().cast::<u8>(), 0, buffer.length() as usize);
    }
}

#[cfg(test)]
mod tests {
    use lattice_metal_runtime::measurement::gpu_test_lock;

    use super::super::tests::device;
    use super::*;

    #[test]
    fn a_touch_writes_four_bytes_and_is_over_when_it_is_gone() {
        let Some(device) = device() else { return };
        let _gpu = gpu_test_lock();
        let context = Context::new(&device).unwrap();
        for finish in [false, true] {
            let new = |_| floats(&device, "touched", &[1 << 18]).unwrap();
            let buffers: Vec<_> = (0..64).map(new).collect();
            for buffer in &buffers {
                write_at(buffer, 0, &[1.0; 3]);
            }
            let touch = context.touch(&buffers).unwrap();
            let command = touch.0.clone();
            if finish {
                touch.finish().unwrap();
            } else {
                drop(touch);
            }
            assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
            for buffer in &buffers {
                assert_eq!(read(buffer, 4), [0.0, 1.0, 1.0, 0.0]);
            }
        }
    }
}
