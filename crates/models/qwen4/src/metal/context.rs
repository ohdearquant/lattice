//! The device, its queue and the buffers of a decoder.

use lattice_inference_core::InferenceError;
use lattice_metal_runtime::{BufferPolicy, ZeroLengthPolicy, allocate};
use metal::{
    Buffer, CommandQueue, ComputeCommandEncoderRef, Device, MTLCommandBufferStatus, foreign_types,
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
}

impl Context {
    pub(super) fn new(device: &Device) -> Result<Self, InferenceError> {
        // SAFETY: newCommandQueue takes no arguments and returns a nullable owned MTLCommandQueue.
        // Nil is rejected before its ownership passes to the wrapper.
        let queue = unsafe {
            let raw: *mut metal::MTLCommandQueue =
                objc::Message::send_message(&**device, Sel::register("newCommandQueue"), ())
                    .map_err(|error| runtime(format!("queue creation failed: {error}")))?;
            if raw.is_null() {
                return Err(runtime("queue allocation failed".into()));
            }
            <CommandQueue as foreign_types::ForeignType>::from_ptr(raw)
        };
        Ok(Self {
            device: device.clone(),
            queue,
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
                // SAFETY: commandBuffer takes no arguments and returns a nullable, autoreleased
                // MTLCommandBuffer. Nil is rejected, and the reference stays inside this pool.
                let command = unsafe {
                    let raw: *mut metal::MTLCommandBuffer = objc::Message::send_message(
                        &*self.queue,
                        Sel::register("commandBuffer"),
                        (),
                    )
                    .map_err(|error| runtime(format!("command creation failed: {error}")))?;
                    if raw.is_null() {
                        return Err(runtime("command buffer allocation failed".into()));
                    }
                    <metal::CommandBufferRef as foreign_types::ForeignTypeRef>::from_ptr(raw)
                };
                // SAFETY: computeCommandEncoder takes no arguments and returns a nullable, autoreleased
                // encoder of this command. Nil is rejected, and the reference stays inside this pool.
                let encoder = unsafe {
                    let raw: *mut metal::MTLComputeCommandEncoder = objc::Message::send_message(
                        command,
                        Sel::register("computeCommandEncoder"),
                        (),
                    )
                    .map_err(|error| runtime(format!("encoder creation failed: {error}")))?;
                    if raw.is_null() {
                        return Err(runtime("compute encoder allocation failed".into()));
                    }
                    <ComputeCommandEncoderRef as foreign_types::ForeignTypeRef>::from_ptr(raw)
                };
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
