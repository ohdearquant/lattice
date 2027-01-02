//! Command submission for a decoder that waits for every step, and the f32 buffers it shares with
//! the CPU.

use lattice_inference_core::InferenceError;
use metal::{
    BlitCommandEncoderRef, Buffer, CommandBuffer, CommandBufferRef, CommandQueue, CommandQueueRef,
    ComputeCommandEncoderRef, Device, DeviceRef, MTLCommandBufferStatus, NSRange, foreign_types,
};
use objc::runtime::Sel;

use crate::q4::invalid;
use crate::{BufferPolicy, ZeroLengthPolicy, allocate};

fn runtime(message: String) -> InferenceError {
    InferenceError::Inference(message)
}

/// Most parts of one [`Context::run_parts`].
pub const COMMANDS: usize = 4;

/// A device and its queues.
///
/// [`Self::run`] and [`Self::run_parts`] submit to one queue in order and return once the GPU is
/// done, so successive calls can use the same scratch buffers.
pub struct Context {
    /// The device.
    pub device: Device,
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

/// A new command queue. There is no GPU work without one, so every queue of lattice comes from here.
///
/// # Errors
///
/// Returns an error if the device cannot create a queue.
///
/// # Panics
///
/// In a test run, which sets `LATTICE_METAL_TEST_ENFORCE`, on macOS: panics if this process does not
/// hold the GPU lock. Two programs on one GPU change each other's times and results.
pub fn command_queue(device: &DeviceRef) -> Result<CommandQueue, InferenceError> {
    #[cfg(target_os = "macos")]
    crate::measurement::require_gpu_lock();
    // SAFETY: newCommandQueue takes no arguments and returns a nullable owned MTLCommandQueue.
    // Nil is rejected before its ownership passes to the wrapper.
    unsafe {
        let raw: *mut metal::MTLCommandQueue =
            objc::Message::send_message(device, Sel::register("newCommandQueue"), ())
                .map_err(|error| runtime(format!("queue creation failed: {error}")))?;
        if raw.is_null() {
            return Err(runtime("queue allocation failed".into()));
        }
        Ok(<CommandQueue as foreign_types::ForeignType>::from_ptr(raw))
    }
}

fn command(queue: &CommandQueueRef) -> Result<&CommandBufferRef, InferenceError> {
    // SAFETY: commandBuffer takes no arguments and returns a nullable, autoreleased
    // MTLCommandBuffer. The callers keep the reference inside their pool.
    unsafe { create(queue, "commandBuffer") }
}

/// A submitted command. The GPU is done with its buffers once this is gone.
#[must_use]
pub struct Touch(CommandBuffer);

impl Touch {
    /// Wait and refuse a command that failed.
    ///
    /// # Errors
    ///
    /// Returns an error if the command did not complete.
    pub fn finish(self) -> Result<(), InferenceError> {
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
    /// Create the queues.
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot create a queue.
    pub fn new(device: &Device) -> Result<Self, InferenceError> {
        Ok(Self {
            device: device.clone(),
            queue: command_queue(device)?,
            aside: command_queue(device)?,
        })
    }

    /// Write zeros to the first four bytes of new buffers, without waiting. The commands of other
    /// calls run beside this one, so they must not use the buffers before it is over.
    ///
    /// # Errors
    ///
    /// Returns an error if the command or its encoder cannot be created.
    pub fn touch(&self, buffers: &[Buffer]) -> Result<Touch, InferenceError> {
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
    ///
    /// # Errors
    ///
    /// Returns the error of `encode`, or an error if the command cannot be created or fails.
    pub fn run(
        &self,
        encode: impl FnOnce(&ComputeCommandEncoderRef) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        self.run_parts(std::iter::once(encode), &mut false, |enc, f| f(enc))
    }

    /// Encode one to [`COMMANDS`] parts, each into a command of its own that is submitted before
    /// the next part is encoded, and wait for all of them. `submitted` becomes true with the first
    /// one. Always drain the queue, including when a later encoder refuses a buffer.
    ///
    /// # Errors
    ///
    /// Refuses any other number of parts. Returns the first error of `encode`, after which no
    /// further part is encoded, or an error if a command cannot be created or fails.
    pub fn run_parts<T>(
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
///
/// # Errors
///
/// Returns an error if the size overflows or the device cannot allocate the buffer.
pub fn floats(device: &Device, label: &str, sizes: &[usize]) -> Result<Buffer, InferenceError> {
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

/// Copy `values` into a buffer from [`floats`], `offset` values after its start.
///
/// # Panics
///
/// Panics if the values do not fit.
///
/// # Safety
///
/// `buffer` must be in shared memory, `values` must lie outside it, and no submitted command or
/// other thread may use it during the call.
pub unsafe fn write_at(buffer: &Buffer, offset: usize, values: &[f32]) {
    let capacity = buffer.length() as usize / size_of::<f32>();
    assert!(offset <= capacity && values.len() <= capacity - offset);
    // SAFETY: the checked range lies in shared memory. The caller passes values from outside it
    // and keeps every other user away.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            buffer.contents().cast::<f32>().add(offset),
            values.len(),
        );
    }
}

/// The first `count` values of a buffer from [`floats`].
///
/// # Panics
///
/// Panics if the buffer is shorter.
///
/// # Safety
///
/// `buffer` must be in shared memory, and no submitted command or other thread may write it during
/// the call.
pub unsafe fn read(buffer: &Buffer, count: usize) -> Vec<f32> {
    assert!(count <= buffer.length() as usize / size_of::<f32>());
    // SAFETY: the values lie in shared memory, and the caller keeps every writer away.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), count) }.to_vec()
}

/// Fill a buffer from [`floats`] with zeros.
///
/// # Safety
///
/// `buffer` must be in shared memory, and no submitted command or other thread may use it during
/// the call.
pub unsafe fn clear(buffer: &Buffer) {
    // SAFETY: the buffer is shared memory of this length, and the caller keeps every user away.
    unsafe {
        std::ptr::write_bytes(buffer.contents().cast::<u8>(), 0, buffer.length() as usize);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
