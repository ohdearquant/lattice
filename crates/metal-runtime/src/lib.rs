//! Shared Metal buffers, command encoding, pipeline construction and shader sources.

#![cfg(target_os = "macos")]
#![warn(missing_docs)]

#[cfg(feature = "metal-gpu")]
use metal::{
    Buffer, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device, Library,
    MTLResourceOptions, MTLSize,
};

#[cfg(feature = "metal-gpu")]
use lattice_inference_core::InferenceError;

#[cfg(feature = "metal-gpu")]
pub mod attention;
#[cfg(feature = "metal-gpu")]
pub mod conv;
#[cfg(feature = "metal-gpu")]
pub mod dense;
#[cfg(feature = "metal-gpu")]
pub mod experts;
/// Repository-internal guards shared by GPU tests and measurement targets.
///
/// This module is hidden from generated documentation and is not a supported
/// production API. It is exported because Cargo builds integration tests, benches,
/// examples, and binaries as separate crates, here and in the crates above this one.
#[cfg(feature = "measurement")]
#[doc(hidden)]
pub mod measurement;
#[cfg(feature = "metal-gpu")]
pub mod msl;
#[cfg(feature = "metal-gpu")]
pub mod norm;
#[cfg(feature = "metal-gpu")]
pub mod q4;
#[cfg(all(test, feature = "metal-gpu"))]
mod testing;

/// Threads per group for elementwise dispatch.
#[cfg(feature = "metal-gpu")]
pub const ELEMENT_THREADS: u64 = 256;

/// Bind the entire buffer at offset zero to a compute argument.
#[cfg(feature = "metal-gpu")]
pub fn bind(enc: &ComputeCommandEncoderRef, index: u64, buffer: &Buffer) {
    enc.set_buffer(index, Some(buffer), 0);
}

/// A place in a buffer.
#[cfg(feature = "metal-gpu")]
#[derive(Debug, Clone, Copy)]
pub struct At<'a> {
    /// The buffer.
    pub buffer: &'a Buffer,
    /// Bytes before the first value.
    pub offset: u64,
}

#[cfg(feature = "metal-gpu")]
impl<'a> From<&'a Buffer> for At<'a> {
    fn from(buffer: &'a Buffer) -> Self {
        Self { buffer, offset: 0 }
    }
}

#[cfg(feature = "metal-gpu")]
impl<'a> At<'a> {
    /// Refuse a place that is not aligned or not followed by `values` values of `bytes` bytes.
    pub(crate) fn check(
        &self,
        name: &str,
        values: Option<usize>,
        bytes: usize,
    ) -> Result<q4::Span<'a>, InferenceError> {
        let bytes = values
            .and_then(|values| values.checked_mul(bytes))
            .ok_or_else(|| q4::invalid(format!("{name}: the size overflows")))?;
        q4::check_aligned(name, self.offset)?;
        q4::check_range(name, self.buffer, self.offset, bytes as u64)
    }

    pub(crate) fn bind(&self, enc: &ComputeCommandEncoderRef, index: u64) {
        enc.set_buffer(index, Some(self.buffer), self.offset);
    }
}

/// Copy one initialized value into a compute argument.
///
/// `NoUninit` excludes uninitialized padding from the bytes copied by Metal.
/// A compile-time assertion rejects zero-sized values and values of 4096 bytes
/// or more, so this helper only uploads nonempty values and stays below Metal's
/// documented 4 KB limit.
/// See Apple's [`setBytes:length:atIndex:` documentation](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbytes(_:length:index:)).
#[cfg(feature = "metal-gpu")]
pub fn scalar<T: bytemuck::NoUninit>(enc: &ComputeCommandEncoderRef, index: u64, value: &T) {
    const { assert!(size_of::<T>() > 0 && size_of::<T>() < 4096) };
    enc.set_bytes(
        index,
        size_of::<T>() as u64,
        std::ptr::from_ref(value).cast(),
    );
}

/// Dispatch enough elementwise thread groups to cover `count` elements.
#[cfg(feature = "metal-gpu")]
pub fn element_dispatch(enc: &ComputeCommandEncoderRef, count: u32) {
    enc.dispatch_thread_groups(
        MTLSize::new(u64::from(count).div_ceil(ELEMENT_THREADS), 1, 1),
        MTLSize::new(ELEMENT_THREADS, 1, 1),
    );
}

/// Allocation length to request for an empty f32 buffer.
#[derive(Clone, Copy)]
#[cfg(feature = "metal-gpu")]
pub enum ZeroLengthPolicy {
    /// Request exactly zero bytes for an empty buffer.
    Exact,
    /// Request at least one f32 for an empty buffer.
    MinimumF32,
}

#[cfg(feature = "metal-gpu")]
impl ZeroLengthPolicy {
    fn allocation_length(self, bytes: u64) -> u64 {
        match self {
            Self::Exact => bytes,
            Self::MinimumF32 => bytes.max(4),
        }
    }
}

/// Empty-allocation behavior and error constructors for buffer operations.
#[derive(Clone, Copy)]
#[cfg(feature = "metal-gpu")]
pub struct BufferPolicy {
    /// Length policy for an empty allocation.
    pub zero_length: ZeroLengthPolicy,
    /// Constructor for invalid element counts or host lengths.
    pub invalid: fn(String) -> InferenceError,
    /// Constructor for device allocation and accessibility errors.
    pub runtime: fn(String) -> InferenceError,
}

/// Copy strategy for initializing a newly allocated shared buffer.
#[cfg(feature = "metal-gpu")]
pub enum UploadCopy {
    /// Copy f32 values directly into shared storage.
    Direct,
    /// Delegate copying to a caller-supplied checked writer.
    Checked(fn(&Buffer, &[f32]) -> Result<(), InferenceError>),
}

/// Check the element count, u32 indexing range and host f32 slice capacity.
#[cfg(feature = "metal-gpu")]
pub fn elements(
    name: &str,
    rows: usize,
    width: usize,
    invalid: fn(String) -> InferenceError,
) -> Result<usize, InferenceError> {
    let count = rows
        .checked_mul(width)
        .ok_or_else(|| invalid(format!("{name} element count overflow")))?;
    u32::try_from(count).map_err(|_| invalid(format!("{name} exceeds u32 indexing")))?;
    let bytes = count
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| invalid(format!("{name} byte count overflow")))?;
    if bytes > isize::MAX as usize {
        return Err(invalid(format!("{name} exceeds host slice capacity")));
    }
    Ok(count)
}

/// Allocate a labeled, CPU-accessible shared buffer for `count` f32 values.
///
/// Checks indexing, host slice and device capacity before allocation. A nil
/// allocation or inaccessible contents is an error. The returned buffer has at
/// least the requested byte length; `policy` controls empty allocation length.
#[cfg(feature = "metal-gpu")]
pub fn allocate(
    device: &Device,
    count: usize,
    label: &str,
    policy: BufferPolicy,
) -> Result<Buffer, InferenceError> {
    let count = elements(label, count, 1, policy.invalid)?;
    allocate_bytes(device, count * size_of::<f32>(), label, policy)
}

#[cfg(feature = "metal-gpu")]
fn allocate_bytes(
    device: &Device,
    bytes: usize,
    label: &str,
    policy: BufferPolicy,
) -> Result<Buffer, InferenceError> {
    let runtime = policy.runtime;
    if bytes > isize::MAX as usize {
        return Err((policy.invalid)(format!(
            "{label} exceeds host slice capacity"
        )));
    }
    let bytes = bytes as u64;
    if bytes > device.max_buffer_length() {
        return Err(runtime(format!(
            "{label} exceeds the device buffer capacity"
        )));
    }
    let selector = objc::runtime::Sel::register("newBufferWithLength:options:");
    // SAFETY: this is the Metal allocation selector with its documented NSUInteger
    // length/options ABI and nullable object return. A raw pointer preserves nil
    // until it can be checked, unlike metal-rs's non-null Buffer return type.
    let raw: *mut metal::MTLBuffer = unsafe {
        objc::Message::send_message(
            &**device,
            selector,
            (
                policy.zero_length.allocation_length(bytes),
                MTLResourceOptions::StorageModeShared,
            ),
        )
    }
    .map_err(|error| runtime(format!("{label} allocation message failed: {error}")))?;
    if raw.is_null() {
        return Err(runtime(format!("{label} allocation failed")));
    }
    // SAFETY: Metal returned a non-null owned (+1) MTLBuffer. Transferring that
    // ownership exactly once to Buffer pairs it with metal-rs's release on drop.
    let buffer = unsafe { <Buffer as metal::foreign_types::ForeignType>::from_ptr(raw) };
    buffer.set_label(label);
    if buffer.contents().is_null() || buffer.length() < bytes {
        return Err(runtime(format!("{label} allocation is not CPU accessible")));
    }
    Ok(buffer)
}

/// Allocate a labeled, CPU-accessible shared buffer and copy `values` into it.
///
/// Uses the nil, capacity and length checks of [`allocate`], then copies directly
/// or calls the supplied checked writer. Empty uploads follow `policy`.
#[cfg(feature = "metal-gpu")]
pub fn upload(
    device: &Device,
    values: &[f32],
    label: &str,
    policy: BufferPolicy,
    copy: UploadCopy,
) -> Result<Buffer, InferenceError> {
    match copy {
        UploadCopy::Direct => {
            let count = elements(label, values.len(), 1, policy.invalid)?;
            let src: &[u8] = bytemuck::cast_slice(values);
            initialize(
                device,
                count * size_of::<f32>(),
                label,
                policy,
                [Ok(src)],
                std::convert::identity,
            )
        }
        UploadCopy::Checked(write) => {
            let buffer = allocate(device, values.len(), label, policy)?;
            write(&buffer, values)?;
            Ok(buffer)
        }
    }
}

/// Fill a new shared buffer from initialized chunks before publishing it.
///
/// Reject empty requests, length mismatches and failed chunks. The producer
/// never sees the allocation, even if it fails after the first write.
#[cfg(feature = "metal-gpu")]
#[doc(hidden)]
pub fn upload_bytes<B: AsRef<[u8]>>(
    device: &Device,
    bytes: usize,
    label: &str,
    chunks: impl IntoIterator<Item = Result<B, String>>,
) -> Result<Buffer, String> {
    if bytes == 0 {
        return Err(format!("{label} requires nonempty data"));
    }
    let policy = BufferPolicy {
        zero_length: ZeroLengthPolicy::Exact,
        invalid: InferenceError::InvalidInput,
        runtime: InferenceError::Inference,
    };
    let buffer = initialize(device, bytes, label, policy, chunks, |e| e.to_string())?;
    if buffer.length() != bytes as u64 {
        return Err(format!("{label} allocation length mismatch"));
    }
    Ok(buffer)
}

#[cfg(feature = "metal-gpu")]
fn initialize<B: AsRef<[u8]>, E>(
    device: &Device,
    bytes: usize,
    label: &str,
    policy: BufferPolicy,
    chunks: impl IntoIterator<Item = Result<B, E>>,
    error: fn(InferenceError) -> E,
) -> Result<Buffer, E> {
    let buffer = allocate_bytes(device, bytes, label, policy).map_err(error)?;
    let dst = buffer.contents().cast::<u8>();
    let mut written = 0;
    for chunk in chunks {
        let chunk = chunk?;
        let src = chunk.as_ref();
        if written > bytes || src.len() > bytes - written {
            return Err(error((policy.invalid)(format!(
                "{label} upload exceeds {bytes} bytes"
            ))));
        }
        // SAFETY: This fresh shared buffer stays private and unsubmitted.
        // written <= bytes and src.len() <= bytes - written, so neither
        // the disjoint copy nor the advance below can exceed the allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.wrapping_add(written), src.len());
        }
        written += src.len();
    }
    if written != bytes {
        return Err(error((policy.invalid)(format!(
            "{label} upload ended at {written} of {bytes} bytes"
        ))));
    }
    Ok(buffer)
}

/// Wrap `bytes` bytes of host memory at `ptr` in a shared buffer without copying them.
///
/// Metal answers nil for a region it cannot wrap, an empty one for example, and
/// `metal::Device::new_buffer_with_bytes_no_copy` returns a non-null `Buffer`, so a nil
/// answer there is an invalid value before any check can see it. This sends the message
/// itself and returns an error for nil, for a length other than `bytes`, and for a buffer
/// whose contents are not the memory at `ptr`.
///
/// # Safety
///
/// The `bytes` bytes at `ptr` must stay valid until the returned buffer and every clone
/// of it have been released, and host writes to them must not overlap GPU work that
/// reads or writes them.
#[cfg(feature = "metal-gpu")]
pub unsafe fn wrap_no_copy(
    device: &Device,
    ptr: *const std::ffi::c_void,
    bytes: u64,
    label: &str,
) -> Result<Buffer, String> {
    if bytes > device.max_buffer_length() {
        return Err(format!(
            "{label} ({bytes} bytes) exceeds the device buffer capacity"
        ));
    }
    let selector =
        objc::runtime::Sel::register("newBufferWithBytesNoCopy:length:options:deallocator:");
    // SAFETY: the selector takes a pointer, an NSUInteger length, resource options and a
    // nullable block, and returns a nullable owned object; the raw return keeps nil until
    // it is checked.
    let raw: *mut metal::MTLBuffer = unsafe {
        objc::Message::send_message(
            &**device,
            selector,
            (
                ptr,
                bytes,
                MTLResourceOptions::StorageModeShared,
                std::ptr::null::<std::ffi::c_void>(),
            ),
        )
    }
    .map_err(|error| format!("{label} wrap message failed: {error}"))?;
    if raw.is_null() {
        return Err(format!(
            "Metal refused to wrap the {bytes} bytes of {label}"
        ));
    }
    // SAFETY: Metal returned a non-null owned (+1) MTLBuffer. Transferring that
    // ownership exactly once to Buffer pairs it with metal-rs's release on drop.
    let buffer = unsafe { <Buffer as metal::foreign_types::ForeignType>::from_ptr(raw) };
    if buffer.length() != bytes || buffer.contents().cast_const() != ptr {
        return Err(format!(
            "Metal did not wrap the {bytes} bytes of {label} in place"
        ));
    }
    buffer.set_label(label);
    Ok(buffer)
}

/// Compile a Metal shader library with fast math disabled.
#[cfg(feature = "metal-gpu")]
pub fn compile_library(
    device: &Device,
    source: &str,
    runtime: fn(String) -> InferenceError,
) -> Result<Library, InferenceError> {
    let options = CompileOptions::new();
    options.set_fast_math_enabled(false);
    device
        .new_library_with_source(source, &options)
        .map_err(|error| runtime(format!("shader compilation failed: {error}")))
}

/// Create a named compute pipeline and check thread and shared-memory capacity.
#[cfg(feature = "metal-gpu")]
pub fn make_pipeline(
    device: &Device,
    library: &Library,
    name: &str,
    threads: u64,
    runtime: fn(String) -> InferenceError,
) -> Result<ComputePipelineState, InferenceError> {
    let function = library
        .get_function(name, None)
        .map_err(|error| runtime(format!("missing {name} kernel: {error}")))?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(|error| runtime(format!("{name} pipeline failed: {error}")))?;
    if pipeline.max_total_threads_per_threadgroup() < threads {
        return Err(runtime(format!(
            "{name} needs {threads} threads per group, pipeline permits {}",
            pipeline.max_total_threads_per_threadgroup()
        )));
    }
    if pipeline.static_threadgroup_memory_length() > device.max_threadgroup_memory_length() {
        return Err(runtime(format!(
            "{name} exceeds threadgroup memory capacity"
        )));
    }
    Ok(pipeline)
}

/// Lanes of a simdgroup in the kernels that add up over one.
#[cfg(feature = "metal-gpu")]
pub const SIMD_LANES: u64 = 32;

/// Like [`make_pipeline`], for a kernel that needs simdgroups of [`SIMD_LANES`] lanes.
#[cfg(feature = "metal-gpu")]
pub fn simd_pipeline(
    device: &Device,
    library: &Library,
    name: &str,
    threads: u64,
    runtime: fn(String) -> InferenceError,
) -> Result<ComputePipelineState, InferenceError> {
    let pipeline = make_pipeline(device, library, name, threads, runtime)?;
    let lanes = pipeline.thread_execution_width();
    if lanes != SIMD_LANES {
        return Err(runtime(format!(
            "{name} needs simdgroups of {SIMD_LANES} lanes, the device has {lanes}"
        )));
    }
    Ok(pipeline)
}

#[cfg(all(test, feature = "metal-gpu"))]
mod tests {
    use super::*;

    #[test]
    fn zero_length_policies_set_the_requested_length() {
        assert_eq!(ZeroLengthPolicy::Exact.allocation_length(0), 0);
        assert_eq!(ZeroLengthPolicy::MinimumF32.allocation_length(0), 4);
        for bytes in [4, 12, 4096] {
            assert_eq!(ZeroLengthPolicy::Exact.allocation_length(bytes), bytes);
            assert_eq!(ZeroLengthPolicy::MinimumF32.allocation_length(bytes), bytes);
        }
    }

    /// A nil answer from Metal comes back as an error, never as a buffer. An empty region
    /// is a request Metal answers with nil.
    #[test]
    fn wrap_no_copy_turns_a_nil_answer_into_an_error() {
        let _lock = crate::measurement::gpu_test_lock();
        let Some(device) = Device::system_default() else {
            assert!(
                std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
                "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device"
            );
            eprintln!("[METAL_TEST_SKIP] context=wrap_no_copy reason=no_device");
            return;
        };
        let page = 16 * 1024;
        let layout = std::alloc::Layout::from_size_align(page, page).expect("page layout");
        // SAFETY: the layout has a nonzero size.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        // SAFETY: `memory` stays allocated until both results are dropped below.
        let (empty, wrapped) = unsafe {
            (
                wrap_no_copy(&device, memory.cast(), 0, "empty"),
                wrap_no_copy(&device, memory.cast(), page as u64, "page"),
            )
        };
        match empty {
            Err(err) => assert!(err.starts_with("Metal refused to wrap"), "{err}"),
            Ok(_) => panic!("an empty region is not a buffer"),
        }
        assert_eq!(wrapped.err(), None);
        // SAFETY: allocated above with `layout`; no buffer over it is alive.
        unsafe { std::alloc::dealloc(memory, layout) };
    }
}
