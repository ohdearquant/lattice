//! What the GPU tests of this crate share.

use lattice_inference_core::InferenceError;
use metal::{
    Buffer, CommandQueue, ComputeCommandEncoderRef, Device, Library, MTLCommandBufferStatus,
};

use crate::blocks::{BLOCK_WEIGHTS, BlockFormat};
use crate::{compile_library, upload_bytes};

/// Run each check on both formats of blocks.
macro_rules! both_formats {
    ($($name:ident),+ $(,)?) => {
        mod four_bits {
            $(#[test]
            fn $name() {
                super::$name::<$crate::q4::Q4>();
            })+
        }
        mod eight_bits {
            $(#[test]
            fn $name() {
                super::$name::<$crate::u8_blocks::U8>();
            })+
        }
    };
}
pub(crate) use both_formats;

pub(crate) struct Gpu {
    pub(crate) device: Device,
    pub(crate) library: Library,
    queue: CommandQueue,
}

impl Gpu {
    pub(crate) fn new_apple7(source: &str) -> Option<Gpu> {
        if Device::system_default().is_some_and(|d| !d.supports_family(metal::MTLGPUFamily::Apple7))
        {
            assert!(
                std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
                "grouped products require Apple7"
            );
            eprintln!("[METAL_TEST_SKIP] context=metal-runtime reason=requires_apple7");
            return None;
        }
        Self::new(source)
    }

    /// The default device and the library of `source`, or `None` on a machine without a GPU.
    pub(crate) fn new(source: &str) -> Option<Self> {
        let Some(device) = Device::system_default() else {
            assert!(
                std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
                "LATTICE_METAL_TEST_ENFORCE=1 but no Metal device"
            );
            eprintln!("[METAL_TEST_SKIP] context=metal-runtime reason=no_device");
            return None;
        };
        Some(Self {
            library: compile_library(&device, source, InferenceError::Inference).unwrap(),
            queue: crate::command_queue(&device).unwrap(),
            device,
        })
    }

    pub(crate) fn buffer<T: bytemuck::NoUninit>(&self, values: &[T]) -> Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        upload_bytes(&self.device, bytes.len(), "test", [Ok(bytes)]).unwrap()
    }

    pub(crate) fn run(&self, encode: impl FnOnce(&ComputeCommandEncoderRef)) {
        let command = self.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        encode(encoder);
        encoder.end_encoding();
        command.commit();
        command.wait_until_completed();
        assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
    }
}

pub(crate) fn floats(buffer: &Buffer) -> Vec<f32> {
    let count = buffer.length() as usize / 4;
    // SAFETY: the test buffers hold initialized 32-bit values and no command is running.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), count) }.to_vec()
}

pub(crate) fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

pub(crate) struct Random(pub(crate) u64);

impl Random {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// `count` multiples of `step` in `[-128 * step, 128 * step)`.
    pub(crate) fn grid(&mut self, count: usize, step: f32) -> Vec<f32> {
        (0..count)
            .map(|_| ((self.next() >> 56) as f32 - 128.0) * step)
            .collect()
    }

    /// The codes of one block.
    pub(crate) fn codes<F: BlockFormat>(&mut self) -> [u8; BLOCK_WEIGHTS] {
        std::array::from_fn(|_| (self.next() >> (64 - F::BITS)) as u8)
    }
}

/// A value and its bits in half precision.
pub(crate) type Half = (f32, u16);

/// Append a block with a scale, an offset and codes, and the weights that it decodes to.
pub(crate) fn push_block<F: BlockFormat>(
    packed: &mut Vec<u8>,
    weights: &mut Vec<f32>,
    [scale, offset]: [Half; 2],
    codes: [u8; BLOCK_WEIGHTS],
) {
    packed.extend(scale.1.to_le_bytes());
    packed.extend(offset.1.to_le_bytes());
    match F::BITS {
        4 => packed.extend(codes.chunks_exact(2).map(|pair| pair[0] | (pair[1] << 4))),
        _ => packed.extend(codes),
    }
    weights.extend(codes.map(|code| f32::from(code) * scale.0 + offset.0));
}

pub(crate) fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().copied().map(f64::from).collect()
}

pub(crate) fn largest_difference(values: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(values.len(), expected.len());
    values
        .iter()
        .zip(expected)
        .map(|(value, expected)| (f64::from(*value) - expected).abs())
        .fold(0.0, |largest, difference| {
            assert!(!difference.is_nan());
            largest.max(difference)
        })
}
