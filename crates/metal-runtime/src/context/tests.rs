use metal::MTLSize;

use super::*;
use crate::measurement::gpu_test_lock;
use crate::testing::Gpu;
use crate::{bind, make_pipeline, scalar};

const COUNT: usize = 1 << 18;

const STEP: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void step(device float* values [[buffer(0)]], constant float& add [[buffer(1)]],
                 uint i [[thread_position_in_grid]])
{
    values[i] = values[i] * 2.0f + add;
}
";

#[test]
fn parts_run_in_order_until_one_is_refused() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(STEP) else { return };
    let context = Context::new(&gpu.device).unwrap();
    let step = make_pipeline(&gpu.device, &gpu.library, "step", 256, runtime).unwrap();
    let values = floats(&gpu.device, "values", &[COUNT]).unwrap();
    let run = |parts: &[f32]| {
        // SAFETY: a buffer in shared memory, and every earlier run is over.
        unsafe {
            write_at(&values, 0, &vec![5.0; COUNT]);
            clear(&values);
        }
        let mut submitted = false;
        let ended = context.run_parts(parts.iter(), &mut submitted, |enc, part| {
            enc.set_compute_pipeline_state(&step);
            bind(enc, 0, &values);
            scalar(enc, 1, part);
            enc.dispatch_threads(MTLSize::new(COUNT as u64, 1, 1), MTLSize::new(256, 1, 1));
            if *part < 0.0 {
                return Err(invalid("refused".into()));
            }
            Ok(())
        });
        // SAFETY: as above, also after an error.
        let all = unsafe { read(&values, COUNT) };
        assert!(all.iter().all(|value| *value == all[0]));
        (ended.is_ok(), submitted, all[0])
    };
    assert_eq!(run(&[]), (false, false, 0.0));
    assert_eq!(run(&[1.0; COMMANDS + 1]), (false, false, 0.0));
    assert_eq!(run(&[-1.0, 1.0]), (false, false, 0.0));
    assert_eq!(run(&[1.0, 2.0, -1.0, 4.0]), (false, true, 4.0));
    assert_eq!(run(&[3.0]), (true, true, 3.0));
    assert_eq!(run(&[1.0, 2.0, 3.0, 4.0]), (true, true, 26.0));
}

#[test]
fn a_buffer_takes_only_what_fits() {
    let _gpu = gpu_test_lock();
    let Some(Gpu { device, .. }) = Gpu::new("") else {
        return;
    };
    assert!(floats(&device, "too large", &[1 << 63, 2]).is_err());
    let buffer = floats(&device, "small", &[2, 2]).unwrap();
    // SAFETY: a buffer in shared memory that no command uses.
    unsafe {
        write_at(&buffer, 0, &[1.0, 2.0, 3.0, 4.0]);
        write_at(&buffer, 3, &[7.0]);
        write_at(&buffer, 4, &[]);
        assert_eq!(read(&buffer, 4), [1.0, 2.0, 3.0, 7.0]);
    }
    let panics =
        |call: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).is_err();
    // SAFETY: as above. The calls stop before they touch memory.
    unsafe {
        assert!(panics(&|| write_at(&buffer, 3, &[0.0; 2])));
        assert!(panics(&|| write_at(&buffer, 5, &[])));
        assert!(panics(&|| drop(read(&buffer, 5))));
    }
}

#[test]
fn a_touch_writes_four_bytes_and_is_over_when_it_is_gone() {
    let _gpu = gpu_test_lock();
    let Some(Gpu { device, .. }) = Gpu::new("") else {
        return;
    };
    let context = Context::new(&device).unwrap();
    for finish in [false, true] {
        let new = |_| floats(&device, "touched", &[COUNT]).unwrap();
        let buffers: Vec<_> = (0..64).map(new).collect();
        for buffer in &buffers {
            // SAFETY: a new buffer in shared memory.
            unsafe { write_at(buffer, 0, &[1.0; 3]) };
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
            // SAFETY: the only command that used it is over.
            assert_eq!(unsafe { read(buffer, 4) }, [0.0, 1.0, 1.0, 0.0]);
        }
    }
}
