mod scan;

use std::collections::BTreeMap;

use lattice_compute::forward::cpu::weight_matrix::WeightMatrix;
use lattice_metal_runtime::measurement::gpu_test_lock;
use lattice_metal_runtime::upload_bytes;
use lattice_weights::q4_weights::q4_f32_to_f16;
use lattice_weights::u8_blocks::unpack;

use super::*;
use crate::cpu::tests::tiny;
use crate::expected_tensors;

pub(crate) fn device() -> Option<Device> {
    let device = Device::system_default();
    assert!(
        device.is_some() || std::env::var_os("LATTICE_METAL_TEST_ENFORCE").is_none(),
        "no Metal device"
    );
    device
}

pub(crate) fn published() -> NemotronHConfig {
    NemotronHConfig::from_json(include_str!("../../tests/fixtures/cascade3_config.json")).unwrap()
}

struct Random(u32);

impl Random {
    fn next(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }
}

pub(crate) fn series(seed: u32, len: usize) -> Vec<f32> {
    let mut rng = Random(seed);
    (0..len)
        .map(|_| (f32::from(rng.next()) - 128.0) / 128.0)
        .collect()
}

pub(crate) struct Fixture<'a> {
    device: &'a Device,
    seed: u32,
    shapes: BTreeMap<String, Vec<usize>>,
    pub(crate) matrices: BTreeMap<String, WeightMatrix>,
    pub(crate) small: BTreeMap<String, Vec<f32>>,
}

impl<'a> Fixture<'a> {
    pub(crate) fn new(device: &'a Device, config: &NemotronHConfig, seed: u32) -> Self {
        let shapes = expected_tensors(config)
            .into_iter()
            .filter(|t| t.name.starts_with("backbone.layers.0.mixer."))
            .map(|t| (t.name, t.shape))
            .collect();
        Self {
            device,
            seed,
            shapes,
            matrices: BTreeMap::new(),
            small: BTreeMap::new(),
        }
    }

    fn check(&mut self, name: &str, shape: &[usize]) -> u32 {
        assert_eq!(self.shapes.remove(name).unwrap(), shape, "{name}");
        name.bytes()
            .fold(self.seed, |s, b| s.wrapping_mul(16_777_619) ^ u32::from(b))
    }

    pub(crate) fn complete(&self) {
        assert!(self.shapes.is_empty());
        assert_eq!((self.matrices.len(), self.small.len()), (2, 6));
    }
}

impl MetalWeights for Fixture<'_> {
    fn matrix(&mut self, name: &str, shape: [usize; 2]) -> Result<Matrix> {
        let [rows, cols] = shape;
        let seed = self.check(name, &shape);
        let n = rows * cols;
        let upload = |bytes: &[u8]| {
            upload_bytes(self.device, bytes.len(), name, [Ok(bytes)])
                .map_err(InferenceError::Inference)
        };
        if !cols.is_multiple_of(32) {
            let bits: Vec<u16> = series(seed, n)
                .into_iter()
                .map(|x| ((x * 0.5).to_bits() >> 16) as u16)
                .collect();
            let matrix = Matrix::Bf16(upload(bytemuck::cast_slice(&bits))?);
            self.matrices
                .insert(name.to_owned(), WeightMatrix::Bf16(bits));
            return Ok(matrix);
        }
        let mut rng = Random(seed);
        let mut blocks = Vec::new();
        for i in 0..n / 32 {
            let scale = if i.is_multiple_of(2) {
                1.0 / 4096.0
            } else {
                -1.0 / 4096.0
            };
            blocks.extend(q4_f32_to_f16(scale).to_le_bytes());
            blocks.extend(q4_f32_to_f16(-127.5 * scale).to_le_bytes());
            blocks.extend(std::iter::repeat_with(|| rng.next()).take(32));
        }
        let matrix = Matrix::U8(upload(&blocks)?);
        self.matrices
            .insert(name.to_owned(), WeightMatrix::F32(unpack(&blocks)));
        Ok(matrix)
    }

    fn slots(&mut self, _: &[String], _: [usize; 2]) -> Result<SlotMatrices> {
        unreachable!("a Mamba block has no experts")
    }

    fn values(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let mut data = series(self.check(name, shape), shape.iter().product());
        for v in &mut data {
            *v = if name.ends_with("norm.weight") {
                1.0 + (*v * 32.0).round() / 128.0
            } else if name.ends_with("dt_bias") {
                -2.0 + (*v * 32.0).round() / 64.0
            } else if name.ends_with("conv1d.weight") {
                *v * 0.5
            } else {
                *v
            };
        }
        self.small.insert(name.to_owned(), data.clone());
        Ok(data)
    }
}

fn read(buffer: &Buffer, words: usize) -> Vec<f32> {
    // SAFETY: these are private shared buffers, read between synchronous operations.
    unsafe { context::read(buffer, words) }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values
        .iter()
        .map(|v| {
            assert!(v.is_finite());
            v.to_bits()
        })
        .collect()
}

#[derive(Debug, PartialEq)]
struct History {
    tokens: usize,
    failed: bool,
    matrix: Vec<u32>,
    ring: Vec<u32>,
}

fn history(s: &State) -> History {
    let words = |b: &Buffer| bits(&read(b, b.length() as usize / 4));
    History {
        tokens: s.tokens(),
        failed: s.failed,
        matrix: words(&s.memory),
        ring: words(&s.ring),
    }
}

#[test]
fn alternating_histories_and_reset_match_isolated_runs() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = tiny();
    let h = config.hidden_size();
    let mut ws = Workspace::new(&device, &config, 8).unwrap();
    let block = ws.load(0, &mut Fixture::new(&device, &config, 11)).unwrap();
    let fresh = || ws.state(&block).unwrap();
    let mut states = [fresh(), fresh()];
    let mut alone = fresh();
    let empty = history(&alone);
    let prompts = [series(23, 19 * h), series(37, 19 * h)];
    let schedules = [[1, 7, 3, 8], [8, 2, 7, 2]];
    let mut expected = Vec::new();
    for (input, schedule) in prompts.iter().zip(schedules) {
        alone.reset();
        assert_eq!(history(&alone), empty);
        let mut pos = 0;
        for count in schedule {
            let end = pos + count * h;
            let row = ws.chunk(&block, &mut alone, &input[pos..end]).unwrap();
            expected.push((bits(row), history(&alone)));
            pos = end;
        }
        assert_eq!(pos, input.len());
    }
    for _ in 0..2 {
        for stage in 0..4 {
            for (i, s) in states.iter_mut().enumerate() {
                let first = s.tokens() * h;
                let last = first + schedules[i][stage] * h;
                let got = ws.chunk(&block, s, &prompts[i][first..last]).unwrap();
                assert_eq!((bits(got), history(s)), expected[4 * i + stage]);
            }
        }
        for s in &mut states {
            assert_ne!(history(s).matrix, empty.matrix);
            assert_ne!(history(s).ring, empty.ring);
            s.reset();
            assert_eq!(history(s), empty);
        }
    }
}

fn refused(ws: &mut Workspace, block: &Block, state: &mut State, input: &[f32], why: &str) {
    let before = history(state);
    let attempts = ws.encodes;
    ws.forbid = true;
    let err = ws.chunk(block, state, input).unwrap_err();
    ws.forbid = false;
    assert!(err.to_string().contains(why), "{why}: {err}");
    assert_eq!(ws.encodes, attempts);
    assert_eq!(history(state), before);
}

#[test]
fn invalid_calls_do_not_encode_or_change_history() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let config = tiny();
    let h = config.hidden_size();
    let mut ws = Workspace::new(&device, &config, 3).unwrap();
    let load = |ws: &Workspace, seed| {
        ws.load(0, &mut Fixture::new(&device, &config, seed))
            .unwrap()
    };
    let block = load(&ws, 11);
    let other = load(&ws, 57);
    let mut state = ws.state(&block).unwrap();
    let input = series(7, 4 * h);
    let row = &input[..h];
    ws.step(&block, &mut state, row).unwrap();
    assert_eq!(ws.encodes, 1);
    refused(&mut ws, &block, &mut state, &[], "empty");
    refused(&mut ws, &block, &mut state, &input, "oversized");
    refused(&mut ws, &block, &mut state, &input[..h + 1], "partial");
    refused(&mut ws, &other, &mut state, row, "another block");
    let mut different = Workspace::new(&device, &config, 3).unwrap();
    assert!(different.state(&block).is_err());
    refused(&mut different, &block, &mut state, row, "another workspace");
    let before = history(&state);
    ws.forbid = true;
    assert!(ws.step(&block, &mut state, &input[..2 * h]).is_err());
    ws.forbid = false;
    assert_eq!(history(&state), before);
    state.tokens = usize::MAX;
    refused(&mut ws, &block, &mut state, row, "overflow");
    state.tokens = 1;
    assert!(state.finish(2, false, Err(invalid("encode"))).is_err());
    assert_eq!(history(&state), before);
    assert!(state.finish(2, true, Err(invalid("submission"))).is_err());
    assert_eq!(state.tokens(), 1);
    refused(&mut ws, &block, &mut state, row, "reset");
    state.reset();
    ws.chunk(&block, &mut state, &input[..3 * h]).unwrap();
    assert_eq!(ws.encodes, 2);
    assert_eq!(state.tokens(), 3);

    for (i, buffer) in [
        &ws.rows.io,
        &ws.rows.gate,
        &ws.rows.xbc,
        &ws.rows.time,
        &state.memory,
        &state.ring,
    ]
    .map(|b| b.length() as usize)
    .into_iter()
    .enumerate()
    {
        let short = vec![0_u8; buffer - 4];
        let small = upload_bytes(&device, short.len(), "short", [Ok(short)]).unwrap();
        // A refusal must precede even the input write. Keep the tripwire armed
        // so a broken check can never submit a short buffer.
        let replace = |w: &mut Workspace, s: &mut State, b| {
            std::mem::replace(
                match i {
                    0 => &mut w.rows.io,
                    1 => &mut w.rows.gate,
                    2 => &mut w.rows.xbc,
                    3 => &mut w.rows.time,
                    4 => &mut s.memory,
                    _ => &mut s.ring,
                },
                b,
            )
        };
        let original = replace(&mut ws, &mut state, small);
        refused(&mut ws, &block, &mut state, &input[..3 * h], "short buffer");
        replace(&mut ws, &mut state, original);
    }
    ws.step(&block, &mut state, row).unwrap();
    assert_eq!(state.tokens(), 4);
}

#[test]
fn invalid_sizes_and_weights_are_refused() {
    let _gpu = gpu_test_lock();
    let Some(device) = device() else { return };
    let mut config = tiny();
    for cap in [0, 1025] {
        assert!(Workspace::new(&device, &config, cap).is_err());
    }
    let ws = Workspace::new(&device, &config, 1).unwrap();
    let mut weights = Fixture::new(&device, &config, 19);
    assert!(ws.load(1, &mut weights).is_err());
    assert!(ws.load(config.layers().len(), &mut weights).is_err());
    config.raw.ssm_state_size = 129;
    assert!(Workspace::new(&device, &config, 1).is_err());
    config.raw.ssm_state_size = 128;
    config.raw.mamba_num_heads = 65536;
    config.raw.conv_kernel = 65536;
    assert!(Workspace::new(&device, &config, 1).is_err());
    let id = device.registry_id();
    let buffer = floats(&device, "short weights", &[16]).unwrap();
    let dense = Matrix::Bf16(buffer.clone());
    assert!(dense.view(id ^ 1, 0, 2, 4).is_err());
    assert!(dense.view(id, 3, 2, 8).is_err());
    // The buffer has room for one row of 36 bytes.
    let packed = Matrix::U8(buffer);
    assert!(packed.view(id, 0, 1, 32).is_ok());
    assert!(packed.view(id, 1, 1, 32).is_err());
    assert!(packed.view(id, 0, 1, 48).is_err());

    struct Bad<'a>(Fixture<'a>, usize);
    impl MetalWeights for Bad<'_> {
        fn matrix(&mut self, name: &str, shape: [usize; 2]) -> Result<Matrix> {
            self.0.matrix(name, shape)
        }
        fn slots(&mut self, names: &[String], shape: [usize; 2]) -> Result<SlotMatrices> {
            self.0.slots(names, shape)
        }
        fn values(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
            let mut values = self.0.values(name, shape)?;
            if name.ends_with("A_log") {
                match self.1 {
                    0 => values.push(0.0),
                    1 => values[0] = f32::NEG_INFINITY,
                    _ => values[0] = f32::MAX,
                }
            }
            Ok(values)
        }
    }
    for fault in 0..3 {
        let mut data = Bad(Fixture::new(&device, &tiny(), 13), fault);
        assert!(ws.load(0, &mut data).is_err(), "fault {fault}");
    }
}

pub(crate) fn account(ws: &Workspace, state: &State, count: usize) {
    let width = ws.config.mamba_width();
    let heads = ws.config.raw.mamba_num_heads;
    let hidden = ws.config.hidden_size();
    let grouped = ws.kernels.grouped.is_some();
    let products = |rows| {
        if grouped
            && lattice_metal_runtime::GemmGroup::standalone(rows, count)
                .unwrap()
                .is_some()
        {
            1
        } else {
            count
        }
    };
    let split = products(width) + products(ws.channels) + products(heads);
    let fused = products(width + ws.channels + heads);
    assert_eq!(ws.kernels.products.get(), split + products(hidden));
    let bytes = state.memory.length() + state.ring.length();
    let rows = &ws.rows;
    let work = rows.io.length() + rows.gate.length() + rows.xbc.length() + rows.time.length();
    let dispatches = ws.kernels.products.get() + 3;
    let extra = split - fused;
    println!(
        "rows={count} grouped={grouped} dispatches={dispatches} split_extra={extra} state_bytes={bytes} workspace_bytes={work}"
    );
}
