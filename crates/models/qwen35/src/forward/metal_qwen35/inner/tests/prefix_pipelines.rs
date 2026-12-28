//! Share only compiled states between the prefix disposition fixtures, under their GPU lock.
use super::super::{MetalQwen35Engine, MetalQwen35Pipelines, Qwen35Config, pipelines};
use metal::{Device, MTLGPUFamily, foreign_types::ForeignType};
use std::cell::Cell;
use std::sync::OnceLock;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn share() -> impl Drop {
    // The guard must drop on this test thread, before the device lock.
    struct Scope(std::marker::PhantomData<std::rc::Rc<()>>);
    impl Drop for Scope {
        fn drop(&mut self) {
            ACTIVE.set(false);
        }
    }
    assert!(!ACTIVE.get());
    ACTIVE.set(true);
    Scope(std::marker::PhantomData)
}

// MSL, language versions, LM_HEAD_LOCAL_KS and LM_HEAD_ROWS_PER_TG are fixed by this binary.
#[derive(PartialEq, Eq)]
struct Inputs {
    registry_id: u64,
    apple7: bool,
    shape: [usize; 4],
}

impl Inputs {
    fn new(device: &Device, cfg: &Qwen35Config) -> Self {
        Self {
            registry_id: device.registry_id(),
            apple7: device.supports_family(MTLGPUFamily::Apple7),
            shape: [
                cfg.hidden_size,
                cfg.head_dim,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
            ],
        }
    }

    // Retry optional compilation on the next upload instead of persisting a transient fallback.
    fn complete(&self, p: &MetalQwen35Pipelines) -> bool {
        let [_, dim, heads, kv_heads] = self.shape;
        let matrix = dim == 256 && heads == 4 * kv_heads;
        p.gdn_recurrence_q36.is_some()
            && p.gdn_precompute_keys.is_some()
            && p.gdn_recurrence_sharded.is_some()
            && p.gdn_norm_silu.is_some()
            && (!self.apple7
                || (p.gemm_q3_tiled.is_some()
                    && p.gemm_q4_tiled.is_some()
                    && p.gemm_q4_short.is_some()
                    && p.gemm_q8_tiled.is_some()
                    && p.gemm_q8_short.is_some()
                    && (!matrix
                        || (p.prefill_attention_matrix.is_some()
                            && p.prefill_attention_matrix_f16.is_some()))))
    }
}

struct Entry {
    device: Device,
    inputs: Inputs,
    states: MetalQwen35Pipelines,
}

fn get_or_build(
    slot: &OnceLock<Entry>,
    device: &Device,
    cfg: &Qwen35Config,
    build: impl FnOnce() -> Result<MetalQwen35Pipelines, String>,
) -> Result<MetalQwen35Pipelines, String> {
    let inputs = Inputs::new(device, cfg);
    if let Some(saved) = slot.get() {
        if saved.device.as_ptr() == device.as_ptr() && saved.inputs == inputs {
            return Ok(saved.states.clone());
        }
        return build();
    }
    let states = build()?;
    if inputs.complete(&states) {
        let _ = slot.set(Entry {
            device: device.clone(),
            inputs,
            states: states.clone(),
        });
    }
    Ok(states)
}

pub(in super::super) fn for_upload(
    device: &Device,
    cfg: &Qwen35Config,
) -> Result<MetalQwen35Pipelines, String> {
    static SLOT: OnceLock<Entry> = OnceLock::new();
    let build = || pipelines::build_pipelines(device, cfg);
    if ACTIVE.get() {
        get_or_build(&SLOT, device, cfg, build)
    } else {
        build()
    }
}

pub(super) fn assert_shape_miss(engine: &MetalQwen35Engine, cfg: &Qwen35Config) {
    let device = &engine.device;
    // Use an isolated slot so this check is independent of test order and driver caching.
    let slot = OnceLock::from(Entry {
        device: device.clone(),
        inputs: Inputs::new(device, cfg),
        states: engine.pipelines.clone(),
    });
    // Each independent miss must reach the builder and preserve its error, without a dispatch.
    let changes: [fn(&mut Qwen35Config); 4] = [
        |c| c.hidden_size *= 2,
        |c| c.head_dim = 64,
        |c| c.num_attention_heads *= 2,
        |c| c.num_key_value_heads *= 2,
    ];
    for change in changes {
        let mut different = cfg.clone();
        change(&mut different);
        let miss = get_or_build(&slot, device, &different, || Err("shape miss".into()));
        assert_eq!(miss.err().as_deref(), Some("shape miss"));
    }
    let incomplete = OnceLock::new();
    let mut partial = engine.pipelines.clone();
    partial.gdn_norm_silu = None;
    get_or_build(&incomplete, device, cfg, || Ok(partial)).unwrap();
    let retry = get_or_build(&incomplete, device, cfg, || Err("retry".into()));
    assert_eq!(retry.err().as_deref(), Some("retry"));
    assert!(incomplete.get().is_none());

    let mut other = cfg.clone();
    other.hidden_size *= 2;
    other.num_attention_heads *= 2;
    other.num_key_value_heads *= 2;
    for (config, expected) in [(cfg, false), (&other, true), (cfg, false)] {
        let mut built = false;
        get_or_build(&slot, device, config, || {
            built = true;
            pipelines::build_pipelines(device, config)
        })
        .expect("prefix fixture pipelines");
        assert_eq!(built, expected, "only the different shape must rebuild");
    }
}
