//! Optional source comparison for the two pinned CPU Decider measurements.
use lattice_model_qwen35::model::qwen35::CpuWeightStore;
use lattice_weights::f32_weights::read_window::{self, Reads};
use std::error::Error;

pub(super) fn mode() -> Result<Option<bool>, Box<dyn Error>> {
    match std::env::var("BENCH_WEIGHT_READ").as_deref() {
        Ok("mmap") => Ok(Some(false)),
        Ok("window") => Ok(Some(true)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        _ => Err("BENCH_WEIGHT_READ must be mmap, window or unset".into()),
    }
}

pub(super) fn load<T, E>(
    mode: Option<bool>,
    store: CpuWeightStore,
    load: impl FnOnce() -> Result<T, E>,
) -> Result<(T, String), Box<dyn Error>>
where
    Box<dyn Error>: From<E>,
{
    let Some(windowed) = mode else {
        return Ok((load()?, String::new()));
    };
    let (result, reads) = read_window::measure(windowed, load);
    let model = result?;
    let bits = if store == CpuWeightStore::Bf16 {
        151
    } else {
        0
    };
    let expected = if windowed {
        Reads {
            mapped: 0,
            windowed: 1,
            requests: 1602,
            bytes: 1_504_786_048,
            bits,
            widened: 320 - bits,
        }
    } else {
        Reads {
            mapped: 1,
            ..Reads::default()
        }
    };
    if reads != expected {
        return Err(format!("unexpected weight reads: {reads:?}").into());
    }
    let reader = if windowed { "window" } else { "mmap" };
    let proof = format!(
        " reader={reader} window_requests={} window_bytes={} window_bits={} window_widened={}",
        reads.requests, reads.bytes, reads.bits, reads.widened
    );
    Ok((model, proof))
}
