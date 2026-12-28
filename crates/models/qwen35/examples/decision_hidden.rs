//! Write the final norm output after the last decoder layer at each decision slot as little-endian f32.
use std::error::Error;
use std::ffi::OsStr;
use std::fs::{File, read_to_string};
use std::io::{BufWriter, Write};
use std::path::Path;

use lattice_model_qwen35::model::qwen35::{CpuWeightStore, Qwen35LoadOptions, Qwen35Model};

fn prompt(path: &OsStr) -> Result<(Vec<u32>, usize), Box<dyn Error>> {
    let text = read_to_string(path)?;
    let mut lines = text.lines();
    let ids = lines
        .next()
        .ok_or("missing token IDs")?
        .split_whitespace()
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    let slot: usize = lines
        .next()
        .and_then(|line| line.split_whitespace().next())
        .ok_or("missing decision slot")?
        .parse()?;
    if ids.len() < 2 || slot >= ids.len() {
        return Err("expected at least two tokens and an in-range decision slot".into());
    }
    Ok((ids, slot))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [directory, store, ids0, out0, ids233, out233] = args.as_slice() else {
        return Err("usage: decision_hidden MODEL f32|bf16 IDS0 OUT0 IDS233 OUT233".into());
    };
    let store = match store.to_str() {
        Some("f32") => CpuWeightStore::F32,
        Some("bf16") => CpuWeightStore::Bf16,
        _ => return Err("expected f32 or bf16".into()),
    };
    let first = prompt(ids0)?;
    let second = prompt(ids233)?;
    let options = Qwen35LoadOptions::default()
        .with_max_positions(first.0.len().max(second.0.len()))
        .with_cpu_weight_store(store);
    let model = Qwen35Model::from_safetensors_with_options(Path::new(directory), options)?;
    let report = model.weight_load_report();
    if report.store() != store || report.held_as(store) == 0 {
        return Err(format!("requested {store}, loaded {report}").into());
    }
    for ((ids, slot), output) in [(first, out0), (second, out233)] {
        let states = model.forward_final_hidden(&ids)?;
        let hidden = states.get(slot).ok_or("missing decision state")?;
        if hidden.len() != model.config().hidden_size || !hidden.iter().all(|x| x.is_finite()) {
            return Err("invalid decision state".into());
        }
        let mut out = BufWriter::new(File::create_new(output)?);
        for value in hidden {
            out.write_all(&value.to_le_bytes())?;
        }
        out.flush()?;
    }
    println!(
        "final_norm_after_last_decoder_layer f32le {}",
        model.config().hidden_size
    );
    println!("{report}");
    Ok(())
}
