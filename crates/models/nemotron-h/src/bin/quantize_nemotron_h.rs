//! Quantize a local Nemotron-H checkpoint.
use std::process::ExitCode;

use lattice_model_nemotron_h::convert::quantize;
use lattice_weights::converted::command;

fn main() -> ExitCode {
    command("quantize_nemotron_h", "Nemotron-H", quantize)
}
