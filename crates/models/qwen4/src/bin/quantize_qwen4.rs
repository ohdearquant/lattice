//! Convert a local Qwen4 checkpoint to the KHQ4 v2 layout.
use std::process::ExitCode;

use lattice_model_qwen4::convert::convert_q4;
use lattice_weights::converted::command;

fn main() -> ExitCode {
    command("quantize_qwen4", "Qwen4", convert_q4)
}
