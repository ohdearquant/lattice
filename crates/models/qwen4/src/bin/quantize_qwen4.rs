//! Convert a local Qwen4 checkpoint to the KHQ4 v2 layout.
use std::env;
use std::path::Path;
use std::process::ExitCode;

use lattice_model_qwen4::convert::convert_q4;

const USAGE: &str = "Usage: quantize_qwen4 <input-dir> <output-dir>
Convert a local BF16 Qwen4 checkpoint to Q4. Use an empty destination on the first run.
Repeat with the same directories to verify and resume. No weights are downloaded.";

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [arg] if arg == "-h" || arg == "--help" => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        [input, output] => match convert_q4(Path::new(input), Path::new(output)) {
            Ok(report) => {
                println!(
                    "{} tensors written, {} verified and reused",
                    report.written, report.reused
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("quantize_qwen4: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
