//! The command line that all converters share.

use std::env;
use std::path::Path;
use std::process::ExitCode;

use lattice_inference_core::InferenceError;

use super::ConversionReport;

/// Run `convert` with the two directories that the arguments of this process name. `program` is the
/// name of the binary and `model` that of the model family, for the messages.
///
/// The exit code is 0 for a complete conversion, 1 for a failed one and 2 for wrong arguments.
pub fn command(
    program: &str,
    model: &str,
    convert: impl FnOnce(&Path, &Path) -> Result<ConversionReport, InferenceError>,
) -> ExitCode {
    let usage = format!(
        "Usage: {program} <input-dir> <output-dir>
Quantize a local BF16 {model} checkpoint. Use an empty destination on the first run.
Repeat with the same directories to verify and resume. No weights are downloaded."
    );
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [arg] if arg == "-h" || arg == "--help" => {
            println!("{usage}");
            ExitCode::SUCCESS
        }
        [input, output] => match convert(Path::new(input), Path::new(output)) {
            Ok(report) => {
                println!(
                    "{} tensors written, {} verified and reused",
                    report.written, report.reused
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{program}: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("{usage}");
            ExitCode::from(2)
        }
    }
}
