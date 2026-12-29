//! Convert multilingual-e5-small for the standalone encoder. Only the
//! tokenizer.json and model.safetensors in MODEL_DIR enter the format.

mod convert;

use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: convert_encoder MODEL_DIR OUTPUT REVISION";
    let mut args = std::env::args_os().skip(1);
    let (Some(dir), Some(output), Some(revision), None) =
        (args.next(), args.next(), args.next(), args.next())
    else {
        return Err(USAGE.into());
    };
    convert::convert(
        Path::new(&dir),
        Path::new(&output),
        revision.to_str().ok_or(USAGE)?,
    )
}
