//! Strict decoder for the standard base64 alphabet, as tokenizer files use it.

const INVALID: u8 = 0xff;

const VALUES: [u8; 256] = {
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut table = [INVALID; 256];
    let mut i = 0;
    while i < alphabet.len() {
        table[alphabet[i] as usize] = i as u8;
        i += 1;
    }
    table
};

// Values are below 64, so any invalid symbol sets the top bit of the union.
fn bits(symbols: &[u8]) -> Result<u32, &'static str> {
    let mut packed = 0;
    let mut seen = 0;
    for &symbol in symbols {
        let value = VALUES[usize::from(symbol)];
        seen |= value;
        packed = packed << 6 | u32::from(value);
    }
    if seen & 0x80 == 0 {
        Ok(packed)
    } else {
        Err("symbol outside the standard alphabet")
    }
}

/// Append the decoded bytes to `out`. Padding is required and unused bits must be zero, so each
/// byte string has exactly one accepted spelling. `out` holds a partial result after an error.
pub(crate) fn decode(text: &str, out: &mut Vec<u8>) -> Result<(), &'static str> {
    let text = text.as_bytes();
    if !text.len().is_multiple_of(4) {
        return Err("length is not a multiple of four");
    }
    let data = text.strip_suffix(b"=").unwrap_or(text);
    let data = data.strip_suffix(b"=").unwrap_or(data);
    out.reserve(text.len() / 4 * 3);
    let groups = data.chunks_exact(4);
    let tail = groups.remainder();
    for group in groups {
        out.extend_from_slice(&bits(group)?.to_be_bytes()[1..]);
    }
    let packed = bits(tail)?;
    let unused = match tail.len() {
        3 => {
            out.extend_from_slice(&[(packed >> 10) as u8, (packed >> 2) as u8]);
            packed & 0x3
        }
        2 => {
            out.push((packed >> 4) as u8);
            packed & 0xf
        }
        _ => 0,
    };
    if unused != 0 {
        return Err("nonzero unused bits");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
