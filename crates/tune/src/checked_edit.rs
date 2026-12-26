//! ADR-120. Every draft is decoded privately from the approved bytes.

use lattice_fann::{Activation, Layer, Network};
use sha2::{Digest, Sha256};

mod tests;

const V1_PREFIX: usize = b"FANN".len() + 2 * size_of::<u32>();
const V1_LAYER_HEADER: usize = 2 * size_of::<u32>() + size_of::<u8>();
const F32_LEN: usize = size_of::<f32>();

type Hash = [u8; 32];
type Result<T> = std::result::Result<T, Refusal>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Request {
    base: Hash,
    layer: usize,
    output: usize,
    input: Option<usize>, // None addresses a bias.
    old: u32,
    new: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Target = 0,
    Preserve = 1,
}

#[derive(Clone, Copy)]
struct Case<'a> {
    role: Role,
    input: &'a [f32],
    expected: &'a [f32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Receipt {
    version: u8,
    request: Request,
    result: Hash,
    cases: Vec<Hash>,
}

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    Limit,
    Base,
    Layout,
    NonFinite,
    Bias,
    Bounds,
    Stale,
    NoChange,
    Cases,
    Conflict(usize),
    AlreadyMet(usize),
    WrongBaseline(usize),
    ImpossibleSingleWeight(usize),
    ImpossibleCoordinate(usize),
    Forward(usize),
    Write,
    Audit,
    Miss(usize),
    Replay,
}

use Refusal::*;

fn check_limits(base: &[u8], cases: &[Case<'_>]) -> Result<()> {
    if base.len() > 2 * 1024 * 1024 || cases.len() > 64 {
        return Err(Limit);
    }
    let mut left = 65_536usize;
    for c in cases {
        left = left
            .checked_sub(c.input.len())
            .and_then(|n| n.checked_sub(c.expected.len()))
            .ok_or(Limit)?;
    }
    Ok(())
}

fn case_hash((index, case): (usize, &Case<'_>)) -> Hash {
    let mut hash = Sha256::new();
    hash.update(b"FANN.edit.case.v1\0");
    hash.update((index as u64).to_le_bytes());
    hash.update([case.role as u8]);
    hash.update(0f32.to_le_bytes());
    for values in [case.input, case.expected] {
        hash.update((values.len() as u64).to_le_bytes());
        for value in values {
            hash.update(value.to_le_bytes());
        }
    }
    hash.finalize().into()
}

fn decode(bytes: &[u8]) -> Result<Network> {
    let net = Network::from_bytes(bytes).map_err(|_| Layout)?;
    if net.to_bytes() != bytes {
        return Err(Layout);
    }
    Ok(net)
}

fn slot(net: &Network, r: Request, input: usize, base: &[u8]) -> Result<usize> {
    let stored = net
        .layer(r.layer)
        .and_then(|l| l.get_weight(r.output, input))
        .ok_or(Bounds)?;
    let new = f32::from_bits(r.new);
    if !f32::from_bits(r.old).is_finite() || !new.is_finite() || !stored.is_finite() {
        return Err(NonFinite);
    }
    if stored.to_bits() != r.old {
        return Err(Stale);
    }
    if stored == new {
        return Err(NoChange);
    }

    // Exact decoding and the byte budget bound these offsets into FANN v1 (Network::to_bytes).
    let mut cursor = V1_PREFIX;
    let mut at = None;
    for (index, layer) in net.layers().iter().enumerate() {
        let mut params = layer.weights().iter().chain(layer.biases());
        if !params.all(|x| x.is_finite()) {
            return Err(NonFinite);
        }
        cursor += match layer.activation() {
            Activation::LeakyReLU(a) if !a.is_finite() => return Err(NonFinite),
            Activation::LeakyReLU(_) => V1_LAYER_HEADER + F32_LEN,
            Activation::Linear
            | Activation::Sigmoid
            | Activation::Tanh
            | Activation::ReLU
            | Activation::Softmax => V1_LAYER_HEADER,
            _ => return Err(Layout),
        };
        if index == r.layer {
            at = Some(cursor + F32_LEN * (r.output * layer.num_inputs() + input));
        }
        cursor += F32_LEN * layer.num_params();
    }
    let at = at.ok_or(Bounds)?;
    if cursor != base.len() || base.get(at..at + F32_LEN) != Some(stored.to_le_bytes().as_slice()) {
        return Err(Audit);
    }
    Ok(at)
}

fn baseline(net: &mut Network, r: Request, cases: &[Case<'_>]) -> Result<()> {
    if !cases.iter().any(|c| c.role == Role::Target)
        || !cases.iter().any(|c| c.role == Role::Preserve)
    {
        return Err(Cases);
    }
    let final_linear = r.layer + 1 == net.num_layers()
        && net
            .layer(r.layer)
            .is_some_and(|l| l.activation() == Activation::Linear);
    for (i, c) in cases.iter().enumerate() {
        if c.input.len() != net.num_inputs() || c.expected.len() != net.num_outputs() {
            return Err(Cases);
        }
        if !c.input.iter().chain(c.expected).all(|v| v.is_finite()) {
            return Err(NonFinite);
        }
        if cases[..i].iter().any(|other| {
            other.expected != c.expected
                && other
                    .input
                    .iter()
                    .zip(c.input)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        }) {
            return Err(Conflict(i));
        }
        let y = net.forward(c.input).map_err(|_| Forward(i))?;
        match c.role {
            Role::Preserve if y != c.expected => return Err(WrongBaseline(i)),
            Role::Target if y == c.expected => return Err(AlreadyMet(i)),
            Role::Target if final_linear => {
                // A hidden weight can fan out. Softmax couples final rows too.
                let mut rows = y
                    .iter()
                    .zip(c.expected)
                    .enumerate()
                    .filter_map(|(j, (a, b))| (a != b).then_some(j));
                let first = rows.next();
                let multiple = rows.next().is_some();
                if multiple && net.num_layers() == 1 {
                    return Err(ImpossibleSingleWeight(i));
                }
                if multiple || first != Some(r.output) {
                    return Err(ImpossibleCoordinate(i));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn checked_edit(
    base: &[u8],
    request: Request,
    cases: &[Case<'_>],
    replay: Option<&Receipt>,
) -> Result<(Vec<u8>, Receipt)> {
    with_writer(base, request, cases, replay, Layer::set_weight)
}

fn with_writer(
    base: &[u8],
    request: Request,
    cases: &[Case<'_>],
    replay: Option<&Receipt>,
    write: impl FnOnce(&mut Layer, usize, usize, f32) -> bool,
) -> Result<(Vec<u8>, Receipt)> {
    check_limits(base, cases)?;
    if Hash::from(Sha256::digest(base)) != request.base {
        return Err(Base);
    }
    let hashes: Vec<_> = cases.iter().enumerate().map(case_hash).collect();
    if replay.is_some_and(|r| r.version != 1 || r.request != request || r.cases != hashes) {
        return Err(Replay);
    }

    let input = request.input.ok_or(Bias)?;
    let mut draft = decode(base)?;
    let at = slot(&draft, request, input, base)?;
    baseline(&mut draft, request, cases)?;
    let layer = draft.layer_mut(request.layer).ok_or(Bounds)?;
    if !write(layer, request.output, input, f32::from_bits(request.new))
        || layer.get_weight(request.output, input).map(f32::to_bits) != Some(request.new)
    {
        return Err(Write);
    }
    let bytes = draft.to_bytes();
    if bytes.len() != base.len()
        || bytes[..at] != base[..at]
        || bytes[at..at + F32_LEN] != request.new.to_le_bytes()
        || bytes[at + F32_LEN..] != base[at + F32_LEN..]
    {
        return Err(Audit);
    }
    drop(draft);

    let mut result = decode(&bytes)?;
    for (i, c) in cases.iter().enumerate() {
        if result.forward(c.input).map_err(|_| Forward(i))? != c.expected {
            return Err(Miss(i));
        }
    }
    let receipt = Receipt {
        version: 1,
        request,
        result: Sha256::digest(&bytes).into(),
        cases: hashes,
    };
    if replay.is_some_and(|r| r != &receipt) {
        return Err(Replay);
    }
    Ok((bytes, receipt))
}
