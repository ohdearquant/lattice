//! Time EmbeddingGemma 2 on the host path and the Metal path over the same inputs.
//!
//! Usage:
//!   cargo run -p lattice-inference --release --features metal-gpu \
//!     --example bench_embeddinggemma2_paths -- --model-dir <dir> \
//!     [--lengths 16,128,1024] [--batch 32] [--batch-lengths 16,128,1024] \
//!     [--iters 20] [--batch-iters 3] [--warmup 2] [--image-size 768]
//!
//! Each text case runs one token sequence of exactly `n` tokens (beginning and end tokens
//! included), cut from one tokenized synthetic document. A batch case runs `--batch` such
//! sequences, each cut at a different offset. The host arm embeds a batch the way the
//! embedding service does, through `encode_ids_batch` (packed forwards); the Metal arm has no
//! batched entry, so it embeds the sequences one after another through
//! `encode_ids_at_widths_metal`. The image case runs one synthetic RGB8 image of
//! `--image-size` square pixels through `encode_parts_at_widths` and
//! `encode_parts_at_widths_metal` (`--image-size 0` skips it); on the Metal arm only the
//! vision tower runs on the GPU. Every call produces the 768-wide embedding and includes host
//! pooling and normalization; tokenization is outside every timed region.
//!
//! Reported, as `@@eg2` lines on stdout: the model load time, the Metal state build time, the
//! first call on each arm before any warmup (text at the first length, then the image), and
//! per case the median, minimum and maximum wall time of a call and the median per item.
//! After warmup the two arms alternate call by call, and the arm that goes first alternates
//! between repetitions, so drift over the run lands on both arms alike. Each case also prints
//! the smallest cosine between the two arms' embeddings of the same input.
//!
//! On macOS with the `metal-gpu` feature the run holds the machine GPU lock throughout, both
//! arms included. Without it only the host arm runs. The run certifies nothing about the
//! machine being quiet; the caller supplies that.

use lattice_model_embeddinggemma2::image::EmbeddingGemma2Rgb8Image;
use lattice_model_embeddinggemma2::model::{EmbeddingGemma2Model, EmbeddingGemma2Part};
use std::error::Error;
use std::path::PathBuf;
use std::time::{Duration, Instant};

type BoxError = Box<dyn Error>;

struct Args {
    model_dir: PathBuf,
    lengths: Vec<usize>,
    batch: usize,
    batch_lengths: Vec<usize>,
    iters: usize,
    batch_iters: usize,
    warmup: usize,
    image_size: usize,
}

#[derive(Clone, Copy)]
enum Work<'w> {
    Text(&'w [u32]),
    Batch(&'w [Vec<u32>]),
    Image(&'w [EmbeddingGemma2Part]),
}

type Arm<'a> = dyn FnMut(Work<'_>) -> Result<Vec<Vec<f32>>, BoxError> + 'a;

struct Inputs {
    singles: Vec<(usize, Vec<u32>)>,
    batches: Vec<(usize, Vec<Vec<u32>>)>,
    image: Option<Vec<EmbeddingGemma2Part>>,
}

fn parse_list(flag: &str, value: &str) -> Result<Vec<usize>, String> {
    value
        .split(',')
        .filter(|v| !v.trim().is_empty())
        .map(|v| {
            v.trim()
                .parse::<usize>()
                .map_err(|e| format!("bad {flag} entry {v:?}: {e}"))
        })
        .collect()
}

fn parse_count(flag: &str, value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|e| format!("bad {flag} {value:?}: {e}"))
}

fn parse_args() -> Result<Args, String> {
    let mut model_dir = None;
    let mut lengths = vec![16, 128, 1024];
    let mut batch = 32;
    let mut batch_lengths = None;
    let mut iters = 20;
    let mut batch_iters = 3;
    let mut warmup = 2;
    let mut image_size = 768;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(value)),
            "--lengths" => lengths = parse_list(&flag, &value)?,
            "--batch" => batch = parse_count(&flag, &value)?,
            "--batch-lengths" => batch_lengths = Some(parse_list(&flag, &value)?),
            "--iters" => iters = parse_count(&flag, &value)?,
            "--batch-iters" => batch_iters = parse_count(&flag, &value)?,
            "--warmup" => warmup = parse_count(&flag, &value)?,
            "--image-size" => image_size = parse_count(&flag, &value)?,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if lengths.is_empty() {
        return Err("--lengths needs at least one length".to_string());
    }
    let batch_lengths = batch_lengths.unwrap_or_else(|| lengths.clone());
    if lengths.iter().chain(&batch_lengths).any(|&n| n < 2) {
        return Err("every length must be at least 2 tokens".to_string());
    }
    if iters == 0 || batch_iters == 0 {
        return Err("--iters and --batch-iters must be at least 1".to_string());
    }
    Ok(Args {
        model_dir: model_dir.ok_or("--model-dir is required")?,
        lengths,
        batch,
        batch_lengths,
        iters,
        batch_iters,
        warmup,
        image_size,
    })
}

fn document() -> String {
    let mut text = String::new();
    for i in 0..600 {
        text.push_str(&format!(
            "Note {i}: the shipment for order {} left the north warehouse on day {} and \
             reached the customer after {} stops, with {} items checked at each stop. ",
            1000 + i * 7,
            i % 28 + 1,
            i % 5 + 2,
            i % 9 + 3
        ));
    }
    text
}

fn cut(stream: &[u32], n: usize, offset: usize) -> Result<Vec<u32>, BoxError> {
    let body = n - 2;
    let start = 1 + offset;
    if stream.len() < start + body + 1 {
        return Err(format!(
            "the synthetic document tokenizes to {} tokens, too few for {n} tokens at offset \
             {offset}",
            stream.len()
        )
        .into());
    }
    let mut ids = Vec::with_capacity(n);
    ids.push(stream[0]);
    ids.extend_from_slice(&stream[start..start + body]);
    ids.push(stream[stream.len() - 1]);
    Ok(ids)
}

fn build_inputs(model: &EmbeddingGemma2Model, args: &Args) -> Result<Inputs, BoxError> {
    let stream = model.tokenize(&document())?;
    let singles = args
        .lengths
        .iter()
        .map(|&n| Ok((n, cut(&stream, n, 0)?)))
        .collect::<Result<Vec<_>, BoxError>>()?;
    let mut batches = Vec::new();
    if args.batch > 0 {
        for &n in &args.batch_lengths {
            let items = (0..args.batch)
                .map(|k| cut(&stream, n, k * 7))
                .collect::<Result<Vec<_>, BoxError>>()?;
            batches.push((n, items));
        }
    }
    let image = if args.image_size == 0 {
        None
    } else {
        let side = args.image_size;
        let data: Vec<u8> = (0..side * side * 3)
            .map(|i| ((i * 37 + (i / (side * 3)) * 11) % 251) as u8)
            .collect();
        Some(vec![EmbeddingGemma2Part::Image(
            EmbeddingGemma2Rgb8Image::new(side, side, data)?,
        )])
    };
    Ok(Inputs {
        singles,
        batches,
        image,
    })
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn host_call(model: &EmbeddingGemma2Model, work: Work<'_>) -> Result<Vec<Vec<f32>>, BoxError> {
    let dim = model.dimensions();
    match work {
        Work::Text(ids) => Ok(model.encode_ids_at_widths(ids, &[dim])?),
        Work::Batch(batch) => Ok(model.encode_ids_batch(batch, dim)?),
        Work::Image(parts) => Ok(model
            .encode_parts_at_widths(parts, &[dim], &mut || false)?
            .embeddings),
    }
}

fn timed(arm: &mut Arm<'_>, work: Work<'_>) -> Result<(f64, Vec<Vec<f32>>), BoxError> {
    let start = Instant::now();
    let out = arm(work)?;
    Ok((ms(start.elapsed()), out))
}

fn cold(name: &str, arm: &mut Arm<'_>, inputs: &Inputs) -> Result<(), BoxError> {
    let (n, ids) = &inputs.singles[0];
    let (t, _) = timed(arm, Work::Text(ids))?;
    println!("@@eg2 cold arm={name} case=text n={n} first_call_ms={t:.3}");
    if let Some(parts) = &inputs.image {
        let (t, _) = timed(arm, Work::Image(parts))?;
        println!("@@eg2 cold arm={name} case=image first_call_ms={t:.3}");
    }
    Ok(())
}

fn min_cosine(a: &[Vec<f32>], b: &[Vec<f32>]) -> Result<f64, BoxError> {
    if a.len() != b.len() {
        return Err(format!("arms returned {} and {} embeddings", a.len(), b.len()).into());
    }
    let mut worst = f64::INFINITY;
    for (x, y) in a.iter().zip(b) {
        if x.len() != y.len() {
            return Err(format!("arms returned widths {} and {}", x.len(), y.len()).into());
        }
        let dot: f64 = x
            .iter()
            .zip(y)
            .map(|(p, q)| f64::from(*p) * f64::from(*q))
            .sum();
        let nx = x.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
        let ny = y.iter().map(|q| f64::from(*q).powi(2)).sum::<f64>().sqrt();
        worst = worst.min(dot / (nx * ny));
    }
    Ok(worst)
}

struct Case<'w> {
    name: &'static str,
    n: Option<usize>,
    items: usize,
    iters: usize,
    warmup: usize,
    work: Work<'w>,
}

impl Case<'_> {
    fn label(&self) -> String {
        let n = self.n.map(|n| format!(" n={n}")).unwrap_or_default();
        format!("case={}{n} items={}", self.name, self.items)
    }
}

fn summarize(case: &Case<'_>, arm: &str, mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    let len = times.len();
    let median = if len % 2 == 1 {
        times[len / 2]
    } else {
        (times[len / 2 - 1] + times[len / 2]) / 2.0
    };
    println!(
        "@@eg2 {} arm={arm} calls={len} median_ms={median:.3} min_ms={:.3} max_ms={:.3} \
         per_item_median_ms={:.3}",
        case.label(),
        times[0],
        times[len - 1],
        median / case.items as f64
    );
    median
}

fn measure_case(arms: &mut [(&str, &mut Arm<'_>)], case: &Case<'_>) -> Result<(), BoxError> {
    for (_, arm) in arms.iter_mut() {
        for _ in 0..case.warmup {
            (*arm)(case.work)?;
        }
    }
    let count = arms.len();
    let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(case.iters); count];
    let mut first: Vec<Option<Vec<Vec<f32>>>> = vec![None; count];
    for rep in 0..case.iters {
        for step in 0..count {
            let index = if rep % 2 == 0 { step } else { count - 1 - step };
            let (t, out) = timed(&mut *arms[index].1, case.work)?;
            times[index].push(t);
            if first[index].is_none() {
                first[index] = Some(out);
            }
        }
    }
    let mut medians = Vec::with_capacity(count);
    for (index, (arm, _)) in arms.iter().enumerate() {
        medians.push(summarize(case, arm, std::mem::take(&mut times[index])));
    }
    if let (Some(Some(a)), Some(Some(b))) = (first.first(), first.get(1)) {
        println!(
            "@@eg2 compare {} {}_over_{}={:.3} min_cosine={:.6}",
            case.label(),
            arms[0].0,
            arms[1].0,
            medians[0] / medians[1],
            min_cosine(a, b)?
        );
    }
    Ok(())
}

fn measure(
    arms: &mut [(&str, &mut Arm<'_>)],
    inputs: &Inputs,
    args: &Args,
) -> Result<(), BoxError> {
    for (n, ids) in &inputs.singles {
        let case = Case {
            name: "text",
            n: Some(*n),
            items: 1,
            iters: args.iters,
            warmup: args.warmup,
            work: Work::Text(ids),
        };
        measure_case(arms, &case)?;
    }
    for (n, batch) in &inputs.batches {
        let case = Case {
            name: "batch",
            n: Some(*n),
            items: batch.len(),
            iters: args.batch_iters,
            warmup: args.warmup.min(1),
            work: Work::Batch(batch),
        };
        measure_case(arms, &case)?;
    }
    if let Some(parts) = &inputs.image {
        let case = Case {
            name: "image",
            n: None,
            items: 1,
            iters: args.iters,
            warmup: args.warmup,
            work: Work::Image(parts),
        };
        measure_case(arms, &case)?;
    }
    Ok(())
}

fn main() -> Result<(), BoxError> {
    let args = parse_args()?;
    let start = Instant::now();
    let model = EmbeddingGemma2Model::from_model_dir(&args.model_dir)?;
    println!("@@eg2 load model_ms={:.1}", ms(start.elapsed()));
    run(&args, &model)
}

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run(args: &Args, model: &EmbeddingGemma2Model) -> Result<(), BoxError> {
    use lattice_model_embeddinggemma2::metal::MetalEmbeddingGemma2State;
    let _gpu = lattice_inference::measurement::gpu_test_lock();
    let inputs = build_inputs(model, args)?;
    let mut host = |work: Work<'_>| host_call(model, work);
    cold("cpu", &mut host, &inputs)?;
    let start = Instant::now();
    let mut state = MetalEmbeddingGemma2State::new(model)?;
    println!("@@eg2 load metal_state_ms={:.1}", ms(start.elapsed()));
    let dim = model.dimensions();
    let mut metal = |work: Work<'_>| -> Result<Vec<Vec<f32>>, BoxError> {
        match work {
            Work::Text(ids) => Ok(model.encode_ids_at_widths_metal(&mut state, ids, &[dim])?),
            Work::Batch(batch) => {
                let mut out = Vec::with_capacity(batch.len());
                for ids in batch {
                    out.extend(model.encode_ids_at_widths_metal(&mut state, ids, &[dim])?);
                }
                Ok(out)
            }
            Work::Image(parts) => Ok(model
                .encode_parts_at_widths_metal(&mut state, parts, &[dim], &mut || false)?
                .0
                .embeddings),
        }
    };
    cold("metal", &mut metal, &inputs)?;
    let host_arm: &mut Arm<'_> = &mut host;
    let metal_arm: &mut Arm<'_> = &mut metal;
    measure(
        &mut [("cpu", host_arm), ("metal", metal_arm)],
        &inputs,
        args,
    )
}

#[cfg(not(all(target_os = "macos", feature = "metal-gpu")))]
fn run(args: &Args, model: &EmbeddingGemma2Model) -> Result<(), BoxError> {
    println!("@@eg2 note metal arm absent: this build is not macOS with the metal-gpu feature");
    let inputs = build_inputs(model, args)?;
    let mut host = |work: Work<'_>| host_call(model, work);
    cold("cpu", &mut host, &inputs)?;
    let host_arm: &mut Arm<'_> = &mut host;
    measure(&mut [("cpu", host_arm)], &inputs, args)
}
