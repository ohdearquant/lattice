mod common;
use common::{Result, Vectors};
use lattice_encoder::{Encoder, Role};
use std::io::{self, BufRead};

fn corpus(model: &Encoder, role: Role) -> Result<()> {
    let prefix = model.pieces(role, "")?;
    let words = "a an the in of is to by at up it for on or my red blue time line day sky \
                 now this you we sun and are can no go her see out home car new two one";
    let mut one = Vec::new();
    for word in words.split_whitespace() {
        if model.pieces(role, word)? == prefix + 1 {
            one.push(word);
        }
    }
    if one.len() < 4 {
        return Err("not enough one-token words".into());
    }
    for line in io::stdin().lock().lines() {
        let row = line?;
        let (n, seed) = row.split_once(' ').ok_or("corpus row")?;
        let n: usize = n.parse()?;
        if !(prefix + 3..=512).contains(&n) {
            return Err("length includes the role and both special tokens".into());
        }
        let mut state: u32 = seed.parse()?;
        let words: Vec<_> = (0..n - prefix - 2)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                one[(state >> 8) as usize % one.len()]
            })
            .collect();
        let text = words.join(" ");
        let ids = model.tokenize(role, &text)?;
        if ids.len() != n || model.pieces(role, &text)? + 2 != n {
            return Err("requested length is not representable".into());
        }
        print!("{text}\t");
        common::print_row(&ids);
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let opening = std::time::Instant::now();
    let model = Encoder::open(std::fs::File::open(args.next().ok_or("model file")?)?)?;
    eprintln!("open_ns={}", opening.elapsed().as_nanos());
    let role = match args.next().as_deref() {
        Some("query") => Role::Query,
        Some("passage") => Role::Passage,
        _ => return Err("role".into()),
    };
    let threads: usize = args.next().ok_or("threads")?.parse()?;
    if threads == 0 {
        eprintln!("{} {}", model.space(), model.sources());
        return corpus(&model, role);
    }
    common::jobs(|job| {
        for (text, ids) in job.raw.iter().zip(&job.ids) {
            if model.pieces(role, text)? + 2 != ids.len() || model.tokenize(role, text)? != *ids {
                return Err("token mismatch".into());
            }
        }
        let n = job.raw.len();
        let count = threads.min(n);
        let part = |i: usize| -> std::result::Result<Vectors, lattice_encoder::Error> {
            (n * i / count..n * (i + 1) / count)
                .map(|j| {
                    if job.text {
                        model.encode(role, &job.raw[j])
                    } else {
                        model.benchmark_ids(&job.ids[j])
                    }
                })
                .collect()
        };
        job.measure(|| {
            if count == 1 {
                return Ok(part(0)?);
            }
            std::thread::scope(|scope| {
                let workers: Vec<_> = (1..count).map(|i| scope.spawn(move || part(i))).collect();
                let mut rows = part(0)?;
                for task in workers {
                    rows.extend(task.join().map_err(|_| "encoder thread")??);
                }
                Ok(rows)
            })
        })
    })?;
    eprintln!("dispatch_bits={}", lattice_encoder::benchmark_dispatch());
    Ok(())
}
