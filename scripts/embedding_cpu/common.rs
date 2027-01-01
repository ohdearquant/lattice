use std::error::Error;
use std::io::{self, BufRead};
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;
pub type Vectors = Vec<Vec<f32>>;

pub struct Job {
    pub text: bool,
    pub raw: Vec<String>,
    pub ids: Vec<Vec<u32>>,
    warm: usize,
    kept: usize,
}

impl Job {
    pub fn measure(&self, mut run: impl FnMut() -> Result<Vectors>) -> Result<()> {
        let mut vectors = run()?;
        for _ in 0..self.warm {
            std::hint::black_box(run()?);
        }
        let mut times = Vec::with_capacity(self.kept);
        for _ in 0..self.kept {
            let start = Instant::now();
            let next = run()?;
            times.push(start.elapsed().as_nanos());
            vectors = next;
        }
        if vectors.len() != self.raw.len() {
            return Err("wrong batch size".into());
        }
        print_row(&times);
        for row in vectors {
            print_row(&row);
        }
        Ok(())
    }
}

pub fn print_row<T: std::fmt::Display>(row: &[T]) {
    let line: Vec<_> = row.iter().map(ToString::to_string).collect();
    println!("{}", line.join(" "));
}

pub fn jobs(mut visit: impl FnMut(Job) -> Result<()>) -> Result<()> {
    if std::env::var_os("LATTICE_BENCH_LOCK_STATUS").is_none() {
        return Err("launch via bench_embedding_cpu.py".into());
    }
    let mut input = io::stdin().lock().lines();
    while let Some(line) = input.next() {
        let header = line?;
        let fields: Vec<_> = header.split_whitespace().collect();
        let [mode, size, warm, kept] = fields.as_slice() else {
            return Err("invalid job header".into());
        };
        let mut job = Job {
            text: *mode == "text",
            raw: Vec::new(),
            ids: Vec::new(),
            warm: warm.parse()?,
            kept: kept.parse()?,
        };
        for _ in 0..size.parse::<usize>()? {
            let row = input.next().ok_or("missing row")??;
            let (text, ids) = row.split_once('\t').ok_or("missing token ids")?;
            job.raw.push(text.to_owned());
            job.ids.push(
                ids.split_whitespace()
                    .map(str::parse)
                    .collect::<std::result::Result<_, _>>()?,
            );
        }
        if job.raw.is_empty() || !matches!(*mode, "text" | "ids") {
            return Err("invalid case".into());
        }
        visit(job)?;
    }
    Ok(())
}
