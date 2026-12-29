//! Time and memory of one sentence encoder on this machine, for an application that
//! embeds questions while a user waits and documents in the background.
//!
//! `cargo run --release -p lattice-model-bert --example encoder_cost -- MODEL_DIR [f32|q8]`
//!
//! Prints the machine, the load time, the median time of one question and of one document, the
//! median time of 32 documents on one and on four threads, and, on Linux, resident memory. The
//! last lines show the cosine of each question with each document, so a wrong model folder or a
//! wrong prefix is visible at once, and the SHA-256 of the weights.
use lattice_compute::pool::BertPooling;
use lattice_model_bert::BertModel;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Instant;

const QUESTIONS: [&str; 2] = [
    "query: how does a ship know where the harbour is at night",
    "query: 面包为什么要发酵两次",
];

const DOCUMENTS: [&str; 2] = [
    "passage: A lighthouse stands where the coast is dangerous or where a harbour begins. Its \
lamp is placed high so that the curve of the earth hides it as late as possible, and a set of \
glass rings around the lamp bends the light into a narrow beam that can be seen for many miles. \
Every lighthouse turns its beam with its own rhythm. A captain who counts the seconds between \
two flashes can look the number up in a printed list and learn which tower is in front of the \
ship, even when nothing else on the shore can be seen. Coloured windows add a second message: \
a red sector warns that the ship is steering toward rocks, and a white one says that the way in \
is clear. In fog the light is of little use, so many stations also had a horn or a bell, each \
with a pattern of its own. For a long time a keeper lived in the tower, carried oil up the \
stairs, cleaned the glass every morning and wrote the weather into a book. Today a sensor \
switches the lamp on at dusk, and a small radio reports to an office on land when something \
breaks. Ships carry satellite receivers now, yet sailors still look for the flash, because it \
needs no battery on board and cannot be wrong about where it is.",
    "passage: 做面包的面团通常要发酵两次。第一次在揉好之后，酵母吃掉面粉里的糖，放出气体，面团慢慢涨到两倍大，\
同时产生香味。这时候里面的气泡有大有小，分布也不均匀，所以要把面团轻轻按压一遍，排出大气泡，\
再整成想要的形状。按压之后面筋变紧，直接进烤箱会又硬又实，因此需要第二次发酵，让面筋松弛下来，\
酵母也把新的小气泡填满整个面团。第二次比第一次短，用手指按下去，小坑慢慢弹回一半就可以烤了。\
如果发过头，气泡会破，面包在烤箱里就会塌。天冷的时候可以把面团放进冰箱过夜，温度低，酵母做得慢，\
味道反而更好，第二天早上取出来回温再烤就行。",
];

fn median_ms(rounds: usize, mut run: impl FnMut()) -> f64 {
    run();
    let mut times: Vec<f64> = (0..rounds)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn memory(when: &str) {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let lines: Vec<&str> = status
            .lines()
            .filter(|line| {
                ["VmHWM", "VmRSS", "RssAnon", "RssFile"]
                    .iter()
                    .any(|key| line.starts_with(key))
            })
            .collect();
        println!("memory {when}: {}", lines.join(" ").replace('\t', " "));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (directory, arm) = match args.as_slice() {
        [directory] => (directory, "f32"),
        [directory, arm] if matches!(arm.as_str(), "f32" | "q8") => (directory, arm.as_str()),
        _ => return Err("usage: encoder_cost MODEL_DIR [f32|q8]".into()),
    };
    println!(
        "{} {}, {} threads available, gemm {}, arm {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism()?,
        cfg!(any(feature = "aarch64-gemm", feature = "x86-gemm")),
        arm,
    );
    memory("at start");
    let start = Instant::now();
    let mut model = BertModel::from_directory(Path::new(directory))?;
    if arm == "q8" {
        model = model.with_q8_feed_forward()?;
    }
    model.set_pooling(BertPooling::Mean);
    println!(
        "load {:.0} ms, {} dimensions",
        start.elapsed().as_secs_f64() * 1e3,
        model.dimensions()
    );
    memory("after loading");

    let start = Instant::now();
    std::hint::black_box(model.encode(QUESTIONS[0])?);
    println!(
        "first question after loading {:.2} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
    for (kind, texts) in [("question", QUESTIONS), ("document", DOCUMENTS)] {
        for (language, text) in ["en", "zh"].into_iter().zip(texts) {
            let pieces = model.embedding_token_counts(text).embedded;
            let ms = median_ms(21, || {
                std::hint::black_box(model.encode(text).expect("timed single encode failed"));
            });
            println!("{kind} {language} {pieces} pieces {ms:.2} ms");
        }
    }

    let batch: Vec<&str> = DOCUMENTS.iter().copied().cycle().take(32).collect();
    for threads in [1, 4] {
        let ms = median_ms(5, || {
            std::thread::scope(|scope| {
                for part in batch.chunks(batch.len() / threads) {
                    let model = &model;
                    scope.spawn(move || {
                        std::hint::black_box(
                            model.encode_batch(part).expect("timed batch encode failed"),
                        )
                    });
                }
            });
        });
        println!(
            "32 documents on {threads} threads {ms:.1} ms, {:.2} ms each",
            ms / 32.0
        );
    }
    memory("at the end");

    for (language, question) in ["en", "zh"].into_iter().zip(QUESTIONS) {
        let question = model.encode(question)?;
        for (other, document) in ["en", "zh"].into_iter().zip(DOCUMENTS) {
            let document = model.encode(document)?;
            let cosine: f32 = question.iter().zip(&document).map(|(a, b)| a * b).sum();
            println!("cosine question {language} document {other} {cosine:.4}");
        }
    }
    let mut digest = Sha256::new();
    std::io::copy(
        &mut std::fs::File::open(Path::new(directory).join("model.safetensors"))?,
        &mut digest,
    )?;
    println!("model.safetensors sha256 {:x}", digest.finalize());
    Ok(())
}
