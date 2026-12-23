//! One CPU embedding model per process, with fixed query inputs and no result cache.
#[cfg(not(feature = "native"))]
fn main() {
    eprintln!("EMB_ERROR native feature required");
    std::process::exit(2);
}

#[cfg(feature = "native")]
fn main() {
    if let Err(error) = cpu::run() {
        eprintln!("EMB_ERROR {error:?}");
        std::process::exit(1);
    }
}

#[cfg(feature = "native")]
mod cpu {
    use lattice_embed::EmbeddingModel;
    use lattice_model_bert::BertModel;
    use lattice_model_embeddinggemma2::EmbeddingGemma2Model;
    use lattice_model_qwen3_embedding::{QwenEmbeddingBackend, QwenModel};
    use lattice_tokenizer::common::EmbeddingTokenCounts;
    use sha2::{Digest, Sha256};
    use std::error::Error;
    use std::fmt::Write;
    use std::fs;
    use std::io::Read;
    use std::path::Path;
    use std::time::Instant;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;
    type Pin = (&'static str, u64, &'static str);
    const MODELS: &[(EmbeddingModel, &[Pin])] = &[
        (
            EmbeddingModel::BgeSmallEnV15,
            &[
                (
                    "config.json",
                    743,
                    "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
                ),
                (
                    "model.safetensors",
                    133_466_304,
                    "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
                ),
                (
                    "vocab.txt",
                    231_508,
                    "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
                ),
            ],
        ),
        (
            EmbeddingModel::MultilingualE5Small,
            &[
                (
                    "config.json",
                    655,
                    "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
                ),
                (
                    "model.safetensors",
                    470_641_600,
                    "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
                ),
                (
                    "tokenizer.json",
                    17_082_730,
                    "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
                ),
            ],
        ),
        (
            EmbeddingModel::Qwen3Embedding0_6B,
            &[
                (
                    "config.json",
                    727,
                    "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
                ),
                (
                    "tokenizer_config.json",
                    9_706,
                    "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
                ),
                (
                    "tokenizer.json",
                    11_423_705,
                    "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
                ),
                (
                    "model.safetensors",
                    1_191_586_416,
                    "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
                ),
            ],
        ),
        (
            EmbeddingModel::EmbeddingGemma2,
            &[
                (
                    ".gitattributes",
                    1_301,
                    "bcdccfaa66bc1240c7192dbd374cfb39b695bb1d8ff6b7ce0113aa5e9ac21a44",
                ),
                (
                    "1_Pooling/config.json",
                    90,
                    "8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9",
                ),
                (
                    "2_Normalize/config.json",
                    97,
                    "cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524",
                ),
                (
                    "chat_template.jinja",
                    1_016,
                    "4b852efc0b9960283e735363331e6f325b33bc74bdbaa076f595bc4e9b94d85e",
                ),
                (
                    "config_sentence_transformers.json",
                    1_565,
                    "031e56a498d33c349ab489a21885bcfe25b4fcba841149dc99e1e90d4a7c28f5",
                ),
                (
                    "config.json",
                    4_455,
                    "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3",
                ),
                (
                    "model.safetensors",
                    1_488_915_288,
                    "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79",
                ),
                (
                    "modules.json",
                    413,
                    "3d02572a0455b832de67fb8e63a54981bc7e8b46e337c95e917bd8122a533bfd",
                ),
                (
                    "preprocessor_config.json",
                    511,
                    "ea2ae257e901064abdd98dceb19f2b0da06af600bed15e0f99f5c85c37ee9d78",
                ),
                (
                    "processor_config.json",
                    1_788,
                    "168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c",
                ),
                (
                    "README.md",
                    21_730,
                    "b677a0ee2818c36f091b65fd3d9b4baea9f04d53b02b49cae916c74bf9682037",
                ),
                (
                    "sentence_bert_config.json",
                    747,
                    "b1bcd9f2dce3ae863b359e87d0710b5dbc3314a59ecb4e2f97c7778fc8e4b228",
                ),
                (
                    "tokenizer_config.json",
                    1_599,
                    "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874",
                ),
                (
                    "tokenizer.json",
                    32_170_510,
                    "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
                ),
                (
                    "tokenizer.model",
                    4_689_013,
                    "e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03",
                ),
            ],
        ),
    ];

    fn verify(dir: &Path) -> Result<(EmbeddingModel, String)> {
        let config = dir.join("config.json").symlink_metadata()?;
        let mut candidates = MODELS.iter().filter(|(_, files)| {
            files
                .iter()
                .any(|&(name, size, _)| name == "config.json" && config.len() == size)
        });
        let &(kind, files) = candidates.next().ok_or("unknown configuration")?;
        if !config.is_file() || candidates.next().is_some() {
            return Err("ambiguous configuration".into());
        }
        let mut pending = vec![dir.to_owned()];
        let mut count = 0;
        while let Some(parent) = pending.pop() {
            for entry in fs::read_dir(parent)? {
                let entry = entry?;
                let path = entry.path();
                let relative = path.strip_prefix(dir)?;
                let ty = entry.file_type()?;
                if ty.is_dir()
                    && files
                        .iter()
                        .any(|&(name, _, _)| Path::new(name).parent() == Some(relative))
                {
                    pending.push(path);
                } else if ty.is_file()
                    && files
                        .iter()
                        .any(|&(name, _, _)| Path::new(name) == relative)
                {
                    count += 1;
                } else {
                    return Err("unexpected model entry".into());
                }
            }
        }
        if count != files.len() {
            return Err("incomplete model directory".into());
        }
        let mut receipt = String::new();
        let mut buf = vec![0; 64 * 1024];
        for &(name, size, expected) in files {
            let mut file = fs::File::open(dir.join(name))?;
            if file.metadata()?.len() != size {
                return Err(format!("wrong length for {name}").into());
            }
            let mut hash = Sha256::new();
            let mut remaining = size;
            while remaining != 0 {
                let n = remaining.min(buf.len() as u64) as usize;
                file.read_exact(&mut buf[..n])?;
                hash.update(&buf[..n]);
                remaining -= n as u64;
            }
            let digest = format!("{:x}", hash.finalize());
            if file.read(&mut buf[..1])? != 0 || digest != expected {
                return Err(format!("identity mismatch for {name}").into());
            }
            writeln!(
                receipt,
                "EMB_FILE model={kind} name={name} bytes={size} sha256={}",
                &digest[..16]
            )?;
        }
        Ok((kind, receipt))
    }

    fn rss_bytes() -> Result<u64> {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()?;
        if !out.status.success() {
            return Err("RSS probe failed".into());
        }
        let kib: u64 = std::str::from_utf8(&out.stdout)?.trim().parse()?;
        kib.checked_mul(1024)
            .filter(|&n| n > 0)
            .ok_or_else(|| "invalid RSS".into())
    }

    const WARM: usize = 5;
    const CALLS: usize = 500;
    const LONG: &str = concat!(
        "How do I save a copy of my work on a second computer and keep it up to date when I ",
        "travel? I have a small team that works in two cities. We use one shared folder for ",
        "meeting notes and another for the files we send to clients. Most days I can read ",
        "both folders at the office. On the train I often lose my connection for an hour. I ",
        "want to read the last version of each file and add notes while the network is down. ",
        "When I get home I want to see what changed before I share my work with the team. ",
        "Please find a guide that explains how to choose which folders to keep on this ",
        "computer, how to check the amount of free space, and how to keep an older copy of a ",
        "file if someone else changed it while I was away. I also need to know how to stop ",
        "the transfer and start again without losing the changes I made on the train.",
    );

    fn short_query(kind: EmbeddingModel) -> Result<&'static str> {
        Ok(match kind {
            EmbeddingModel::BgeSmallEnV15 | EmbeddingModel::EmbeddingGemma2 => {
                "How do I save a copy of my work?"
            }
            EmbeddingModel::Qwen3Embedding0_6B => "Save a copy",
            EmbeddingModel::MultilingualE5Small => {
                "How do I save a copy of my work on a second computer?"
            }
            _ => return Err("unknown query".into()),
        })
    }

    fn vector_digest(vector: &[f32], dim: usize) -> Result<[u8; 32]> {
        if vector.len() != dim {
            return Err("wrong vector width".into());
        }
        let norm2: f64 = vector.iter().map(|&x| f64::from(x).powi(2)).sum();
        if !norm2.is_finite() || (norm2 - 1.0).abs() > 0.001 {
            return Err("invalid normalized vector".into());
        }
        let mut hash = Sha256::new();
        for value in vector {
            hash.update(value.to_le_bytes());
        }
        Ok(hash.finalize().into())
    }

    fn summarize(times: &mut [u128; CALLS]) -> Result<(u128, u128)> {
        times.sort_unstable();
        if times[0] == 0 {
            return Err("zero duration".into());
        }
        Ok((
            times[CALLS / 2 - 1].midpoint(times[CALLS / 2]),
            times[(95 * CALLS).div_ceil(100) - 1],
        ))
    }

    fn measure(
        kind: EmbeddingModel,
        load_ns: u128,
        count: impl Fn(&str) -> Result<EmbeddingTokenCounts>,
        encode: impl Fn(&str) -> Result<Vec<f32>>,
    ) -> Result<String> {
        let loaded = rss_bytes()?;
        let dim = kind.native_dimensions();
        let prompt = kind
            .query_instruction()
            .ok_or("missing query instruction")?;
        let texts = [short_query(kind)?, LONG].map(|query| format!("{prompt}{query}"));
        let mut lengths = [0; 2];
        for (i, band) in [16..=26, 175..=225].into_iter().enumerate() {
            let n = count(&texts[i])?;
            if n.before_truncation != n.embedded || !band.contains(&n.embedded) {
                return Err(format!(
                    "case={i} n_tok={} before={} outside band or truncated",
                    n.embedded, n.before_truncation
                )
                .into());
            }
            lengths[i] = n.embedded;
        }

        let mut samples = [[0u128; CALLS]; 2];
        let mut expected = [[0u8; 32]; 2];
        let mut thousand = 0;
        for round in 0..WARM + CALLS {
            for (i, text) in texts.iter().enumerate() {
                let start = Instant::now();
                let vector = encode(text)?;
                let ns = start.elapsed().as_nanos();
                let digest = vector_digest(&vector, dim)?;
                if round == 0 {
                    expected[i] = digest;
                } else if digest != expected[i] {
                    return Err("output changed across calls".into());
                }
                if round >= WARM {
                    samples[i][round - WARM] = ns;
                }
            }
            if (round + 1) * 2 == 1000 {
                thousand = rss_bytes()?;
            }
        }
        let done = rss_bytes()?;
        let total = 2 * (WARM + CALLS);
        if thousand == 0 || load_ns == 0 {
            return Err("missing measurement".into());
        }
        let mut report = format!(
            "EMB_LOAD model={kind} backend=cpu width={dim} load_ns={load_ns} rss_bytes={loaded}\n\
             EMB_MEMORY model={kind} rss_1000_bytes={thousand} calls={total} rss_end_bytes={done}\n"
        );
        for (i, case) in ["short", "long"].into_iter().enumerate() {
            let (median, p95) = summarize(&mut samples[i])?;
            let input = format!("{:x}", Sha256::digest(texts[i].as_bytes()));
            let output = u64::from_be_bytes(expected[i][..8].try_into()?);
            writeln!(
                report,
                "EMB_LATENCY model={kind} case={case} n_tok={} warm={WARM} samples={CALLS} \
                 median_ns={median} p95_ns={p95} input_sha256={} vector_sha256={output:016x}",
                lengths[i],
                &input[..16]
            )?;
        }
        Ok(report)
    }
    pub(super) fn run() -> Result<()> {
        if cfg!(feature = "metal-gpu") {
            return Err("build the CPU example without metal-gpu".into());
        }
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        let [flag, dir] = args.as_slice() else {
            return Err("expected --model-dir PATH".into());
        };
        if flag != "--model-dir" || dir.is_empty() {
            return Err("expected --model-dir PATH".into());
        }
        let dir = Path::new(dir);
        let (kind, receipt) = verify(dir)?;
        let start = Instant::now();
        let report = match kind {
            EmbeddingModel::BgeSmallEnV15 | EmbeddingModel::MultilingualE5Small => {
                let mut model = BertModel::from_directory(dir)?;
                model.set_pooling(kind.bert_pooling().ok_or("missing pooling")?);
                measure(
                    kind,
                    start.elapsed().as_nanos(),
                    |s| Ok(model.embedding_token_counts(s)),
                    |s| Ok(model.encode(s)?),
                )?
            }
            EmbeddingModel::Qwen3Embedding0_6B => {
                let model = QwenModel::from_directory(dir)?;
                if model.has_gpu() || model.cache_size() != 0 {
                    return Err("expected fresh CPU model".into());
                }
                let report = measure(
                    kind,
                    start.elapsed().as_nanos(),
                    |s| Ok(model.embedding_token_counts(s)),
                    |s| {
                        let (vector, backend) = model.encode_identified_uncached(s)?;
                        if backend != QwenEmbeddingBackend::Cpu {
                            return Err("expected CPU".into());
                        }
                        Ok(vector)
                    },
                )?;
                if model.cache_size() != 0 {
                    return Err("result cache populated".into());
                }
                report
            }
            EmbeddingModel::EmbeddingGemma2 => {
                let model = EmbeddingGemma2Model::from_model_dir(dir)?;
                measure(
                    kind,
                    start.elapsed().as_nanos(),
                    |s| Ok(model.tokenize_with_counts(s)?.1),
                    |s| Ok(model.encode(s, None)?),
                )?
            }
            _ => return Err("unsupported model".into()),
        };
        println!("{receipt}{report}EMB_END model={kind}");
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn summaries_exclude_zero_and_use_nearest_rank_for_the_tail() {
            let mut times = std::array::from_fn(|i| 2 * (CALLS - i) as u128);
            assert_eq!(summarize(&mut times).unwrap(), (501, 950));
            times[CALLS / 2] = 0;
            assert!(summarize(&mut times).is_err());
        }

        #[test]
        fn every_vector_must_have_the_native_width_and_unit_norm() {
            let hash = vector_digest(&[1.0, 0.0], 2).unwrap();
            assert_ne!(hash, vector_digest(&[0.0, 1.0], 2).unwrap());
            assert!(vector_digest(&[1.0], 2).is_err());
            assert!(vector_digest(&[0.0], 1).is_err());
            assert!(vector_digest(&[f32::NAN], 1).is_err());
        }

        #[test]
        fn similar_names_or_sizes_do_not_establish_identity() {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            fs::write(dir.join("config.json"), [0; 743]).unwrap();
            assert!(verify(dir).is_err());
            fs::write(dir.join("model.safetensors"), []).unwrap();
            fs::write(dir.join("vocab.txt"), []).unwrap();
            let failure = || verify(dir).unwrap_err().to_string();
            assert!(failure().contains("identity mismatch"));
            fs::write(dir.join("tokenizer.json"), []).unwrap();
            assert!(failure().contains("unexpected model entry"));
        }
    }
}
