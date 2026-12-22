use super::*;
use crate::pretrain::ledger::tests::{policy, row};
use crate::pretrain::model::{EMBED, ModelShape};
use crate::pretrain::sampler::{PackedSampler, permutation};
use crate::pretrain::shard::{ShardReader, ShardSpec, ShardWriter};
use lattice_backward::block::BlockShape;

const TILE: Tile = Tile { rows: 2, cols: 127 };
const IDS: [u32; 12] = [101, 199, 173, 2, 101, 102, 2, 101, 103, 124, 260, 2];
const ENDS: [u64; 12] = [1, 2, 3, 3, 1, 2, 2, 1, 2, 3, 5, 5];
const LAYOUTS: [&[usize]; 4] = [&[0, 3], &[0, 1, 3], &[0, 2, 3], &[0, 1, 2, 3]];

fn model(vocab: usize) -> PretrainModel {
    PretrainModel::new(ModelShape {
        vocab,
        layers: 1,
        block: BlockShape {
            dim: 8,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            rope_dim: 2,
            ffn: 12,
            eps: 1e-6,
        },
        context: 12,
        theta: 1e4,
    })
    .expect("model")
}

struct Fixture {
    readers: Vec<ShardReader>,
    ledgers: Vec<Ledger>,
    vocab: Vec<Vec<u8>>,
    _dir: tempfile::TempDir,
}

const START: [usize; 4] = [0, 4, 7, 12];
const LENGTHS: [u64; 3] = [3, 2, 5];
const TEXT: [&str; 3] = ["aé", "ab", "acxde"];

impl Fixture {
    fn new(layout: &[usize], vocab_size: usize, split: Split) -> Self {
        let dir = tempfile::tempdir().expect("dir");
        let mut vocab = vec![Vec::new(); vocab_size];
        for b in 0..=u8::MAX {
            vocab[4 + b as usize] = vec![b];
        }
        vocab[260] = b"de".to_vec();
        let spec = ShardSpec {
            vocab_size: vocab_size as u32,
            eos_id: 2,
            controls: vec![0, 1, 2, 3],
            tokenizer_sha256: [7; 32],
        };
        let mut readers = Vec::new();
        let mut ledgers = Vec::new();
        for pair in layout.windows(2) {
            let name = format!("shard-{}", pair[0]);
            let mut writer =
                ShardWriter::create(&dir.path().join(format!("{name}.tmp")), spec.clone())
                    .expect("writer");
            let mut rows = Vec::new();
            let base = START[pair[0]];
            for d in pair[0]..pair[1] {
                let (a, b) = (START[d], START[d + 1]);
                writer.push_doc(&IDS[a..b - 1]).expect("document");
                let mut entry = row(
                    rows.len() as u64,
                    ["A", "B", "C"][d],
                    TEXT[d],
                    ((a - base) as u64, (b - base) as u64),
                );
                entry.split = split;
                rows.push(entry);
            }
            let ledger = Ledger { shard: name, rows };
            readers.push(
                writer
                    .finish(ledger.sha256(), &dir.path().join(&ledger.shard))
                    .expect("shard"),
            );
            ledgers.push(ledger);
        }
        Self {
            readers,
            ledgers,
            vocab,
            _dir: dir,
        }
    }

    fn shards(&self) -> Vec<ValidationShard<'_>> {
        let mut doc = 0;
        self.ledgers
            .iter()
            .map(|ledger| {
                let first = doc;
                doc += ledger.rows.len();
                ValidationShard {
                    name: &ledger.shard,
                    ledger,
                    byte_ends: &ENDS[START[first]..START[doc]],
                    text_lengths: &LENGTHS[first..doc],
                }
            })
            .collect()
    }

    fn sampler<const S: usize>(&self, seed: u64, epoch: u64) -> BoundSampler<'_, S> {
        PackedSampler::<S>::new(seed, S)
            .expect("sampler")
            .bind(&self.readers, epoch)
            .expect("split")
    }
}

#[test]
fn uniform_logits_keep_eot_in_perplexity_but_out_of_text_bits() {
    let model = model(8192);
    let params = vec![0.; model.layout().scalars()];
    let mut reference = None;
    for layout in LAYOUTS {
        let fixture = Fixture::new(layout, 8192, Split::Validation);
        let data = Validation {
            shards: &fixture.shards(),
            vocab: &fixture.vocab,
            policy: &policy(),
        };
        let mut sampler = fixture.sampler::<6>(0, 0);
        sampler.seek(1).expect("advanced cursor");
        assert_eq!(sampler.source_window(0), Some(1));
        let result =
            heldout_perplexity(&model, &params, &sampler, &data, 9, TILE).expect("metrics");
        assert_eq!(BoundSampler::position(&sampler), 1);
        assert_eq!(result.valid, 9);
        assert_eq!(result.text.bytes, 8);
        let ln = 13.0 * std::f64::consts::LN_2;
        assert!((result.nll_sum - 9.0 * ln).abs() < 1e-5);
        assert!((result.perplexity - 8192.).abs() < 0.01);
        assert!((result.text.nll_sum - 7.0 * ln).abs() < 1e-5);
        assert!((result.text_bpb - 11.375).abs() < 1e-5);
        assert_eq!(result.families.len(), 3);
        for (family, count, bytes) in [
            ("family-A", 2., 2),
            ("family-B", 1., 1),
            ("family-C", 4., 5),
        ] {
            let text = result.families[family];
            assert_eq!(text.bytes, bytes);
            assert!((text.nll_sum - count * ln).abs() < 1e-5);
        }
        if let Some(expected) = &reference {
            assert_eq!(&result, expected);
        }
        reference = Some(result);
    }
}

#[test]
fn perplexity_weights_targets_and_rejects_nonfinite_metrics() {
    let mut totals = Totals::default();
    for probability in [0.5f32, 0.25, 0.25, 0.25] {
        totals.record("A", 1, -probability.ln()).expect("loss");
    }
    let result = totals.finish(4).expect("ppl");
    assert!((result.perplexity - 2f64.powf(7. / 4.)).abs() < 1e-6);
    for loss in [f32::NAN, f32::INFINITY, 1000.] {
        let mut bad = Totals::default();
        bad.record("A", 1, loss).expect("row");
        assert!(matches!(bad.finish(1), Err(EvalError::NonFinite)));
    }
}

#[test]
fn source_logits_and_row_losses_detect_a_swap_even_when_the_sum_agrees() {
    let model = model(261);
    let mut params = vec![0.; model.layout().scalars()];
    let table = model
        .layout()
        .tensors()
        .iter()
        .find(|s| s.name == EMBED)
        .expect("table");
    // With all residual branches zero, the hidden state is the normalized input row.
    let value = |i: usize| ((i % 7) as f32 - 3.) * 0.25;
    for i in 0..261 {
        params[table.offset + 8 * i] = value(i);
    }
    let expected_positions = [7usize, 8, 9, 10, 11, 1, 2, 3, 4];
    let mut reference = Vec::new();
    for window in [6, 0] {
        let hidden = model
            .final_hidden(&params, &IDS[window..window + 6])
            .expect("hidden");
        let scored = if window == 6 { 5 } else { 4 };
        for r in 0..scored {
            let position = window + r + 1;
            let x = f64::from(value(IDS[position - 1] as usize));
            let h = x / (x * x / 8. + f64::from(model.shape().block.eps)).sqrt();
            let mut sum = 0.;
            for k in 0..261 {
                let logit = h * f64::from(value(k));
                let got = hidden[8 * r..8 * (r + 1)]
                    .iter()
                    .zip(&params[table.offset + 8 * k..table.offset + 8 * (k + 1)])
                    .map(|(l, w)| f64::from(*l) * f64::from(*w))
                    .sum::<f64>();
                assert!((got - logit).abs() < 1e-5, "position {position}, id {k}");
                sum += logit.exp();
            }
            reference.push(sum.ln() - h * f64::from(value(IDS[position] as usize)));
        }
    }

    let matches = |losses: &[f32]| {
        losses.len() == reference.len()
            && losses
                .iter()
                .zip(&reference)
                .all(|(&loss, &want)| (f64::from(loss) - want).abs() < 3e-5)
    };
    let mut previous = None;
    for layout in LAYOUTS {
        let fixture = Fixture::new(layout, 261, Split::Validation);
        let data = Validation {
            shards: &fixture.shards(),
            vocab: &fixture.vocab,
            policy: &policy(),
        };
        let sampler = fixture.sampler::<6>(0, 0);
        let mut losses = Vec::new();
        visit_rows(
            &model,
            &params,
            &sampler,
            &data,
            9,
            TILE,
            |position, id, family, bytes, loss| {
                let i = losses.len();
                let pos = expected_positions[i];
                let expected_family = ["C", "C", "C", "C", "C", "A", "A", "A", "B"][i];
                assert_eq!((position, id), (pos as u64, IDS[pos]));
                assert_eq!(family, format!("family-{expected_family}"));
                assert_eq!(bytes, [1, 1, 1, 2, 0, 1, 1, 0, 1][i]);
                losses.push(loss);
                Ok(())
            },
        )
        .expect("visit");
        assert!(matches(&losses));
        let total = |v: &[f32]| v.iter().copied().map(f64::from).sum::<f64>();
        let result =
            heldout_perplexity(&model, &params, &sampler, &data, 9, TILE).expect("metrics");
        assert_eq!(result.nll_sum, total(&losses));
        assert_eq!(result.families["family-C"].nll_sum, total(&losses[..4]));
        if let Some(expected) = &previous {
            assert_eq!(&result, expected);
        }
        losses.swap(0, 1);
        assert_eq!(total(&losses), result.nll_sum);
        previous = Some(result);
        assert!(!matches(&losses));
    }
}

#[test]
fn refuses_wrong_split_epoch_budget_and_control_only_coverage() {
    let model = model(261);
    let params = vec![0.; model.layout().scalars()];
    for split in [Split::Train, Split::Test, Split::Validation] {
        let fixture = Fixture::new(LAYOUTS[1], 261, split);
        let data = Validation {
            shards: &fixture.shards(),
            vocab: &fixture.vocab,
            policy: &policy(),
        };
        let call = |epoch, budget| {
            heldout_perplexity(
                &model,
                &params,
                &fixture.sampler::<6>(0, epoch),
                &data,
                budget,
                TILE,
            )
        };
        if split != Split::Validation {
            assert!(matches!(call(0, 9), Err(EvalError::Ledger(_))));
            continue;
        }
        assert!(call(1, 9).is_err());
        assert!(call(0, 0).is_err());
        assert!(call(0, 11).is_err());
        assert_eq!(
            call(0, 4).expect("four").text,
            call(0, 5).expect("five").text
        );
        assert_eq!(call(0, 10).expect("ten").text.bytes, 9);
        let eos = fixture.sampler::<5>(0, 0);
        assert_eq!(eos.window(0).expect("window")[1], 2);
        assert!(heldout_perplexity(&model, &params, &eos, &data, 1, TILE).is_err());
        assert_eq!(BoundSampler::position(&eos), 0);
    }
}

#[test]
fn rejects_mismatched_metadata_including_unscored_text_and_equal_size_spellings() {
    let model = model(261);
    let params = vec![0.; model.layout().scalars()];
    let fixture = Fixture::new(LAYOUTS[1], 261, Split::Validation);
    let sampler = fixture.sampler::<6>(0, 0);
    let check = |shards: &[ValidationShard<'_>], vocab: &[Vec<u8>]| {
        let data = Validation {
            shards,
            vocab,
            policy: &policy(),
        };
        heldout_perplexity(&model, &params, &sampler, &data, 1, TILE)
    };
    let mut shards = fixture.shards();
    let vocab = &fixture.vocab;
    check(&shards, vocab).expect("valid");
    assert!(check(&shards[..1], vocab).is_err());
    let mut wrong = vocab.clone();
    wrong[199][0] ^= 1;
    assert!(matches!(
        check(&shards, &wrong),
        Err(Invalid("token bytes differ from the reviewed text"))
    ));
    // Swapping the four- and eight-token shards fails before ledger admission.
    shards.swap(0, 1);
    assert!(matches!(
        check(&shards, vocab),
        Err(Invalid("tokenizer or sidecar mismatch"))
    ));
    shards.swap(0, 1);
    let mut misnamed = fixture.shards();
    misnamed[0].name = "wrong";
    assert!(matches!(check(&misnamed, vocab), Err(EvalError::Ledger(_))));
    let mut bad = fixture.shards();
    bad[0].text_lengths = &[2];
    assert!(matches!(check(&bad, vocab), Err(EvalError::Encode(_))));
    for ends in [&[1, 2, 3][..], &[1, 3, 3, 3], &[1, 2, 3, 4]] {
        shards[0].byte_ends = ends;
        assert!(check(&shards, vocab).is_err());
    }
}

#[test]
fn every_budget_maps_to_the_flat_stream_across_all_document_cuts() {
    fn check<const S: usize>(fixture: &Fixture, data: &Validation<'_>) {
        for seed in 0..16 {
            let sampler = fixture.sampler::<S>(seed, 0);
            let flat: Vec<_> = permutation(seed, 0, (IDS.len() / S) as u64)
                .expect("permutation")
                .into_iter()
                .flat_map(|w| (1..S).map(move |i| w as usize * S + i))
                .collect();
            for budget in 1..=flat.len() as u64 {
                let mut seen = 0;
                for q in 0..sampler.budget_windows(budget).expect("budget") {
                    let ids = sampler.window(q).expect("window");
                    let source = sampler.source_window(q).expect("source");
                    let quota = sampler.window_labels(q, budget).expect("quota");
                    let (targets, mask) = targets_and_mask(&ids, quota);
                    for (r, &active) in mask.iter().enumerate() {
                        if !active {
                            continue;
                        }
                        let p = flat[seen];
                        let (pos, family, bytes) =
                            target(&sampler, data, source, r).expect("target");
                        let doc = START.partition_point(|&a| a <= p) - 1;
                        assert_eq!((pos, targets[r]), (p as u64, IDS[p]));
                        assert_eq!(family, ["family-A", "family-B", "family-C"][doc]);
                        assert_eq!(bytes, [1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 2, 0][p]);
                        seen += 1;
                    }
                }
                assert_eq!(seen as u64, budget);
            }
        }
    }
    for layout in LAYOUTS {
        let fixture = Fixture::new(layout, 261, Split::Validation);
        let data = Validation {
            shards: &fixture.shards(),
            vocab: &fixture.vocab,
            policy: &policy(),
        };
        data.check(&fixture.sampler::<6>(0, 0), 261)
            .expect("admitted");
        check::<2>(&fixture, &data);
        check::<3>(&fixture, &data);
        check::<4>(&fixture, &data);
        check::<5>(&fixture, &data);
        check::<6>(&fixture, &data);
        check::<7>(&fixture, &data);
        check::<8>(&fixture, &data);
        check::<9>(&fixture, &data);
        check::<10>(&fixture, &data);
        check::<11>(&fixture, &data);
        check::<12>(&fixture, &data);
    }
}
