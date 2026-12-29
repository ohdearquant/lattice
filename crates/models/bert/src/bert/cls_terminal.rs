use super::*;

const CONFIG: [u8; 32] = [
    0x09, 0x4f, 0x8e, 0x89, 0x1b, 0x93, 0x2f, 0x20, 0x00, 0xc9, 0x2c, 0xfc, 0x66, 0x3b, 0xac, 0x4c,
    0x62, 0x06, 0x9f, 0x5d, 0x8a, 0xf5, 0xb5, 0x27, 0x8c, 0x43, 0x06, 0xae, 0xf3, 0x08, 0x47, 0x50,
];
const VOCAB: [u8; 32] = [
    0x07, 0xec, 0xed, 0x37, 0x5c, 0xec, 0x14, 0x4d, 0x27, 0xc9, 0x00, 0x24, 0x1f, 0x3e, 0x33, 0x94,
    0x78, 0xde, 0xc9, 0x58, 0xf9, 0x2f, 0xdd, 0xbc, 0x55, 0x1f, 0x29, 0x5c, 0x99, 0x20, 0x38, 0xa3,
];
const WEIGHTS: [u8; 32] = [
    0x3c, 0x9f, 0x31, 0x66, 0x54, 0x47, 0xc8, 0x91, 0x15, 0x17, 0x62, 0x07, 0x62, 0x20, 0x0d, 0x22,
    0x45, 0xa2, 0x51, 0x8d, 0x6e, 0x72, 0x08, 0xac, 0xc7, 0x8c, 0xd9, 0xdb, 0x31, 0x7e, 0x21, 0xad,
];

pub(super) fn identified(model: &BertModel) -> bool {
    let Some(report) = model.load_report() else {
        return false;
    };
    let [(c, config), (v, vocab)] = report.tokenizer() else {
        return false;
    };
    let b = &model.config;
    c == "read.0/config.json"
        && v == "read.1/vocab.txt"
        && config.digest() == CONFIG
        && report.config().digest() == config.digest()
        && vocab.digest() == VOCAB
        && report.tokenizer_format() == "wordpiece-vocab-txt"
        && report.weights().content_digest() == Some(WEIGHTS)
        && b.hidden_size == 384
        && b.intermediate_size == 1536
        && b.num_hidden_layers == 12
        && b.num_attention_heads == 12
        && b.vocab_size == 30522
        && b.type_vocab_size == 2
        && b.position_offset == 0
        && b.max_positions() == 512
        && model.tokenizer.max_seq_len() == 512
}

pub(super) fn admitted(inputs: &[TokenizedInput], cu: &[usize]) -> bool {
    inputs.len() > OWNED_PROJECTION_MAX_ROWS
        && cu.len() == inputs.len() + 1
        && cu[0] == 0
        && cu[inputs.len()] > inputs.len()
        && inputs.iter().zip(cu.windows(2)).all(|(input, p)| {
            let l = input.real_length;
            (1..=512).contains(&l)
                && l <= input.pre_truncation_len
                && p[1].checked_sub(p[0]) == Some(l)
                && l <= input.input_ids.len()
                && input.input_ids[0] == 101
                && l <= input.token_type_ids.len()
                && input.token_type_ids[..l].iter().all(|&id| id == 0)
                && l <= input.attention_mask.len()
                && input.attention_mask[..l].iter().all(|&mask| mask == 1)
        })
}

pub(super) struct Compact(());
pub(super) struct ClsRows(pub(super) Vec<f32>);
impl PackedPass for Compact {
    type Output = ClsRows;

    fn hook(&self) -> &dyn LoraHook {
        &NoopLoraHook
    }
    fn compact(&self) -> bool {
        true
    }
    fn finish(self, hidden: Vec<f32>) -> ClsRows {
        ClsRows(hidden)
    }
}

pub(super) fn select(
    pooling: BertPooling,
    inputs: &[TokenizedInput],
    cu: &[usize],
    matches_checkpoint: impl FnOnce() -> bool,
) -> Option<Compact> {
    // Other backends may send a retained row through a different reduction kernel.
    (cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && pooling == BertPooling::CLS
        && admitted(inputs, cu)
        && matches_checkpoint())
    .then_some(Compact(()))
}

pub(super) fn gather(hidden: &mut Vec<f32>, cu: &[usize], width: usize) {
    // Positive lengths put every future source strictly beyond this destination.
    let count = cu.len() - 1;
    assert_eq!(hidden.len(), cu[count] * width);
    for (row, &source) in cu[..count].iter().enumerate() {
        #[cfg(test)]
        cls_terminal_tests::observe(|t| t.picks.push(source));
        if source != row {
            hidden.copy_within(source * width..(source + 1) * width, row * width);
        }
    }
    hidden.truncate(count * width);
}
