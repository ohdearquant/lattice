#[test]
fn bert_model_declares_weights_before_safetensors() {
    fn weights_first(fields: &str) -> bool {
        fields
            .lines()
            .filter_map(|line| line.trim().split_once(':'))
            .map(|(name, _)| name)
            .filter(|name| matches!(*name, "weights" | "_safetensors"))
            .eq(["weights", "_safetensors"])
    }

    let (_, model) = include_str!("../bert.rs")
        .split_once("\npub struct BertModel {")
        .expect("BertModel declaration");
    let (fields, _) = model.split_once("\n}").expect("end of BertModel");
    assert!(weights_first(fields));

    let reversed = fields.lines().rev().collect::<Vec<_>>().join("\n");
    assert!(!weights_first(&reversed));
}
