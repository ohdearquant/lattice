use super::*;
use crate::codec::{
    AlphaSource, apply_peft_sidecar, decode_peft_safetensors, encode_peft_safetensors,
    parse_peft_sidecar,
};
use crate::{LoraProjectionShape, LoraTargetGeometry};

const LEFT: &str = "feed.left.gate";
const RIGHT: &str = "feed.right.gate";
const A: &str = "net.blocks.0.feed.left.gate.lora_A.weight";
const B: &str = "net.blocks.0.feed.left.gate.lora_B.weight";

struct Table;

impl LoraTargetGeometry for Table {
    fn num_layers(&self) -> usize {
        2
    }

    fn projection_shape(&self, layer: usize, path: &str) -> Result<LoraProjectionShape, String> {
        // Deliberately accepts LEFT on any index. The codec must enforce the layer count.
        let (d_in, d_out) = match (layer, path) {
            (_, LEFT) | (0, RIGHT) => (3, 2),
            (1, "readout") => (2, 3),
            _ => return Err("unknown projection".into()),
        };
        Ok(LoraProjectionShape { d_in, d_out })
    }
}

fn layout() -> LoraLayout<'static> {
    LoraLayout {
        layers: "net.blocks",
        targets: &Table,
    }
}

fn layer() -> LoraLayer {
    LoraLayer {
        a: vec![1., 2., 3., 4., 5., 6.],
        b: vec![7., 8., 9., 10.],
        rank: 2,
        d_in: 3,
        d_out: 2,
    }
}

fn file(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    let views = tensors.iter().zip(&bytes).map(|(&(name, shape, _), data)| {
        (
            name,
            TensorView::new(Dtype::F32, shape.to_vec(), data).unwrap(),
        )
    });
    serialize(views, &None).unwrap()
}

fn rejected<T>(result: Result<T, LoraError>, needle: &str) {
    let Err(e) = result else {
        panic!("accepted {needle}")
    };
    assert!(e.message().contains(needle), "{e} must name {needle}");
}

#[test]
fn the_full_path_distinguishes_two_equal_shapes_with_the_same_leaf() {
    let left = layer();
    let mut right = layer();
    right.a[1] = -0.;
    right.b[3] = -3.;
    let head = LoraLayer {
        d_in: 2,
        d_out: 3,
        rank: 2,
        a: left.b.clone(),
        b: left.a.clone(),
    };
    let rows = [(0, RIGHT, &right), (1, "readout", &head), (0, LEFT, &left)];
    let bytes = layout()
        .encode(rows, HashMap::from([("alpha".into(), "4".into())]))
        .unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    assert_eq!(tensors.len(), 6);
    let mut decoded = layout().decode(&bytes).unwrap();
    assert_eq!(decoded.rank, 2);
    assert_eq!(decoded.alpha, 4.);
    assert_eq!(decoded.alpha_source, AlphaSource::Header);
    assert_eq!(decoded.target_modules, [LEFT, RIGHT, "readout"]);
    assert_eq!(
        decoded.peft_module_paths,
        [
            "net.blocks.0.feed.left.gate",
            "net.blocks.0.feed.right.gate",
            "net.blocks.1.readout"
        ]
    );
    assert!(!decoded.has_mlx_factors && decoded.skipped.is_empty());
    for (i, module, pair) in rows {
        let got = &decoded.layers[&(i, module.into())];
        assert_eq!(got.a, pair.a);
        assert_eq!(got.b, pair.b);
        for (side, shape, values) in [
            ('A', [2, pair.d_in], &pair.a),
            ('B', [pair.d_out, 2], &pair.b),
        ] {
            let key = format!("base_model.model.net.blocks.{i}.{module}.lora_{side}.weight");
            let view = tensors.tensor(&key).unwrap();
            assert_eq!(view.dtype(), Dtype::F32);
            assert_eq!(view.shape(), shape);
            let data: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(view.data(), data);
        }
    }
    let sidecar = parse_peft_sidecar(br#"{"r":2,"lora_alpha":4,"target_modules":["gate","readout"],"exclude_modules":["feed.right.gate"]}"#).unwrap();
    rejected(
        apply_peft_sidecar(&mut decoded, &sidecar),
        "net.blocks.0.feed.right.gate",
    );
    assert_eq!(decoded.alpha_source, AlphaSource::Header);
    let sidecar = parse_peft_sidecar(br#"{"r":2,"lora_alpha":4,"target_modules":["feed.left.gate","feed.right.gate","readout"]}"#).unwrap();
    apply_peft_sidecar(&mut decoded, &sidecar).unwrap();
    assert_eq!(decoded.alpha_source, AlphaSource::PeftSidecar);
}

#[test]
fn bare_and_wrapped_peft_and_mlx_normalize_both_factors() {
    let l = layer();
    for prefix in ["", "base_model.model."] {
        for mlx in [false, true] {
            for sa in ["", ".weight"] {
                for sb in ["", ".weight"] {
                    let stem = format!("{prefix}net.blocks.0.{LEFT}");
                    let (a, b) = if mlx { ("a", "b") } else { ("A", "B") };
                    let ka = format!("{stem}.lora_{a}{sa}");
                    let kb = format!("{stem}.lora_{b}{sb}");
                    let bytes = if mlx {
                        file(&[
                            (&ka, &[3, 2], &[1., 4., 2., 5., 3., 6.]),
                            (&kb, &[2, 2], &[7., 9., 8., 10.]),
                        ])
                    } else {
                        file(&[(&ka, &[2, 3], &l.a), (&kb, &[2, 2], &l.b)])
                    };
                    let got = layout().decode(&bytes).unwrap();
                    assert_eq!(got.has_mlx_factors, mlx);
                    assert_eq!(got.peft_module_paths.is_empty(), mlx);
                    assert_eq!(got.alpha_source, AlphaSource::RankDefault);
                    assert_eq!(got.alpha, 2.);
                    let pair = &got.layers[&(0, LEFT.into())];
                    assert_eq!((pair.rank, pair.d_in, pair.d_out), (2, 3, 2));
                    assert_eq!(pair.a, l.a);
                    assert_eq!(pair.b, l.b);
                }
            }
        }
    }
}

#[test]
fn new_paths_do_not_change_the_legacy_layout() {
    let l = layer();
    let old = encode_peft_safetensors([(1, "gate_proj", &l)], HashMap::new()).unwrap();
    let key = "base_model.model.model.layers.1.mlp.gate_proj.lora_A.weight";
    assert!(SafeTensors::deserialize(&old).unwrap().tensor(key).is_ok());
    assert!(
        decode_peft_safetensors(&old)
            .unwrap()
            .layers
            .contains_key(&(1, "gate_proj".into()))
    );
    rejected(layout().decode(&old), key);
    rejected(
        encode_peft_safetensors([(0, LEFT, &l)], HashMap::new()),
        LEFT,
    );
    let bytes = layout().encode([(0, LEFT, &l)], HashMap::new()).unwrap();
    rejected(
        decode_peft_safetensors(&bytes),
        &format!("base_model.model.{A}"),
    );
}

#[test]
fn a_bad_key_does_not_disappear_beside_a_complete_pair() {
    let l = layer();
    for index in ["+0", "00", "01", "-1", "2", "18446744073709551616"] {
        let a = format!("net.blocks.{index}.{LEFT}.lora_A");
        let b = format!("net.blocks.{index}.{LEFT}.lora_B");
        rejected(
            layout().decode(&file(&[(&a, &[2, 3], &l.a), (&b, &[2, 2], &l.b)])),
            &a,
        );
    }
    for bad in [
        "net.blocks.0.feed.left.gate.weight",
        "net.blocks.0.feed.left.gate.lora_C.weight",
        "net.blocks.0.feed.left.gate.lora_A.default.weight",
        "net.blocks.0.feed.left.gate.lora_A.weight.weight",
        "net.blocks.0..feed.left.gate.lora_A",
        "net.blocks.0.feed..left.gate.lora_A",
        "net.blocks.0.feed.left.gate..lora_A",
        "net.blocks.0.lora_A",
        "net.blocks.0.gate.lora_A",
        "net.blocks.1.feed.right.gate.lora_A",
        "net.blocks.2.feed.left.gate.lora_A",
        "net.blocks.00.feed.left.gate.lora_A",
        "net.blocks.+0.feed.left.gate.lora_A",
        "net.blocks.-1.feed.left.gate.lora_A",
        "net.blocks.18446744073709551616.feed.left.gate.lora_A",
        "net.blocks.x.feed.left.gate.lora_A",
        "net.blocksX.0.feed.left.gate.lora_A",
        "base_model.model.base_model.model.net.blocks.0.feed.left.gate.lora_A",
        "net.blocks.0.feed.left.gate.lora_A",
        "net.blocks.0.feed.left.gate.lora_B",
    ] {
        let (shape, data) = if bad.ends_with("_B") {
            ([2, 2], &l.b)
        } else {
            ([2, 3], &l.a)
        };
        let bytes = file(&[(A, &[2, 3], &l.a), (B, &[2, 2], &l.b), (bad, &shape, data)]);
        rejected(layout().decode(&bytes), bad);
    }
}

#[test]
fn a_pair_cannot_cross_paths_or_change_orientation_or_wrapper() {
    let l = layer();
    let a = (A, &[2, 3][..], l.a.as_slice());
    let b = (B, &[2, 2][..], l.b.as_slice());
    rejected(layout().decode(&file(&[a])), A);
    rejected(layout().decode(&file(&[b])), B);
    for other in [
        "net.blocks.0.feed.right.gate.lora_B",
        "net.blocks.1.feed.left.gate.lora_B",
    ] {
        rejected(layout().decode(&file(&[a, (other, b.1, b.2)])), A);
    }
    for other in [
        "net.blocks.0.feed.left.gate.lora_b",
        "base_model.model.net.blocks.0.feed.left.gate.lora_B",
    ] {
        let message = layout()
            .decode(&file(&[a, (other, b.1, b.2)]))
            .unwrap_err()
            .message();
        assert!(message.contains(A) && message.contains(other), "{message}");
    }
    let right = "net.blocks.0.feed.right.gate.lora_a";
    let mixed = file(&[
        a,
        b,
        (right, &[3, 2], a.2),
        ("net.blocks.0.feed.right.gate.lora_b", b.1, b.2),
    ]);
    rejected(layout().decode(&mixed), right);
    let rank_one = "net.blocks.0.feed.right.gate.lora_A";
    let mixed = file(&[
        a,
        b,
        (rank_one, &[1, 3], &l.a[..3]),
        ("net.blocks.0.feed.right.gate.lora_B", &[2, 1], &l.b[..2]),
    ]);
    rejected(layout().decode(&mixed), rank_one);
}

#[test]
fn shape_and_dtype_checks_name_the_offending_tensor() {
    let l = layer();
    let a = (A, &[2, 3][..], l.a.as_slice());
    let b = (B, &[2, 2][..], l.b.as_slice());
    for shape in [&[6][..], &[1, 2, 3], &[3, 2]] {
        rejected(layout().decode(&file(&[(A, shape, &l.a), b])), A);
    }
    rejected(layout().decode(&file(&[(A, &[0, 3], &[]), b])), A);
    rejected(layout().decode(&file(&[a, (B, &[3, 2], &l.a)])), B);
    rejected(layout().decode(&file(&[a, (B, &[2, 1], &l.b[..2])])), B);
    let mlx = "net.blocks.0.feed.left.gate.lora_a";
    rejected(layout().decode(&file(&[(mlx, &[2, 3], &l.a)])), mlx);
    let bad = TensorView::new(Dtype::I32, vec![2, 3], &[0; 24]).unwrap();
    rejected(layout().decode(&serialize([(A, bad)], &None).unwrap()), A);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut pair = layer();
        pair.a[4] = value;
        pair.b[2] = value;
        rejected(layout().decode(&file(&[(A, a.1, &pair.a), b])), A);
        rejected(layout().decode(&file(&[a, (B, b.1, &pair.b)])), B);
        let also_bad = layout()
            .decode(&file(&[(A, a.1, &pair.a), (B, &[2, 1], &l.b[..2])]))
            .unwrap_err();
        assert!(
            also_bad.message().contains(B),
            "check every shape before reading values"
        );
    }
}

#[test]
fn half_precision_is_expanded_and_checked_before_returning_a_pair() {
    for (dtype, one, inf) in [
        (Dtype::BF16, 0x3f80_u16, 0x7f80_u16),
        (Dtype::F16, 0x3c00, 0x7c00),
    ] {
        for bad in [false, true] {
            let a = one.to_le_bytes().repeat(6);
            let mut b = one.to_le_bytes().repeat(4);
            if bad {
                b[4..6].copy_from_slice(&inf.to_le_bytes());
            }
            let views = [
                (A, TensorView::new(dtype, vec![2, 3], &a).unwrap()),
                (B, TensorView::new(dtype, vec![2, 2], &b).unwrap()),
            ];
            let decoded = layout().decode(&serialize(views, &None).unwrap());
            if bad {
                rejected(decoded, B);
            } else {
                let adapter = decoded.unwrap();
                let pair = &adapter.layers[&(0, LEFT.into())];
                assert_eq!(pair.a, [1.; 6]);
                assert_eq!(pair.b, [1.; 4]);
            }
        }
    }
}

fn insert_key(bytes: &[u8], entry: &str) -> Vec<u8> {
    let end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut raw = vec![b'{'];
    raw.extend_from_slice(entry.as_bytes());
    raw.extend_from_slice(&bytes[9..end]);
    raw.resize(raw.len().next_multiple_of(8), b' ');
    let mut out = (raw.len() as u64).to_le_bytes().to_vec();
    out.extend(raw);
    out.extend_from_slice(&bytes[end..]);
    out
}

#[test]
fn duplicate_json_keys_and_bad_alpha_are_not_lost_in_a_map() {
    let l = layer();
    let bytes = file(&[(A, &[2, 3], &l.a), (B, &[2, 2], &l.b)]);
    for key in [A.to_owned(), A.replace("gate", r"g\u0061te")] {
        let entry = format!(r#""{key}":{{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}},"#);
        let bad = insert_key(&bytes, &entry);
        rejected(layout().decode(&bad), A);
    }
    for entry in [
        r#""__metadata__":{"alpha":"4","alpha":"5"},"#,
        r#""__metadata__":{"alpha":"NaN"},"#,
        r#""__metadata__":{"alpha":"x"},"#,
    ] {
        rejected(layout().decode(&insert_key(&bytes, entry)), "alpha");
    }
    assert!(
        layout()
            .decode(&insert_key(
                &bytes,
                r#""__metadata__":{},"__metadata__":{},"#
            ))
            .is_err()
    );
    rejected(layout().decode(&file(&[])), "no LoRA");
    rejected(layout().decode(b"invalid"), "safetensors");
}

#[test]
fn writer_refuses_placeholders_invalid_values_and_shapes() {
    let valid = layer();
    let left_a = format!("base_model.model.{A}");
    let left_b = format!("base_model.model.{B}");
    for side in [true, false] {
        let target = if side { &left_a } else { &left_b };
        for delta in [-1, 0, 1, 2] {
            let mut l = layer();
            let data = if side { &mut l.a } else { &mut l.b };
            match delta {
                -1 => {
                    data.pop();
                }
                0 => data.clear(),
                1 => data.push(1.),
                _ => data[0] = f32::NAN,
            }
            rejected(layout().encode([(0, LEFT, &l)], HashMap::new()), target);
        }
        let mut l = layer();
        if side {
            l.d_in = 1;
            l.a.truncate(2);
        } else {
            l.d_out = 1;
            l.b.truncate(2);
        }
        rejected(layout().encode([(0, LEFT, &l)], HashMap::new()), target);
    }
    let mut l = layer();
    l.rank = 0;
    l.a.clear();
    l.b.clear();
    rejected(layout().encode([(0, LEFT, &l)], HashMap::new()), &left_a);
    let mut l = layer();
    l.rank = usize::MAX;
    rejected(layout().encode([(0, LEFT, &l)], HashMap::new()), &left_a);
    let rank_one = LoraLayer {
        d_in: 3,
        d_out: 2,
        rank: 1,
        a: vec![0.; 3],
        b: vec![0.; 2],
    };
    rejected(
        layout().encode([(0, LEFT, &valid), (0, RIGHT, &rank_one)], HashMap::new()),
        "net.blocks.0.feed.right.gate.lora_A.weight",
    );
    rejected(
        layout().encode([(0, LEFT, &valid), (0, LEFT, &valid)], HashMap::new()),
        &left_a,
    );
    rejected(layout().encode([], HashMap::new()), "no LoRA");
    for (i, path) in [
        (1, RIGHT),
        (2, LEFT),
        (0, "gate"),
        (0, ""),
        (0, "feed..left.gate"),
    ] {
        let name = format!("base_model.model.net.blocks.{i}.{path}.lora_A.weight");
        rejected(layout().encode([(i, path, &valid)], HashMap::new()), &name);
    }
    for layers in ["", "net..blocks", "base_model.model.net.blocks"] {
        let bad = LoraLayout { layers, ..layout() };
        let name = format!("base_model.model.{layers}.0.{LEFT}.lora_A.weight");
        rejected(bad.encode([(0, LEFT, &valid)], HashMap::new()), &name);
    }
    for alpha in ["Inf", "NaN", "not a number"] {
        let metadata = HashMap::from([("alpha".to_owned(), alpha.to_owned())]);
        rejected(layout().encode([(0, LEFT, &valid)], metadata), "alpha");
    }
}

#[test]
fn all_headers_are_checked_before_any_factor_buffer() {
    use super::super::FACTOR_BUFFERS;
    let l = layer();
    let a = (A, &[2, 3][..], l.a.as_slice());
    let b = (B, &[2, 2][..], l.b.as_slice());
    let valid = file(&[a, b]);
    let mlx = file(&[
        ("net.blocks.0.feed.left.gate.lora_a", &[3, 2], &l.a),
        ("net.blocks.0.feed.left.gate.lora_b", &[2, 2], &l.b),
    ]);
    for bytes in [&valid, &mlx] {
        FACTOR_BUFFERS.set(0);
        layout().decode(bytes).unwrap();
        assert_eq!(FACTOR_BUFFERS.get(), 2);
    }
    let right = "net.blocks.0.feed.right.gate.lora_A";
    let bad = [
        file(&[a, b, ("net.blocks.1.unknown.lora_A", a.1, a.2)]),
        file(&[a, b, (right, &[3, 2], a.2)]),
        file(&[a, b, (right, &[2, 2], b.2)]),
        file(&[a, b, (right, a.1, a.2)]),
        file(&[a, b, ("net.blocks.0.feed.left.gate.lora_A", a.1, a.2)]),
        file(&[
            a,
            b,
            (
                "base_model.model.net.blocks.0.feed.right.gate.lora_A",
                a.1,
                a.2,
            ),
        ]),
        file(&[a, b, ("net.blocks.0.feed.right.gate.lora_a", &[3, 2], a.2)]),
        insert_key(&valid, r#""__metadata__":{"alpha":"NaN"},"#),
    ];
    for bytes in bad {
        FACTOR_BUFFERS.set(0);
        assert!(layout().decode(&bytes).is_err());
        assert_eq!(FACTOR_BUFFERS.get(), 0);
    }
}

#[test]
fn transposed_half_factors_keep_the_original_coordinates() {
    let a = "net.blocks.0.feed.left.gate.lora_a";
    let b = "net.blocks.0.feed.left.gate.lora_b";
    let words = [
        (
            Dtype::F16,
            [0x3c00u16, 0x4400, 0x4000, 0x4500, 0x4200, 0x4600],
            0x7c00u16,
        ),
        (
            Dtype::BF16,
            [0x3f80, 0x4080, 0x4000, 0x40a0, 0x4040, 0x40c0],
            0x7f80,
        ),
    ];
    for (dtype, mut data, inf) in words {
        for invalid in [false, true] {
            if invalid {
                data[3] = inf;
            }
            let bytes: Vec<u8> = data.into_iter().flat_map(u16::to_le_bytes).collect();
            let file = serialize(
                [
                    (a, TensorView::new(dtype, vec![3, 2], &bytes).unwrap()),
                    (b, TensorView::new(dtype, vec![2, 2], &bytes[..8]).unwrap()),
                ],
                &None,
            )
            .unwrap();
            let decoded = layout().decode(&file);
            if invalid {
                let error = decoded.unwrap_err().message();
                assert!(error.contains(a) && error.contains("index 3:"), "{error}");
            } else {
                let decoded = decoded.unwrap();
                let pair = &decoded.layers[&(0, LEFT.to_owned())];
                assert_eq!(pair.a, [1., 2., 3., 4., 5., 6.]);
                assert_eq!(pair.b, [1., 2., 4., 5.]);
            }
        }
    }
}

#[test]
fn oversized_shapes_are_rejected_from_metadata_alone() {
    struct Declared([usize; 2]);
    impl View for Declared {
        fn dtype(&self) -> Dtype {
            Dtype::F16
        }
        fn shape(&self) -> &[usize] {
            &self.0
        }
        fn data_len(&self) -> usize {
            2 * self.0[0] * self.0[1]
        }
        fn data(&self) -> Cow<'_, [u8]> {
            panic!("attempted to read an oversized factor")
        }
    }
    let max = MAX_ADAPTER_FILE_BYTES.min(isize::MAX as u64) as usize;
    let rank = max / 12 + 1;
    rejected(
        layout().plan([(A, Declared([rank, 3]))]),
        "expanded factors",
    );
    let rank = max / 20 + 1;
    let result = layout().plan([(A, Declared([rank, 3])), (B, Declared([2, rank]))]);
    rejected(result, B);
    check_size(MAX_ADAPTER_FILE_BYTES).unwrap();
    rejected(check_size(MAX_ADAPTER_FILE_BYTES + 1), "file size");
}

#[test]
fn empty_mlx_and_peft_matrices_keep_the_old_zero_rank_contract() {
    for (a, b, sa, sb) in [("A", "B", [0, 3], [2, 0]), ("a", "b", [3, 0], [0, 2])] {
        let a = format!("model.layers.0.self_attn.q_proj.lora_{a}.weight");
        let b = format!("model.layers.0.self_attn.q_proj.lora_{b}.weight");
        let bytes = file(&[(&a, &sa, &[]), (&b, &sb, &[])]);
        let old = decode_peft_safetensors(&bytes).unwrap();
        let layer = &old.layers[&(0, "q_proj".to_owned())];
        assert_eq!((layer.rank, layer.d_in, layer.d_out), (0, 3, 2));
        assert!(layer.a.is_empty() && layer.b.is_empty());
    }
}

#[test]
fn wrapper_errors_identify_the_first_mismatch_in_header_order() {
    let l = layer();
    let bytes = file(&[(A, &[2, 3], &l.a), (B, &[2, 2], &l.b)]);
    let header = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let key = "base_model.model.net.blocks.1.feed.left.gate.lora_A.weight";
    let old = std::str::from_utf8(&bytes[8..8 + header])
        .unwrap()
        .trim_end();
    let json = format!(
        r#"{},"{key}":{{"dtype":"F32","shape":[2,3],"data_offsets":[40,64]}}}}"#,
        old.strip_suffix('}').unwrap()
    );
    let mut mixed = (json.len() as u64).to_le_bytes().to_vec();
    mixed.extend_from_slice(json.as_bytes());
    mixed.extend_from_slice(&bytes[8 + header..]);
    mixed.extend_from_slice(&[0; 24]);
    let error = layout().decode(&mixed).unwrap_err().message();
    assert!(
        error.contains(&format!("tensor '{key}'")) && error.contains(A),
        "{error}"
    );
}
