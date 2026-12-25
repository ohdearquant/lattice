//! A downstream user of the CPU weight types.
//!
//! It constructs, takes apart and matches them the way another crate can today, with no wildcard
//! arm and no `..`. A new variant, a changed payload, a new field or a non-exhaustive marker stops
//! this file compiling, which is the breaking change it is here to report.

use lattice_compute::attention::gdn::GatedDeltaNetWeights;
use lattice_compute::forward::cpu::weight_matrix::{CpuWeightStore, WeightMatrix};

fn take(matrix: WeightMatrix) -> (Vec<f32>, Vec<u16>) {
    match matrix {
        WeightMatrix::F32(values) => (values, Vec::new()),
        WeightMatrix::Bf16(bits) => (Vec::new(), bits),
    }
}

fn store_name(store: CpuWeightStore) -> &'static str {
    match store {
        CpuWeightStore::F32 => "f32",
        CpuWeightStore::Bf16 => "bf16",
    }
}

#[test]
fn both_weight_enums_construct_and_match_without_a_wildcard() {
    let f = WeightMatrix::F32(vec![1.0f32, -2.0]);
    let b = WeightMatrix::Bf16(vec![0x3f80u16, 0xc000]);
    assert_eq!(f.to_f32(), b.to_f32());
    assert_eq!(take(f), (vec![1.0, -2.0], Vec::new()));
    assert_eq!(take(b), (Vec::new(), vec![0x3f80, 0xc000]));
    for store in [CpuWeightStore::F32, CpuWeightStore::Bf16] {
        assert_eq!(store_name(store), store.as_str());
    }
}

#[test]
fn the_linear_layer_block_builds_and_comes_apart_field_by_field() {
    let block = GatedDeltaNetWeights {
        in_proj_qkv: vec![1.0f32; 6].into(),
        in_proj_qkv_rows: 3,
        in_proj_qkv_cols: 2,
        in_proj_z: WeightMatrix::Bf16(vec![0x3f80; 2]),
        in_proj_z_rows: 1,
        in_proj_z_cols: 2,
        in_proj_b: vec![2.0; 2],
        in_proj_b_rows: 1,
        in_proj_b_cols: 2,
        in_proj_a: vec![3.0; 2],
        in_proj_a_rows: 1,
        in_proj_a_cols: 2,
        a_log: vec![4.0],
        dt_bias: vec![5.0],
        conv1d_weight: vec![6.0; 12],
        conv_dim: 3,
        kernel_size: 4,
        norm_weight: vec![7.0],
        out_proj: vec![8.0f32; 2].into(),
        out_proj_rows: 2,
        out_proj_cols: 1,
    };
    let GatedDeltaNetWeights {
        in_proj_qkv,
        in_proj_qkv_rows,
        in_proj_qkv_cols,
        in_proj_z,
        in_proj_z_rows,
        in_proj_z_cols,
        in_proj_b,
        in_proj_b_rows,
        in_proj_b_cols,
        in_proj_a,
        in_proj_a_rows,
        in_proj_a_cols,
        a_log,
        dt_bias,
        conv1d_weight,
        conv_dim,
        kernel_size,
        norm_weight,
        out_proj,
        out_proj_rows,
        out_proj_cols,
    } = block;
    assert_eq!(in_proj_qkv.len(), in_proj_qkv_rows * in_proj_qkv_cols);
    assert_eq!(in_proj_z.len(), in_proj_z_rows * in_proj_z_cols);
    assert_eq!(in_proj_b.len(), in_proj_b_rows * in_proj_b_cols);
    assert_eq!(in_proj_a.len(), in_proj_a_rows * in_proj_a_cols);
    assert_eq!(out_proj.len(), out_proj_rows * out_proj_cols);
    assert_eq!(conv1d_weight.len(), conv_dim * kernel_size);
    assert_eq!(
        (a_log, dt_bias, norm_weight),
        (vec![4.0], vec![5.0], vec![7.0])
    );
}

/// The training accessors lend f32 slices and the owned linear block.
#[cfg(feature = "train-backward")]
#[test]
#[allow(clippy::type_complexity)] // the spelled-out signature is what this test pins
fn the_training_accessors_keep_their_signatures() {
    use lattice_model_qwen35::model::qwen35::Qwen35Model;

    let _: for<'a> fn(
        &'a Qwen35Model,
        usize,
    ) -> Option<(
        &'a GatedDeltaNetWeights,
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
    )> = Qwen35Model::gdn_layer_weights;
    let _: for<'a> fn(
        &'a Qwen35Model,
        usize,
    ) -> Option<(
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
        &'a [f32],
    )> = Qwen35Model::gqa_layer_weights;
}
