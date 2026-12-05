//! Facade parity for the QuaRot prefusion-norm items. A child of `facade_api_parity`, kept in its
//! own file because that file sits at the repository's line cap.

use lattice_inference::quant as facade;
use lattice_quant as extracted;
use std::marker::PhantomData;

fn same_type<T>(_: PhantomData<T>, _: PhantomData<T>) {}

fn same_function<F>(_: F, _: F) {}

#[test]
fn prefusion_types_are_the_same_type_at_both_paths() {
    same_type(
        PhantomData::<facade::quarot::prefusion::PrefusionNormKind>,
        PhantomData::<extracted::quarot::prefusion::PrefusionNormKind>,
    );
    same_type(
        PhantomData::<facade::quarot::prefusion::PrefusionNorms>,
        PhantomData::<extracted::quarot::prefusion::PrefusionNorms>,
    );
    same_type(
        PhantomData::<facade::quarot::PrefusionNormKind>,
        PhantomData::<extracted::quarot::PrefusionNormKind>,
    );
    same_type(
        PhantomData::<facade::quarot::PrefusionNorms>,
        PhantomData::<extracted::quarot::PrefusionNorms>,
    );
}

#[test]
fn prefusion_adapter_rotation_is_the_same_function_at_both_paths() {
    same_function(
        facade::quarot::lora::rotate_adapter_for_quarot_with_prefusion_norms,
        extracted::quarot::lora::rotate_adapter_for_quarot_with_prefusion_norms,
    );
}
