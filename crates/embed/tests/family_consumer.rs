//! A decoder consumer using the shared generation driver.
#![cfg(feature = "native")]

use lattice_arch::decoder::driver;
use lattice_inference::family::{DecoderModel, Qwen35CpuDecoder};
use lattice_inference::model::qwen35::test_support::tiny_zero_model;
use lattice_inference::{GenerateConfig, StopReason};

fn greedy(max_new_tokens: usize) -> GenerateConfig {
    let mut config = GenerateConfig::default();
    config.max_new_tokens = max_new_tokens;
    config.temperature = 0.0;
    config.stop_token_ids = vec![];
    config.enable_thinking = false;
    config
}

#[test]
fn a_consumer_drives_a_loaded_decoder_through_the_trait_object() {
    let expected = tiny_zero_model()
        .generate("abc", &greedy(4))
        .expect("the facade generates");
    let mut decoder: Box<dyn DecoderModel> = Box::new(Qwen35CpuDecoder::new(tiny_zero_model()));
    for _ in 0..2 {
        let request = decoder
            .admit("abc", greedy(4))
            .expect("the prompt is admitted");
        let text = decoder.text();
        let mut stream = text.stream();
        let mut session = decoder.session(&request).expect("the session opens");
        let mut full = String::new();
        let mut offsets = Vec::new();
        let never_cancel = || false;
        let result = driver::run_into(
            session.as_mut(),
            &request,
            false,
            &never_cancel,
            |_| {},
            |id, out| stream.push_into(id, out),
            &mut full,
            &mut offsets,
            |_, _| true,
            || {},
            String::new,
        )
        .expect("the driver runs the session");
        drop(session);
        full.push_str(&stream.finish());
        assert_eq!(result.generated_ids, expected.token_ids);
        assert_eq!(full, expected.text);
        assert_eq!(Some(result.stop_reason), expected.stop_reason);
        assert_eq!(result.stop_reason, StopReason::Length);
    }
}
