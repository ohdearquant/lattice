use super::*;

#[test]
fn forward_buffers_reuse_the_widest_projection() {
    let layout = |b: &ForwardBuffers| {
        [&b.hidden, &b.residual, &b.projected, &b.scattered].map(|v| (v.len(), v.as_ptr()))
    };
    for (hidden, inter, projected, scattered) in [
        (1024, 3072, 6144, 6144),
        (33, 2048, 4096, 4096),
        (33, 15, 4096, 4096),
        (8193, 15, 8193, 4096),
        (4, 0, 4096, 4096),
    ] {
        let cfg = QwenConfig {
            hidden_size: hidden,
            intermediate_size: inter,
            ..QwenConfig::qwen3_embedding_0_6b()
        };
        let mut buffers = ForwardBuffers::default();
        for n in [1, 3] {
            buffers.ensure_capacity(n, n, &cfg);
            let warm = layout(&buffers);
            assert_eq!(
                warm.map(|v| v.0),
                [hidden, hidden, projected, scattered].map(|w| w * n)
            );
            buffers.ensure_capacity(n, n, &cfg);
            buffers.ensure_capacity(1, 1, &cfg);
            assert_eq!(layout(&buffers), warm);
        }
    }
}
