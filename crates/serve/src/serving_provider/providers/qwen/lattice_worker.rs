use crate::serve::lora::ResidencyLimits;
use crate::serve::metal_worker::{ContextWindowPolicy, StartupError};
use crate::serving_factory::ServingFactory;
use crate::serving_host::ServingHandle;
use crate::serving_provider::LatticeOpenOptions;
use crate::serving_provider::providers::qwen::vision::VisionRuntime;
use crate::serving_runtime_contract::WorkerMetadata;
use crate::serving_worker::AffineWorker;
use lattice_inference::forward::metal_qwen35::{MetalQwen35State, metal_chat_tokenizer};
use lattice_inference::model::qwen35_config::Qwen35Config;
use lattice_inference::tokenizer::bpe::BpeTokenizer;
use std::path::PathBuf;
use std::sync::Arc;

pub(super) fn open(
    model_dir: PathBuf,
    options: LatticeOpenOptions,
) -> Result<ServingHandle, String> {
    let tokenizer_path = options
        .tokenizer_dir
        .as_deref()
        .unwrap_or(&model_dir)
        .join("tokenizer.json");
    let tokenizer = BpeTokenizer::from_tokenizer_json(&tokenizer_path)
        .map_err(|e| format!("tokenizer load failed ({}): {e}", tokenizer_path.display()))?;
    let cfg = Qwen35Config::from_model_dir(&model_dir)
        .map_err(|e| format!("config.json load failed: {e}"))?;
    let tokenizer = Arc::new(metal_chat_tokenizer(
        tokenizer,
        &cfg,
        options.max_context,
        options.context_window,
    ));
    let context_window = tokenizer.max_seq_len();
    let tokenizer_for_worker = (*tokenizer).clone();
    let mut vision_runtime = VisionRuntime::from_model_config(model_dir.clone(), &cfg);
    if options.preload_vision {
        // Eager-load now, on this startup thread, before the Metal worker
        // thread spawns. Lazy stays the default (see the `--preload-vision`
        // help text); a failure here must not abort startup. Warn and fall
        // back to the normal lazy load on the first image request, exactly
        // as if this flag were absent.
        if let Err(err) = vision_runtime.preload() {
            eprintln!(
                "Warning: --preload-vision failed, falling back to lazy vision loading: {err}"
            );
        }
    }
    let (owner, client, _meta, _preparation) = AffineWorker::spawn_with_vision(
        ServingFactory::qwen_metal_with_history(
            move || {
                let mut cfg = cfg;
                // Requests here leave `enable_mtp` unset, so without the switch the head goes unused.
                if !lattice_model_io::env_switch_enabled("LATTICE_MTP") {
                    cfg.mtp_num_hidden_layers = 0;
                }
                let state = MetalQwen35State::from_q4_dir(
                    &model_dir,
                    &tokenizer_path,
                    &cfg,
                    context_window,
                )
                .map_err(|e| format!("Q4 model load failed: {e}"))?;
                Ok((
                    state,
                    tokenizer_for_worker,
                    WorkerMetadata {
                        format: "q4".to_string(),
                        model_max_context: context_window,
                        context_window_policy: ContextWindowPolicy::PromptAndMaxTokens,
                    },
                ))
            },
            vision_runtime,
            options.restore_empty_reasoning,
        ),
        options.max_pending,
        ResidencyLimits {
            max_adapters: options.max_resident_adapters,
            max_bytes: options.max_resident_adapter_bytes,
        },
    )
    .map_err(|error| match error {
        StartupError::Load(message) => message,
        // Keep the unified CLI's prior wording, distinct from the standalone
        // worker's generic `StartupError::ThreadExited` display text, for the
        // same condition: the worker exited before sending readiness.
        StartupError::ThreadExited => {
            "Metal worker thread exited before loading finished".to_string()
        }
        // The CLI parser rejects an out-of-range `--max-pending` before this
        // call, so this arm is unreachable through normal CLI startup. Keep
        // the display mapping for defense in depth.
        err @ StartupError::InvalidMaxPending { .. } => err.to_string(),
        err @ StartupError::InvalidResidencyLimits { .. } => err.to_string(),
    })?;
    // The explicit owner is not needed by this binary: every production
    // `MetalWorkerClient` retains an owner clone. The clone held by `client`
    // keeps the worker alive through the router's lifetime; on a normal
    // return, dropping the last client closes the queue before the last owner
    // performs its bounded join. As with the standalone server, that
    // guarantee does not reach this file's fatal `std::process::exit` calls:
    // process exit never runs destructors, so any owner clone still alive at
    // that point is dropped without performing the bounded join.
    drop(owner);
    eprintln!("[lattice serve] Q4 Metal context={context_window}");
    Ok(ServingHandle::affine_cli(client, tokenizer, context_window))
}
