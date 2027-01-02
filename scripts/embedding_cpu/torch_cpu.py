"""Transformers BERT, FP32 CPU inference without the unused classification pooler."""


def load(model, threads):
    from time import perf_counter_ns

    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    import transformers
    from transformers import BertModel

    version = str(torch.__version__)
    if version not in ("2.16.0", "2.16.0+cpu") or torch.version.cuda is not None:
        raise ValueError("expected a CPU-only PyTorch 2.16.0 wheel")
    bert, info = BertModel.from_pretrained(
        model, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        output_loading_info=True, add_pooling_layer=False, attn_implementation="sdpa")
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError("incomplete BERT checkpoint")
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in bert.parameters()):
        raise ValueError("expected FP32 CPU weights")
    bert.eval()

    @torch.inference_mode()
    def run(inputs, dense):
        start = perf_counter_ns()
        result = bert(**inputs, return_dict=False)
        interval = start, perf_counter_ns()
        states = result[0]
        mask = inputs["attention_mask"]
        if states.dtype != torch.float32 or states.shape != (*mask.shape, 384):
            raise ValueError("unexpected hidden state")
        if dense:
            pooled = states.mean(dim=1)
        else:
            total = states.masked_fill(~mask.bool().unsqueeze(-1), 0.0).sum(dim=1)
            pooled = total / mask.sum(dim=1, keepdim=True)
        return torch.nn.functional.normalize(pooled, p=2, dim=1).numpy(), interval

    return run, {"version": version, "transformers": transformers.__version__,
                 "attention": bert.config._attn_implementation, "dtype": "float32",
                 "intra": torch.get_num_threads(), "inter": torch.get_num_interop_threads()}
