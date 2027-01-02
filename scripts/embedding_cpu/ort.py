"""ONNX Runtime CPU EP. Only the hidden state is needed for E5 mean pooling."""


def load(model, threads):
    from time import perf_counter_ns

    import onnxruntime as ort

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("unexpected execution provider")
    names = [x.name for x in session.get_inputs()]
    if not {"input_ids", "attention_mask"} <= set(names) <= {"input_ids", "attention_mask", "token_type_ids"}:
        raise ValueError("unexpected E5 inputs")
    hidden, = [x.name for x in session.get_outputs() if len(x.shape) == 3]

    outputs = [hidden]

    def run(inputs):
        start = perf_counter_ns()
        result = session.run(outputs, inputs)
        interval = start, perf_counter_ns()
        return result[0], interval

    return run, {"version": ort.__version__, "provider": "CPUExecutionProvider", "inputs": names,
                 "graph": "all", "mode": "sequential", "intra": threads, "inter": 1}
