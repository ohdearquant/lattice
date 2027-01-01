"""FP32 E5 IR on the CPU plugin. One infer request per calling thread."""
import os
from importlib.metadata import version
from threading import local
from time import perf_counter_ns


def load(xml, intra, workers, executed):
    telemetry = version("openvino-telemetry")
    if os.environ.get("OPENVINO_TELEMETRY_OPTOUT") != "1" or telemetry != "2026.5.1":
        raise ValueError("expected openvino-telemetry 2026.5.1 with reporting disabled")
    release = version("openvino")
    if release != "2026.5.1":
        raise ValueError("expected OpenVINO 2026.5.1")
    import openvino as ov
    core = ov.Core()
    ir = core.read_model(str(xml), str(xml.with_suffix(".bin")))
    if {x.any_name for x in ir.inputs} != {"input_ids", "attention_mask", "token_type_ids"}:
        raise ValueError("unexpected E5 inputs")
    budget = intra * workers
    hint = "THROUGHPUT" if workers > 1 else "LATENCY"
    compiled = core.compile_model(ir, "CPU", {
        "INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": hint,
        "INFERENCE_NUM_THREADS": budget, "NUM_STREAMS": workers,
        "PERF_COUNT": executed is not None,
    })
    threads = compiled.get_property("INFERENCE_NUM_THREADS")
    streams = int(compiled.get_property("NUM_STREAMS"))
    if (compiled.get_property("INFERENCE_PRECISION_HINT") != ov.Type.f32
            or not 1 <= threads <= budget or not 1 <= streams <= workers):
        raise ValueError("unexpected OpenVINO precision or CPU allocation")
    (output,) = compiled.outputs
    tls = local()

    def run(feeds):
        if not hasattr(tls, "request"):
            tls.request = compiled.create_infer_request()
        request = tls.request
        start = perf_counter_ns()
        result = request.infer(feeds, share_inputs=True, share_outputs=True)
        interval = start, perf_counter_ns()
        if executed is not None:
            executed.update(p.exec_type for p in request.get_profiling_info()
                            if p.status == ov.ProfilingInfo.Status.EXECUTED and p.exec_type)
        # The shared result is pooled before this thread can reuse the request.
        return result[output], interval

    return run, {"version": release, "build": ov.get_version(), "device": "CPU",
                 "precision": "f32", "hint": hint, "streams": streams, "threads": threads,
                 "pinning": compiled.get_property("ENABLE_CPU_PINNING"),
                 "telemetry": telemetry, "telemetry_optout": True,
                 "profiling": executed is not None}
