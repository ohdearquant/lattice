"""Local Hugging Face tokenizer and shared E5 input/output boundaries."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib
import json
import os
import sys
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns


def run(engine, model, role, threads, snapshot, workers, pool, profile):
    opening = perf_counter_ns()
    from records import covered
    import numpy as np
    import tokenizers
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    pad = tokenizer.token_to_id("<pad>")
    if pad is None:
        raise ValueError("missing pad token")
    executed = set() if engine == "openvino" and profile else None
    if engine == "openvino":
        import openvino_cpu
        infer, details = openvino_cpu.load(model, threads, workers, executed)
    else:
        worker = {"ort": "ort", "torch": "torch_cpu"}[engine]
        infer, details = importlib.import_module(worker).load(model, threads)
    if engine == "torch":
        import torch
    if pool:
        if engine != "openvino" and (details["intra"] != 1 or details["inter"] != 1):
            raise ValueError("split requires single-thread calls")
        barrier = Barrier(workers, timeout=60)

        def ready(_):
            barrier.wait()
            if engine == "torch" and torch.get_num_threads() != 1:
                raise ValueError("unexpected PyTorch intra-op thread count")

        list(pool.map(ready, range(workers)))
    details.update(workers=workers, numpy=np.__version__, tokenizers=tokenizers.__version__)
    print(f"open_ns={perf_counter_ns() - opening}", file=sys.stderr)
    print("settings", json.dumps(details), file=sys.stderr)

    def tokenize(texts):
        return [x.ids for x in tokenizer.encode_batch([role + ": " + text for text in texts])]

    def prepare(rows):
        length = len(rows[0])
        dense = all(len(row) == length for row in rows)
        if dense:
            ids = np.asarray(rows, dtype=np.int64)
            mask = np.ones_like(ids)
        else:
            ids = np.full((len(rows), max(map(len, rows))), pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, row in enumerate(rows):
                ids[i, :len(row)] = row
                mask[i, :len(row)] = 1
        arrays = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        if engine == "ort":
            arrays = {name: arrays[name] for name in details["inputs"]}
        elif engine == "torch":
            arrays = {name: torch.from_numpy(a) for name, a in arrays.items()}
        return arrays, dense

    def forward(prepared):
        batch, dense = prepared
        if engine == "torch":
            return infer(batch, dense)
        states, interval = infer(batch)
        mask = batch["attention_mask"]
        if states.dtype != np.float32 or states.shape != (*mask.shape, 384):
            raise ValueError("unexpected hidden state")
        if dense:
            pooled = states.mean(axis=1)
        else:
            total = np.sum(states, axis=1, where=mask[:, :, None] != 0)
            pooled = total / mask.sum(axis=1, dtype=np.float32)[:, None]
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True), interval

    for header in sys.stdin:
        mode, size, warm, kept = header.split()
        raw, ids = [], []
        for _ in range(int(size)):
            text, values = next(sys.stdin).rstrip("\n").split("\t")
            raw.append(text)
            ids.append(list(map(int, values.split())))
        serial = mode.endswith(("-serial", "-split-each"))
        if ("-split" in mode) != bool(pool) or len(ids) < workers:
            raise ValueError("invalid strategy")
        text_mode = mode.startswith("text")
        parts = []
        for i in range(workers):
            lo = i * len(ids) // workers
            hi = (i + 1) * len(ids) // workers
            groups = [[x] for x in raw[lo:hi]] if serial else [raw[lo:hi]]
            expected = [[x] for x in ids[lo:hi]] if serial else [ids[lo:hi]]
            if [tokenize(group) for group in groups] != expected:
                raise ValueError("token mismatch")
            parts.append([(group, prepare(rows)) for group, rows in zip(groups, expected, strict=True)])

        def compute(part):
            return [forward(prepare(tokenize(group)) if text_mode else batch) for group, batch in part]

        def invoke():
            if not serial and not pool:
                group, batch = parts[0][0]
                vector, interval = forward(prepare(tokenize(group)) if text_mode else batch)
                return vector, [interval]
            work = pool.map(compute, parts) if pool else map(compute, parts)
            pieces = [item for chunk in work for item in chunk]
            return np.concatenate([v for v, _ in pieces]), [span for _, span in pieces]

        vectors, _ = invoke()
        for _ in range(int(warm)):
            invoke()
        times, inner = [], []
        for _ in range(int(kept)):
            start = perf_counter_ns()
            result, intervals = invoke()
            times.append(perf_counter_ns() - start)
            inner.append(covered(intervals))
            vectors = result
        print(*times)
        print(*inner)
        for row in vectors:
            print(*row.tolist())
    if executed is not None:
        print("executed", json.dumps(sorted(executed)), file=sys.stderr)


if __name__ == "__main__":
    if not os.environ.get("LATTICE_BENCH_LOCK_STATUS"):
        raise SystemExit("launch via bench_embedding_cpu.py")
    engine, model, role, threads, snapshot, width, phase = sys.argv[1:]
    count = int(width)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        with ThreadPoolExecutor(max_workers=count) if count > 1 else nullcontext() as pool:
            run(engine, Path(model), role, int(threads), Path(snapshot), count, pool, phase == "validate")
    except ModuleNotFoundError as error:
        print("not installed:", error.name, file=sys.stderr)
        raise SystemExit(77) from error
