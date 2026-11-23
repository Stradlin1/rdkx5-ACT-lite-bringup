"""Bench an existing fixed-shape ACT transformer_head.onnx on the ACTUAL RDK X5.

Does not claim BPU integration or return end-to-end latency. Requires
onnxruntime installed on the board and the real trained/exported head ONNX.
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np


def benchmark(path: str, threads: int = 4, warmup: int = 30, loops: int = 300) -> dict:
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    feeds = {}
    for inp in session.get_inputs():
        shape = []
        for d in inp.shape:
            if not isinstance(d, int) or d <= 0:
                raise ValueError(f"Dynamic input {inp.name} shape {inp.shape}; export fixed dimensions first")
            shape.append(d)
        if inp.type != "tensor(float)":
            raise ValueError(f"Input {inp.name} type {inp.type}; this benchmark expects float32")
        feeds[inp.name] = rng.normal(size=shape).astype(np.float32)
    for _ in range(warmup):
        session.run(None, feeds)
    durations = []
    for _ in range(loops):
        start = time.perf_counter_ns()
        session.run(None, feeds)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    arr = np.array(durations)
    return {"model": path, "threads": threads, "loops": loops,
            "input_shapes": {k: list(v.shape) for k, v in feeds.items()},
            "mean_ms": float(np.mean(arr)), "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)), "p99_ms": float(np.percentile(arr, 99)),
            "note": "CPU model-only measurements (random inputs); not full camera-to-motor latency"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--loops", type=int, default=300)
    a = p.parse_args(argv)
    print(json.dumps(benchmark(a.model, a.threads, a.warmup, a.loops), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
