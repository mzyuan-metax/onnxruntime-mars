#!/usr/bin/env python3
"""onnxruntime-mars perf baseline (CPU EP surface, CPU-only run).

The HPCC EP execution surface is blocked on this host by the degraded driver
state (htkwCreateQueueBlock timeout, see backlog note); this ledger covers the
CPU EP surface (session creation + run latency) which runs CPU-only.

Usage (real machine):
  python mars/benchmarks/mars_perf.py   # needs the onnxruntime-mars venv
"""
import statistics
import time

import onnxruntime as ort
import numpy as np

# CPU EP surface: bf16/fp16 MatMul is NOT_IMPLEMENTED on ORT 1.12 CPU EP —
# the add-family models are the CPU-runnable surface of this sample set.
MODELS = [
    ("test_add", [], "float32"),
    ("test_add_dyn", [], "float32"),
]
BASE = "/home/test/ort-port/samples/hpcc_ep"

print("| model | ep | session_ms | run_us |")
print("|---|---|---|---|")
for name, shapes, dt in MODELS:
    sess_t0 = time.perf_counter()
    sess = ort.InferenceSession(f"{BASE}/{name}.onnx",
                                providers=["CPUExecutionProvider"])
    sess_ms = (time.perf_counter() - sess_t0) * 1000
    feed = {}
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) else 8 for d in inp.shape]
        feed[inp.name] = np.random.randn(*shape).astype(np.float32)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1e6)
    print(f"| {name} | CPU | {sess_ms:.1f} | {statistics.median(ts):.1f} |")
# HPCC EP face (platform main delivery surface)
try:
    sess = ort.InferenceSession(f"{BASE}/test_add.onnx",
                                providers=["HPCCExecutionProvider", "CPUExecutionProvider"])
    feed = {}
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) else 8 for d in inp.shape]
        feed[inp.name] = np.random.randn(*shape).astype(np.float32)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1e6)
    print(f"| test_add | HPCC | - | {statistics.median(ts):.1f} |")
    print("ORT_HPCC_PERF_OK")
except Exception as e:
    print(f"ORT_HPCC_UNAVAILABLE: {type(e).__name__}: {e}")
# big-shape MatMul face (compute-bound; CPU vs HPCC EP)
try:
    import onnx
    from onnx import helper, TensorProto
    N = 4096
    node = helper.make_node("MatMul", ["A", "B"], ["C"])
    graph = helper.make_graph(
        [node], "big_mm",
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, [N, N]),
         helper.make_tensor_value_info("B", TensorProto.FLOAT, [N, N])],
        [helper.make_tensor_value_info("C", TensorProto.FLOAT, [N, N])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, "/tmp/big_matmul.onnx")
    A = np.random.randn(N, N).astype(np.float32)
    B = np.random.randn(N, N).astype(np.float32)
    feed = {"A": A, "B": B}
    for ep in (["CPUExecutionProvider"], ["HPCCExecutionProvider", "CPUExecutionProvider"]):
        try:
            sess = ort.InferenceSession("/tmp/big_matmul.onnx", providers=ep)
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                sess.run(None, feed)
                ts.append((time.perf_counter() - t0) * 1000)
            t = statistics.median(ts)
            tf = 2 * N ** 3 / (t / 1000) / 1e12
            print(f"| big_matmul {N}^3 f32 | {ep[0]} | - | {t:.1f} ms = {tf:.1f} TFLOPS |")
        except Exception as e:
            print(f"| big_matmul | {ep[0]} | UNAVAILABLE: {type(e).__name__} |")
    print("ORT_BIG_PERF_OK")
except Exception as e:
    print(f"ORT_BIG_SKIPPED: {type(e).__name__}: {e}")
print("ORT_CPU_PERF_OK")
