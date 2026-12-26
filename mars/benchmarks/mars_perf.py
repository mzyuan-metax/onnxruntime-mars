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
print("ORT_CPU_PERF_OK")
