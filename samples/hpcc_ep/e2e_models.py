#!/usr/bin/env python3
"""E2E validation: run CNN/transformer ONNX models from /mnt/data1/models-cnn
on CPU EP vs HPCC EP, compare numerics, measure HPCC throughput.

Usage: e2e_models.py [model.onnx ...]   (default: a representative subset)
"""
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort

MODEL_DIR = "/mnt/data1/models-cnn"
DEFAULT_MODELS = [
    "se_resnet50_224x224.onnx",
    "vgg16_224x224.onnx",
    "yolov5s_sim_dy_640x640.onnx",
    "yolov5m_dy_640x640.onnx",
    "yolox_s_dy_640x640.onnx",
    "unet_640x959.onnx",
    "bert/bert_squad_v1.onnx",
]

# fallback shapes for dynamic axes, per model basename
DYNAMIC_FALLBACK = {
    "yolov5s_sim_dy_640x640.onnx": (1, 3, 640, 640),
    "yolov5m_dy_640x640.onnx": (1, 3, 640, 640),
    "yolox_s_dy_640x640.onnx": (1, 3, 640, 640),
    "unet_640x959.onnx": (1, 3, 640, 959),
    "bert_squad_v1.onnx": (1, 128),
    "bert_large_384.onnx": (1, 384),
}


def resolve_shape(vi, model_name):
    # ORT 1.12 python NodeArg: .shape is a list of int (static) or str (dynamic).
    shape = [d if isinstance(d, int) else None for d in vi.shape]
    if any(s is None for s in shape):
        fb = DYNAMIC_FALLBACK.get(model_name)
        if fb and len(fb) == len(shape):
            shape = [fb[i] if shape[i] is None else shape[i] for i in range(len(shape))]
        else:
            shape = [s if s is not None else 1 for s in shape]
    return shape


def main():
    models = sys.argv[1:] or DEFAULT_MODELS
    results = []
    for rel in models:
        path = rel if os.path.isabs(rel) else os.path.join(MODEL_DIR, rel)
        name = os.path.basename(rel)
        if not os.path.exists(path):
            print(f"[SKIP] {name}: not found")
            continue
        try:
            m = onnx.load(path)
            onnx.checker.check_model(m)
        except Exception as e:  # noqa: BLE001
            print(f"[SKIP] {name}: invalid ONNX ({e})")
            continue

        try:
            sess_cpu = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        except Exception as e:  # noqa: BLE001
            print(f"[SKIP] {name}: CPU session failed ({e})")
            continue

        in_shapes = []
        feeds = {}
        for vi in sess_cpu.get_inputs():
            shape = resolve_shape(vi, name)
            in_shapes.append((vi.name, tuple(shape), vi.type))
            if "float16" in vi.type:
                feeds[vi.name] = np.random.randn(*shape).astype(np.float16)
            elif "double" in vi.type:
                feeds[vi.name] = np.random.randn(*shape).astype(np.float64)
            elif "int" in vi.type:
                dt = np.int32 if "int32" in vi.type else np.int64
                feeds[vi.name] = np.ones(shape, dtype=dt)
            else:
                feeds[vi.name] = np.random.randn(*shape).astype(np.float32)

        try:
            t0 = time.time()
            out_cpu = sess_cpu.run(None, feeds)
            t_cpu = time.time() - t0
        except Exception as e:  # noqa: BLE001
            print(f"[SKIP] {name}: CPU run failed ({e})")
            continue

        try:
            sess_hpcc = ort.InferenceSession(
                path, providers=["HPCCExecutionProvider"],
                provider_options=[{"device_id": 0}])
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {name}: HPCC session failed ({e})")
            results.append((name, "session", str(e)))
            continue

        try:
            t0 = time.time()
            out_hpcc = sess_hpcc.run(None, feeds)
            t_first = time.time() - t0
            n_iter = 5
            t0 = time.time()
            for _ in range(n_iter):
                out_hpcc = sess_hpcc.run(None, feeds)
            t_fps = n_iter / max(time.time() - t0, 1e-9)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {name}: HPCC run failed ({e})")
            results.append((name, "run", str(e)))
            continue

        # numeric comparison
        max_diffs = []
        cos_sims = []
        for a, b in zip(out_cpu, out_hpcc):
            a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
            max_diffs.append(float(np.max(np.abs(a64 - b64))))
            denom = np.linalg.norm(a64) * np.linalg.norm(b64)
            cos_sims.append(float(np.dot(a64, b64) / denom) if denom > 0 else 1.0)
        max_diff = max(max_diffs) if max_diffs else 0.0
        min_cos = min(cos_sims) if cos_sims else 1.0

        # tolerance: fp32 CPU-vs-GPU accumulation-order differences are
        # expected; judge by relative error + cosine similarity.
        ref_scale = max(float(np.max(np.abs(o.astype(np.float64)))) for o in out_cpu) if out_cpu else 1.0
        rel_err = max_diff / max(ref_scale, 1.0)
        is_fp16 = any("float16" in t for _, _, t in in_shapes)
        ok = (rel_err < 2e-3 and min_cos > 0.9999) if not is_fp16 else (max_diff < 5e-2 and min_cos > 0.999)
        verdict = "PASS" if ok else "FAIL"
        print(f"[{verdict}] {name}: inputs={[(n, s) for n, s, _ in in_shapes]} "
              f"max_abs_diff={max_diff:.3e} min_cos={min_cos:.6f} "
              f"hpcc_first_run={t_first:.2f}s hpcc_fps={t_fps:.1f} cpu_run={t_cpu:.2f}s")
        results.append((name, verdict, f"max_diff={max_diff:.3e} cos={min_cos:.6f} fps={t_fps:.1f}"))

    print()
    fails = [r for r in results if r[1] == "FAIL" or r[1] in ("session", "run")]
    if fails:
        print(f"E2E RESULT: {len(fails)} failures out of {len(results)}")
        for r in fails:
            print("  -", r)
        sys.exit(1)
    print(f"E2E RESULT: ALL PASS ({len(results)} models)")


if __name__ == "__main__":
    main()