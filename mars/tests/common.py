#!/usr/bin/env python3
"""Shared helpers for the onnxruntime-mars functional test suite (mars/tests).

Denominator statement (see mars/reports/api-coverage.md): this project's
delivery surface is the HPCC contract surface plus the core Python API subset
used for validation -- not the full ONNX Runtime API surface.

Test discipline:
  - GPU leg runs on the device given by ORT_TEST_DEVICE_ID (default 1;
    GPU0 may host external services on shared machines).
  - Models are generated on the fly with the `onnx` package (no external
    model assets required).
  - Every check is PASS / FAIL / SKIP; the suite exits non-zero on any FAIL.
"""
import os
import sys
import tempfile

import numpy as np

# ------------------------------------------------------------------ config --

DEVICE_ID = int(os.environ.get("ORT_TEST_DEVICE_ID", "1"))
HPCC_EP = "HPCCExecutionProvider"
CPU_EP = "CPUExecutionProvider"

_TMPDIR = tempfile.mkdtemp(prefix="ort-mars-tests-")


def tmpdir():
    return _TMPDIR


def tmpfile(name):
    return os.path.join(_TMPDIR, name)


# ----------------------------------------------------------------- results --

RESULTS = []  # (status, name, detail)


def check(name, cond, detail=""):
    """Record a binary check. cond truthy -> PASS, else FAIL."""
    status = "PASS" if cond else "FAIL"
    RESULTS.append((status, name, detail))
    line = f"[{status}] {name}"
    if detail:
        line += f" -- {detail}"
    print(line, flush=True)
    return bool(cond)


def skip(name, reason):
    RESULTS.append(("SKIP", name, reason))
    print(f"[SKIP] {name} -- {reason}", flush=True)


def info(name, detail=""):
    line = f"[INFO] {name}"
    if detail:
        line += f" -- {detail}"
    print(line, flush=True)


def finish(suite):
    """Print suite summary and exit 0 (no FAIL) / 1 (any FAIL)."""
    n_pass = sum(1 for s, _, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for s, _, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for s, _, _ in RESULTS if s == "SKIP")
    print(f"SUMLINE {suite} pass={n_pass} fail={n_fail} skip={n_skip}", flush=True)
    if n_fail:
        print(f"RESULT: {suite}: {n_fail} FAILURES", flush=True)
        for s, name, detail in RESULTS:
            if s == "FAIL":
                print(f"  FAIL: {name} -- {detail}", flush=True)
        sys.exit(1)
    print(f"RESULT: {suite}: ALL PASS", flush=True)
    sys.exit(0)


# --------------------------------------------------------------- sessions ---

def hpcc_options(device_id=None):
    return [{"device_id": DEVICE_ID if device_id is None else device_id}]


def make_session(model_path, ep=HPCC_EP, provider_options=None):
    import onnxruntime as ort

    if ep == HPCC_EP:
        if provider_options is None:
            provider_options = hpcc_options()
        return ort.InferenceSession(model_path, providers=[ep],
                                    provider_options=provider_options)
    return ort.InferenceSession(model_path, providers=[ep])


# ----------------------------------------------------------------- models ---
# All graphs are generated with the `onnx` package; opsets target 1.13
# (the onnx package shipped in the validation venv).

def _save(model, name):
    import onnx

    path = tmpfile(name)
    onnx.save(model, path)
    return path


def gen_add(name="t_add.onnx"):
    from onnx import TensorProto, helper

    a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 4])
    b = helper.make_tensor_value_info("B", TensorProto.FLOAT, [1, 4])
    c = helper.make_tensor_value_info("C", TensorProto.FLOAT, [1, 4])
    g = helper.make_graph([helper.make_node("Add", ["A", "B"], ["C"])], "add", [a, b], [c])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    return _save(m, name)


def gen_add_dyn(name="t_add_dyn.onnx"):
    from onnx import TensorProto, helper

    a = helper.make_tensor_value_info("A", TensorProto.FLOAT, ["N", 4])
    b = helper.make_tensor_value_info("B", TensorProto.FLOAT, ["N", 4])
    c = helper.make_tensor_value_info("C", TensorProto.FLOAT, ["N", 4])
    g = helper.make_graph([helper.make_node("Add", ["A", "B"], ["C"])], "add_dyn", [a, b], [c])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    return _save(m, name)


def gen_matmul_softmax(name="t_mmsoftmax.onnx"):
    from onnx import TensorProto, helper
    import numpy as np

    w = np.random.default_rng(7).standard_normal((8, 8)).astype(np.float32) * 0.3
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [8, 8],
                                w.ravel().tolist())
    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["M"]),
        helper.make_node("Softmax", ["M"], ["Y"], axis=1),
    ]
    g = helper.make_graph(nodes, "mmsoftmax", [x], [y], initializer=[w_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    return _save(m, name), w


def gen_conv_relu(name="t_convrelu.onnx"):
    from onnx import TensorProto, helper
    import numpy as np

    rng = np.random.default_rng(11)
    w = rng.standard_normal((4, 3, 3, 3)).astype(np.float32) * 0.2
    b = np.zeros((4,), np.float32)
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4, 14, 14])
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [4, 3, 3, 3], w.ravel().tolist())
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [4], b.tolist())
    nodes = [
        helper.make_node("Conv", ["X", "W", "B"], ["C"], kernel_shape=[3, 3]),
        helper.make_node("Relu", ["C"], ["Y"]),
    ]
    g = helper.make_graph(nodes, "convrelu", [x], [y],
                          initializer=[w_init, b_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    return _save(m, name), w, b


def gen_gemm(name="t_gemm.onnx"):
    from onnx import TensorProto, helper
    import numpy as np

    rng = np.random.default_rng(13)
    a = rng.standard_normal((2, 4)).astype(np.float32)
    b = rng.standard_normal((4, 3)).astype(np.float32)
    xa = helper.make_tensor_value_info("A", TensorProto.FLOAT, [2, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])
    nodes = [helper.make_node("Gemm", ["A", "B"], ["Y"], alpha=1.0, beta=0.0)]
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [4, 3], b.ravel().tolist())
    g = helper.make_graph(nodes, "gemm", [xa], [y], initializer=[b_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    return _save(m, name), a, b


def gen_qdq_matmul(name="t_qdq.onnx"):
    """INT8 QDQ MatMul: X -> QuantizeLinear -> DequantizeLinear -> MatMul.

    Scale-only Q/DQ (zero point defaults to 0): the zero-point tensor must
    match the quantized dtype (int8), and scale-only form keeps the graph
    valid on both EPs (a float zero-point tensor is a type error -- verified
    empirically, KI note in t04 history).
    """
    from onnx import TensorProto, helper
    import numpy as np

    rng = np.random.default_rng(17)
    x = rng.standard_normal((1, 8)).astype(np.float32)
    w = rng.standard_normal((8, 8)).astype(np.float32) * 0.3
    scale = 0.02

    xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])
    s_init = helper.make_tensor("S", TensorProto.FLOAT, [], [scale])
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [8, 8], w.ravel().tolist())
    nodes = [
        helper.make_node("QuantizeLinear", ["X", "S"], ["XQ"]),
        helper.make_node("DequantizeLinear", ["XQ", "S"], ["XD"]),
        helper.make_node("MatMul", ["XD", "W"], ["Y"]),
    ]
    g = helper.make_graph(nodes, "qdq_matmul", [xi], [y],
                          initializer=[s_init, w_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    return _save(m, name), x, w, scale


def gen_fp16_matmul(name="t_fp16.onnx"):
    """FP16 MatMul executed on the GPU EP; reference is fp32 numpy."""
    from onnx import TensorProto, helper
    import numpy as np

    rng = np.random.default_rng(19)
    a32 = rng.standard_normal((4, 8)).astype(np.float32)
    b32 = rng.standard_normal((8, 4)).astype(np.float32)
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [4, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [4, 4])
    b_init = helper.make_tensor("B", TensorProto.FLOAT16, [8, 4],
                                b32.astype(np.float16).ravel().tolist())
    nodes = [helper.make_node("MatMul", ["X", "B"], ["Y"])]
    g = helper.make_graph(nodes, "fp16_matmul", [x], [y], initializer=[b_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    return _save(m, name), a32, b32


# ---------------------------------------------------------------- parity ----

def max_abs_diff(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def cosine(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 1.0
    return float(np.dot(a, b) / denom)


def cpu_vs_hpcc(model_path, feeds, name, atol=1e-5, rtol=1e-4, cos_min=0.9999,
                expect=None):
    """Run one graph on CPU EP and HPCC EP; compare; record a check.

    Returns (max_abs_diff, cos) or (None, None) when the HPCC leg could not
    run (caller records SKIP).
    """
    import onnxruntime as ort

    try:
        sess_cpu = ort.InferenceSession(model_path, providers=[CPU_EP])
        out_cpu = sess_cpu.run(None, feeds)[0]
    except Exception as e:  # noqa: BLE001
        check(f"{name}: CPU EP leg", False, repr(e)[:160])
        return None, None
    try:
        sess_hpcc = make_session(model_path)
        out_hpcc = sess_hpcc.run(None, feeds)[0]
    except Exception as e:  # noqa: BLE001
        check(f"{name}: HPCC EP leg", False, repr(e)[:160])
        return None, None

    mad = max_abs_diff(out_cpu, out_hpcc)
    cos = cosine(out_cpu, out_hpcc)
    shape_ok = out_hpcc.shape == out_cpu.shape
    finite = bool(np.isfinite(out_hpcc).all())
    ok = shape_ok and finite and mad <= atol + rtol * float(np.max(np.abs(out_cpu))) \
        and cos >= cos_min
    detail = f"max_abs_diff={mad:.3e} cos={cos:.6f} shape={out_hpcc.shape}"
    if expect is not None:
        exp_mad = max_abs_diff(expect, out_hpcc)
        ok = ok and exp_mad <= max(atol * 10, 1e-2)
        detail += f" vs_ref={exp_mad:.3e}"
    check(f"{name}: CPU vs HPCC parity", ok, detail)
    return mad, cos
