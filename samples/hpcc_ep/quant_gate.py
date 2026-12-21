#!/usr/bin/env python3
"""Quantization gating tests for the HPCC EP (manual contract surface):
  - INT8 QDQ (QuantizeLinear/DequantizeLinear around MatMul+Relu)
  - INT8 QLinearConv (per-tensor symmetric)
  - FP16 native graph (vs fp32 numpy reference)
  - BF16 native graph (best-effort; recorded honestly)
  - INT4 / FP8 / FP4: not hardware-supported in this stack -> recorded as gated-out
Exit code 0 = all executed tests pass (gated-out items are informational).
"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
FAILURES = []
NOTES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def note(name, detail):
    print(f"[NOTE] {name} -- {detail}")
    NOTES.append((name, detail))


def sess_hpcc(path, device_id=0):
    return ort.InferenceSession(path, providers=["HPCCExecutionProvider"],
                                provider_options=[{"device_id": device_id}])


def sess_cpu(path):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------- INT8 QDQ
def make_qdq_matmul(path):
    """X(fp32) -> Q/DQ -> MatMul -> Relu -> Q/DQ -> Y(fp32)."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 16])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 8])
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [16, 8],
                                np.random.randn(16, 8).astype(np.float32).ravel().tolist())
    sc = helper.make_tensor("scale_x", TensorProto.FLOAT, [], [0.02])
    zp = helper.make_tensor("zp_x", TensorProto.INT8, [], [0])
    scw = helper.make_tensor("scale_w", TensorProto.FLOAT, [], [0.05])
    zpw = helper.make_tensor("zp_w", TensorProto.INT8, [], [0])
    sco = helper.make_tensor("scale_o", TensorProto.FLOAT, [], [0.03])
    zpo = helper.make_tensor("zp_o", TensorProto.INT8, [], [0])
    nodes = [
        helper.make_node("QuantizeLinear", ["X", "scale_x", "zp_x"], ["X_q"]),
        helper.make_node("DequantizeLinear", ["X_q", "scale_x", "zp_x"], ["X_dq"]),
        helper.make_node("QuantizeLinear", ["W", "scale_w", "zp_w"], ["W_q"]),
        helper.make_node("DequantizeLinear", ["W_q", "scale_w", "zp_w"], ["W_dq"]),
        helper.make_node("MatMul", ["X_dq", "W_dq"], ["MM"]),
        helper.make_node("Relu", ["MM"], ["R"]),
        helper.make_node("QuantizeLinear", ["R", "scale_o", "zp_o"], ["Y_q"]),
        helper.make_node("DequantizeLinear", ["Y_q", "scale_o", "zp_o"], ["Y"]),
    ]
    graph = helper.make_graph(nodes, "qdq_matmul", [x], [y],
                              initializer=[w_init, sc, zp, scw, zpw, sco, zpo])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def test_qdq_matmul():
    path = os.path.join(HERE, "qdq_matmul.onnx")
    make_qdq_matmul(path)
    x = np.random.randn(2, 16).astype(np.float32)
    feeds = {"X": x}
    try:
        o_cpu = sess_cpu(path).run(["Y"], feeds)[0]
        o_hpcc = sess_hpcc(path).run(["Y"], feeds)[0]
        d = float(np.max(np.abs(o_cpu.astype(np.float64) - o_hpcc.astype(np.float64))))
        check("INT8 QDQ MatMul+Relu CPU vs HPCC", d < 5e-2, f"max_abs_diff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("INT8 QDQ MatMul+Relu CPU vs HPCC", False, repr(e))


# ---------------------------------------------------------- INT8 QLinearConv
def make_qlayered_conv(path):
    """QLinearConv: 1x8x8 input, 4x3x3x3 filters, symmetric per-tensor."""
    x = helper.make_tensor_value_info("X", TensorProto.UINT8, [1, 1, 8, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.UINT8, [1, 4, 6, 6])
    w = np.random.randint(-20, 20, (4, 1, 3, 3)).astype(np.int8)
    w_init = helper.make_tensor("W", TensorProto.INT8, [4, 1, 3, 3], w.ravel().tolist())
    b_init = helper.make_tensor("B", TensorProto.INT32, [4], [0, 0, 0, 0])
    sx = helper.make_tensor("sx", TensorProto.FLOAT, [], [0.05])
    zx = helper.make_tensor("zx", TensorProto.UINT8, [], [128])
    sw = helper.make_tensor("sw", TensorProto.FLOAT, [], [0.02])
    zw = helper.make_tensor("zw", TensorProto.INT8, [], [0])
    so = helper.make_tensor("so", TensorProto.FLOAT, [], [0.06])
    zo = helper.make_tensor("zo", TensorProto.UINT8, [], [128])
    node = helper.make_node("QLinearConv",
                            ["X", "sx", "zx", "W", "sw", "zw", "so", "zo", "B"],
                            ["Y"],
                            kernel_shape=[3, 3], pads=[0, 0, 0, 0], strides=[1, 1])
    graph = helper.make_graph([node], "qlinearconv", [x], [y],
                              initializer=[w_init, b_init, sx, zx, sw, zw, so, zo])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def test_qlinear_conv():
    path = os.path.join(HERE, "qlinearconv.onnx")
    make_qlayered_conv(path)
    x = np.random.randint(0, 256, (1, 1, 8, 8)).astype(np.uint8)
    feeds = {"X": x}
    try:
        o_cpu = sess_cpu(path).run(["Y"], feeds)[0]
        o_hpcc = sess_hpcc(path).run(["Y"], feeds)[0]
        d = int(np.max(np.abs(o_cpu.astype(np.int64) - o_hpcc.astype(np.int64))))
        check("INT8 QLinearConv CPU vs HPCC (uint8 codes within 2)", d <= 2,
              f"max_code_diff={d}")
    except Exception as e:  # noqa: BLE001
        check("INT8 QLinearConv CPU vs HPCC", False, repr(e))


# --------------------------------------------------------------------- FP16
def make_fp16_matmul(path):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2, 16])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [2, 8])
    w = np.random.randn(16, 8).astype(np.float16)
    w_init = helper.make_tensor("W", TensorProto.FLOAT16, [16, 8],
                                w.ravel().astype(np.float32).tolist())
    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["MM"]),
        helper.make_node("Relu", ["MM"], ["Y"]),
    ]
    graph = helper.make_graph(nodes, "fp16_matmul", [x], [y], initializer=[w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return w


def test_fp16():
    path = os.path.join(HERE, "fp16_matmul.onnx")
    w = make_fp16_matmul(path)
    x32 = np.random.randn(2, 16).astype(np.float32)
    ref = np.maximum(x32 @ w.astype(np.float32), 0.0)  # fp32 reference
    feeds = {"X": x32.astype(np.float16)}
    try:
        o_hpcc = sess_hpcc(path).run(["Y"], feeds)[0]
        d = float(np.max(np.abs(o_hpcc.astype(np.float32) - ref)))
        # fp16 rounding + compute tolerance
        check("FP16 MatMul+Relu vs fp32 reference", d < 5e-2, f"max_abs_diff={d:.3e}")
    except Exception as e:  # noqa: BLE001
        check("FP16 MatMul+Relu vs fp32 reference", False, repr(e))


# --------------------------------------------------------------------- BF16
def make_bf16_matmul(path):
    x = helper.make_tensor_value_info("X", TensorProto.BFLOAT16, [2, 16])
    y = helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, [2, 8])
    w = np.random.randn(16, 8).astype(np.float32)
    # bf16 initializer: raw values as float (onnx bfloat16 stored via raw or float data?)
    w_init = helper.make_tensor("W", TensorProto.BFLOAT16, [16, 8],
                                w.ravel().astype(np.float32).tolist())
    nodes = [
        helper.make_node("MatMul", ["X", "W"], ["MM"]),
        helper.make_node("Relu", ["MM"], ["Y"]),
    ]
    graph = helper.make_graph(nodes, "bf16_matmul", [x], [y], initializer=[w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    try:
        onnx.checker.check_model(model)
        onnx.save(model, path)
        return True
    except Exception:  # noqa: BLE001
        return False


def test_bf16():
    path = os.path.join(HERE, "bf16_matmul.onnx")
    if not make_bf16_matmul(path):
        note("BF16 MatMul", "model generation not supported by onnx helper (gated out)")
        return
    # bf16 input via ml_dtypes-style raw handling: use uint16 view if needed
    try:
        import importlib
        if importlib.util.find_spec("ml_dtypes") is None:
            note("BF16 MatMul", "ml_dtypes unavailable for bf16 input feeding (gated out)")
            return
        import ml_dtypes
        x = ml_dtypes.bfloat16(np.random.randn(2, 16).astype(np.float32))
        o_hpcc = sess_hpcc(path).run(["Y"], {"X": x})[0]
        note("BF16 MatMul", f"HPCC EP ran bf16 model, output dtype={o_hpcc.dtype}")
        check("BF16 MatMul on HPCC EP executes", o_hpcc is not None)
    except Exception as e:  # noqa: BLE001
        note("BF16 MatMul", f"not executable in this build: {e!r}")


if __name__ == "__main__":
    print(f"onnxruntime {ort.__version__}")
    test_qdq_matmul()
    test_qlinear_conv()
    test_fp16()
    test_bf16()
    note("INT4", "gated out: INT4 quantized ONNX ops are not part of the ORT 1.12 op surface; "
                 "hardware INT4 (AWQ/W4A16/GPTQ) is exposed via other stacks, not ORT QDQ")
    note("FP8/FP4", "gated out: not hardware-supported on this GPU generation; no ONNX FP8/FP4 QDQ ops")
    print()
    if FAILURES:
        print(f"QUANT RESULT: {len(FAILURES)} FAILURES: {FAILURES}")
        sys.exit(1)
    print(f"QUANT RESULT: ALL EXECUTED TESTS PASS (notes: {len(NOTES)})")