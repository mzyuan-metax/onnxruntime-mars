#!/usr/bin/env python3
"""Generate the test_add ONNX model (manual HpccRT verification model) plus
a dynamic-batch variant and test data. Used by the HPCC EP contract smoke test."""
import numpy as np
import onnx
from onnx import helper, TensorProto


def make_test_add(path="test_add.onnx"):
    x = helper.make_tensor_value_info("add_in_1", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("add_in_2", TensorProto.FLOAT, [1, 4])
    z = helper.make_tensor_value_info("add_out", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Add", ["add_in_1", "add_in_2"], ["add_out"])
    graph = helper.make_graph([node], "test_add", [x, y], [z])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    np.savez(
        path.replace(".onnx", "_data.npz"),
        add_in_1=np.random.randn(1, 4).astype(np.float32),
        add_in_2=np.random.randn(1, 4).astype(np.float32),
    )
    print(f"wrote {path}")


def make_test_add_dyn(path="test_add_dyn.onnx"):
    """Add with a dynamic batch axis."""
    x = helper.make_tensor_value_info("A", TensorProto.FLOAT, ["N", 8])
    b = helper.make_tensor_value_info("B", TensorProto.FLOAT, ["N", 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["N", 8])
    node = helper.make_node("Add", ["A", "B"], ["Y"])
    graph = helper.make_graph([node], "test_add_dyn", [x, b], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    make_test_add()
    make_test_add_dyn()