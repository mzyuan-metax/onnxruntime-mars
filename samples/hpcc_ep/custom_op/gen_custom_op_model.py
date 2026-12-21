#!/usr/bin/env python3
"""Generate the ONNX model for the CustomAddScalar custom operator sample."""
import os

import numpy as np
import onnx
from onnx import helper, TensorProto

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])
    node = helper.make_node("CustomAddScalar", ["X"], ["Y"],
                            domain="custom.op", scalar=1.0)
    graph = helper.make_graph([node], "custom_add_scalar", [x], [y])
    model = helper.make_model(graph,
                              opset_imports=[helper.make_opsetid("custom.op", 1),
                                             helper.make_opsetid("", 13)])
    model.ir_version = 8
    # checker would reject the unknown custom domain; skip checking, the
    # runtime resolves the domain from the registered custom op library.
    onnx.save(model, os.path.join(HERE, "model_custom_addscalar.onnx"))
    np.save(os.path.join(HERE, "expected.npy"),
            (np.arange(8, dtype=np.float32) + 1.0))
    print("wrote model_custom_addscalar.onnx")


if __name__ == "__main__":
    main()