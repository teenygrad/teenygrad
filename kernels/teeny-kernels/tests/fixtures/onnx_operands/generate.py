#!/usr/bin/env python3
"""Generate the ONNX model and ONNX Runtime reference for test_onnx_operands.rs.

    python3 tests/fixtures/onnx_operands/generate.py

The model carries every weight as an initializer and leaves every node unnamed, as
many exporters do (teenygrad#131):

    x [1,3,8,8] -> Conv 3x3 (weight, bias) -> BatchNormalization -> Relu
                -> Conv 1x1 (weight only) -> LayerNormalization (scale, bias) -> y

Writes model.onnx, x.bin and y.bin (little-endian f32) next to this script.
"""

import os

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(131)


def init(name, *shape, low=-0.5, high=0.5):
    return numpy_helper.from_array(rng.uniform(low, high, shape).astype(np.float32), name)


initializers = [
    init("w1", 4, 3, 3, 3),
    init("b1", 4),
    init("bn_scale", 4, low=0.5, high=1.5),
    init("bn_shift", 4),
    init("bn_mean", 4),
    init("bn_var", 4, low=0.5, high=1.5),
    init("w2", 6, 4, 1, 1),
    init("ln_scale", 8, low=0.5, high=1.5),
    init("ln_bias", 8),
]
nodes = [
    helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], pads=[1, 1, 1, 1]),
    helper.make_node(
        "BatchNormalization", ["c1", "bn_scale", "bn_shift", "bn_mean", "bn_var"], ["bn"]
    ),
    helper.make_node("Relu", ["bn"], ["r"]),
    helper.make_node("Conv", ["r", "w2"], ["c2"]),
    helper.make_node("LayerNormalization", ["c2", "ln_scale", "ln_bias"], ["y"], axis=-1),
]
graph = helper.make_graph(
    nodes,
    "onnx_operands",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 6, 8, 8])],
    initializers,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
model = onnx.shape_inference.infer_shapes(model)
onnx.save(model, os.path.join(HERE, "model.onnx"))

x = rng.uniform(-1, 1, (1, 3, 8, 8)).astype(np.float32)
(y,) = onnxruntime.InferenceSession(model.SerializeToString()).run(None, {"x": x})
x.tofile(os.path.join(HERE, "x.bin"))
y.astype(np.float32).tofile(os.path.join(HERE, "y.bin"))
print("model.onnx, x.bin", x.shape, "y.bin", y.shape)
