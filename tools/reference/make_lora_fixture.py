"""Writes src/runtime/onnx/__fixtures__/lora-branches.onnx: x [2, 32] float32 through three linear layers with
module-path names (a MatMul, a Gemm with transB, a 4-bit MatMulNBits on float16), each followed by an Identity so its
output isn't a graph output. external-weights.test.ts adds LoRA branches to it and checks the outputs move by
x · down · up.

    tools/export/.venv/bin/python tools/reference/make_lora_fixture.py
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'export'))
from onnx_export import MS, Settings, matmul_nbits  # noqa: E402

rng = np.random.default_rng(0)
nodes, inits = [], []
w1 = rng.standard_normal((32, 8)).astype(np.float32)
w2 = rng.standard_normal((8, 32)).astype(np.float32)
inits += [numpy_helper.from_array(w1, 'w1'), numpy_helper.from_array(w2, 'w2')]
nodes.append(helper.make_node('MatMul', ['x', 'w1'], ['a0'], name='/blocks.0/attn/to_q/MatMul'))
nodes.append(helper.make_node('Gemm', ['x', 'w2'], ['b0'], name='/blocks.0/ff/net.2/Gemm', transB=1))


class Tiny:
    """The small part of onnx_export.Graph matmul_nbits uses."""

    def __init__(self):
        self.nodes, self.inits = [], []

    def init(self, name, array, dtype):
        self.inits.append(numpy_helper.from_array(array, name))
        return name

    def node(self, op, inputs, name, outputs=None, domain='', **attrs):
        outputs = outputs or [f'{name}/output_0']
        self.nodes.append(helper.make_node(op, inputs, outputs, name=name, domain=domain, **attrs))
        return outputs[0]


Settings.bits, Settings.block = 4, 32
t = Tiny()
t.node('Cast', ['x'], '/cast_in', outputs=['x16'], to=TensorProto.FLOAT16)
w3 = torch.from_numpy(rng.standard_normal((8, 32)).astype(np.float32))
y = matmul_nbits(t, 'x16', w3, '/blocks.1/attn/to_k')
t.node('Cast', [y], '/cast_out', outputs=['c0'], to=TensorProto.FLOAT)
nodes += t.nodes
inits += t.inits
for src, out in (('a0', 'a'), ('b0', 'b'), ('c0', 'c')):
    nodes.append(helper.make_node('Identity', [src], [out], name=f'/out_{out}'))
graph = helper.make_graph(
    nodes, 'lora-branches', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 32])],
    [helper.make_tensor_value_info(n, TensorProto.FLOAT, [2, 8]) for n in 'abc'], inits)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17), helper.make_opsetid(MS, 1)], ir_version=9)
onnx.save(model, str(ROOT / 'src/runtime/onnx/__fixtures__/lora-branches.onnx'))
print('ok')

# src/runtime/onnx/__fixtures__/rewrite-upcast-lookup.onnx: a float16 embedding table (only looked up) and a float16
# multiply, for computeFloat32 keeping lookup-only tables float16 (external-weights.test.ts).
table = (rng.standard_normal((500, 64)) * 0.5).astype(np.float16)
scale = rng.standard_normal(64).astype(np.float16)
g2 = helper.make_graph(
    [helper.make_node('Gather', ['table', 'ids'], ['rows'], name='/embed/Gather'),
     helper.make_node('Mul', ['rows', 'scale'], ['y'], name='/scale/Mul')],
    'rewrite-upcast-lookup', [helper.make_tensor_value_info('ids', TensorProto.INT64, [1, 3])],
    [helper.make_tensor_value_info('y', TensorProto.FLOAT16, [1, 3, 64])],
    [numpy_helper.from_array(table, 'table'), numpy_helper.from_array(scale, 'scale')])
onnx.save(helper.make_model(g2, opset_imports=[helper.make_opsetid('', 17)], ir_version=9),
          str(ROOT / 'src/runtime/onnx/__fixtures__/rewrite-upcast-lookup.onnx'))
print('ok lookup')
