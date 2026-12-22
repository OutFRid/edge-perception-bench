#!/usr/bin/env python3
"""R12 · 验证 CA 算子确实进入导出图（对比原版 ONNX 的算子直方图）。"""
from collections import Counter

import onnx

a = onnx.load("/root/quant/yolov8n_fp32.onnx")
b = onnx.load("/root/r12/yolov8n_ca_sppf.onnx")
ca = Counter(n.op_type for n in a.graph.node)
cb = Counter(n.op_type for n in b.graph.node)
print(f"{'op':16} {'orig':>6} {'ca':>6} {'diff':>6}")
for op in sorted(set(ca) | set(cb)):
    d = cb.get(op, 0) - ca.get(op, 0)
    print(f"{op:16} {ca.get(op,0):>6} {cb.get(op,0):>6} {d:>+6}")
print("total nodes:", len(a.graph.node), "->", len(b.graph.node))
assert cb.get("ReduceMean", 0) > ca.get("ReduceMean", 0), "CA ReduceMean missing!"
print("R12_CA_GRAPH_VERIFIED")