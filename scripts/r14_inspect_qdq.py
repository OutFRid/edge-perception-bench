#!/usr/bin/env python3
"""R14 · 勘察 AMCT deploy_model / fake_quant_model 图结构，定位可回退的量化节点形态。

混合量化 Pareto 需要知道：INT8 是以「QuantizeLinear/DequantizeLinear 对」还是
「原生 int8 算子」存在；层名能否映射回 yolov8 的 backbone/bottleneck/head 分组。
"""
import sys
from collections import Counter
import onnx

for path in sys.argv[1:]:
    m = onnx.load(path)
    g = m.graph
    ops = Counter(n.op_type for n in g.node)
    print(f"\n===== {path}")
    print(f"nodes={len(g.node)}  inputs={[(i.name) for i in g.input]}  outputs={[o.name for o in g.output]}")
    print("op types (top15):", ops.most_common(15))
    # 关注量化相关 op 的命名规律
    qnames = [n.name for n in g.node if "uant" in n.op_type or "antize" in n.op_type or "nt8" in n.op_type.lower()]
    print(f"quant-ish nodes: {len(qnames)}  sample: {qnames[:8]}")
    # int8 权重 initializer
    i8 = [i.name for i in g.initializer if i.data_type in (3, 2)]  # INT8=3, UINT8=2
    print(f"int8/uint8 initializers: {len(i8)}  sample: {i8[:5]}")
    # 打印卷积节点命名，判断能否按 yolov8 层号分组
    convs = [n.name for n in g.node if n.op_type in ("Conv", "ConvInteger", "QLinearConv")]
    print(f"conv nodes: {len(convs)}  sample: {convs[:6]}")
    if convs:
        print("conv name tail pattern:", [c.split("/")[-1] for c in convs[:10]])
