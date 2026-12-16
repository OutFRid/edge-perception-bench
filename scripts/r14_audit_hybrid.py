#!/usr/bin/env python3
"""R14 · 审计混合量化产物图：逐层 quant/dequant 存在性，解释节点计数不一致。

背景：h4_stem 注入 6 层回退后，图内 AscendQuant=53 而 AscendDequant=58（其余两组
两者相等）。若不能解释这 5 个差值，Pareto 图 x 轴（"INT8 层数"）就不可信。
本脚本按 layer（model.N）聚合，输出：
  - 每层是否有 .quant / .dequant
  - 只有 dequant 没有 quant 的层（dequant-only）
  - 只有 quant 没有 dequant 的层（quant-only）
  - dequant 的 param 张量 dtype 与元素个数（区分权重尺度 vs 激活尺度）
用法（WSL）: python3 r14_audit_hybrid.py <deploy_model.onnx> [more.onnx ...]
"""
import collections
import sys

import onnx


def layer_of(name):
    for seg in name.split("/"):
        if seg.startswith("model."):
            return seg
    return "-"


def audit(path):
    g = onnx.load(path).graph
    init = {i.name for i in g.initializer}
    q = [n for n in g.node if n.op_type == "AscendQuant"]
    d = [n for n in g.node if n.op_type == "AscendDequant"]
    ql = collections.Counter(layer_of(n.name) for n in q)
    dl = collections.Counter(layer_of(n.name) for n in d)
    print(f"\n########## {path}")
    print(f"AscendQuant={len(q)}  AscendDequant={len(d)}  "
          f"quant-layers={len(ql)}  dequant-layers={len(dl)}")
    only_d = sorted(set(dl) - set(ql))
    only_q = sorted(set(ql) - set(dl))
    print(f"dequant-only layers ({len(only_d)}): {only_d}")
    print(f"quant-only   layers ({len(only_q)}): {only_q}")
    # 每层 dequant 次数 >1 的（权重 + 激活分别 dequant）
    multi = {k: v for k, v in dl.items() if v > 1}
    print(f"layers with >1 dequant: {multi}")
    # 看 dequant 的第二个输入是否 initializer（=权重尺度）还是运行时张量（=激活尺度）
    w_type, a_type = 0, 0
    for n in d:
        src = n.input[1] if len(n.input) > 1 else ""
        if src in init:
            w_type += 1
        else:
            a_type += 1
    print(f"dequant scale source: initializer(权重)={w_type}  runtime-tensor(激活)={a_type}")
    # quant 节点归属层直方图（前 12 项）
    print("quant per layer (top):", dict(sorted(ql.items(),
          key=lambda kv: int(kv[0].split(".")[1]) if "." in kv[0] and kv[0].split(".")[1].isdigit() else 999)[:25]))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            audit(p)
        except Exception as e:
            print(f"[fail] {p}: {type(e).__name__}: {e}")
    print("\nR14_AUDIT_DONE")
