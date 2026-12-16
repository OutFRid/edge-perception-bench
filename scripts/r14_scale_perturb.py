#!/usr/bin/env python3
"""R14 · 量化 scale 敏感性扫描的图编辑入口（Pareto 第二根轴）。

动机：AMCT/IFMR 的 scale 由标定统计估出，本质是估计值。若真实分布漂移导致 scale
偏差 x%，输出会退化多少？这决定「量化余量」能否吃得住工况变化。
注入点（实测 deploy 模型结构）：
  - AscendQuant  : attr scale(float,≈255)/offset/dst_type —— 激活量化乘子
  - AscendDequant: 第二个 input 是 initializer `<op>.param`（64 个，per-channel scale 数组）
本脚本只动 `.param`（dequant 重建尺度），因为它直接等于「反量化乘回的系数」，
物理含义清晰、且不会破坏 int8 权重本身。

【重要坑】实测 deploy 模型里 `.param` 的 dtype 是 **UINT64**（ONNX data_type=13），
每个元素低 32 位存放 float32 的位模式（例 0x390E0841 -> 1.35e-4，即 per-channel scale）。
若直接按 float32 乘完写回，ATC 会报
`data type DT_FLOAT of input [deq_scale] is not supported ... DT_UINT64`。
因此必须做**位级重打包**：取低 32 位 view 成 float32 乘因子，再写回低 32 位，
高位与 dtype/dims 原样保留（保证 factor=1.0 时字节级等价于原文件）。

两种扰动模式：
  uniform : 全部 ×f（系统性偏差，例如标定分布整体偏移）
  jitter  : 每个张量 ×(1+U(-f,f))（随机误差，更接近逐层独立估计噪声）
用法（WSL）:
    python3 r14_scale_perturb.py --in .../r14_yolov8n_coco12_deploy_model.onnx \
        --mode uniform --factor 1.10 --out /root/amct/quant/pert_uni_110_deploy_model.onnx
"""
import argparse
import random
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def perturb_tensor(arr, f):
    """保持原 dtype 的尺度扰动；UINT64/INT64 打包格式走低 32 位 float32 重打包。"""
    if arr.dtype in (np.uint64, np.int64):
        u = arr.astype(np.uint64) if arr.dtype == np.uint64 else arr.view(np.uint64)
        hi = u & np.uint64(0xFFFFFFFF00000000)
        lo32 = (u & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        fl = lo32.view(np.float32) * np.float32(f)
        packed = hi | fl.view(np.uint32).astype(np.uint64)
        out = packed.astype(arr.dtype)
        # 校验：factor=1.0 时必须字节等价
        if f == 1.0:
            assert np.array_equal(out.view(np.uint64), u), "bit roundtrip broken"
        return out
    return (arr.astype(np.float32) * f).astype(arr.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--mode", choices=("uniform", "jitter"), required=True)
    ap.add_argument("--factor", type=float, required=True,
                    help="uniform: 乘子(如1.10)；jitter: 幅度(如0.10)")
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    m = onnx.load(args.src)
    g = m.graph
    init = {i.name: i for i in g.initializer}

    # 找到所有 AscendDequant 的 param 张量
    targets = []
    for n in g.node:
        if n.op_type != "AscendDequant":
            continue
        for name in n.input:
            if name in init and name.endswith(".param"):
                targets.append(name)
    targets = sorted(set(targets))
    rng = random.Random(args.seed)

    touched, deltas = 0, []
    for name in targets:
        t = init[name]
        arr = numpy_helper.to_array(t)          # 保持原 dtype（实测全部为 UINT64 打包）
        if args.mode == "uniform":
            f = args.factor
        else:
            f = 1.0 + rng.uniform(-args.factor, args.factor)
        new = perturb_tensor(arr, f)
        deltas.append(f)
        nt = numpy_helper.from_array(new, name=name)
        # 原位替换
        for i, oi in enumerate(g.initializer):
            if oi.name == name:
                g.initializer[i].CopyFrom(nt)
                break
        touched += 1

    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, args.dst)
    # 自校验：写回后 data_type 必须与原始一致（否则 ATC 会拒 deq_scale）
    back = {i.name: i.data_type for i in onnx.load(args.dst).graph.initializer}
    orig_dt = {i.name: i.data_type for i in onnx.load(args.src).graph.initializer}
    bad = [n for n in targets if back.get(n) != orig_dt.get(n)]
    if bad:
        raise SystemExit(f"[FATAL] dtype changed on {len(bad)} tensors, e.g. {bad[0]}")
    print(f"[perturb] dtype preserved on all {len(targets)} tensors "
          f"(data_type={orig_dt[targets[0]]})")
    # 可读性：把 UINT64 打包里的真实 scale 解出来打印，确认扰动量级合理
    t0 = init[targets[0]]
    a0 = numpy_helper.to_array(t0)
    if a0.dtype in (np.uint64, np.int64):
        dec = (a0.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32)
        dec_note = (f"decoded[{targets[0]}] scale[:3]={np.round(dec[:3], 8).tolist()} "
                    f"range=[{dec.min():.3g},{dec.max():.3g}]")
    else:
        dec_note = f"dtype={a0.dtype}"
    print(f"[perturb] mode={args.mode} factor={args.factor} touched={touched} "
          f"scale tensors; f range [{min(deltas):.4f}, {max(deltas):.4f}] "
          f"mean={np.mean(deltas):.4f}")
    print(f"[perturb] {dec_note}")
    print(f"[perturb] out={args.dst} size={Path(args.dst).stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
