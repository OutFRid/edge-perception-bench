# -*- coding: utf-8 -*-
"""R13 · 训练对照两臂权重 → ONNX（官方导出链路，opset12，与 R12 预检同口径）。

base 臂：普通 yolov8n fine-tune 权重；ca 臂：checkpoint 内 SPPF 挂 ca 子模块 + forward hook
（需 r15_ca_module 可 import，hook 随模块 pickle 保存，trace 时生效）。
产出：/root/r15/onnx/r15_base.onnx / r15_ca.onnx；打印节点数差（R12 预检 +23，本轮训练权重导出 +20，
均含完整 CA 算子序列；断言 >=20 防 trainer 重建丢模块回归）。
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onnx
from ultralytics import YOLO

OUT = Path("/root/r15/onnx")
OUT.mkdir(parents=True, exist_ok=True)

counts = {}
for arm in ("base", "ca"):
    w = Path(f"/root/r15/weights_{arm}.pt")
    assert w.exists(), f"missing {w}"
    y = YOLO(str(w))
    exported = y.export(format="onnx", imgsz=640, opset=12,
                        simplify=False, dynamic=False, device="cpu")
    dst = OUT / f"r15_{arm}.onnx"
    shutil.move(str(exported), str(dst))
    counts[arm] = len(onnx.load(str(dst)).graph.node)
    print(f"ONNX {arm}: {dst} {dst.stat().st_size} bytes nodes={counts[arm]}", flush=True)
print("NODE_DELTA ca-base =", counts["ca"] - counts["base"], flush=True)
assert counts["ca"] - counts["base"] >= 20, "CA 未进入导出图（trainer 重建丢模块？）"
print("R15_EXPORT_DONE", flush=True)