# -*- coding: utf-8 -*-
"""R14 · T1/T2 各臂权重 → ONNX（与 R13 同口径：opset12 / simplify=False / cpu）。

臂：cap4 cap5 sesppf（T1 消融）longbase longca（T2 50ep 复核）。
节点数防回归断言：CA 臂相对 262（R13 base 实测）>=+20；SE 臂 >=+5；
base 系臂与 262 偏差 <=2。hook 随 checkpoint pickle，需 r15/r16 模块可 import。
用法: python3 r16_export.py --arms cap4 cap5 sesppf
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onnx
from ultralytics import YOLO

OUT = Path("/root/r16/onnx")
BASE_NODES = 262  # R13 r15_base 实测


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    for arm in args.arms:
        w = Path(f"/root/r16/weights_{arm}.pt")
        assert w.exists(), f"missing {w}"
        y = YOLO(str(w))
        exported = y.export(format="onnx", imgsz=640, opset=12,
                            simplify=False, dynamic=False, device="cpu")
        dst = OUT / f"r16_{arm}.onnx"
        shutil.move(str(exported), str(dst))
        counts[arm] = len(onnx.load(str(dst)).graph.node)
        print(f"ONNX {arm}: {dst} {dst.stat().st_size} bytes nodes={counts[arm]}",
              flush=True)
    for arm, n in counts.items():
        d = n - BASE_NODES
        if arm in ("cap4", "cap5", "longca"):
            assert d >= 20, f"{arm}: CA 未进入导出图 delta={d}"
        elif arm == "sesppf":
            assert d >= 5, f"{arm}: SE 未进入导出图 delta={d}"
        else:
            assert abs(d) <= 2, f"{arm}: base 图节点异常 delta={d}"
        print(f"NODE_DELTA {arm} vs base262 = {d}", flush=True)
    print("R16_EXPORT_DONE", flush=True)


if __name__ == "__main__":
    main()