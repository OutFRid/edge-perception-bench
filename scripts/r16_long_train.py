# -*- coding: utf-8 -*-
"""R14 · T2 训练长度复核（WSL torch214 环境）：同 20000 子集、50 epochs 两臂。

目的：裁决 R13「CA@SPPF 无增益」是否为欠训练假象——注意力门控可能需要更长
schedule 才收敛。除 epochs=50 外与 R13 协议逐字一致（cos_lr 随 epochs 拉伸）。
产物：/root/r16/weights_longbase.pt / weights_longca.pt
用法: python3 r16_long_train.py [--epochs 50]
"""
import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from r15_ca_module import make_ca_trainer

ROOT = Path("/root/r15")
DATA = "/root/data/coco/subset20k/data.yaml"
OUT = Path("/root/r16")


def find_pt():
    for cand in ["/root/yolov8n.pt", "/root/quant/yolov8n.pt", "/mnt/g/Git_repo/yolov8n.pt"]:
        if Path(cand).exists():
            return cand
    raise SystemExit("NO_PT_FOUND")


def train_arm(arm, epochs):
    print(f"=== train {arm} epochs={epochs} (long-schedule recheck) ===", flush=True)
    assert torch.cuda.is_available(), "CUDA not available"
    n = len(list(Path("/root/data/coco/subset20k/images").glob("*.jpg")))
    if n != 20000:
        raise SystemExit(f"SUBSET_NOT_READY: {n}/20000 images")
    model = YOLO(find_pt())
    kw = {}
    if arm == "longca":
        kw["trainer"] = make_ca_trainer()
    model.train(
        data=DATA,
        epochs=epochs, imgsz=640, batch=16, seed=0,
        workers=8, device=0, val=False, lr0=0.001, cos_lr=True,
        warmup_epochs=1.0,
        project=str(OUT / "runs"), name=f"long_{arm}", exist_ok=True,
        verbose=True, **kw,
    )
    best = OUT / "runs" / f"long_{arm}" / "weights" / "best.pt"
    last = OUT / "runs" / f"long_{arm}" / "weights" / "last.pt"
    src = best if best.exists() else last
    shutil.copy(src, OUT / f"weights_{arm}.pt")
    print(f"[{arm}] weights -> {OUT / f'weights_{arm}.pt'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in ("longbase", "longca"):
        train_arm(arm, args.epochs)
    print("LONG_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()