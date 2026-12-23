# -*- coding: utf-8 -*-
"""R14 · T1 插入位置/模块消融训练（WSL torch214 环境，RTX 4070 SUPER）。

三臂（与 R13 完全同协议：20000 子集 / 15 epochs / 640 / batch16 / seed0 /
optimizer=auto / cos_lr / warmup1 / AMP / deterministic / workers8 / val=False）：
  cap4   : CA@layer6 (C2f P4, 128ch)
  cap5   : CA@layer8 (C2f P5, 256ch, SPPF 前)
  sesppf : SE@layer9 (SPPF, 256ch)
对照：r15base / r15ca（R13 已训，同协议）板端同轮重测。
产物：/root/r16/weights_<arm>.pt + /root/r16/runs/ablation_<arm>/results.csv
用法: python3 r16_abl_train.py [--epochs 15] [--arms cap4 cap5 sesppf]
"""
import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from r16_abl_module import make_attach_trainer

ROOT = Path("/root/r15")          # 复用 R13 子集数据
DATA = "/root/data/coco/subset20k/data.yaml"
OUT = Path("/root/r16")
ARMS = {"cap4": (6, "ca"), "cap5": (8, "ca"), "sesppf": (9, "se")}


def find_pt():
    for cand in ["/root/yolov8n.pt", "/root/quant/yolov8n.pt", "/mnt/g/Git_repo/yolov8n.pt"]:
        if Path(cand).exists():
            return cand
    raise SystemExit("NO_PT_FOUND")


def train_arm(arm, epochs):
    idx, kind = ARMS[arm]
    print(f"=== train {arm}: {kind}@layer{idx} epochs={epochs} ===", flush=True)
    assert torch.cuda.is_available(), "CUDA not available"
    n = len(list(Path("/root/data/coco/subset20k/images").glob("*.jpg")))
    if n != 20000:
        raise SystemExit(f"SUBSET_NOT_READY: {n}/20000 images")
    model = YOLO(find_pt())
    model.train(
        trainer=make_attach_trainer(idx, kind),
        data=DATA,
        epochs=epochs, imgsz=640, batch=16, seed=0,
        workers=8, device=0, val=False, lr0=0.001, cos_lr=True,
        warmup_epochs=1.0,
        project=str(OUT / "runs"), name=f"ablation_{arm}", exist_ok=True,
        verbose=True,
    )
    best = OUT / "runs" / f"ablation_{arm}" / "weights" / "best.pt"
    last = OUT / "runs" / f"ablation_{arm}" / "weights" / "last.pt"
    src = best if best.exists() else last
    shutil.copy(src, OUT / f"weights_{arm}.pt")
    print(f"[{arm}] weights -> {OUT / f'weights_{arm}.pt'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        train_arm(arm, args.epochs)
    print("ABLATION_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()