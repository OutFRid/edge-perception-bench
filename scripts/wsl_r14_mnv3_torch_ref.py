#!/usr/bin/env python3
"""R14 · PyTorch mobilenet_v3_small 参考输出（与板端 OM 同图同预处理）。

目的：构成 PyTorch(float) vs 板端 FP32 OM vs 板端 INT8 OM 三方对照，
分离「量化引入的误差」与「ATC/图编译本身引入的误差」。
预处理与板端严格一致：BGR->RGB, resize(256,256) 双线性, center crop 224,
ImageNet mean/std, NCHW float32。取 sorted() 前 500 张。
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights as W

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
N = 500

files = sorted(Path("/root/data/coco/val2017").glob("*.jpg"))[:N]
assert files, "no coco images"
model = mobilenet_v3_small(weights=W.IMAGENET1K_V1).eval()

rows, logits = [], []
with torch.no_grad():
    for i, p in enumerate(files):
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
        img = img[16:240, 16:240]
        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        t = torch.from_numpy(np.transpose(x, (2, 0, 1))[None])
        lg = model(t).numpy()[0]
        logits.append(lg.astype(np.float32))
        top5 = np.argsort(-lg)[:5]
        rows.append({"image": p.stem, "image_id": int(p.stem),
                     "top1": int(top5[0]), "top5": [int(v) for v in top5],
                     "margin": round(float(lg[top5[0]] - lg[top5[1]]), 4)})
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)

np.savez_compressed("/root/r14/mnv3_torch_logits.npz", np.array(logits, np.float32))
Path("/root/r14/mnv3_torch_ref.json").write_text(json.dumps(rows), encoding="utf-8")
Path("/mnt/g/Git_repo/edge-perception-bench/results/doc/r14_mnv3_torch_ref.json").write_text(
    json.dumps(rows), encoding="utf-8")
print("wrote", len(rows), "rows; logits shape", np.array(logits).shape)
print("torch softmax top1 sample:", [r["top1"] for r in rows[:10]])
