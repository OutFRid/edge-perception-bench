#!/bin/bash
# R14 · 生成 COCO 标定集（val2017 前 300 张，letterbox 640 float32 raw bin）
# 口径：标定用 0001-0300，评测用 0301-5000（剔除标定图，避免泄漏）。
set -e
export HOME=/root
OUT=/root/amct/calib_coco300
mkdir -p "$OUT"
python3 - <<'PY'
import sys, glob, os
import cv2, numpy as np
sys.path.insert(0, "/mnt/g/Git_repo/edge-perception-bench/scripts")
from infer_dms_pipeline import LetterboxPreprocess

files = sorted(glob.glob("/root/data/coco/val2017/*.jpg"))[:300]
pre = LetterboxPreprocess(imgsz=640)
out = "/root/amct/calib_coco300"
n = 0
for i, p in enumerate(files):
    img = cv2.imread(p)
    if img is None:
        continue
    t, _, _ = pre(img)                      # (1,3,640,640) float32
    t.astype(np.float32).tofile(f"{out}/{n:04d}.bin")
    n += 1
print(f"calib bins: {n}  (from {len(files)} candidates)")
PY
ls "$OUT" | wc -l
du -sh "$OUT"
echo CALIB_SET_DONE
