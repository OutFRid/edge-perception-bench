#!/usr/bin/env python3
"""R13 · 修复 det 结果文件的 category_id 映射（离线重映射，免重跑板端推理）。

bug：r13_map_infer.py 曾把模型类索引直接写成 idx+1；正确应为 ultralytics
COCO 80 类索引 -> COCO category_id 表（1..11,13,...,91，跳过 12/26/29/30... ）。
"""
import json
import sys
from pathlib import Path

# 权威做法：从 GT 注记文件取 80 个 category_id 升序（ultralytics 类索引按升序对齐），
# 避开手抄表漏项（实测手抄易漏 28/74 等）。
ANN = sys.argv[3] if len(sys.argv) > 3 else "/root/data/coco/annotations/instances_val2017.json"
COCO_IDS = sorted(c["id"] for c in json.loads(Path(ANN).read_text())["categories"])
assert len(COCO_IDS) == 80, f"expect 80 cats, got {len(COCO_IDS)}"
print("coco ids:", COCO_IDS)

src_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/data/coco/det")
dst_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "/root/data/coco/det_fixed")
dst_dir.mkdir(parents=True, exist_ok=True)

bad = 0
for tag in ("fp32", "amct", "modelslim"):
    src = src_dir / f"r13_coco_det_{tag}.json"
    if not src.exists():
        print(f"[skip] {src}")
        continue
    dets = json.loads(src.read_text())
    out = []
    for d in dets:
        old = d["category_id"]
        if old < 1 or old > 80:
            bad += 1
            continue
        d = dict(d)
        d["category_id"] = COCO_IDS[old - 1]
        out.append(d)
    p = dst_dir / f"r13_coco_det_{tag}.json"
    p.write_text(json.dumps(out))
    print(f"{tag}: {len(out)} dets -> {p}")
print("out-of-range skipped:", bad)
