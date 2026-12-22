# -*- coding: utf-8 -*-
"""R13 · CA 训练对照的数据准备（WSL 侧）。

口径：COCO train2017 按 file_name 排序取前 20000 张作 fine-tune 子集（确定性、可复现），
与 val2017 完全不相交 → 板端 COCO 5000 评分无泄漏。
产出：
  /root/data/coco/subset20k/images/          图片（由 xargs curl 并行下载填充）
  /root/data/coco/subset20k/labels/*.txt     YOLO 格式标注（本脚本生成）
  /root/data/coco/subset20k/urls.txt         官方 S3 逐图 URL（images.cocodataset.org）
  /root/data/coco/subset20k/data.yaml        ultralytics 数据配置
  /root/r15/subset_manifest.json             子集清单（入仓库留痕）
"""
import json
import os
from collections import defaultdict

COCO = "/root/data/coco"
ROOT = os.path.join(COCO, "subset20k")
N = 20000

ann = json.load(open(os.path.join(COCO, "annotations/instances_train2017.json"), encoding="utf-8"))
cats = sorted(ann["categories"], key=lambda c: c["id"])
cid2idx = {c["id"]: i for i, c in enumerate(cats)}
imgs = sorted(ann["images"], key=lambda im: im["file_name"])[:N]
by_img = defaultdict(list)
for a in ann["annotations"]:
    by_img[a["image_id"]].append(a)

os.makedirs(os.path.join(ROOT, "images"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "labels"), exist_ok=True)
urls, manifest = [], []
for im in imgs:
    urls.append("http://images.cocodataset.org/train2017/" + im["file_name"])
    w, h = im["width"], im["height"]
    lines = []
    for a in by_img[im["id"]]:
        if a.get("iscrowd", 0):
            continue
        x, y, bw, bh = a["bbox"]
        cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
        lines.append(f"{cid2idx[a['category_id']]} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
    stem = os.path.splitext(im["file_name"])[0]
    with open(os.path.join(ROOT, "labels", stem + ".txt"), "w") as f:
        f.write("\n".join(lines))
    manifest.append({"file_name": im["file_name"], "id": im["id"], "n_ann": len(lines)})

with open(os.path.join(ROOT, "urls.txt"), "w") as f:
    f.write("\n".join(urls) + "\n")
with open(os.path.join(ROOT, "data.yaml"), "w") as f:
    f.write(f"path: {ROOT}\ntrain: images\nval: {COCO}/val2017\n")
    f.write(f"nc: {len(cats)}\nnames: {json.dumps([c['name'] for c in cats])}\n")
os.makedirs("/root/r15", exist_ok=True)
with open("/root/r15/subset_manifest.json", "w") as f:
    json.dump({"n": N, "rule": "sorted(file_name)[:20000] of train2017",
               "source": "instances_train2017.json", "images": manifest}, f)
print("SUBSET_PREP_DONE", len(imgs), "labels+urls+yaml written")