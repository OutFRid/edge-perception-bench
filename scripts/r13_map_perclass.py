#!/usr/bin/env python3
"""R13 · 逐类别 AP 诊断：判定板端 FP32 OM 是原始 COCO 权还是域微调权。

用法（WSL）:
    python3 r13_map_perclass.py --gt /root/data/coco/annotations/instances_val2017.json \
        --det-dir /root/data/coco/det --out /tmp/r13_perclass.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

NAMES = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow",
    22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe", 27: "backpack",
    33: "car(app)", 38: "skateboard", 40: "tie", 41: "sandal", 43: "cup",
    46: "bottle", 51: "TV", 56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 62: "toilet", 63: "tv", 64: "laptop", 66: "cell phone",
    67: "microwave", 69: "book", 71: "clock", 72: "vase", 73: "scissors",
    74: "teddy bear", 75: "hair drier", 76: "toothbrush",
}


def per_class_ap(gt_path, det_path):
    gt = COCO(gt_path)
    dt = gt.loadRes(det_path)
    ce = COCOeval(gt, dt, "bbox")
    ce.params.maxDets = [100, 300, 1000]
    ce.evaluate()
    ce.accumulate()
    ce.summarize()          # stats 只在 summarize() 里填充，不调则 ce.stats 为空
    # precision: [T(10), I(40), K(cat), A(100), M(3 maxDets)]
    p = ce.eval["precision"]
    iou50 = 0  # IoU threshold index for 0.50
    ap = {}
    for k, cat in enumerate(ce.params.catIds):
        pk = p[iou50, :, k, :, 2]          # recall axis, maxDets=1000
        pk = pk[pk > -1]
        ap[int(cat)] = float(pk.mean() * 100) if len(pk) else 0.0
    return ap, ce.stats


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--gt", default="/root/data/coco/annotations/instances_val2017.json")
    ap_.add_argument("--det-dir", default="/root/data/coco/det")
    ap_.add_argument("--tags", default="fp32,amct,modelslim")
    ap_.add_argument("--out", default="/tmp/r13_perclass.json")
    args = ap_.parse_args()

    result = {}
    for tag in args.tags.split(","):
        det = Path(args.det_dir) / f"r13_coco_det_{tag}.json"
        if not det.exists():
            print(f"[skip] {det}")
            continue
        ap, stats = per_class_ap(args.gt, str(det))
        ranked = sorted(ap.items(), key=lambda kv: -kv[1])
        n_nonzero = sum(1 for v in ap.values() if v > 1.0)
        print(f"=== {tag}: mAP50(all)={stats[1]*100:.2f}  nonzero(>1%)类数={n_nonzero}/80")
        for cid, v in ranked[:20]:
            print(f"    {NAMES.get(cid, f'cat{cid}')}({cid}): AP50={v:.1f}")
        result[tag] = {"per_cat_ap50": ap, "n_nonzero": n_nonzero,
                       "stats": [float(s) for s in stats]}
        json.dump(result, open(args.out, "w"), indent=1)
        print(f"  -> partial saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
