#!/usr/bin/env python3
"""R13 · COCO GT-mAP 评分（WSL 侧，pycocotools 标准口径）。

输入：板端 r13_coco_det_<tag>.json × N + instances_val2017.json
输出：每模型 mAP@0.5:0.95 / mAP@0.5 / mAP75 / AP_small/med/large，
      另单列 person 类（与 DMD 场景相关）。FP32 用于对齐 ultralytics
      官方 yolov8n 报告值（≈37.3 / 51.7），验证管线本身。

用法（WSL）:
    python3 r13_map_score.py --ann ~/data/coco/val2017/annotations/instances_val2017.json \
        --det-dir results/doc/
"""
import argparse
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate(coco_gt, dets, tag, cat_ids=None):
    coco_dt = coco_gt.loadRes(dets)
    ce = COCOeval(coco_gt, coco_dt, "bbox")
    if cat_ids:
        ce.params.catIds = cat_ids
    ce.evaluate()
    ce.accumulate()
    ce.summarize()
    stat = ce.stats
    return {
        "tag": tag + ("_person_only" if cat_ids else ""),
        "mAP_50_95": round(stat[0] * 100, 2),
        "mAP_50": round(stat[1] * 100, 2),
        "mAP_75": round(stat[2] * 100, 2),
        "AP_small": round(stat[3] * 100, 2),
        "AP_medium": round(stat[4] * 100, 2),
        "AP_large": round(stat[5] * 100, 2),
        "n_dets": len(dets),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--json", default=None, help="汇总输出（默认 det-dir/r13_map_coco.json）")
    args = ap.parse_args()

    coco_gt = COCO(args.ann)
    rows = []
    for p in sorted(Path(args.det_dir).glob("r13_coco_det_*.json")):
        tag = p.stem.replace("r13_coco_det_", "")
        dets = json.loads(p.read_text())
        if not dets:
            print(f"[{tag}] EMPTY detections -> mAP 0（如 modelslim 预期崩坏，如实记录）")
            rows.append({"tag": tag, "mAP_50_95": 0.0, "mAP_50": 0.0, "n_dets": 0})
            continue
        print(f"\n===== [{tag}] all 80 classes =====")
        rows.append(evaluate(coco_gt, dets, tag))
        print(f"\n===== [{tag}] person only (cat 1) =====")
        rows.append(evaluate(coco_gt, dets, tag, cat_ids=[1]))

    out = Path(args.json or Path(args.det_dir) / "r13_map_coco.json")
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nsummary -> {out}")
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
