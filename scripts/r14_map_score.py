#!/usr/bin/env python3
"""R14 · 多模型 COCO mAP 评分（双口径，防标定泄漏）。

背景：R14 的量化标定集取自 val2017 sorted() 前 300 张（见 wsl_r14_calib_set.sh），
若直接在完整 5000 张上评测，被评模型有 6% 的图见过标定数据，属于轻微泄漏，
且与未见过这些图的对照模型不完全公平。因此本脚本输出两套口径：

  primary   : 剔除前 300 张标定图后的 4700 张 —— 跨模型公平对比用这套
  secondary : 完整 5000 张 —— 与 R13 及 ultralytics 官方报告值可比

每个模型再单列 person 类（DMD 场景相关）。
用法（WSL，先把板端 r14_coco_det_*.json 收到 results/doc/）:
    python3 r14_map_score.py --ann /root/data/coco/annotations/instances_val2017.json \
        --det-dir /mnt/g/Git_repo/edge-perception-bench/results/doc \
        --json  /mnt/g/Git_repo/edge-perception-bench/results/doc/r14_map_coco.json
"""
import argparse
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def score(coco_gt, dets, img_ids=None, cat_ids=None):
    coco_dt = coco_gt.loadRes(dets)
    ce = COCOeval(coco_gt, coco_dt, "bbox")
    if img_ids is not None:
        ce.params.imgIds = sorted(img_ids)
    if cat_ids:
        ce.params.catIds = cat_ids
    ce.evaluate()
    ce.accumulate()
    ce.summarize()
    return ce.stats


def row(tag, scope, cls, stats, n_dets):
    return {
        "tag": tag, "scope": scope, "classes": cls,
        "mAP_50_95": round(stats[0] * 100, 2),
        "mAP_50": round(stats[1] * 100, 2),
        "mAP_75": round(stats[2] * 100, 2),
        "AP_small": round(stats[3] * 100, 2),
        "AP_medium": round(stats[4] * 100, 2),
        "AP_large": round(stats[5] * 100, 2),
        "n_dets": n_dets,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--images", default="/root/data/coco/val2017",
                    help="用于复现 sorted() 前 N 张标定图集合")
    ap.add_argument("--calib-skip", type=int, default=300)
    ap.add_argument("--json", required=True)
    ap.add_argument("--prefix", default="r14_coco_det_")
    args = ap.parse_args()

    coco_gt = COCO(args.ann)
    all_ids = set(coco_gt.getImgIds())
    calib = {int(Path(p).stem) for p in sorted(Path(args.images).glob("*.jpg"))[:args.calib_skip]}
    calib &= all_ids
    keep = sorted(all_ids - calib)
    print(f"images: total={len(all_ids)} calib={len(calib)} eval_primary={len(keep)}")

    rows = []
    for p in sorted(Path(args.det_dir).glob(args.prefix + "*.json")):
        tag = p.stem.replace(args.prefix, "")
        dets = json.loads(p.read_text())
        if not dets:
            print(f"[{tag}] EMPTY detections -> 0")
            rows.append(row(tag, "empty", "all", [0] * 12, 0))
            continue
        print(f"\n===== [{tag}] primary ({len(keep)} imgs, calib excluded) =====")
        rows.append(row(tag, f"no_calib_{len(keep)}", "all",
                        score(coco_gt, dets, img_ids=keep), len(dets)))
        print(f"\n===== [{tag}] primary person-only =====")
        rows.append(row(tag, f"no_calib_{len(keep)}", "person",
                        score(coco_gt, dets, img_ids=keep, cat_ids=[1]), len(dets)))
        print(f"\n===== [{tag}] full 5000 (comparable to R13) =====")
        rows.append(row(tag, "full_5000", "all", score(coco_gt, dets), len(dets)))

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    print("\n\n================ R14 mAP 汇总 ================")
    print(f"{'tag':18} {'scope':14} {'cls':7} {'mAP':>6} {'mAP50':>7} {'mAP75':>7} "
          f"{'APs':>6} {'APm':>6} {'APL':>6}")
    for r in rows:
        print(f"{r['tag']:18} {r['scope']:14} {r['classes']:7} {r['mAP_50_95']:>6.2f} "
              f"{r['mAP_50']:>7.2f} {r['mAP_75']:>7.2f} {r['AP_small']:>6.2f} "
              f"{r['AP_medium']:>6.2f} {r['AP_large']:>6.2f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
