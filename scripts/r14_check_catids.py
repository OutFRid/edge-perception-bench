#!/usr/bin/env python3
"""R11 · 排查 r14_coco_det_*.json 的 category_id 是否为 COCO 非连续官方表。

判据：官方 val2017 的 80 个类别 id 含大量缺口（12/26/29/30/45/66/68/69/71/74/75/…
均不存在，最大 id = 90）。若检测结果里出现的 id 是 1..80 连续，则说明解码器用了
`idx+1` 的朴素映射，person(1)/bicycle(2)…car 之前的类恰好正确，car 之后整体错位
一格 —— 正是「person mAP 正常、全类 mAP 崩到个位数」的成因。
"""
import json
import sys
from collections import Counter
from pathlib import Path

OFFICIAL = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
            22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
            43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
            62, 63, 64, 65, 67, 70, 72, 73, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86,
            87, 88, 89, 90]

DOC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "doc"

for name in ("r14_coco_det_fp32.json", "r14_coco_det_q12.json", "r14_coco_det_v8sfp32.json"):
    p = DOC / name
    if not p.exists():
        print(f"[skip] {name} not found")
        continue
    dets = json.loads(p.read_text())
    ids = sorted({d["category_id"] for d in dets})
    cnt = Counter(d["category_id"] for d in dets)
    print(f"\n{name}: n={len(dets)} distinct_cat={len(ids)}")
    print(f"  min={ids[0]} max={ids[-1]}  连续1..80? {ids == list(range(1, 81))}")
    print(f"  含官方缺口 id (12/26/29/30/45)? {[i for i in (12, 26, 29, 30, 45) if i in ids]}")
    print(f"  是否全在官方 80 表内? {set(ids) <= set(OFFICIAL)}")
    print(f"  top-8 类别: {cnt.most_common(8)}")
