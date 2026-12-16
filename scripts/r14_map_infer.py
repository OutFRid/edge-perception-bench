#!/usr/bin/env python3
"""R14 · 多模型 COCO 批量推理（模型矩阵 + 混合量化 Pareto 一次过图）。

与 r13_map_infer 的差别：模型清单改为命令行传入，且**所有模型共享同一次
decode + letterbox**——既保证跨模型严格同预处理，又把 9 个模型的板端总耗时
从 9 次独立过图压缩到 1 次（预处理是板端大头）。解码/NMS/类别映射全部复用
r13_map_infer.decode_coco（含修正后的 COCO 非连续 category_id 表）。

用法（板端，先 source set_env.sh）:
    python3 r14_map_infer.py --images /root/epb/coco/val2017 \
        --models fp32=/mnt/e61/workspace/dmd/model/yolov8n.om,q12=/root/epb/models/r14_yolov8n_q12.om \
        --out-dir /root/epb/results/
产出: r14_coco_det_<tag>.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_dms_pipeline import AclContext, AclExecutor, LetterboxPreprocess  # noqa
from r13_map_infer import decode_coco  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="/root/epb/coco/val2017")
    ap.add_argument("--models", required=True, help="tag=path,tag=path,...")
    ap.add_argument("--out-dir", default="/root/epb/results/")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    spec = []
    for item in args.models.split(","):
        tag, _, path = item.partition("=")
        spec.append((tag.strip(), path.strip()))

    files = sorted(Path(args.images).glob("*.jpg"))
    if args.limit:
        files = files[:args.limit]
    print(f"images: {len(files)}  models: {[t for t, _ in spec]}", flush=True)

    pre = LetterboxPreprocess(imgsz=640)
    ctx = AclContext()
    execs = {}
    for tag, om in spec:
        if not Path(om).exists():
            print(f"[skip missing] {tag}: {om}", flush=True)
            continue
        execs[tag] = AclExecutor(ctx, om)
        print(f"loaded {tag} out_dims={execs[tag].out_dims}", flush=True)

    out = {t: [] for t in execs}
    t_all = time.perf_counter()
    for i, f in enumerate(files):
        frame = cv2.imread(str(f))
        if frame is None:
            continue
        h0, w0 = frame.shape[:2]
        tensor, r, pad = pre(frame)
        image_id = int(f.stem)
        for tag, m in execs.items():
            outputs, _ = m.execute([tensor])
            dets = decode_coco(outputs[0], r, pad, (w0, h0))
            out[tag].extend({**d, "image_id": image_id} for d in dets)
        if (i + 1) % 500 == 0:
            el = time.perf_counter() - t_all
            print(f"[{i + 1}/{len(files)}] {el:.0f}s ({el / (i + 1) * 1000:.1f} ms/img "
                  f"for {len(execs)} models)", flush=True)

    for t, m in execs.items():
        m.destroy()
    ctx.destroy()

    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    for tag, dets in out.items():
        p = od / f"r14_coco_det_{tag}.json"
        p.write_text(json.dumps(dets))
        print(f"wrote {p}  ({len(dets)} detections)")
    print("R14_MAP_INFER_DONE", flush=True)


if __name__ == "__main__":
    main()
