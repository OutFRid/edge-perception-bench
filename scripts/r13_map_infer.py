#!/usr/bin/env python3
"""R13 · COCO val2017 GT-mAP 板端推理（产 COCO detections 结果文件）。

口径对齐 ultralytics val：letterbox 640 / BILINEAR、conf>0.001、
**类内 NMS**（IoU 0.7）、坐标逆映射回原图。三模型（FP32/modelslim/AMCT）
单进程单 ACL context 一次过图（同帧同预处理，延时/精度天然对齐）。

用法（板端，先 source set_env.sh）:
    python3 r13_map_infer.py --images /root/epb/coco/val2017 \
        --out-dir /root/epb/results/
产出: r13_coco_det_<tag>.json（COCO results 格式，供 WSL pycocotools 评分）
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_dms_pipeline import AclContext, AclExecutor, LetterboxPreprocess  # noqa

# ultralytics 80 类索引 -> COCO category_id 表（跳过 12/26/29 等，非连续！）
# 早版误用 idx+1，导致除前 11 类外全部类别错位（已由 scripts/r13_remap_cat.py 离线修正）。
COCO_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19,
           20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38,
           39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
           56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75,
           76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]  # 80 项

MODELS = [
    ("/mnt/e61/workspace/dmd/model/yolov8n.om", "fp32"),
    ("/root/epb/models/yolov8n_s3_int8.om", "modelslim"),
    ("/root/epb/models/yolov8n_amct_int8.om", "amct"),
]


def decode_coco(output, ratio, pad, orig_wh, conf_th=0.001, nms_th=0.7):
    """YOLOv8 输出 84x8400 -> COCO results 条目（类内 NMS，xywh 原图像素）。"""
    o = np.squeeze(output).T                     # (8400, 84)
    boxes, scores = o[:, :4], o[:, 4:]
    cls = np.argmax(scores, 1)
    conf = np.max(scores, 1)
    m = conf > conf_th
    boxes, cls, conf = boxes[m], cls[m], conf[m]
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1, y1 = cx - w / 2, cy - h / 2
    dets = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        nms_in = [[float(x1[i]), float(y1[i]), float(w[i]), float(h[i])] for i in idx]
        keep = cv2.dnn.NMSBoxes(nms_in, conf[idx].tolist(), conf_th, nms_th)
        pl, pt = pad
        ow, oh = orig_wh
        for i in (keep.flatten() if len(keep) else []):
            i = idx[int(i)]
            bx1 = min(max((x1[i] - pl) / ratio, 0), ow)
            by1 = min(max((y1[i] - pt) / ratio, 0), oh)
            bx2 = min(max((x1[i] + w[i] - pl) / ratio, 0), ow)
            by2 = min(max((y1[i] + h[i] - pt) / ratio, 0), oh)
            dets.append({"category_id": COCO_IDS[int(c)],
                         "bbox": [round(float(bx1), 2), round(float(by1), 2),
                                  round(float(bx2 - bx1), 2), round(float(by2 - by1), 2)],
                         "score": round(float(conf[i]), 5)})
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="/root/epb/coco/val2017")
    ap.add_argument("--out-dir", default="/root/epb/results/")
    ap.add_argument("--limit", type=int, default=0, help="0=全部 5000 张")
    args = ap.parse_args()

    files = sorted(Path(args.images).glob("*.jpg"))
    if args.limit:
        files = files[:args.limit]
    print(f"images: {len(files)}")

    pre = LetterboxPreprocess(imgsz=640)
    ctx = AclContext()
    execs = {}
    for om, tag in MODELS:
        if Path(om).exists():
            execs[tag] = AclExecutor(ctx, om)
            print(f"loaded {tag}: out_dims={execs[tag].out_dims}")

    out = {t: [] for t in execs}
    t_all = time.perf_counter()
    for i, f in enumerate(files):
        frame = cv2.imread(str(f))
        if frame is None:
            print(f"[skip] {f}")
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
            print(f"[{i + 1}/{len(files)}] {el:.0f}s ({el / (i + 1) * 1000:.1f} ms/img)",
                  flush=True)

    for t, m in execs.items():
        m.destroy()
    ctx.destroy()

    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    for tag, dets in out.items():
        p = od / f"r13_coco_det_{tag}.json"
        p.write_text(json.dumps(dets))
        print(f"wrote {p}  ({len(dets)} detections)")


if __name__ == "__main__":
    main()
