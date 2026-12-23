# -*- coding: utf-8 -*-
"""R14 · T3 真实视频流 E2E：DVPP 预处理 vs OpenCV 预处理同口径对照（板端）。

复用 r14_e2e_stream 的供帧/消费/统计结构（30fps 节拍、覆盖式队列丢帧计），
仅替换 preprocess：--pre cv = LetterboxPreprocess（R14 基线口径）；
--pre dvpp = DvppLetterbox（resize offload 到 VPC，paste/normalize 仍 Host）。
首帧额外做 uint8 resize 数值对照（DVPP 双线性 vs cv2 双线性，R7 结论复核）。
用法（板端）: python3 r16_e2e_dvpp.py --om models/r14_yolov8n_q12.om \
    --pre dvpp --n-clips 2 --seconds 120 --json results/r16_e2e_dvpp.json
"""
import argparse
import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_dms_pipeline import AclContext, AclExecutor, LetterboxPreprocess  # noqa
from r14_e2e_stream import CoverQueue, producer, postprocess, pct  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--om", required=True)
    ap.add_argument("--pre", choices=["cv", "dvpp"], required=True)
    ap.add_argument("--clips-dir", default="/mnt/e61/workspace/dmd/gA")
    ap.add_argument("--n-clips", type=int, default=2)
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--target-fps", type=float, default=30.0)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    vids = sorted(Path(args.clips_dir).glob("*/*/*_mosaic.avi"))[: args.n_clips]
    if len(vids) < args.n_clips:
        vids = sorted(Path(args.clips_dir).glob("**/*.avi"))[: args.n_clips]
    assert vids, f"no clips under {args.clips_dir}"
    print("clips:", [v.name for v in vids], "pre:", args.pre)

    ctx = AclContext()
    model = AclExecutor(ctx, args.om)
    if args.pre == "dvpp":
        from r16_dvpp_pre import DvppLetterbox
        pre = DvppLetterbox(imgsz=640)
    else:
        pre = LetterboxPreprocess(imgsz=640)

    stage = {"pre": [], "infer": [], "post": [], "e2e": []}
    pstats = {"decode_ms": []}
    queues = [CoverQueue() for _ in vids]
    stop = threading.Event()
    plog = []
    ths = [threading.Thread(target=producer, args=(str(v), q, args.target_fps, stop, plog, pstats),
                            daemon=True) for v, q in zip(vids, queues)]
    for t in ths:
        t.start()

    lat_ring = deque(maxlen=2000)
    numeric_check = None
    done = 0
    t_start = time.perf_counter()
    time.sleep(1.0)
    t_meas = time.perf_counter()
    while time.perf_counter() - t_meas < args.seconds:
        for q in queues:
            got = q.get()
            if got is None:
                continue
            t_in = time.perf_counter()
            frame = got
            h0, w0 = frame.shape[:2]
            t0 = time.perf_counter()
            tensor, r, pad = pre(frame)
            t1 = time.perf_counter()
            if numeric_check is None and args.pre == "dvpp":
                nw, nh = int(round(w0 * r)), int(round(h0 * r))
                cvr = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
                diff = np.abs(pre.last_resized.astype(np.int16) - cvr.astype(np.int16))
                numeric_check = {"max_abs_diff": int(diff.max()),
                                 "mean_abs_diff": round(float(diff.mean()), 3),
                                 "pixels_mismatch_gt2": int((diff > 2).sum())}
            outputs, _ = model.execute([tensor])
            t2 = time.perf_counter()
            postprocess(outputs[0], r, pad, (w0, h0))
            t3 = time.perf_counter()
            stage["pre"].append((t1 - t0) * 1000)
            stage["infer"].append((t2 - t1) * 1000)
            stage["post"].append((t3 - t2) * 1000)
            stage["e2e"].append((t3 - t_in) * 1000)
            lat_ring.append((t3 - t_in) * 1000)
            done += 1
    t_end = time.perf_counter()
    stop.set()
    for t in ths:
        t.join(timeout=2)

    arrived = sum(q.arrived for q in queues)
    dropped = sum(q.dropped_overwrite for q in queues)
    wall = t_end - t_meas
    per_stream = args.n_clips * args.target_fps
    out = {
        "om": args.om, "pre": args.pre, "n_clips": args.n_clips,
        "target_fps": args.target_fps, "seconds": round(wall, 1),
        "frames_arrived": arrived, "frames_done": done,
        "frames_dropped_overwrite": dropped,
        "drop_rate_pct": round(100 * dropped / arrived, 2) if arrived else None,
        "throughput_fps_total": round(done / wall, 2),
        "throughput_fps_per_stream": round(done / wall / args.n_clips, 2),
        "realtime_achieved_pct": round(100 * done / (per_stream * wall), 2) if wall else None,
        "stage_ms": {k: {"mean": round(float(np.mean(v)), 2), "p95": pct(v, 95)}
                     for k, v in stage.items() if v},
        "e2e_latency_ms": {"p50": pct(list(lat_ring), 50), "p95": pct(list(lat_ring), 95),
                           "p99": pct(list(lat_ring), 99)},
        "supply_fps_per_stream": round(arrived / (t_end - t_start), 2),
        "decode_ms_mean": round(float(np.mean(pstats["decode_ms"])), 2) if pstats["decode_ms"] else None,
        "pre_numeric_check_vs_cv2": numeric_check,
        "producer_errors": plog,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))

    if args.pre == "dvpp":
        pre.destroy()
    model.destroy()
    ctx.destroy()


if __name__ == "__main__":
    main()