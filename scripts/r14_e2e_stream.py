#!/usr/bin/env python3
"""R14 · 真实视频流 E2E 稳态吞吐与丢帧率（板端运行）。

与 R7「多路并发」的区别：R7 是同一张图反复喂 N 路（纯推理并发），本脚本是
**按 30fps 节拍持续供帧的完整流水线** decode→preprocess→infer→postprocess，
供帧速度固定，处理不过来就丢帧——测的是真实相机接入下的可达吞吐与丢帧率。

结构：每路一个 producer 线程按节拍读帧并压入容量 1 的覆盖式队列（drop-oldest，
等价于「只保留最新帧」的实时策略）；主线程 round-robin 消费。

用法（板端，先 source set_env.sh）:
    python3 r14_e2e_stream.py --om models/yolov8n_amct_int8.om \
        --clips 2 --seconds 120 --target-fps 30 --json results/r14_e2e_2way.json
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


class CoverQueue:
    """容量 1 的覆盖式帧队列：新帧到达挤掉未消费的旧帧（计为丢帧）。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.item = None
        self.arrived = 0
        self.dropped_overwrite = 0

    def put(self, x):
        with self.lock:
            self.arrived += 1
            if self.item is not None:
                self.dropped_overwrite += 1
            self.item = x

    def get(self):
        with self.lock:
            out, self.item = self.item, None
            return out


def producer(cap_path, q, target_fps, stop, log, stats):
    """按节拍供帧：模拟 30fps 相机，不能提前把整段视频灌进队列。"""
    cap = cv2.VideoCapture(cap_path)
    if not cap.isOpened():
        log.append(f"[producer] cannot open {cap_path}")
        return
    interval = 1.0 / target_fps
    nxt = time.perf_counter()
    while not stop.is_set():
        d0 = time.perf_counter()
        ok, frame = cap.read()
        stats["decode_ms"].append((time.perf_counter() - d0) * 1000)
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # 循环播放，保证长跑不断流
            continue
        q.put(frame)
        nxt += interval
        d = nxt - time.perf_counter()
        if d > 0:
            time.sleep(d)
        else:
            nxt = time.perf_counter()             # 落后过多则重置节拍
    cap.release()


def postprocess(output, ratio, pad, orig_wh, conf_th=0.25, nms_th=0.7):
    """与 r13 同口径的简化解码 + 类内 NMS，返回框数（E2E 只关心耗时与可用性）。"""
    o = np.squeeze(output).T
    boxes, scores = o[:, :4], o[:, 4:]
    cls = np.argmax(scores, 1)
    conf = np.max(scores, 1)
    m = conf > conf_th
    boxes, cls, conf = boxes[m], cls[m], conf[m]
    n = 0
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        x, y = boxes[idx, 0] - boxes[idx, 2] / 2, boxes[idx, 1] - boxes[idx, 3] / 2
        inp = [[float(a), float(b), float(w), float(h)]
               for a, b, w, h in zip(x, y, boxes[idx, 2], boxes[idx, 3])]
        keep = cv2.dnn.NMSBoxes(inp, conf[idx].tolist(), conf_th, nms_th)
        n += len(keep.flatten()) if len(keep) else 0
    return n


def pct(vals, p):
    if not vals:
        return None
    return round(float(np.percentile(vals, p)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--om", required=True)
    ap.add_argument("--clips-dir", default="/mnt/e61/workspace/dmd/gA")
    ap.add_argument("--n-clips", type=int, default=2)
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--target-fps", type=float, default=30.0)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    # 取 N 个不同 clip（文件名含 ';'，Python 侧无 shell 转义问题）
    vids = sorted(Path(args.clips_dir).glob("*/*/*_mosaic.avi"))[: args.n_clips]
    if len(vids) < args.n_clips:
        vids = sorted(Path(args.clips_dir).glob("**/*.avi"))[: args.n_clips]
    assert vids, f"no clips under {args.clips_dir}"
    print("clips:", [v.name for v in vids])

    ctx = AclContext()
    model = AclExecutor(ctx, args.om)
    pre = LetterboxPreprocess(imgsz=640)

    stage = {"decode": [], "pre": [], "infer": [], "post": [], "e2e": []}
    pstats = {"decode_ms": []}
    queues = [CoverQueue() for _ in vids]
    stop = threading.Event()
    plog = []
    ths = [threading.Thread(target=producer, args=(str(v), q, args.target_fps, stop, plog, pstats),
                            daemon=True) for v, q in zip(vids, queues)]
    for t in ths:
        t.start()

    stage = {"decode": [], "pre": [], "infer": [], "post": [], "e2e": []}
    lat_ring = deque(maxlen=2000)      # 每帧从入队到处理完的时延
    done = 0
    t_start = time.perf_counter()
    time.sleep(1.0)                     # 让 producer 先填满，进入稳态再计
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
            outputs, _ = model.execute([tensor])
            t2 = time.perf_counter()
            nbox = postprocess(outputs[0], r, pad, (w0, h0))
            t3 = time.perf_counter()
            stage["pre"].append((t1 - t0) * 1000)
            stage["infer"].append((t2 - t1) * 1000)
            stage["post"].append((t3 - t2) * 1000)
            stage["e2e"].append((t3 - t_in) * 1000)
            lat_ring.append((t3 - t_in) * 1000)   # 单位 ms（早版漏乘 1000，p50 读成 0.05）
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
        "om": args.om, "n_clips": args.n_clips, "target_fps": args.target_fps,
        "seconds": round(wall, 1),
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
        "producer_errors": plog,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))

    model.destroy()
    ctx.destroy()


if __name__ == "__main__":
    main()
