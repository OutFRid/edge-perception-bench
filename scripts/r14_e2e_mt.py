#!/usr/bin/env python3
"""R14 · E2E 流水线瓶颈归因实验：串行消费者 vs 每路一个消费者线程（板端运行）。

动机（诚实修正）：r14_e2e_stream.py 的消费端是**单线程串行** pre→infer→post，
所以「总吞吐 ≈ 1000/(pre+infer+post)」与路数无关——1 路 17.57fps 对上 55.8ms 的
阶段和正是如此。这意味着「多路扩展为负收益」有**一半是测量装置造成的**，而不是
硬件上限。本脚本用同一套供帧/队列/统计口径，只改消费端并发方式做 A/B：

  serial : 与 r14_e2e_stream 一致，主线程串行消费（对照组）
  mt     : 每路一个 consumer 线程做 pre/post，model.execute 用全局锁串行化
           （NPU 单设备，推理必须串行；但 CPU 预处理可吃满多核）

若 mt 明显高于 serial，则瓶颈确证在 CPU 侧且可通过并发改造解决；
若几乎不变，则是 GIL / ACL 调用开销 / NPU 串行的硬上限。
另用 --cv2-threads 控制 OpenCV 内部线程数（默认不动），排查 resize 抢核。

用法（板端，先 source set_env.sh）:
    python3 r14_e2e_mt.py --om /root/epb/models/r14_yolov8n_q12.om \
        --n-clips 4 --seconds 120 --mode mt --json results/r14_e2emt_int8_4way.json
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
from r14_e2e_stream import CoverQueue, pct, postprocess, producer  # noqa


def bind_ctx(ctx, device=0):
    """把主线程创建的 ACL context 绑到当前工作线程。

    实测坑：昇腾运行层的 current context 是**线程局部**的——AclContext 在主线程
    set_device + create_context，工作线程直接调 model.execute 会在第一个
    acl.rt.malloc 就报 ACL 107002（表现为 frames_done=0、吞吐全 0）。
    """
    try:
        ctx.acl.rt.set_device(device)
    except Exception:
        pass                                  # 部分版本 set_device 返回元组，忽略
    ret = ctx.acl.rt.set_context(ctx.context)
    if isinstance(ret, tuple):
        ret = ret[-1]
    if ret != 0:
        raise RuntimeError(f"ACL set_context failed: {ret}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--om", required=True)
    ap.add_argument("--clips-dir", default="/mnt/e61/workspace/dmd/gA")
    ap.add_argument("--n-clips", type=int, default=2)
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--target-fps", type=float, default=30.0)
    ap.add_argument("--mode", choices=("serial", "mt"), default="mt")
    ap.add_argument("--cv2-threads", type=int, default=-1,
                    help="-1=不改用 OpenCV 默认；否则 cv2.setNumThreads(n)")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    if args.cv2_threads >= 0:
        cv2.setNumThreads(args.cv2_threads)
    cv2t = cv2.getNumThreads()

    vids = sorted(Path(args.clips_dir).glob("*/*/*_mosaic.avi"))[: args.n_clips]
    if len(vids) < args.n_clips:
        vids = sorted(Path(args.clips_dir).glob("**/*.avi"))[: args.n_clips]
    assert vids, f"no clips under {args.clips_dir}"
    print(f"clips={[v.name for v in vids]} mode={args.mode} cv2_threads={cv2t}", flush=True)

    ctx = AclContext()
    model = AclExecutor(ctx, args.om)
    pre = LetterboxPreprocess(imgsz=640)
    npu_lock = threading.Lock()
    stop = threading.Event()
    meas = threading.Event()          # 到点才开始统计（跳过预热）
    counters = {"done": 0}
    clock = threading.Lock()
    # 字段含义（订正后）：infer = 排队等锁 + 锁内执行；npu_exec = 纯执行；queue_wait = 两者之差
    stage = {"pre": [], "infer": [], "post": [], "e2e": [],
             "npu_exec": [], "queue_wait": []}
    lat_ring = deque(maxlen=4000)
    pstats = {"decode_ms": []}
    plog = []

    queues = [CoverQueue() for _ in vids]
    prods = [threading.Thread(target=producer,
                              args=(str(v), q, args.target_fps, stop, plog, pstats), daemon=True)
             for v, q in zip(vids, queues)]

    def handle(frame, t_in):
        h0, w0 = frame.shape[:2]
        t0 = time.perf_counter()
        tensor, r, pad = pre(frame)
        t1 = time.perf_counter()
        with npu_lock:                        # NPU 单设备：推理串行
            w0_ = time.perf_counter()
            outputs, _ = model.execute([tensor])
            exec_ms = (time.perf_counter() - w0_) * 1000   # 锁内纯执行时长
        t2 = time.perf_counter()
        # 旧版把 exec_ms 记成 "lock_wait"，命名是错的：t1 取在**取锁之前**，
        # 所以 (t2-t1) 才含排队，真实排队 = (t2-t1) - exec_ms。
        queue_ms = (t2 - t1) * 1000 - exec_ms
        postprocess(outputs[0], r, pad, (w0, h0))
        t3 = time.perf_counter()
        if meas.is_set():
            with clock:
                stage["pre"].append((t1 - t0) * 1000)
                stage["infer"].append((t2 - t1) * 1000)
                stage["post"].append((t3 - t2) * 1000)
                stage["e2e"].append((t3 - t_in) * 1000)
                stage["npu_exec"].append(exec_ms)
                stage["queue_wait"].append(queue_ms)
                lat_ring.append((t3 - t_in) * 1000)
                counters["done"] += 1

    def consumer_serial():
        bind_ctx(ctx)                         # ← 线程局部 context，必须绑
        while not stop.is_set():
            for q in queues:
                got = q.get()
                if got is None:
                    continue
                handle(got, time.perf_counter())

    def consumer_per_stream(q):
        bind_ctx(ctx)                         # ← 线程局部 context，必须绑
        while not stop.is_set():
            got = q.get()
            if got is None:
                time.sleep(0.0005)
                continue
            handle(got, time.perf_counter())

    for t in prods:
        t.start()
    if args.mode == "serial":
        cons = [threading.Thread(target=consumer_serial, daemon=True)]
    else:
        cons = [threading.Thread(target=consumer_per_stream, args=(q,), daemon=True)
                for q in queues]
    for t in cons:
        try:
            t.start()
        except Exception as e:                # 绑失败立刻暴露，而不是静默产出 0
            stop.set()
            raise RuntimeError(f"consumer thread start failed: {e}") from e
    # 前置门：确认消费端真的在工作（有异常会在线程内抛出并打印 traceback）
    time.sleep(3.0)
    if not stage["pre"] and counters["done"] == 0:
        print("WARN: 预热 3s 内没有任何帧被消费，检查上方 traceback", flush=True)

    t_start = time.perf_counter()
    time.sleep(2.0)                       # 预热（含 ACL 首帧）
    meas.set()
    t_meas = time.perf_counter()
    while time.perf_counter() - t_meas < args.seconds:
        time.sleep(0.2)
    t_end = time.perf_counter()
    meas.clear()
    stop.set()
    for t in cons + prods:
        t.join(timeout=3)

    arrived = sum(q.arrived for q in queues)
    dropped = sum(q.dropped_overwrite for q in queues)
    wall = t_end - t_meas
    done = counters["done"]
    per_stream = args.n_clips * args.target_fps
    out = {
        "om": args.om, "mode": args.mode, "cv2_threads": cv2t,
        "n_clips": args.n_clips, "target_fps": args.target_fps,
        "seconds": round(wall, 1),
        "frames_arrived": arrived, "frames_done": done,
        "frames_dropped_overwrite": dropped,
        "drop_rate_pct": round(100 * dropped / arrived, 2) if arrived else None,
        "throughput_fps_total": round(done / wall, 2),
        "throughput_fps_per_stream": round(done / wall / args.n_clips, 2),
        "realtime_achieved_pct": round(100 * done / (per_stream * wall), 2) if wall else None,
        "stage_ms": {k: {"mean": round(float(np.mean(v)), 2), "p95": pct(v, 95)}
                     for k, v in stage.items() if v},
        "e2e_latency_ms": {"p50": pct(list(lat_ring), 50), "p95": pct(list(lat_ring), 95)},
        "npu_queue_share_pct": (round(100 * sum(stage["queue_wait"])
                                      / max(sum(stage["infer"]), 1e-9), 2)
                                if stage["infer"] else None),
        "supply_fps_per_stream": round(arrived / (t_end - t_start), 2),
        "decode_ms_mean": round(float(np.mean(pstats["decode_ms"])), 2) if pstats["decode_ms"] else None,
        "producer_errors": plog,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)

    model.destroy()
    ctx.destroy()
    print("R14_E2E_MT_DONE", flush=True)


if __name__ == "__main__":
    main()
