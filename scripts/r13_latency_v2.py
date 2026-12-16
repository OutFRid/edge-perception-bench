"""R13 · 延时统计重测（学术口径升级版 bench_latency_acl）。

相对 R8 口径的三点升级：
  1. 5 轮 × 200 iters + 显式 warmup 50：轮间独立性可查（跨轮 std 对比轮内 std）
  2. 统计量补齐 std / p99（R8 只有 mean/median/p95/min/max）
  3. 每轮前后采样 npu-smi 温度/功耗/AICore + CPU 调频 governor，测量环境入档

用法（板端，先 source set_env.sh）:
    python3 r13_latency_v2.py --json /root/epb/results/r13_latency_v2.json
默认测 yolov8n 三路线（FP32 / modelslim / AMCT INT8）。
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ACL_SUCCESS = 0
H2D, D2H = 1, 2

DEFAULT_OMS = [
    ("/mnt/e61/workspace/dmd/model/yolov8n.om", "yolov8n_fp32"),
    ("/root/epb/models/yolov8n_s3_int8.om", "yolov8n_int8_modelslim"),
    ("/root/epb/models/yolov8n_amct_int8.om", "yolov8n_int8_amct"),
]


def _check(r, m=""):
    if r != ACL_SUCCESS:
        raise RuntimeError(f"ACL error {r}: {m}")


def sample_env():
    """采集板端测量环境：NPU 温度/功耗/AICore%、CPU 频率与 governor、热区。"""
    out = {"npu": {}, "cpu": {}, "thermal": {}}
    try:
        txt = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                             timeout=20).stdout
        m = re.search(r"\|\s*\d+\s+310B\d*\s+\|\s+\w+\s+\|\s+([\d.]+)\s+([\d.]+)", txt)
        if m:
            out["npu"]["power_w"], out["npu"]["temp_c"] = float(m.group(1)), float(m.group(2))
        m = re.search(r"\|\s+0\s+0\s+\|\s+\w+\s+\|\s+(\d+)\s", txt)
        if m:
            out["npu"]["aicore_pct"] = int(m.group(1))
    except Exception as e:  # 采样失败不阻断测量，只记录
        out["npu_error"] = repr(e)
    try:
        cpuinfo = Path("/sys/devices/system/cpu/cpu0/cpufreq")
        out["cpu"]["governor"] = (cpuinfo / "scaling_governor").read_text().strip()
        out["cpu"]["cur_freq_khz"] = int((cpuinfo / "scaling_cur_freq").read_text())
    except Exception as e:
        out["cpu_error"] = repr(e)
    try:
        for tz in Path("/sys/class/thermal").glob("thermal_zone*"):
            try:
                out["thermal"][(tz / "type").read_text().strip()] = \
                    int((tz / "temp").read_text()) / 1000.0
            except Exception:
                pass
    except Exception as e:
        out["thermal_error"] = repr(e)
    return out


def stat(x):
    sx = sorted(x)
    return {
        "mean": round(statistics.mean(x), 3),
        "std": round(statistics.stdev(x), 3) if len(x) > 1 else 0.0,
        "p50": round(sx[int(len(sx) * 0.50) - 1], 3),
        "p95": round(sx[int(len(sx) * 0.95) - 1], 3),
        "p99": round(sx[int(len(sx) * 0.99) - 1], 3),
        "min": round(sx[0], 3),
        "max": round(sx[-1], 3),
    }


def bench_one(om_path, tag, iters, rounds, warmup, keep_raw=False):
    import acl
    _check(acl.init(""))
    _check(acl.rt.set_device(0))
    ctx, ret = acl.rt.create_context(0)
    _check(ret, "create_context")

    mid, ret = acl.mdl.load_from_file(om_path)
    _check(ret, "load_from_file")
    desc = acl.mdl.create_desc()
    _check(acl.mdl.get_desc(desc, mid), "get_desc")
    in_sizes = [acl.mdl.get_input_size_by_index(desc, i)
                for i in range(acl.mdl.get_num_inputs(desc))]
    out_sizes = [acl.mdl.get_output_size_by_index(desc, i)
                 for i in range(acl.mdl.get_num_outputs(desc))]

    in_dev, out_dev, in_bufs, out_bufs = [], [], [], []
    for sz in in_sizes:
        p, _ = acl.rt.malloc(sz, 0)
        in_dev.append(p)
        in_bufs.append(acl.create_data_buffer(p, sz))
    for sz in out_sizes:
        p, _ = acl.rt.malloc(sz, 0)
        out_dev.append(p)
        out_bufs.append(acl.create_data_buffer(p, sz))
    in_ds = acl.mdl.create_dataset()
    for b in in_bufs:
        _check(acl.mdl.add_dataset_buffer(in_ds, b)[1])
    out_ds = acl.mdl.create_dataset()
    for b in out_bufs:
        _check(acl.mdl.add_dataset_buffer(out_ds, b)[1])

    host_in = [np_rand(sz) for sz in in_sizes]
    host_out_bufs = [np_zero(sz) for sz in out_sizes]

    def do_h2d():
        for i, sz in enumerate(in_sizes):
            _check(acl.rt.memcpy(in_dev[i], sz, host_in[i].ctypes.data, sz, H2D))

    def do_exec_sync():
        _check(acl.mdl.execute(mid, in_ds, out_ds))
        _check(acl.rt.synchronize_stream(0))

    def do_d2h():
        for i, sz in enumerate(out_sizes):
            _check(acl.rt.memcpy(host_out_bufs[i].ctypes.data, sz, out_dev[i], sz, D2H))

    for _ in range(warmup):
        do_h2d(); do_exec_sync(); do_d2h()

    rounds_out, all_comp, all_h2d, all_d2h = [], [], [], []
    for r in range(rounds):
        env_pre = sample_env()
        t_comp, t_h2d, t_d2h = [], [], []
        for _ in range(iters):
            t0 = time.perf_counter(); do_h2d(); t1 = time.perf_counter()
            do_exec_sync(); t2 = time.perf_counter()
            do_d2h(); t3 = time.perf_counter()
            t_h2d.append((t1 - t0) * 1000)
            t_comp.append((t2 - t1) * 1000)
            t_d2h.append((t3 - t2) * 1000)
        env_post = sample_env()
        rc, rh, rd = stat(t_comp), stat(t_h2d), stat(t_d2h)
        rounds_out.append({"round": r, "compute_ms": rc, "h2d_ms": rh, "d2h_ms": rd,
                           "total_infer_ms": round(rc["mean"] + rh["mean"] + rd["mean"], 3),
                           "env_pre": env_pre, "env_post": env_post})
        all_comp += t_comp; all_h2d += t_h2d; all_d2h += t_d2h
        print(f"[{tag}] round {r}: compute={rc['mean']:.3f}+-{rc['std']:.3f} "
              f"total={rounds_out[-1]['total_infer_ms']:.3f} ms", flush=True)

    sc, sh, sd = stat(all_comp), stat(all_h2d), stat(all_d2h)
    total = sc["mean"] + sh["mean"] + sd["mean"]
    # 跨轮均值散布：轮间 mean 的 std（区分"轮内抖动"与"轮间漂移/热效应"）
    comp_means = [r["compute_ms"]["mean"] for r in rounds_out]
    result = {
        "om": str(om_path), "tag": tag, "in_bytes": in_sizes, "out_bytes": out_sizes,
        "iters_per_round": iters, "rounds": rounds, "warmup": warmup,
        "compute_ms": sc, "h2d_ms": sh, "d2h_ms": sd,
        "total_infer_ms": round(total, 3), "fps": round(1000 / total, 1),
        "cross_round_compute_std": round(statistics.stdev(comp_means), 3),
        "rounds_detail": rounds_out,
    }
    if keep_raw:
        result["raw_compute_ms"] = [round(x, 3) for x in all_comp]
        result["raw_h2d_ms"] = [round(x, 3) for x in all_h2d]
        result["raw_d2h_ms"] = [round(x, 3) for x in all_d2h]

    for ds in (in_ds, out_ds):
        acl.mdl.destroy_dataset(ds)
    for b in in_bufs + out_bufs:
        acl.destroy_data_buffer(b)
    for p in in_dev + out_dev:
        acl.rt.free(p)
    acl.mdl.unload(mid)
    acl.mdl.destroy_desc(desc)
    acl.rt.destroy_context(ctx)
    acl.rt.reset_device(0)
    acl.finalize()
    return result


def np_rand(sz):
    import numpy as np
    return np.frombuffer(bytes(sz), dtype=np.uint8)


def np_zero(sz):
    import numpy as np
    return np.zeros(sz, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="/root/epb/results/r13_latency_v2.json")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--keep-raw", action="store_true", help="逐次原始值入档（文件大）")
    ap.add_argument("--oms", nargs="*", default=None,
                    help="覆盖默认 OM 列表，格式 path:tag")
    args = ap.parse_args()

    oms = DEFAULT_OMS
    if args.oms:
        oms = [tuple(s.rsplit(":", 1)) for s in args.oms]

    results = []
    for om, tag in oms:
        if not Path(om).exists():
            print(f"SKIP missing OM: {om}", file=sys.stderr)
            continue
        results.append(bench_one(om, tag, args.iters, args.rounds, args.warmup,
                                 keep_raw=args.keep_raw))
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"saved -> {p}", flush=True)


if __name__ == "__main__":
    main()
