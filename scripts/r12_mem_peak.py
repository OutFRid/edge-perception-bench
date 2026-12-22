"""R12 · 内存峰值补采（开题报告 3.2(4)/6.2.1 承诺的「内存峰值」此前无数据）。

双口径：
  device 侧 —— 轮询 npu-smi info 的 Memory-Usage(MB)，取推理期间峰值与加载前后差值；
  host 侧   —— /proc/self/status 的 VmRSS 与 VmHWM（进程常驻内存峰值）。

诚实边界：
  1. npu-smi 的 Memory-Usage 是**整卡**占用（含 runtime 预留与其他进程），分辨率 1 MB，
     因此绝对值不可当作「本模型占用」，只有**同一进程内的差值**有意义；
  2. 采样间隔 0.2 s，短于间隔的瞬时尖峰可能漏采，峰值是**下界**；
  3. 一次进程只测一个 OM（acl.init/finalize 不可在同进程重复调用）。

用法（板端，先 source set_env.sh）:
    python3 r12_mem_peak.py --om /mnt/e61/workspace/dmd/model/yolov8n.om \
        --tag yolov8n_fp32 --iters 600 --json /root/epb/results/r12_mem_fp32.json
"""

import argparse
import json
import re
import subprocess
import threading
import time
from pathlib import Path

ACL_SUCCESS = 0
H2D, D2H = 1, 2


def _check(r, m=""):
    if r != ACL_SUCCESS:
        raise RuntimeError(f"ACL error {r}: {m}")


def device_mem_mb():
    """解析 npu-smi info 第二行的 Memory-Usage：used / total（MB）。"""
    txt = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                         timeout=20).stdout
    # 实测行格式：| 0  0 | NA | <AICore%>  <used> / <total> |（AICore 与内存在同一栏）
    m = re.search(r"\|\s*0\s+0\s+\|[^|]*\|\s*\d+\s+(\d+)\s*/\s*(\d+)", txt)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def host_mem_kb():
    d = {}
    for ln in Path("/proc/self/status").read_text().splitlines():
        if ln.startswith(("VmRSS:", "VmHWM:")):
            k, v = ln.split(":", 1)
            d[k] = int(v.strip().split()[0])
    return d


class Sampler(threading.Thread):
    """后台轮询 device 内存，记录峰值与时间线。"""

    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_flag = threading.Event()
        self.samples = []
        self.peak = None
        self.total = None
        self.t0 = time.perf_counter()

    def run(self):
        while not self.stop_flag.is_set():
            used, total = device_mem_mb()
            if used is not None:
                self.peak = used if self.peak is None else max(self.peak, used)
                self.total = total
                self.samples.append({"t_sec": round(time.perf_counter() - self.t0, 2),
                                     "device_used_mb": used})
            self.stop_flag.wait(self.interval)

    def stop(self):
        self.stop_flag.set()
        self.join(timeout=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--om", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    import numpy as np
    import acl

    idle_used, idle_total = device_mem_mb()
    host_before = host_mem_kb()

    _check(acl.init(""))
    _check(acl.rt.set_device(0))
    ctx, ret = acl.rt.create_context(0)
    _check(ret, "create_context")
    after_init_used, _ = device_mem_mb()

    mid, ret = acl.mdl.load_from_file(args.om)
    _check(ret, "load_from_file")
    after_load_used, _ = device_mem_mb()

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

    host_in = [np.frombuffer(bytes(sz), dtype=np.uint8) for sz in in_sizes]
    host_out = [np.zeros(sz, dtype=np.uint8) for sz in out_sizes]

    def one_iter():
        for i, sz in enumerate(in_sizes):
            _check(acl.rt.memcpy(in_dev[i], sz, host_in[i].ctypes.data, sz, H2D))
        _check(acl.mdl.execute(mid, in_ds, out_ds))
        _check(acl.rt.synchronize_stream(0))
        for i, sz in enumerate(out_sizes):
            _check(acl.rt.memcpy(host_out[i].ctypes.data, sz, out_dev[i], sz, D2H))

    for _ in range(args.warmup):
        one_iter()

    sampler = Sampler()
    sampler.start()
    t0 = time.perf_counter()
    for _ in range(args.iters):
        one_iter()
    exec_sec = time.perf_counter() - t0
    sampler.stop()
    host_during = host_mem_kb()

    for ds in (in_ds, out_ds):
        acl.mdl.destroy_dataset(ds)
    for b in in_bufs + out_bufs:
        acl.destroy_data_buffer(b)
    for p in in_dev + out_dev:
        acl.rt.free(p)
    acl.mdl.unload(mid)
    acl.mdl.destroy_desc(desc)
    after_unload_used, _ = device_mem_mb()
    acl.rt.reset_device(0)
    acl.finalize()

    res = {
        "round": "R12",
        "date": "2026-12-22",
        "tag": args.tag,
        "om": args.om,
        "om_file_mb": round(Path(args.om).stat().st_size / 1048576, 2),
        "iters": args.iters,
        "warmup": args.warmup,
        "exec_seconds": round(exec_sec, 2),
        "fps": round(args.iters / exec_sec, 1),
        "input_bytes": in_sizes,
        "output_bytes": out_sizes,
        "device_mem_mb": {
            "total": idle_total,
            "idle_before_init": idle_used,
            "after_acl_init": after_init_used,
            "after_model_load": after_load_used,
            "peak_during_exec": sampler.peak,
            "after_unload": after_unload_used,
            "delta_load_minus_idle": (after_load_used - idle_used
                                      if None not in (after_load_used, idle_used) else None),
            "delta_peak_minus_idle": (sampler.peak - idle_used
                                      if None not in (sampler.peak, idle_used) else None),
        },
        "host_mem_kb": {
            "before_init": host_before,
            "during_exec": host_during,
            "vmhwm_peak": host_during.get("VmHWM"),
        },
        "device_sample_interval_sec": 0.2,
        "device_samples": sampler.samples,
        "caveats": [
            "npu-smi Memory-Usage is whole-device (runtime reserved + other processes), 1 MB resolution; "
            "only in-process deltas are attributable to this model",
            "0.2 s polling may miss sub-interval spikes; reported peak is a lower bound",
            "host VmHWM is process-lifetime peak RSS, includes numpy/ACL libs, not model-only",
        ],
    }
    p = Path(args.json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    d = res["device_mem_mb"]
    print(f"[{args.tag}] device idle={d['idle_before_init']}MB "
          f"after_load={d['after_model_load']}MB peak={d['peak_during_exec']}MB "
          f"delta_peak={d['delta_peak_minus_idle']}MB | "
          f"host VmHWM={res['host_mem_kb']['vmhwm_peak']}KB fps={res['fps']}", flush=True)
    print("saved ->", p, flush=True)


if __name__ == "__main__":
    main()
