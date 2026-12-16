"""R13 · 功耗 + 热稳态长跑（边缘设备论文必备的能量维度）。

连续推理 10 min/模型，每 10s 采样 npu-smi（温度/功耗/AICore%）+ 热区，
按窗口对齐吞吐 → 产出 mJ/frame、温升曲线、降频（fps 漂移）证据。

用法（板端，先 source set_env.sh）:
    python3 r13_power_sustained.py --seconds 600 \
        --json /root/epb/results/r13_power_sustained.json
默认对比 yolov8n FP32 vs AMCT INT8（modelslim 精度不可用，不进功耗对比）。
"""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

ACL_SUCCESS = 0
H2D, D2H = 1, 2

DEFAULT_OMS = [
    ("/mnt/e61/workspace/dmd/model/yolov8n.om", "yolov8n_fp32"),
    ("/root/epb/models/yolov8n_amct_int8.om", "yolov8n_int8_amct"),
]


def _check(r, m=""):
    if r != ACL_SUCCESS:
        raise RuntimeError(f"ACL error {r}: {m}")


def npu_smi_fields():
    """解析 npu-smi info：power_w / temp_c / aicore_pct。"""
    txt = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                         timeout=20).stdout
    out = {}
    m = re.search(r"\|\s*\d+\s+310B\d*\s+\|\s+\w+\s+\|\s+([\d.]+)\s+([\d.]+)", txt)
    if m:
        out["power_w"], out["temp_c"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"\|\s+0\s+0\s+\|\s+\w+\s+\|\s+(\d+)\s", txt)
    if m:
        out["aicore_pct"] = int(m.group(1))
    # 热区全量入档（soc/pa 等，找降频触发源）
    for tz in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            out["tz_" + (tz / "type").read_text().strip()] = \
                int((tz / "temp").read_text()) / 1000.0
        except Exception:
            pass
    return out


def run_one(om_path, tag, seconds, sample_interval):
    import numpy as np  # noqa: F401  (与 latency 脚本保持同源依赖面)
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
    import numpy as np
    host_in = [np.frombuffer(bytes(sz), dtype=np.uint8) for sz in in_sizes]
    host_out_bufs = [np.zeros(sz, dtype=np.uint8) for sz in out_sizes]

    def one_iter():
        for i, sz in enumerate(in_sizes):
            _check(acl.rt.memcpy(in_dev[i], sz, host_in[i].ctypes.data, sz, H2D))
        _check(acl.mdl.execute(mid, in_ds, out_ds))
        _check(acl.rt.synchronize_stream(0))
        for i, sz in enumerate(out_sizes):
            _check(acl.rt.memcpy(host_out_bufs[i].ctypes.data, sz, out_dev[i], sz, D2H))

    # 空闲基线（未加载推理前的功耗参考）——加载后先 warmup 30s
    for _ in range(200):
        one_iter()

    samples, frames, t_start = [], 0, time.perf_counter()
    last_mark, last_frames = t_start, 0
    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= seconds:
            break
        t_end = min(t_start + seconds, time.perf_counter() + sample_interval)
        while time.perf_counter() < t_end:
            one_iter()
            frames += 1
        now = time.perf_counter()
        window_frames = frames - last_frames
        window_sec = now - last_mark
        samples.append({"t_sec": round(now - t_start, 1),
                        "window_fps": round(window_frames / window_sec, 1),
                        **npu_smi_fields()})
        last_mark, last_frames = now, frames
        print(f"[{tag}] t={samples[-1]['t_sec']:6.1f}s fps={samples[-1]['window_fps']:6.1f} "
              f"pow={samples[-1].get('power_w', '?')}W temp={samples[-1].get('temp_c', '?')}C",
              flush=True)

    total_sec = time.perf_counter() - t_start
    idle = npu_smi_fields()  # finalize 后立刻采（近似回落基线）
    for ds in (in_ds, out_ds):
        acl.mdl.destroy_dataset(ds)
    for b in in_bufs + out_bufs:
        acl.destroy_data_buffer(b)
    for p in in_dev + out_dev:
        acl.rt.free(p)
    acl.mdl.unload(mid)
    acl.mdl.destroy_desc(desc)
    acl.rt.reset_device(0)
    acl.finalize()

    fps_list = [s["window_fps"] for s in samples if s["window_fps"] > 0]
    pow_list = [s["power_w"] for s in samples if "power_w" in s]
    steady = fps_list[len(fps_list) // 2:]  # 后半段视为稳态
    mean_fps = sum(steady) / len(steady) if steady else 0
    mean_pow = (sum(pow_list[len(pow_list) // 2:]) / len(pow_list[len(pow_list) // 2:])
                if pow_list else 0)
    return {
        "om": om_path, "tag": tag, "seconds": round(total_sec, 1),
        "total_frames": frames,
        "samples": samples,
        "post_idle": idle,
        "steady_fps": round(mean_fps, 1),
        "fps_drift_pct": round((max(fps_list) - min(fps_list)) / mean_fps * 100, 1)
                          if mean_fps else None,
        "mean_power_w": round(mean_pow, 2),
        "mj_per_frame": round(mean_pow * 1000 / mean_fps, 2)
                        if mean_pow and mean_fps else None,
        "temp_start_c": pow_list and samples[0].get("temp_c"),
        "temp_end_c": samples[-1].get("temp_c"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="/root/epb/results/r13_power_sustained.json")
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--sample-interval", type=int, default=10)
    ap.add_argument("--oms", nargs="*", default=None, help="path:tag 覆盖默认")
    args = ap.parse_args()
    oms = DEFAULT_OMS
    if args.oms:
        oms = [tuple(s.rsplit(":", 1)) for s in args.oms]
    results = []
    for om, tag in oms:
        if not Path(om).exists():
            print(f"SKIP missing OM: {om}", flush=True)
            continue
        results.append(run_one(om, tag, args.seconds, args.sample_interval))
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"saved -> {p}", flush=True)


if __name__ == "__main__":
    main()
