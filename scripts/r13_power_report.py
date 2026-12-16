#!/usr/bin/env python3
"""R13 · 功耗/热稳态结果汇总（读 r13_power_*.json → 控制台摘要 + r13_power_summary.json）。

字段口径见 scripts/r13_power_sustained.py：steady_fps 取后半段均值，
mj_per_frame = mean_power_w * 1000 / steady_fps。
"""
import json
import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "results" / "doc"
FILES = ["r13_power_yolov8n_fp32.json", "r13_power_yolov8n_int8_amct.json"]
IDLE_TXT = DOC / "r13_idle_baseline.txt"   # 板端空载基线（run_r13_idle.sh 采集）


def idle_power_w():
    """从空载基线原始行解析 npu-smi 功耗列（| 0 310B4 | OK | 7.7 51 15/15 |）。"""
    import re
    if not IDLE_TXT.exists():
        return None
    vals = []
    for line in IDLE_TXT.read_text(errors="ignore").splitlines():
        m = re.search(r"\|\s*0\s+310B\d*\s+\|\s+\w+\s+\|\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            vals.append(float(m.group(1)))
    return round(sum(vals) / len(vals), 3) if vals else None

rows = []
IDLE_W = idle_power_w()
for name in FILES:
    p = DOC / name
    if not p.exists():
        print(f"[pending] {name}")
        continue
    d = json.loads(p.read_text())[0]
    s = d["samples"]
    temps = [x.get("temp_c") for x in s if x.get("temp_c")]
    pows = [x.get("power_w") for x in s if x.get("power_w")]
    fps_raw = [x["window_fps"] for x in s if x["window_fps"] > 0]
    # 头/尾窗口不完整（首个含预热、末个为不到 10s 的零头），统计一律去掉
    fps = fps_raw[1:-1] if len(fps_raw) > 4 else fps_raw
    steady = fps[len(fps) // 2:]
    steady_fps = sum(steady) / len(steady)
    mean_pow = sum(pows) / len(pows) if pows else None
    drift = (max(fps) - min(fps)) / steady_fps * 100 if steady_fps else None
    rows.append({
        "tag": d["tag"],
        "seconds": d["seconds"],
        "total_frames": d["total_frames"],
        "fps_first3": fps_raw[:3],
        "steady_fps": round(steady_fps, 1),
        "steady_fps_raw_field": d["steady_fps"],
        "fps_min_max": [min(fps), max(fps)],
        "fps_min_max_raw": [min(fps_raw), max(fps_raw)],
        "fps_drift_pct": round(drift, 1),
        "fps_drift_pct_raw_field": d["fps_drift_pct"],
        "mean_power_w": round(mean_pow, 2),
        "mj_per_frame": round(mean_pow * 1000 / steady_fps, 2) if mean_pow else None,
        "temp_c": [temps[0] if temps else None, max(temps) if temps else None,
                   temps[-1] if temps else None],
        # npu-smi 读数分辨率证据（阶梯状曲线源于量化精度，非真实波动）
        "temp_distinct": sorted(set(temps)),
        "power_distinct": sorted(set(pows)),
        "power_w_range": [min(pows) if pows else None, max(pows) if pows else None],
        "post_idle_w": (d.get("post_idle") or {}).get("power_w"),
        "idle_baseline_w": IDLE_W,
        "dynamic_power_w": round(mean_pow - IDLE_W, 2) if IDLE_W else None,
        "mj_per_frame_dynamic": round((mean_pow - IDLE_W) * 1000 / steady_fps, 2)
                               if IDLE_W else None,
        "n_samples": len(s),
    })
    print(f"--- {d['tag']}: {d['seconds']}s / {d['total_frames']} frames")
    print(f"    fps: 首段 {fps_raw[:3]} → 稳态(去头尾) {steady_fps:.1f} "
          f"[min/max {min(fps)}/{max(fps)}, 漂移 {drift:.1f}%]")
    print(f"    功耗: mean {mean_pow:.2f}W  range {min(pows)}-{max(pows)}W  → "
          f"{rows[-1]['mj_per_frame']} mJ/frame")
    print(f"    温度: {temps[0]} → peak {max(temps)} → end {temps[-1]} C   停算后 idle: "
          f"{(d.get('post_idle') or {}).get('power_w')}W")
    if IDLE_W:
        print(f"    扣除空载 {IDLE_W}W 后：动态功耗 {rows[-1]['dynamic_power_w']}W → "
              f"动态 mJ/frame {rows[-1]['mj_per_frame_dynamic']}")
    print(f"    读数分辨率: 温度仅 {len(set(temps))} 个离散值 {sorted(set(temps))}, "
          f"功耗仅 {len(set(pows))} 个 {sorted(set(pows))}")

if rows:
    out = DOC / "r13_power_summary.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print("summary ->", out)
    if len(rows) == 2:
        a, b = rows[0], rows[1]
        print(f"\n[对比] INT8 AMCT vs FP32: 稳态 fps {b['steady_fps']} vs {a['steady_fps']} "
              f"({(b['steady_fps'] / a['steady_fps'] - 1) * 100:+.1f}%), "
              f"mJ/frame {b['mj_per_frame']} vs {a['mj_per_frame']} "
              f"({(b['mj_per_frame'] / a['mj_per_frame'] - 1) * 100:+.1f}%)")
        if a.get("mj_per_frame_dynamic"):
            print(f"[动态口径] mJ/frame {b['mj_per_frame_dynamic']} vs {a['mj_per_frame_dynamic']} "
                  f"({(b['mj_per_frame_dynamic'] / a['mj_per_frame_dynamic'] - 1) * 100:+.1f}%), "
                  f"动态功耗 {b['dynamic_power_w']}W vs {a['dynamic_power_w']}W")
