#!/usr/bin/env python3
"""R13 · 学术口径补采数据的图表生成（与 r9_make_charts.py 同款风格）。

数据来源（results/doc/）：
  fig7  r13_lat_*.json          5轮×200iters 延时分布 + 跨轮一致性 + 环境温度
  fig8  r4_prof/ + r13_prof_*.json  FP32 vs INT8 双路线 device 管道归因
  fig9  r13_power_*.json        10min 长跑 fps/温度/功耗时序 + mJ/frame
  fig10 r13_map_coco.json       COCO GT-mAP 三路线柱状（含官方锚点）
缺哪个数据就跳过哪张图（增量可重跑）。
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib import font_manager
_avail = {f.name for f in font_manager.fontManager.ttflist}
for _fam in ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"):
    if _fam in _avail:
        matplotlib.rcParams["font.sans-serif"] = [_fam] + matplotlib.rcParams["font.sans-serif"]
        break
matplotlib.rcParams["axes.unicode_minus"] = False

DOC = Path(__file__).resolve().parent.parent / "results" / "doc"
FIG = Path(__file__).resolve().parent.parent / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TAGS = [("yolov8n_fp32", "FP32"), ("yolov8n_int8_modelslim", "INT8\nmodelslim"),
        ("yolov8n_int8_amct", "INT8\nAMCT")]


def fig7_latency_stats():
    files = [(t, lbl, DOC / f"r13_lat_{t}.json") for t, lbl in TAGS]
    files = [(t, l, f) for t, l, f in files if f.exists()]
    if not files:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    # (a) 延时分布：mean±std + p50/p95/p99
    ax = axes[0]
    xs = range(len(files))
    means, stds, p50s, p95s, p99s = [], [], [], [], []
    for _, _, f in files:
        d = json.loads(f.read_text())[0]["compute_ms"]
        means.append(d["mean"]); stds.append(d["std"])
        p50s.append(d["p50"]); p95s.append(d["p95"]); p99s.append(d["p99"])
    ax.bar(xs, means, yerr=stds, capsize=4, color="#4C72B0", alpha=.85, label="mean±std")
    ax.scatter(xs, p50s, color="k", zorder=3, label="p50")
    ax.scatter(xs, p95s, color="#C44E52", marker="^", zorder=3, label="p95")
    ax.scatter(xs, p99s, color="#DD8452", marker="D", zorder=3, label="p99")
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.35, f"{m:.2f}", ha="center", fontsize=9)
    ax.set_xticks(list(xs)); ax.set_xticklabels([l for _, l, _ in files])
    ax.set_ylabel("compute (ms)"); ax.legend(fontsize=8)
    ax.set_title("(a) 纯推理 compute 分布（1000 iters/模型）")
    # (b) 跨轮均值散布
    ax = axes[1]
    for i, (_, lbl, f) in enumerate(files):
        rd = json.loads(f.read_text())[0]["rounds_detail"]
        vals = [r["compute_ms"]["mean"] for r in rd]
        ax.plot(range(1, len(vals) + 1), vals, "o-", label=lbl.replace("\n", " "))
    ax.set_xlabel("round"); ax.set_ylabel("compute mean (ms)")
    ax.set_title("(b) 5 轮均值散布（跨轮稳定性）"); ax.legend(fontsize=8)
    # (c) 测量环境（首轮前后 npu-smi）
    ax = axes[2]
    temps, powers = [], []
    for _, _, f in files:
        rd = json.loads(f.read_text())[0]["rounds_detail"]
        e = rd[-1]["env_post"].get("npu", {})
        temps.append(e.get("temp_c", 0)); powers.append(e.get("power_w", 0))
    ax.barh([l for _, l, _ in files], temps, color="#55A868", alpha=.8, label="Temp (C)")
    ax2 = ax.twiny()
    ax2.scatter(powers, range(len(files)), color="#C44E52", zorder=3, marker="s",
                label="Power (W)")
    ax.set_xlabel("NPU 温度 (C)"); ax2.set_xlabel("板级功耗 (W)")
    ax.set_title("(c) 末轮测量环境"); ax.legend(fontsize=8, loc="lower right")
    ax2.legend(fontsize=8, loc="upper right")
    fig.suptitle("R13 · 延时统计严谨性（5 轮 × 200 iters，warmup 50）")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_latency_stats.png", dpi=150)
    plt.close(fig)
    print("fig7 ok")


def fig8_pipeline_attribution():
    fp32 = DOC / "r4_prof" / "r4_profiling.json"
    amct = DOC / "r13_prof_amct.json"
    ms = DOC / "r13_prof_modelslim.json"
    srcs = [("FP32 (R4)", fp32), ("INT8 AMCT", amct), ("INT8 modelslim", ms)]
    srcs = [(l, f) for l, f in srcs if f.exists()]
    if len(srcs) < 2:
        return
    names = ["mac", "vec", "mte1", "mte2", "mte3", "fixpipe"]
    groups = {"算力 mac+vec": ["mac", "vec"],
              "搬运 mte1/2/3+fixpipe": ["mte1", "mte2", "mte3", "fixpipe"]}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # (a) 分管道柱状
    ax = axes[0]
    w = 0.24
    for i, (lbl, f) in enumerate(srcs):
        bp = json.loads(f.read_text())["single_forward"]["by_pipe_ms"]
        ax.bar([j + i * w for j in range(len(names))], [bp.get(n, 0) for n in names],
               w, label=lbl)
    ax.set_xticks([j + w for j in range(len(names))]); ax.set_xticklabels(names)
    ax.set_ylabel("单次前向耗时 (ms)"); ax.legend(fontsize=8)
    ax.set_title("(a) 六管道逐项对比")
    # (b) 算力 vs 搬运二分
    ax = axes[1]
    for gi, (gname, keys) in enumerate(groups.items()):
        vals = [sum(json.loads(f.read_text())["single_forward"]["by_pipe_ms"].get(k, 0)
                    for k in keys) for _, f in srcs]
        off = -0.18 if gi == 0 else 0.18
        ax.bar([j + off for j in range(len(srcs))], vals, 0.35, label=gname)
    ax.set_xticks(range(len(srcs)))
    ax.set_xticklabels([l for l, _ in srcs])
    ax.set_ylabel("ms"); ax.legend(fontsize=8)
    ax.set_title("(b) 算力 vs 搬运：INT8 收益主要在搬运侧")
    fig.suptitle("R13 · device 管道归因：FP32 vs INT8 双路线（msprof 同口径）")
    fig.tight_layout()
    fig.savefig(FIG / "fig8_int8_pipeline.png", dpi=150)
    plt.close(fig)
    print("fig8 ok")


def fig9_power():
    files = [(DOC / "r13_power_yolov8n_fp32.json", "FP32"),
             (DOC / "r13_power_yolov8n_int8_amct.json", "INT8 AMCT")]
    files = [(f, l) for f, l in files if f.exists()]
    if not files:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for f, lbl in files:
        d = json.loads(f.read_text())[0]
        ts = [s["t_sec"] for s in d["samples"]]
        axes[0].plot(ts, [s["window_fps"] for s in d["samples"]], ".-", label=lbl, ms=4)
        axes[1].plot(ts, [s.get("temp_c") for s in d["samples"]], ".-", label=lbl, ms=4)
        axes[2].plot(ts, [s.get("power_w") for s in d["samples"]], ".-", label=lbl, ms=4)
    axes[0].set_ylabel("聚合吞吐 (fps)"); axes[0].set_title("(a) 稳态吞吐/降频")
    axes[1].set_ylabel("NPU 温度 (C)"); axes[1].set_title("(b) 温升曲线")
    axes[2].set_ylabel("板级功耗 (W)"); axes[2].set_title("(c) 功耗")
    for a in axes:
        a.set_xlabel("时间 (s)"); a.legend(fontsize=8); a.grid(alpha=.3)
    # npu-smi 读数分辨率注记（避免把阶梯误读成真实波动）
    for a in axes[1:]:
        a.text(0.98, 0.04, "阶梯=npu-smi 读数步长\n(1°C / 0.05W)，非真实波动",
               transform=a.transAxes, ha="right", fontsize=7.5, color="#555555")
    labels = [l for _, l in files]
    # mJ/frame 优先用 r13_power_summary.json（已去头尾不完整窗口 + 含动态口径），
    # 无汇总时退回原始 JSON 字段（含边界窗口，偏大）。
    summ = {}
    sp = DOC / "r13_power_summary.json"
    if sp.exists():
        for r in json.loads(sp.read_text()):
            summ[r["tag"]] = r
    mj, dyn = [], []
    for f, _ in files:
        tag = json.loads(f.read_text())[0]["tag"]
        r = summ.get(tag)
        mj.append(r["mj_per_frame"] if r else json.loads(f.read_text())[0].get("mj_per_frame"))
        dyn.append(r.get("mj_per_frame_dynamic") if r else None)
    title = ("R13 · 10min 连续推理热稳态    mJ/frame: "
             + " / ".join(f"{l} {m}" for l, m in zip(labels, mj)))
    if all(dyn):
        title += "    扣除空载后: " + " / ".join(f"{l} {m}" for l, m in zip(labels, dyn))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIG / "fig9_power_sustained.png", dpi=150)
    plt.close(fig)
    print("fig9 ok")


def fig10_map():
    f = DOC / "r13_map_coco.json"
    if not f.exists():
        return
    rows = json.loads(f.read_text())
    order = {"fp32": 0, "amct": 1, "modelslim": 2}
    rows.sort(key=lambda r: order.get(r["tag"].replace("_person_only", ""), 9))
    allr = [r for r in rows if not r["tag"].endswith("_person_only")]
    pers = {r["tag"].replace("_person_only", ""): r
            for r in rows if r["tag"].endswith("_person_only")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    # (a) COCO 全 80 类
    ax = axes[0]
    xs = range(len(allr))
    m50 = [r.get("mAP_50", 0) for r in allr]
    m5095 = [r.get("mAP_50_95", 0) for r in allr]
    ax.bar([i - 0.18 for i in xs], m50, 0.35, label="mAP@0.5", color="#4C72B0")
    ax.bar([i + 0.18 for i in xs], m5095, 0.35, label="mAP@0.5:0.95", color="#55A868")
    for i in xs:
        ax.text(i - 0.18, m50[i] + 0.5, f"{m50[i]:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.18, m5095[i] + 0.5, f"{m5095[i]:.1f}", ha="center", fontsize=9)
    ax.axhline(37.3, ls="--", color="#C44E52", lw=1, label="官方 yolov8n 37.3 (50-95)")
    ax.axhline(51.7, ls=":", color="#8172B2", lw=1, label="官方 yolov8n 51.7 (50)")
    ax.set_xticks(list(xs)); ax.set_xticklabels([r["tag"] for r in allr])
    ax.set_ylabel("COCO val2017 mAP (%)"); ax.legend(fontsize=8)
    ax.set_title("(a) 全 80 类（5000 张全量）")
    # (b) person 子集（与 DMD 驾驶场景相关）
    ax = axes[1]
    tags = [r["tag"] for r in allr if r["tag"] in pers]
    xs2 = range(len(tags))
    p50 = [pers[t]["mAP_50"] for t in tags]
    p5095 = [pers[t]["mAP_50_95"] for t in tags]
    ax.bar([i - 0.18 for i in xs2], p50, 0.35, label="mAP@0.5", color="#4C72B0")
    ax.bar([i + 0.18 for i in xs2], p5095, 0.35, label="mAP@0.5:0.95", color="#55A868")
    for i in xs2:
        ax.text(i - 0.18, p50[i] + 0.5, f"{p50[i]:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.18, p5095[i] + 0.5, f"{p5095[i]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(list(xs2)); ax.set_xticklabels(tags)
    ax.set_ylim(0, max(p50 + p5095 + [1]) * 1.25)
    ax.set_ylabel("person AP (%)"); ax.legend(fontsize=8)
    ax.set_title("(b) person 子集（catId=1）")
    fig.suptitle("R13 · COCO GT-mAP（pycocotools 标准口径，修复类索引映射后）")
    fig.tight_layout()
    fig.savefig(FIG / "fig10_coco_map.png", dpi=150)
    plt.close(fig)
    print("fig10 ok")


if __name__ == "__main__":
    fig7_latency_stats()
    fig8_pipeline_attribution()
    fig9_power()
    fig10_map()
    print("charts ->", FIG)
