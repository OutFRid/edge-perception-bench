#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R9 · 全景对比图表生成

读取 results/doc/ 下 R3 / R4 / R6 / R7 / R8 的实测 JSON,一次性输出 6 张对比图到
results/figures/,供 R10《8TOPS 边缘设备上感知推理的性能瓶颈分析》报告直接引用。

口径与各周志保持一致:
- 纯推理延时:板端 bench_latency_acl,200 iters(compute / h2d / d2h 分段)。
- 精度对照:DMD 16 帧同帧 INT8 OM vs FP3 OM(输出 cosine / 匹配框 IoU / person conf / 检出数)。
- 多路并发:N 路独立进程,100 iters/路,聚合墙钟吞吐 + 单路 mean/p95 延时。
- device 管道:板端 msprof 一次前向按管道归因。

重跑:  python scripts/r9_make_charts.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无显示环境,直接落盘
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "results" / "doc"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- 中文字体(Windows: 优先 Microsoft YaHei) ----
for _f in ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"):
    if any(x.name == _f for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"

# ---- 统一配色(与双路线叙事绑定) ----
C_FP32 = "#4C72B0"   # 蓝:FP32 基线
C_MODEL = "#C44E52"  # 红:modelslim INT8(延时最优但精度崩)
C_AMCT = "#55A868"   # 绿:AMCT INT8(IFMR 标定,精度达标)
C_MISC = "#8172B2"   # 紫:其他辅助
C_COMPUTE = "#4C72B0"  # 算力
C_MEM = "#DD8452"      # 访存/搬运


def load(name):
    with open(DOC / name, encoding="utf-8") as fh:
        return json.load(fh)


def _save(fig, fname, note=""):
    path = FIG / fname
    fig.savefig(path)
    plt.close(fig)
    print(f"[fig] {path.relative_to(ROOT)}  {note}")


def _bar_labels(ax, rects, fmt="{:.2f}", dy=0.02, fontsize=9, color="#222"):
    for r in rects:
        h = r.get_height()
        ax.annotate(fmt.format(h), (r.get_x() + r.get_width() / 2, h),
                    xytext=(0, dy * 10), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fontsize, color=color)


# ============================================================================
# 图 1:量化三路线 · 纯推理分段延时堆叠柱状(R8)
# ============================================================================
def fig1_latency_breakdown():
    data = {d["tag"]: d for d in load("r8_latency_3way.json")}
    order = [("yolov8n_fp32_r8", "FP32", C_FP32),
             ("yolov8n_int8_r8", "INT8\nmodelslim", C_MODEL),
             ("yolov8n_amct_int8_r8", "INT8\nAMCT", C_AMCT)]
    labels = [o[1] for o in order]
    compute = [data[o[0]]["compute_ms"]["mean"] for o in order]
    h2d = [data[o[0]]["h2d_ms"]["mean"] for o in order]
    d2h = [data[o[0]]["d2h_ms"]["mean"] for o in order]
    total = [data[o[0]]["total_infer_ms"] for o in order]
    fps = [data[o[0]]["fps"] for o in order]

    x = np.arange(len(labels))
    w = 0.55
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    b1 = ax.bar(x, compute, w, label="compute(NPU 前向)", color=C_COMPUTE)
    b2 = ax.bar(x, h2d, w, bottom=compute, label="h2d(输入拷贝)", color="#8FB4E6")
    b3 = ax.bar(x, d2h, w, bottom=np.array(compute) + np.array(h2d),
                label="d2h(输出拷贝)", color="#C9D9F0")

    for xi, (c, h, dh, tt, fp) in enumerate(zip(compute, h2d, d2h, total, fps)):
        ax.annotate(f"{c:.2f}", (xi, c / 2), ha="center", va="center",
                    fontsize=9, color="white")
        ax.text(xi, tt + 0.35, f"合计 {tt:.2f} ms\n{fp:.1f} fps",
                ha="center", va="bottom", fontsize=9.5, color="#222")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("纯推理延时 (ms)")
    ax.set_ylim(0, max(total) * 1.28)
    ax.set_title("yolov8n 量化三路线 · 板端纯推理分段延时\n(200 iters,同 OM 口径;INT8 输入字节减半使 h2d 骤降)",
                 fontsize=11.5)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.set_axisbelow(True)
    _save(fig, "fig1_latency_breakdown.png",
          f"FP32 {total[0]:.2f} / modelslim {total[1]:.2f} / AMCT {total[2]:.2f} ms")


# ============================================================================
# 图 2:精度-速度散点 + Pareto 前沿(R8)
# ============================================================================
def fig2_accuracy_speed():
    data = {d["tag"]: d for d in load("r8_latency_3way.json")}
    amct = load("r8_board_eval_amct.json")["accuracy"]
    model = load("r8_board_eval_v2.json")["accuracy"]
    # 匹配框 IoU:FP32 与自身对照恒为 1.0(参考点)
    pts = [
        (data["yolov8n_fp32_r8"]["fps"], 1.0, "FP32", C_FP32),
        (data["yolov8n_int8_r8"]["fps"], model["matched_box_iou_mean"], "INT8 modelslim", C_MODEL),
        (data["yolov8n_amct_int8_r8"]["fps"], amct["matched_box_iou_mean"], "INT8 AMCT", C_AMCT),
    ]
    cos = {
        "FP32": 1.0,
        "INT8 modelslim": model["output_cosine_mean"],
        "INT8 AMCT": amct["output_cosine_mean"],
    }

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    # 可用区(IoU>=0.9)着色
    ax.axhspan(0.9, 1.06, color="#55A868", alpha=0.08)
    ax.axhline(0.9, ls="--", color="#55A868", lw=1, alpha=0.6)
    ax.text(60.3, 0.915, "可用区  IoU ≥ 0.9", fontsize=9, color="#3c7d4c")

    for fps, iou, name, c in pts:
        ax.scatter(fps, iou, s=240, zorder=5, color=c, edgecolor="white", linewidth=1.5)
        ax.annotate(f"{name}\nIoU={iou:.3f} · cos={cos[name]:.4f}",
                    (fps, iou), textcoords="offset points", xytext=(12, 6),
                    fontsize=9.5, color="#222")

    # Pareto 连线(FP32 -> AMCT 为有效前沿;modelslim 掉出前沿)
    ax.plot([pts[0][0], pts[2][0]], [pts[0][1], pts[2][1]], "--", color="#888", lw=1, zorder=2)
    ax.annotate("量化甜点:较 FP32 提速 +15.8% 且精度几乎无损",
                (pts[2][0], pts[2][1]), xytext=(0, -46), textcoords="offset points",
                ha="center", fontsize=9, color="#3c7d4c",
                arrowprops=dict(arrowstyle="->", color="#3c7d4c", lw=1))
    ax.annotate("延时最快但框回归崩坏(IoU=0)→ 不可用",
                (pts[1][0], pts[1][1]), xytext=(-6, 34), textcoords="offset points",
                ha="right", fontsize=9, color="#a5383c",
                arrowprops=dict(arrowstyle="->", color="#a5383c", lw=1))

    ax.set_xlabel("吞吐 (fps,越高越快)")
    ax.set_ylabel("匹配框 IoU(vs FP32,越高越准)")
    ax.set_xlim(58, 90)
    ax.set_ylim(-0.08, 1.08)
    ax.set_title("yolov8n INT8 量化 · 精度-速度权衡(板端口径)\n(单看 fps 会误判 modelslim 最优;叠加 IoU 后 AMCT 才是甜点)",
                 fontsize=11.5)
    ax.grid(ls=":", alpha=0.5)
    ax.set_axisbelow(True)
    _save(fig, "fig2_accuracy_speed.png",
          f"AMCT fps={pts[2][0]:.1f} IoU={pts[2][1]:.3f}")


# ============================================================================
# 图 3:量化前后精度指标分组柱状(R8)
# ============================================================================
def fig3_quant_before_after():
    amct = load("r8_board_eval_amct.json")["accuracy"]
    model = load("r8_board_eval_v2.json")["accuracy"]
    fp32_conf = amct["person_conf_mean"]["fp32"]
    fp32_det = amct["det_count_mean"]["fp32"]

    metrics = [
        ("输出\n(cosine)", 1.0, model["output_cosine_mean"], amct["output_cosine_mean"]),
        ("匹配框\nIoU", 1.0, model["matched_box_iou_mean"], amct["matched_box_iou_mean"]),
        ("person\n置信度", fp32_conf, model["person_conf_mean"]["int8"], amct["person_conf_mean"]["int8"]),
        ("检出框\n数(均值)", fp32_det, model["det_count_mean"]["int8"], amct["det_count_mean"]["int8"]),
    ]
    names = [m[0] for m in metrics]
    fp = [m[1] for m in metrics]
    ms = [m[2] for m in metrics]
    am = [m[3] for m in metrics]

    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    r1 = ax.bar(x - w, fp, w, label="FP32 (基线)", color=C_FP32)
    r2 = ax.bar(x, ms, w, label="INT8 modelslim", color=C_MODEL)
    r3 = ax.bar(x + w, am, w, label="INT8 AMCT", color=C_AMCT)
    for rects in (r1, r2, r3):
        _bar_labels(ax, rects, fmt="{:.3f}", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("指标值")
    ax.set_ylim(0, max(fp32_det, max(am)) * 1.22)
    ax.set_title("yolov8n INT8 量化前后 · 四项精度指标对照(DMD 16 帧同帧)\n"
                 "modelslim:IoU=0 框回归崩坏 / 漏检(cosine 0.97 也藏不住);AMCT:与 FP32 几乎持平 · 权重 ONNX 12.2→3.4 MB",
                 fontsize=11)
    ax.legend(loc="upper center", ncol=3, fontsize=9)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.set_axisbelow(True)
    _save(fig, "fig3_quant_before_after.png", "4 指标 × 3 配置")


# ============================================================================
# 图 4:多路并发吞吐曲线(R7)
# ============================================================================
def fig4_multi_stream():
    cases = load("r7_multi_stream.json")
    streams = [c["case"]["streams"] for c in cases]
    agg_fps = [c["case"]["aggregate_fps"] for c in cases]
    lat_mean = [c["case"]["per_stream_lat_mean_ms"] for c in cases]
    lat_p95 = [c["case"]["per_stream_lat_p95_ms"] for c in cases]

    fig, ax1 = plt.subplots(figsize=(8.0, 5.2))
    ax1.axvspan(2, 4, color="#55A868", alpha=0.10)
    ax1.text(2.05, 92, "部署甜区 2~4 路", fontsize=9, color="#3c7d4c")

    l1, = ax1.plot(streams, agg_fps, "-o", color=C_MISC, lw=2.2, ms=9,
                   label="聚合吞吐 (fps)")
    ax1.set_xlabel("并发路数")
    ax1.set_ylabel("聚合吞吐 (fps)", color=C_MISC)
    ax1.set_ylim(0, 108)
    ax1.set_xticks(streams)
    ax1.tick_params(axis="y", labelcolor=C_MISC)
    for s, f in zip(streams, agg_fps):
        ax1.annotate(f"{f:.1f}", (s, f), xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=9, color=C_MISC)

    ax2 = ax1.twinx()
    l2, = ax2.plot(streams, lat_mean, "-s", color=C_FP32, lw=1.8, ms=7,
                   label="单路均值 (ms)")
    l3, = ax2.plot(streams, lat_p95, "--^", color=C_MODEL, lw=1.8, ms=7,
                   label="单路 p95 (ms)")
    ax2.set_ylabel("单路延时 (ms)")
    ax2.set_ylim(0, 280)

    ax1.annotate("4 路饱和 88.1 fps", (4, 88.1), xytext=(-4, 20),
                 textcoords="offset points", ha="right", fontsize=9, color="#333",
                 arrowprops=dict(arrowstyle="->", color="#666", lw=1))
    ax1.annotate("8 路退化 −21% · p95 飙至 251 ms", (8, 69.83), xytext=(-4, -30),
                 textcoords="offset points", ha="right", fontsize=9, color="#a5383c",
                 arrowprops=dict(arrowstyle="->", color="#a5383c", lw=1))

    lines = [l1, l2, l3]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=9)
    ax1.set_title("yolov8n 多路并发 · 310B 单 NPU 吞吐-延时曲线\n(独立进程,100 iters/路;聚合吞吐 1→4 路仅 1.38×,4 路见顶)",
                  fontsize=11.5)
    ax1.grid(ls=":", alpha=0.4)
    _save(fig, "fig4_multi_stream.png", f"峰值 {max(agg_fps):.1f} fps @4 路")


# ============================================================================
# 图 5:device 管道归因 · 算力 vs 访存搬运(R4)
# ============================================================================
def fig5_device_pipeline():
    with open(DOC / "r4_prof" / "r4_profiling.json", encoding="utf-8") as fh:
        prof = json.load(fh)
    pipe = prof["single_forward"]["by_pipe_ms"]
    total = prof["single_forward"]["total_task_time_ms"]

    compute = pipe["mac"] + pipe["vec"]
    mem = pipe["mte1"] + pipe["mte2"] + pipe["mte3"] + pipe["fixpipe"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.0, 5.0),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    # 左:逐管道柱状(按类别着色)
    order = ["mte2", "vec", "mte3", "mac", "mte1", "fixpipe"]
    cat = {"mte2": C_MEM, "mte1": C_MEM, "mte3": C_MEM, "fixpipe": C_MEM,
           "mac": C_COMPUTE, "vec": C_COMPUTE}
    meaning = {"mac": "mac 矩阵乘", "vec": "vec 向量化", "mte1": "mte1 L1→L2",
               "mte2": "mte2 DDR→L2", "mte3": "mte3 L2→输出", "fixpipe": "fixpipe 写回DDR"}
    vals = [pipe[k] for k in order]
    names = [meaning[k] for k in order]
    ypos = np.arange(len(order))
    axL.barh(ypos, vals, color=[cat[k] for k in order])
    axL.set_yticks(ypos)
    axL.set_yticklabels(names, fontsize=9.5)
    axL.invert_yaxis()
    for i, v in enumerate(vals):
        axL.text(v + 0.04, i, f"{v:.3f}", va="center", fontsize=9)
    axL.set_xlabel("一次前向耗时 (ms)")
    axL.set_title("msprof device 侧 · 逐管道耗时", fontsize=11)
    axL.grid(axis="x", ls=":", alpha=0.5)
    axL.set_axisbelow(True)

    # 右:算力 vs 访存 汇总
    bars = axR.bar(["算力\nmac+vec", "访存搬运\nmte1/2/3+fixpipe"], [compute, mem],
                   color=[C_COMPUTE, C_MEM], width=0.6)
    _bar_labels(axR, bars, fmt="{:.2f} ms", fontsize=10.5)
    axR.set_ylabel("耗时 (ms)")
    axR.set_ylim(0, max(compute, mem) * 1.28)
    axR.set_title(f"归因汇总(一次前向 device 总时长 {total:.2f} ms)\n访存搬运 {mem:.2f} > 算力 {compute:.2f} → 310B 上 yolov8n 是访存/搬运 bound",
                  fontsize=10.5)
    axR.grid(axis="y", ls=":", alpha=0.5)
    axR.set_axisbelow(True)
    _save(fig, "fig5_device_pipeline.png", f"访存 {mem:.2f} vs 算力 {compute:.2f} ms")


# ============================================================================
# 图 6:模型规模延时(R3)+ 预处理 DVPP vs OpenCV(R7)
# ============================================================================
def fig6_scale_and_preprocess():
    # (a) 模型规模:纯推理 compute + 传输
    bA = {d["tag"]: d for d in load("bench_A_latency.json")}
    bB = {d["tag"]: d for d in load("bench_B_latency.json")}
    models = [
        ("MobileNetV3\n(分类)", bA["mobilenetv3_cls"]),
        ("YOLOv8n\n(检测)", bA["yolov8n_det"]),
        ("YOLOv8s\n(检测)", bB["yolov8s_det"]),
    ]
    names = [m[0] for m in models]
    compute = [m[1]["compute_ms"]["mean"] for m in models]
    io = [m[1]["h2d_ms"]["mean"] + m[1]["d2h_ms"]["mean"] for m in models]
    fps = [m[1]["fps"] for m in models]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.4, 5.2))

    x = np.arange(len(names))
    w = 0.55
    axL.bar(x, compute, w, label="compute(NPU)", color=C_COMPUTE)
    axL.bar(x, io, w, bottom=compute, label="h2d+d2h(传输)", color="#C9D9F0")
    for xi, (c, i, fp) in enumerate(zip(compute, io, fps)):
        axL.text(xi, c / 2, f"{c:.2f}", ha="center", va="center", fontsize=9, color="white")
        axL.text(xi, c + i + 0.6, f"{fp:.0f} fps", ha="center", fontsize=9, color="#222")
    axL.set_xticks(x)
    axL.set_xticklabels(names, fontsize=9.5)
    axL.set_ylabel("纯推理延时 (ms)")
    axL.set_ylim(0, max(np.array(compute) + np.array(io)) * 1.22)
    axL.set_title("R3 · 模型规模/类型 · 纯推理延时\n(yolov8s compute 近 yolov8n 翻倍;分类小模型传输几乎可忽略)",
                  fontsize=10.5)
    axL.legend(fontsize=9)
    axL.grid(axis="y", ls=":", alpha=0.5)
    axL.set_axisbelow(True)

    # (b) 预处理分段堆叠:OpenCV vs DVPP
    pp = load("r7_preprocess_bench.json")
    cv = pp["opencv"]
    dv = pp["dvpp"]
    cv_steps = [("resize", cv["resize"]["mean"]), ("pad", cv["pad"]["mean"]),
                ("norm", cv["norm"]["mean"]), ("transpose", cv["transpose"]["mean"])]
    dv_steps = [("h2d", dv["h2d"]["mean"]), ("vpc_resize", dv["vpc_resize"]["mean"]),
                ("vpc_paste", dv["vpc_paste"]["mean"]), ("d2h", dv["d2h"]["mean"]),
                ("host_tail", dv["host_tail"]["mean"])]
    cv_colors = ["#4C72B0", "#6A9AD6", "#8FB4E6", "#B9CDEC"]
    dv_colors = ["#DD8452", "#E8A87C", "#F0C4A0", "#C9D9F0", "#55A868"]

    pos = np.array([0, 1])
    h = [0.0, 0.0]
    for (nm, val), col in zip(cv_steps, cv_colors):
        axR.bar(0, val, 0.5, bottom=h[0], color=col, label=f"OpenCV·{nm}")
        axR.text(0, h[0] + val / 2, f"{val:.2f}", ha="center", va="center", fontsize=8, color="white")
        h[0] += val
    for (nm, val), col in zip(dv_steps, dv_colors):
        axR.bar(1, val, 0.5, bottom=h[1], color=col, label=f"DVPP·{nm}")
        axR.text(1, h[1] + val / 2, f"{val:.2f}", ha="center", va="center", fontsize=8, color="white")
        h[1] += val
    axR.text(0, h[0] + 0.15, f"合计 {cv['total_mean_ms']:.2f} ms", ha="center", fontsize=9.5, color=C_FP32)
    axR.text(1, h[1] + 0.15, f"合计 {dv['total_mean_ms']:.2f} ms", ha="center", fontsize=9.5, color=C_MEM)
    axR.set_xticks(pos)
    axR.set_xticklabels(["OpenCV", "DVPP (acl.media)"], fontsize=10)
    axR.set_xlim(-0.6, 1.6)
    axR.set_ylim(0, max(h) * 1.62)
    axR.set_ylabel("预处理延时 (ms)")
    axR.set_title("R7 · 1280×720→letterbox640 分段(30 帧)\n输出逐位一致(diff=0)但 DVPP 总延时反慢 7%:H2D/D2H 往返吃掉 device 收益",
                  fontsize=10)
    axR.legend(fontsize=7.5, ncol=2, loc="upper center")
    axR.grid(axis="y", ls=":", alpha=0.5)
    axR.set_axisbelow(True)
    _save(fig, "fig6_scale_and_preprocess.png",
          f"OpenCV {cv['total_mean_ms']:.2f} vs DVPP {dv['total_mean_ms']:.2f} ms")


def main():
    fig1_latency_breakdown()
    fig2_accuracy_speed()
    fig3_quant_before_after()
    fig4_multi_stream()
    fig5_device_pipeline()
    fig6_scale_and_preprocess()
    print(f"\n全部图表已输出到 {FIG}")


if __name__ == "__main__":
    main()
