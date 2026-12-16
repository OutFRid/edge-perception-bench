#!/usr/bin/env python3
"""R14 · 图表生成（fig11~fig13），与 r13_make_charts.py 同款风格、增量可重跑。

数据来源（results/doc/）：
  fig11  r14_e2e_summary.json      真实视频流流水线 vs bench 口径（吞吐/丢帧/分阶段耗时）
  fig12  r14_map_coco.json + r14_latency_ext.json   混合量化 Pareto 前沿（精度-算力）
  fig13  r14_mnv3_eval.json + r14_map_coco.json     跨拓扑泛化（v8n / v8s / mnv3s）
  fig14  r14_scale_summary.json    标定 scale 扰动敏感（检出数 / cosine / IoU）
缺哪个数据就跳过哪张图。
"""
import json
import sys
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

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "results" / "doc"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BENCH_FPS = {"fp32": 59.2, "int8": 69.1}


def _load(name):
    p = DOC / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fig11_e2e():
    s = _load("r14_e2e_summary.json")
    if not s or not s.get("rows"):
        return None
    rows = s["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # (a) 吞吐：流水线口径 vs bench 口径
    ax = axes[0]
    for i, tag in enumerate(("fp32", "int8")):
        xs, ys = [], []
        for r in rows:
            if r["om"] == tag:
                xs.append(r["streams"]); ys.append(r["throughput_fps_total"])
        order = sorted(range(len(xs)), key=lambda k: xs[k])
        ax.plot([xs[k] for k in order], [ys[k] for k in order], marker="o",
                label=f"{tag.upper()} 流水线")
        if BENCH_FPS.get(tag):
            ax.axhline(BENCH_FPS[tag], ls="--", alpha=.6,
                       label=f"{tag.upper()} bench 纯推理循环")
    ax.axhline(30, ls=":", color="k", alpha=.5, label="1×30fps 实时线")
    ax.set_xlabel("并发路数"); ax.set_ylabel("总吞吐 (fps)")
    ax.set_title("(a) 流水线口径吞吐 vs bench 口径"); ax.legend(fontsize=7)

    # (b) 丢帧率与实时达成率
    ax = axes[1]
    labels, drops, reals = [], [], []
    for r in rows:
        labels.append(f"{r['om']}\n{r['streams']}way")
        drops.append(r["drop_rate_pct"]); reals.append(r["realtime_achieved_pct"])
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], drops, width=.4, label="丢帧率", color="#C44E52")
    ax.bar([i + 0.2 for i in x], reals, width=.4, label="实时达成率", color="#55A868")
    for i, (d, rl) in enumerate(zip(drops, reals)):
        ax.text(i - 0.2, d + 1.5, f"{d:.0f}", ha="center", fontsize=8)
        ax.text(i + 0.2, rl + 1.5, f"{rl:.0f}", ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("%"); ax.set_ylim(0, 105); ax.legend(fontsize=8)
    ax.set_title("(b) 覆盖式队列（容量1）下的丢帧与实时性")

    # (c) 分阶段耗时堆叠
    ax = axes[2]
    labels, pre, inf, post = [], [], [], []
    for r in rows:
        st = r["stage_ms"]
        labels.append(f"{r['om']}\n{r['streams']}way")
        pre.append(st.get("pre", {}).get("mean", 0))
        inf.append(st.get("infer", {}).get("mean", 0))
        post.append(st.get("post", {}).get("mean", 0))
    x = range(len(labels))
    ax.bar(x, pre, label="preprocess", color="#4C72B0")
    ax.bar(x, inf, bottom=pre, label="infer", color="#DD8452")
    bt = [a + b for a, b in zip(pre, inf)]
    ax.bar(x, post, bottom=bt, label="postprocess", color="#55A868")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("per-frame stage mean (ms)")
    ax.set_title("(c) 阶段耗时：CPU 侧 preprocess 与 infer 同量级")
    ax.legend(fontsize=8, ncol=3, loc="upper left")

    fig.tight_layout()
    out = FIG / "fig11_e2e_pipeline.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def fig12_pareto():
    m = _load("r14_map_coco.json")
    lat = _load("r14_latency_ext.json")
    if not m or not lat:
        return None
    # INT8 层数（共 64 个可量化 Conv）：取自注入日志的 FP 回退计数 19/31/6
    LAYERS = {"fp32": 0, "amct_dmd12": 64, "q12": 64, "q32": 64,
              "h1": 45, "h2": 33, "h4": 58}
    TAGMAP = {"v8n_fp32": "fp32", "v8n_int8_dmd12": "amct_dmd12",
              "v8n_int8_coco12": "q12", "v8n_int8_coco32": "q32",
              "v8n_h1_head": "h1", "v8n_h2_p5head": "h2", "v8n_h4_stem": "h4"}
    prim = {(r["tag"] + "|" + r["classes"]): r for r in m if r["scope"].startswith("no_calib")}
    lats = {}
    for e in lat:
        t = TAGMAP.get(e["tag"])
        if t:
            lats[t] = e["compute_ms"]["mean"]
    pts = []
    for t, nq in LAYERS.items():
        r = prim.get(f"{t}|all")
        if r and t in lats:
            pts.append((nq, r["mAP_50_95"], lats[t], t))
    if len(pts) < 3:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=70, color="#4C72B0", zorder=3)
    for nq, mp, _, t in pts:
        ax.annotate(t, (nq, mp), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("量化为 INT8 的 Conv 层数（共 64 层）")
    ax.set_ylabel("COCO mAP@0.5:0.95（4700 图口径）")
    ax.set_title("(a) 混合量化 Pareto：精度 vs 量化范围")
    ax = axes[1]
    ax.scatter([p[0] for p in pts], [p[2] for p in pts], s=70, color="#C44E52", zorder=3)
    for nq, _, ms, t in pts:
        ax.annotate(t, (nq, ms), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("量化为 INT8 的 Conv 层数")
    ax.set_ylabel("compute mean (ms)")
    ax.set_title("(b) 混合量化 Pareto：NPU 耗时 vs 量化范围")
    fig.tight_layout()
    out = FIG / "fig12_hybrid_quant_pareto.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def fig13_cross_topology():
    m = _load("r14_map_coco.json")
    ev = _load("r14_mnv3_eval.json")
    if not m and not ev:
        return None
    prim = {(r["tag"] + "|" + r["classes"]): r for r in (m or []) if r["scope"].startswith("no_calib")}
    full = {(r["tag"] + "|" + r["classes"]): r for r in (m or []) if r["scope"] == "full_5000"}
    pairs = [("fp32", "amct_dmd12", "v8n\nAMCT(dmd12)"),
             ("fp32", "q32", "v8n\nAMCT(coco32)"),
             ("v8sfp32", "v8sq12", "v8s\nAMCT(coco12)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    labels, base, q = [], [], []
    for a, b, lbl in pairs:
        ra, rb = prim.get(f"{a}|all"), prim.get(f"{b}|all")
        if not ra or not rb:
            continue
        labels.append(lbl); base.append(ra["mAP_50_95"]); q.append(rb["mAP_50_95"])
    if not labels:
        ax.text(.5, .5, "待 r14_map_coco.json", ha="center")
        ax.set_axis_off()
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], base, width=.4, label="FP32", color="#4C72B0")
    ax.bar([i + 0.2 for i in x], q, width=.4, label="INT8", color="#C44E52")
    for i, (b, qq) in enumerate(zip(base, q)):
        ax.text(i - 0.2, b + .2, f"{b:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, qq + .2, f"{qq:.2f}\n{qq - b:+.2f}", ha="center", fontsize=9)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("mAP@0.5:0.95"); ax.legend(fontsize=9)
    ax.set_title("(a) INT8 精度损失跨拓扑复现（4700 图口径）")

    ax = axes[1]
    if ev and ev.get("pairs"):
        pr = {p["pair"]: p for p in ev["pairs"]}
        keys = [k for k in ("fp32 vs int8", "torch vs fp32", "torch vs int8") if k in pr]
        if keys:
            ax.bar(range(len(keys)), [pr[k]["top1_agree_pct"] for k in keys],
                   color=["#55A868", "#4C72B0", "#C44E52"])
            for i, k in enumerate(keys):
                ax.text(i, pr[k]["top1_agree_pct"] + .5,
                        f"{pr[k]['top1_agree_pct']:.2f}%", ha="center", fontsize=9)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels([k.replace(" vs ", "\nvs ") for k in keys], fontsize=9)
            ax.set_ylim(0, 108); ax.set_ylabel("Top-1 一致率 %")
            ax.set_title("(b) mobilenetv3_small 三方一致率（500 图）")
        else:
            ax.text(.5, .5, "mnv3 一致率数据缺 pair", ha="center")
            ax.set_axis_off()
    else:
        ax.text(.5, .5, "待 r14_mnv3_eval.json", ha="center")
        ax.set_axis_off()
    fig.tight_layout()
    out = FIG / "fig13_cross_topology.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def fig14_scale_sensitivity():
    """标定 scale 扰动：任务级指标（检出数/IoU）崩，而 raw cosine 几乎不动。"""
    rows = _load("r14_scale_summary.json")
    if not rows:
        return None
    by = {r["tag"]: r for r in rows}
    order = ["uni090", "uni095", "id100", "uni105", "uni110"]
    have = [t for t in order if t in by]
    if len(have) < 3:
        return None
    base = by["id100"]["det_fp32_mean"] or 3.87
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    ax = axes[0]
    dets = [by[t]["det_int8_mean"] or 0 for t in have]
    cols = ["#C44E52" if (by[t]["det_int8_mean"] or 0) < 0.5 else "#4C72B0" for t in have]
    ax.bar(range(len(have)), dets, color=cols)
    ax.axhline(base, ls="--", color="#55A868", label=f"FP32 基准 {base:.2f} 框")
    for i, (t, d) in enumerate(zip(have, dets)):
        ax.text(i, d + .15, f"{d:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(have)))
    ax.set_xticklabels([{"uni090": "x0.90", "uni095": "x0.95", "id100": "identity",
                         "uni105": "x1.05", "uni110": "x1.10"}.get(t, t)
                        for t in have], fontsize=9)
    ax.set_xlabel("dequant scale 全体偏置因子")
    ax.set_ylabel("平均检出框数（79 帧 DMD）")
    ax.legend(fontsize=9)
    ax.set_title("(a) ±5% 已让检出数 −49%/+97%，−10% 直接零检出")

    ax = axes[1]
    x = range(len(have))
    cos = [by[t]["cosine_mean"] for t in have]
    ious = [by[t]["matched_iou_mean"] for t in have]
    ax.plot(list(x), cos, "o-", color="#4C72B0", label="raw logits cosine mean")
    ax.set_ylim(min(cos) - .004, 1.0005)
    ax.set_ylabel("cosine（vs FP32 OM）", color="#4C72B0")
    ax2 = ax.twinx()
    ax2.plot(list(x), ious, "s--", color="#C44E52", label="matched-IoU mean")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("matched-IoU mean", color="#C44E52")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["-10%", "-5%", "0", "+5%", "+10%"][:len(have)], fontsize=9)
    ax.set_xlabel("dequant scale 系统性偏差")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower center")
    ax.set_title("(b) 同期 cosine 仍 ≥ 0.984 → raw 指标在检测任务上是盲的")
    fig.tight_layout()
    out = FIG / "fig14_scale_sensitivity.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def main():
    global DOC
    doc = Path(sys.argv[1]) if len(sys.argv) > 1 else DOC
    DOC = doc
    made = []
    for fn in (fig11_e2e, fig12_pareto, fig13_cross_topology, fig14_scale_sensitivity):
        try:
            r = fn()
        except Exception as e:      # 单图失败不影响其余
            r = None
            print(f"[skip] {fn.__name__}: {type(e).__name__}: {e}")
        if r:
            made.append(r)
            print("wrote", r)
    print("R14_CHARTS_DONE:", len(made), "figures")


if __name__ == "__main__":
    main()
