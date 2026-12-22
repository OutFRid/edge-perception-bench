# -*- coding: utf-8 -*-
"""R13 · r14 十一模型延时矩阵补 Bootstrap 95% CI（离线，板端零成本）。

数据：results/doc/r15_lat_<tag>.json（R13 板端重跑，--keep-raw，5 轮×200 iters）。
方法：百分位法，对每模型 1000 个逐次 compute_ms 有放回重采样 2000 次，
      取 p50/p95/p99/mean 统计量的 2.5%/97.5% 分位为 CI；
      加速比/开销比 = 两模型独立重采样统计量之比的分布分位（同 R12 口径）。
输出：results/doc/r15_bootstrap_ci.json
"""
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parent.parent / "results" / "doc"
REPS, SEED = 2000, 20261223
TAGS = ["mnv3s_fp32", "mnv3s_int8", "v8n_fp32", "v8n_h1_head", "v8n_h2_p5head",
        "v8n_h4_stem", "v8n_int8_coco12", "v8n_int8_coco32", "v8n_int8_dmd12",
        "v8s_fp32", "v8s_int8_coco12"]
# 训练对照两臂（R13 板端回收后自动纳入）
TAGS += [t for t in ("r15base", "r15ca") if (DOC / f"r15_lat_{t}.json").exists()]
# (分子, 分母, 含义)：比值<1 为加速，>1 为开销
PAIRS = [
    ("mnv3s_int8", "mnv3s_fp32", "mnv3s INT8/FP32"),
    ("v8s_int8_coco12", "v8s_fp32", "v8s INT8/FP32"),
    ("v8n_int8_coco12", "v8n_fp32", "v8n INT8(coco12)/FP32"),
    ("v8n_int8_coco32", "v8n_fp32", "v8n INT8(coco32)/FP32"),
    ("v8n_int8_dmd12", "v8n_fp32", "v8n INT8(dmd12)/FP32"),
    ("v8n_h1_head", "v8n_fp32", "h1_head/FP32"),
    ("v8n_h2_p5head", "v8n_fp32", "h2_p5head/FP32"),
    ("v8n_h4_stem", "v8n_fp32", "h4_stem/FP32"),
    ("v8n_h1_head", "v8n_int8_coco12", "h1_head/全INT8（回退代价）"),
]
if "r15ca" in TAGS and "r15base" in TAGS:
    PAIRS.append(("r15ca", "r15base", "CA插入/基线（训练对照开销）"))


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]


def main():
    rng = np.random.default_rng(SEED)
    samples = {}
    for t in TAGS:
        d = json.loads((DOC / f"r15_lat_{t}.json").read_text(encoding="utf-8"))
        e = d[0] if isinstance(d, list) else d
        samples[t] = np.asarray(e["raw_compute_ms"], dtype=np.float64)
    n = min(len(v) for v in samples.values())
    idx = rng.integers(0, n, size=(REPS, n))
    boot = {t: v[idx] for t, v in samples.items()}
    stats = {t: {k: np.percentile(b, q, axis=1)
                 for k, q in [("p50", 50), ("p95", 95), ("p99", 99)]}
             for t, b in boot.items()}
    means = {t: b.mean(axis=1) for t, b in boot.items()}

    out = {"method": "percentile bootstrap, reps=%d seed=%d, n=%d/模型, R13 板端重跑 raw" % (REPS, SEED, n),
           "models": {}, "ratios": {}}
    for t in TAGS:
        pt = {k: round(float(np.percentile(samples[t], q)), 3)
              for k, q in [("p50", 50), ("p95", 95), ("p99", 99)]}
        pt["mean"] = round(float(samples[t].mean()), 3)
        out["models"][t] = {"point": pt,
                            "ci95": {k: ci(stats[t][k]) for k in stats[t]},
                            "mean_ci95": ci(means[t])}
    for a, b, label in PAIRS:
        r50 = stats[a]["p50"] / stats[b]["p50"]
        r99 = stats[a]["p99"] / stats[b]["p99"]
        out["ratios"][label] = {
            "p50_ratio": round(float(np.median(r50)), 4), "p50_ci95": ci(r50),
            "p99_ratio": round(float(np.median(r99)), 4), "p99_ci95": ci(r99)}
    p = DOC / "r15_bootstrap_ci.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for t in TAGS:
        m = out["models"][t]
        print(f"{t:18s} p50={m['point']['p50']:7.3f} CI{m['ci95']['p50']}  "
              f"p99={m['point']['p99']:7.3f} CI{m['ci95']['p99']}")
    for label, r in out["ratios"].items():
        print(f"{label:28s} p50x={r['p50_ratio']:.4f} CI{r['p50_ci95']}")
    print("saved ->", p)


if __name__ == "__main__":
    main()