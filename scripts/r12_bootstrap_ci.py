# -*- coding: utf-8 -*-
"""R12: 对板端逐次延时原始样本做 Bootstrap，给出 p50/p99/mean 的 95% 置信区间。

背景：开题报告 6.2.5 承诺「重复实验并以 Bootstrap 估计不确定性」，但此前
r13/r14 的汇总 JSON 只存了统计量，无法重采样。本脚本改用带 --keep-raw 落盘的
五个文件（各 1000 条逐次 compute 延时），离线重采样，不需上板。

口径：compute_ms = aclmdlExecute 同步调用耗时（纯推理，不含 h2d/d2h）。
局限：仅覆盖 yolov8n 的 fp32 / fp16 / int8_amct / int8_modelslim / ca_sppf 五档，
      11 模型矩阵的其余档位无原始样本，不在本 CI 覆盖范围内。

用法：python scripts/r12_bootstrap_ci.py [--reps 2000] [--seed 20261222]
输出：results/doc/r12_bootstrap_ci.json
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOC = os.path.join(ROOT, "results", "doc")

SOURCES = [
    ("yolov8n_fp32", "r13_lat_yolov8n_fp32.json"),
    ("yolov8n_fp16", "r13_lat_yolov8n_fp16.json"),
    ("yolov8n_int8_amct", "r13_lat_yolov8n_int8_amct.json"),
    ("yolov8n_int8_modelslim", "r13_lat_yolov8n_int8_modelslim.json"),
    ("yolov8n_ca_sppf", "r13_lat_yolov8n_ca_sppf.json"),
]


def ci(vals, reps, rng):
    """百分位 Bootstrap：重采样 reps 次，取 2.5/97.5 分位作 95% CI。"""
    a = np.asarray(vals, dtype=np.float64)
    n = a.size
    idx = rng.integers(0, n, size=(reps, n))
    boots = a[idx]
    stats = {
        "mean": boots.mean(axis=1),
        "p50": np.percentile(boots, 50, axis=1),
        "p95": np.percentile(boots, 95, axis=1),
        "p99": np.percentile(boots, 99, axis=1),
    }
    out = {}
    for k, v in stats.items():
        point = float(a.mean()) if k == "mean" else float(np.percentile(a, int(k[1:])))
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[k] = {
            "point": round(point, 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "ci95_width": round(float(hi - lo), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    res = {
        "round": "R12",
        "date": "2026-12-22",
        "method": "percentile bootstrap on per-iteration compute_ms",
        "metric_definition": "compute_ms = aclmdlExecute synchronous call, pure inference (excludes h2d/d2h)",
        "reps": args.reps,
        "seed": args.seed,
        "coverage_limit": "only yolov8n fp32/fp16/int8_amct/int8_modelslim/ca_sppf have raw samples (1000 each); "
                          "other models in the 11-model matrix store aggregates only",
        "models": {},
    }

    samples = {}
    for tag, fn in SOURCES:
        path = os.path.join(DOC, fn)
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        entries = d if isinstance(d, list) else [d]
        e = next(x for x in entries if isinstance(x, dict) and "raw_compute_ms" in x)
        vals = e["raw_compute_ms"]
        samples[tag] = np.asarray(vals, dtype=np.float64)
        res["models"][tag] = {
            "source_file": "results/doc/" + fn,
            "n_samples": len(vals),
            "om": e.get("om"),
            "iters_per_round": e.get("iters_per_round"),
            "rounds": e.get("rounds"),
            "bootstrap": ci(vals, args.reps, rng),
        }

    # 加速比值的 CI：独立重采样两组，算 fp32/候选档的 p50 比值分布
    base = samples["yolov8n_fp32"]
    res["speedup_ratio_ci"] = {}
    for tag in ("yolov8n_fp16", "yolov8n_int8_amct", "yolov8n_int8_modelslim"):
        q = samples[tag]
        nb, nq = base.size, q.size
        ib = rng.integers(0, nb, size=(args.reps, nb))
        iq = rng.integers(0, nq, size=(args.reps, nq))
        ratio = (np.percentile(base[ib], 50, axis=1)
                 / np.percentile(q[iq], 50, axis=1))
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        point = float(np.percentile(base, 50) / np.percentile(q, 50))
        res["speedup_ratio_ci"][tag] = {
            "definition": "p50(fp32) / p50(candidate), >1 means candidate faster",
            "point": round(point, 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "speedup_pct_point": round((point - 1) * 100, 2),
            "speedup_pct_ci95": [round((float(lo) - 1) * 100, 2),
                                 round((float(hi) - 1) * 100, 2)],
        }

    # CA 插入开销比值的 CI：p50(ca)/p50(fp32)，>1 的部分即额外开销
    q = samples["yolov8n_ca_sppf"]
    nb, nq = base.size, q.size
    ib = rng.integers(0, nb, size=(args.reps, nb))
    iq = rng.integers(0, nq, size=(args.reps, nq))
    ratio = (np.percentile(q[iq], 50, axis=1)
             / np.percentile(base[ib], 50, axis=1))
    lo, hi = np.percentile(ratio, [2.5, 97.5])
    point = float(np.percentile(q, 50) / np.percentile(base, 50))
    res["ca_overhead_ratio_ci"] = {
        "definition": "p50(ca_sppf) / p50(fp32), >1 means CA adds latency",
        "point": round(point, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "overhead_pct_point": round((point - 1) * 100, 2),
        "overhead_pct_ci95": [round((float(lo) - 1) * 100, 2),
                              round((float(hi) - 1) * 100, 2)],
    }

    out = os.path.join(DOC, "r12_bootstrap_ci.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved:", out)
    for tag, m in res["models"].items():
        b = m["bootstrap"]
        print("%-26s n=%d p50=%.3f [%.3f,%.3f] p99=%.3f [%.3f,%.3f]" % (
            tag, m["n_samples"], b["p50"]["point"], b["p50"]["ci95_low"],
            b["p50"]["ci95_high"], b["p99"]["point"], b["p99"]["ci95_low"],
            b["p99"]["ci95_high"]))
    for tag, r in res["speedup_ratio_ci"].items():
        print("%-26s speedup=%+.2f%% CI95=[%+.2f%%,%+.2f%%]" % (
            tag, r["speedup_pct_point"], r["speedup_pct_ci95"][0], r["speedup_pct_ci95"][1]))
    r = res["ca_overhead_ratio_ci"]
    print("%-26s overhead=%+.2f%% CI95=[%+.2f%%,%+.2f%%]" % (
        "yolov8n_ca_sppf", r["overhead_pct_point"], r["overhead_pct_ci95"][0], r["overhead_pct_ci95"][1]))


if __name__ == "__main__":
    main()
