# -*- coding: utf-8 -*-
"""R14 · T1/T2/T4 板端 raw 延时 Bootstrap 95% CI（离线，方法同 R13：2000 reps seed 20261223）。

数据：results/doc/r16_lat_<tag>.json（--keep-raw，5 轮×200 iters）。
比值对：消融各臂/同轮 base；longca/longbase（50ep 复核开销）；
casppf/base（R13 结论同轮复测）；h1h4/同轮全 INT8（贪心组合回退代价）。
输出：results/doc/r16_bootstrap_ci.json
"""
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parent.parent / "results" / "doc"
REPS, SEED = 2000, 20261223
CAND = ["r16base", "r16casppf", "r16cap4", "r16cap5", "r16sesppf",
        "r16longbase", "r16longca", "r16h1h4", "r16int8ref"]
TAGS = [t for t in CAND if (DOC / f"r16_lat_{t}.json").exists()]
PAIRS = []
for t in ("r16casppf", "r16cap4", "r16cap5", "r16sesppf"):
    if t in TAGS and "r16base" in TAGS:
        PAIRS.append((t, "r16base", f"{t}/base（同轮消融开销）"))
if "r16longca" in TAGS and "r16longbase" in TAGS:
    PAIRS.append(("r16longca", "r16longbase", "longca/longbase（50ep 复核开销）"))
if "r16h1h4" in TAGS and "r16int8ref" in TAGS:
    PAIRS.append(("r16h1h4", "r16int8ref", "h1h4/全INT8（贪心组合回退代价）"))


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]


def main():
    rng = np.random.default_rng(SEED)
    samples = {}
    for t in TAGS:
        d = json.loads((DOC / f"r16_lat_{t}.json").read_text(encoding="utf-8"))
        e = d[0] if isinstance(d, list) else d
        samples[t] = np.asarray(e["raw_compute_ms"], dtype=np.float64)
    n = min(len(v) for v in samples.values())
    idx = rng.integers(0, n, size=(REPS, n))
    boot = {t: v[idx] for t, v in samples.items()}
    stats = {t: {k: np.percentile(b, q, axis=1)
                 for k, q in [("p50", 50), ("p95", 95), ("p99", 99)]}
             for t, b in boot.items()}
    means = {t: b.mean(axis=1) for t, b in boot.items()}
    out = {"method": "percentile bootstrap, reps=%d seed=%d, n=%d/模型, R14 板端 raw" % (REPS, SEED, n),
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
    p = DOC / "r16_bootstrap_ci.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for t in TAGS:
        m = out["models"][t]
        print(f"{t:14s} p50={m['point']['p50']:7.3f} CI{m['ci95']['p50']}  "
              f"p99={m['point']['p99']:7.3f} CI{m['ci95']['p99']}")
    for label, r in out["ratios"].items():
        print(f"{label:36s} p50x={r['p50_ratio']:.4f} CI{r['p50_ci95']}")
    print("saved ->", p)


if __name__ == "__main__":
    main()