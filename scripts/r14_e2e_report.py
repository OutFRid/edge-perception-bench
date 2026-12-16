#!/usr/bin/env python3
"""R14 · 汇总 E2E 视频流矩阵，并与 bench 口径（纯推理循环）对照。

关键对照：r13 的延时/吞吐是「同一张图反复喂 NPU」的 bench 口径；E2E 是「按 30fps
节拍持续供帧 + 完整流水线」口径。两者之差即真实业务的可用吞吐。
用法: python r14_e2e_report.py <results_dir>
"""
import json
import sys
from pathlib import Path

# r13 板端 bench 口径稳态吞吐（来源 results/doc/r13_power_summary.json）
BENCH_FPS = {"fp32": 59.2, "int8": 69.1}

rows = []
d = Path(sys.argv[1])
for tag in ("fp32", "int8"):
    for n in (1, 2, 4):
        p = d / f"r14_e2e_{tag}_{n}way.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        bench = BENCH_FPS.get(tag)
        rows.append({
            "om": tag, "streams": n,
            "target_fps_total": j["n_clips"] * j["target_fps"],
            "supply_fps_per_stream": j.get("supply_fps_per_stream"),
            "throughput_fps_total": j["throughput_fps_total"],
            "realtime_achieved_pct": j["realtime_achieved_pct"],
            "drop_rate_pct": j["drop_rate_pct"],
            "e2e_p50_ms": j["e2e_latency_ms"]["p50"],
            "e2e_p95_ms": j["e2e_latency_ms"]["p95"],
            "stage_ms": j["stage_ms"],
            "decode_ms_mean": j.get("decode_ms_mean"),
            "bench_fps_ref": bench,
            "pipeline_vs_bench_pct": (round(100 * j["throughput_fps_total"] / bench, 1)
                                      if bench else None),
        })

out = {"rows": rows,
       "note": "bench 口径=纯推理循环(r13 稳态 fps)；E2E=30fps 持续供帧完整流水线(decode+pre+infer+post)",
       }
Path(d / "r14_e2e_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                            encoding="utf-8")

print(f"{'om':6} {'streams':>7} {'tput':>7} {'real%':>7} {'drop%':>7} "
      f"{'pre_ms':>7} {'infer_ms':>9} {'post_ms':>8} {'p50_ms':>7} {'vs_bench%':>9}")
for r in rows:
    s = r["stage_ms"]
    print(f"{r['om']:6} {r['streams']:>7} {r['throughput_fps_total']:>7.2f} "
          f"{r['realtime_achieved_pct']:>7.1f} {r['drop_rate_pct']:>7.1f} "
          f"{s.get('pre', {}).get('mean', 0):>7.2f} {s.get('infer', {}).get('mean', 0):>9.2f} "
          f"{s.get('post', {}).get('mean', 0):>8.2f} {r['e2e_p50_ms']:>7.1f} "
          f"{r['pipeline_vs_bench_pct']:>9.1f}")
print("\nwrote", d / "r14_e2e_summary.json")
