#!/usr/bin/env python3
"""R11 · 汇总 phase5 补采的两张表：11 模型延时矩阵 + E2E 消费端并发 A/B。

只读 results/doc，打印可直接粘进周志的 markdown 表格。
字段名兼容性处理：r13_latency_v2.py 在不同版本里用过 compute_ms / compute_p50，
这里两者都试，取第一个存在的。
"""
import json
import sys
from pathlib import Path

DOC = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(__file__).resolve().parents[1] / "results" / "doc"


def pick(rec, *keys, default="?"):
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
    return default


def stat(v, key="mean"):
    """compute_ms 是 {mean,std,p50,p95,p99,min,max} 字典；兼容标量。"""
    if isinstance(v, dict):
        return v.get(key, "?")
    return v if v is not None else "?"


print("### 延时矩阵（r14_latency_ext.json）")
lat = json.loads((DOC / "r14_latency_ext.json").read_text())
if isinstance(lat, dict):
    lat = lat.get("results", lat)
print(f"共 {len(lat)} 项；字段样例 keys = {sorted(lat[0].keys())}\n")
print("| 模型 | compute mean | p50 | p99 | h2d | d2h | total_infer | fps | 轮间 std |")
print("|---|---|---|---|---|---|---|---|---|")
for r in lat:
    comp = r.get("compute_ms", {})
    print(f"| {r.get('tag', '?')} | {stat(comp)} | {stat(comp, 'p50')} | "
          f"{stat(comp, 'p99')} | {stat(r.get('h2d_ms'))} | {stat(r.get('d2h_ms'))} | "
          f"{stat(r.get('total_infer_ms'))} | {r.get('fps', '?')} | "
          f"{r.get('cross_round_compute_std', '?')} |")

print("\n### E2E 消费端并发 A/B（r14_e2emt_*.json）")
print("""字段订正：采集脚本里的 `stage.lock_wait` 名字是错的——它在 `with npu_lock:`
内部计时，记录的是**锁内执行时长**；而 `stage.infer = t2-t1` 在**取锁之前**起表，
所以 infer = 排队等锁 + 执行。旧字段 `npu_lock_wait_share_pct` 对串行模式恒为 50%（无信息）。
本表不重跑，直接离线导出真实排队：queue = infer - exec。""")
print("| 档位 | 模式 | cv2 | 总吞吐 fps | 单路 fps | done 帧 | 丢帧% | pre | "
      "infer(含排队) | exec(锁内) | queue=排队 | queue 占 infer% | E2E p50 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
rows = []
for p in sorted(DOC.glob("r14_e2emt_*.json")):
    d = json.loads(p.read_text())
    st = d.get("stage_ms", {})
    infer = st.get("infer", {}).get("mean")
    exec_ = st.get("lock_wait", {}).get("mean")        # 实为锁内执行时长
    queue = round(infer - exec_, 2) if infer and exec_ else None
    qshare = round(100 * queue / infer, 1) if queue is not None and infer else None
    rows.append([
        p.stem.replace("r14_e2emt_", ""),
        d.get("mode", "?"),
        d.get("cv2_threads", "?"),
        d.get("throughput_fps_total", "?"),
        d.get("throughput_fps_per_stream", "?"),
        d.get("frames_done", "?"),
        d.get("drop_rate_pct", "?"),
        st.get("pre", {}).get("mean", "?"),
        infer, exec_, queue, qshare,
        d.get("e2e_latency_ms", {}).get("p50", "?"),
    ])
order = {"smoke": 0, "serial_1way": 1, "mt_1way": 2, "serial_2way": 3,
         "mt_2way": 4, "serial_4way": 5, "mt_4way": 6, "mt4_cv1": 7}
for r in sorted(rows, key=lambda x: order.get(x[0], 99)):
    print("| " + " | ".join(str(x) for x in r) + " |")

print("\n### 同路数下 mt 相对 serial 的吞吐差")
for n in (1, 2, 4):
    s = [r for r in rows if r[0] == f"serial_{n}way"]
    m = [r for r in rows if r[0] == f"mt_{n}way"]
    if s and m:
        a, b = s[0][3], m[0][3]
        print(f"  {n} 路：serial {a} fps -> mt {b} fps = "
              f"{100 * (b - a) / a:+.1f}%")
