#!/usr/bin/env python3
"""R11 · 汇总 scale 扰动扫描的板端一致性结果（本地跑，产出一张表）。

输入：results/doc/r14_scale_<tag>.json（r8_board_eval.py 的输出格式）
输出：打印对比表 + 写 results/doc/r14_scale_summary.json
"""
import json
import statistics
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "results" / "doc"

# 变体含义：uniXXX = 全部 dequant scale 同乘 XXX/100；jitXXX = 逐通道高斯抖动
DESC = {
    "id100": "identity (factor=1.00, 对照组)",
    "uni090": "uniform x0.90",
    "uni095": "uniform x0.95",
    "uni105": "uniform x1.05",
    "uni110": "uniform x1.10",
    "jit005": "per-channel jitter sigma=0.05",
    "jit010": "per-channel jitter sigma=0.10",
}


def load(tag):
    f = DOC / f"r14_scale_{tag}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    pf = d.get("per_frame", [])
    cos = [x["cosine"] for x in pf if x.get("cosine") is not None]
    det_i = [x.get("det_int8") for x in pf if x.get("det_int8") is not None]
    det_f = [x.get("det_fp32") for x in pf if x.get("det_fp32") is not None]
    acc = d.get("accuracy", {})
    ex = d.get("board_exec_ms", {})
    return {
        "tag": tag,
        "desc": DESC.get(tag, tag),
        "frames": len(pf),
        "cosine_mean": round(statistics.mean(cos), 5) if cos else None,
        "cosine_min": round(min(cos), 5) if cos else None,
        "det_int8_mean": round(statistics.mean(det_i), 2) if det_i else None,
        "det_fp32_mean": round(statistics.mean(det_f), 2) if det_f else None,
        "det_int8_zero_frames": sum(1 for v in det_i if v == 0) if det_i else None,
        "matched_iou_mean": acc.get("matched_box_iou_mean"),
        "exec_int8_ms": (ex.get("int8") or {}).get("mean"),
        "person_conf_int8": (acc.get("person_conf_mean") or {}).get("int8"),
    }


def main():
    rows = [r for r in (load(t) for t in DESC) if r]
    if not rows:
        raise SystemExit("no r14_scale_*.json found in results/doc")
    hdr = (f"{'variant':<8} {'desc':<34} {'cos_mean':>9} {'cos_min':>9} "
           f"{'det_int8':>9} {'det_fp32':>9} {'zero_frames':>11} {'IoU':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        iou = f"{r['matched_iou_mean']:.3f}" if r["matched_iou_mean"] else "  n/a"
        print(f"{r['tag']:<8} {r['desc']:<34} {r['cosine_mean']:>9} "
              f"{r['cosine_min']:>9} {str(r['det_int8_mean']):>9} "
              f"{str(r['det_fp32_mean']):>9} {str(r['det_int8_zero_frames']):>11} {iou:>6}")
    out = DOC / "r14_scale_summary.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
