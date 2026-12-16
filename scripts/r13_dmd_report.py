#!/usr/bin/env python3
"""R13 · DMD 一致性口径升级对照：R8 的 16 帧 vs R13 的 237 帧（79 clip × 3）。

读 results/doc/r8_board_eval_amct.json（16 帧）与 r13_dmd237_{amct,modelslim}.json，
输出聚合指标并排表 + cosine 分布（min/p5/median），落盘 r13_dmd_summary.json。
"""
import json
import statistics
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "results" / "doc"


def summarize(path, label):
    d = json.loads((DOC / path).read_text())
    acc = d["accuracy"]
    cos = sorted(f["cosine"] for f in d.get("per_frame", []))
    row = {
        "source": path, "label": label,
        "eval_frames": d.get("eval_frames"),
        "cosine_mean": acc["output_cosine_mean"],
        "cosine_min": acc["output_cosine_min"],
        "cosine_p5": round(cos[int(len(cos) * 0.05)], 5) if cos else None,
        "cosine_median": round(statistics.median(cos), 5) if cos else None,
        "det_mean_fp32": acc["det_count_mean"]["fp32"],
        "det_mean_int8": acc["det_count_mean"]["int8"],
        "person_conf_fp32": acc["person_conf_mean"]["fp32"],
        "person_conf_int8": acc["person_conf_mean"]["int8"],
        "matched_iou_mean": acc["matched_box_iou_mean"],
        "matched_iou_min": acc["matched_box_iou_min"],
        "exec_ms_fp32": d.get("board_exec_ms", {}).get("fp32", {}).get("mean"),
        "exec_ms_int8": d.get("board_exec_ms", {}).get("int8", {}).get("mean"),
    }
    print(f"--- {label}  ({row['eval_frames']} frames)")
    for k in ("cosine_mean", "cosine_min", "cosine_p5", "cosine_median",
              "det_mean_fp32", "det_mean_int8", "person_conf_fp32",
              "person_conf_int8", "matched_iou_mean", "matched_iou_min",
              "exec_ms_fp32", "exec_ms_int8"):
        print(f"    {k:18} {row[k]}")
    return row


rows = [
    summarize("r8_board_eval_amct.json", "AMCT · R8 16帧口径"),
    summarize("r13_dmd237_amct.json", "AMCT · R13 237帧口径"),
    summarize("r13_dmd237_modelslim.json", "modelslim · R13 237帧口径"),
]
out = DOC / "r13_dmd_summary.json"
out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
print("\nsummary ->", out)
