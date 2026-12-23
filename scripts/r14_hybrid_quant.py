#!/usr/bin/env python3
"""R14 · 混合量化（层组选择性 FP 回退）——AMCT 官方流程 + quant_config 注入。

为什么不能直接用 CLI：`--calibration_config` 期望的是算法定义 .cfg（protobuf text），
而带 per-layer `quant_enable` 的 quant_config.json 是 AMCT 每次运行在临时目录里
**新生成**的（command.py: create_quant_config → parse_quant_config → quantize_model），
CLI 没有「读回用户 quant_config」的入口。

做法：monkey-patch `amct_onnx.create_quant_config`，在它生成 quant_config.json 之后、
被 parse 之前，把目标层组的 quant_enable 置 False，随后完全复用官方标定/量化/保存流程
（含数据加载与 IFMR 搜索），保证除层开关外与纯 INT8 基线严格同口径。

用法（WSL，amct conda 环境）:
    python r14_hybrid_quant.py --group h1_head --out-prefix /root/amct/quant/r14_h1
"""
import argparse
import json
import re
import sys

GROUPS = {
    # 只回退检测头（model.22 的 cv2/cv3/dfl，共 19 个 Conv）
    "h1_head": r"/model\.22/",
    # SPPF + neck/head 后半段（model.9, 16~22）
    "h2_p5_head": r"/model\.(9|1[6-9]|2[0-2])/",
    # 只回退输入侧 stem 与首个 C2f（model.0/1/2）
    "h4_stem": r"/model\.(0|1|2)/",
    # R14 T4 贪心组合：head + stem（h1 ∪ h4， disjoint 层组）
    "h1h4_head_stem": r"/model\.(22|0|1|2)/",
}

ap = argparse.ArgumentParser()
ap.add_argument("--group", required=True, choices=sorted(GROUPS))
ap.add_argument("--model", default="/root/quant/yolov8n_fp32.onnx")
ap.add_argument("--data-dir", default="/root/amct/calib_coco300/")
ap.add_argument("--out-prefix", required=True)
ap.add_argument("--batch-num", type=int, default=12)
a = ap.parse_args()

pat = re.compile(GROUPS[a.group])

sys.argv = [
    "amct_onnx", "calibration",
    "--model", a.model,
    "--save_path", a.out_prefix,
    "--input_shape", "images:1,3,640,640",
    "--data_dir", a.data_dir,
    "--data_types", "float32",
    "--batch_num", str(a.batch_num),
]

import amct_onnx as amct  # noqa: E402

_orig_create = amct.create_quant_config
stats = {"fp": 0, "total": 0}


def patched_create(config_file, **kw):
    ret = _orig_create(config_file, **kw)
    with open(config_file, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["batch_num"] = a.batch_num          # 防残留大 batch_num 触发 OOM
    for k, v in cfg.items():
        if isinstance(v, dict) and "quant_enable" in v:
            stats["total"] += 1
            if pat.search(k):
                v["quant_enable"] = False
                stats["fp"] += 1
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)
    print(f"[inject] group={a.group}: {stats['fp']}/{stats['total']} layers -> FP, "
          f"INT8={stats['total'] - stats['fp']}", flush=True)
    return ret


amct.create_quant_config = patched_create

from amct_onnx.cmd_line_tools.command import main  # noqa: E402

try:
    main()
finally:
    print(f"[result] {a.group}: FP={stats['fp']} INT8={stats['total'] - stats['fp']}",
          flush=True)
