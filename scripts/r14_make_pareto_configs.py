#!/usr/bin/env python3
"""R14 · 生成混合量化（层组选择性 FP16 回退）的 AMCT calibration_config。

原理：AMCT calibration 首次运行会自动产出一份 quant_config.json，其中每个可量化层
带 "quant_enable": true。把它按层组改成 false 再用 `--calibration_config` 传回去，
即可让该层组保持浮点、其余层仍 INT8 —— 这是官方支持的混合量化入口，不需要手改图。

层组依据 yolov8n 的 64 个可量化 Conv 命名（/model.<idx>/...）划分：
    H1 head_detect : /model.22/ 全部（cv2 三类 + cv3 三类 + dfl），检测头数值范围最极端
    H2 p5_head     : /model.9/ + idx>=16（SPPF 与整个 neck/head 后半段）
    H4 stem        : /model.0/ /model.1/ /model.2/（输入侧首层，动态范围大）
用法:
    python r14_make_pareto_configs.py <baseline_quant_config.json> <out_dir>
"""
import json
import re
import sys
from pathlib import Path

GROUPS = {
    "h1_head": lambda idx, name: idx == 22,
    "h2_p5_head": lambda idx, name: idx == 9 or idx >= 16,
    "h4_stem": lambda idx, name: idx in (0, 1, 2),
}


def layer_idx(name):
    m = re.search(r"/model\.(\d+)/", name)
    return int(m.group(1)) if m else -1


def main():
    src, outdir = sys.argv[1], sys.argv[2]
    batch_num = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    base = json.load(open(src, encoding="utf-8"))
    layers = [k for k, v in base.items() if isinstance(v, dict) and "quant_enable" in v]
    Path(outdir).mkdir(parents=True, exist_ok=True)
    report = {}
    for gname, pred in GROUPS.items():
        cfg = json.loads(json.dumps(base))          # 深拷贝
        # 必须对齐 batch_num：config 里残留的 300 会让 AMCT 按 300 张标定→OOM(exit 137)
        cfg["batch_num"] = batch_num
        hit = [n for n in layers if pred(layer_idx(n), n)]
        for n in hit:
            cfg[n]["quant_enable"] = False
        p = Path(outdir) / f"{gname}_config.json"
        p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        report[gname] = {"fp_layers": len(hit), "int8_layers": len(layers) - len(hit),
                         "config": str(p), "sample": hit[:3]}
    print(f"total quantizable layers: {len(layers)}")
    for g, r in report.items():
        print(f"\n[{g}] FP={r['fp_layers']} INT8={r['int8_layers']}  -> {r['config']}")
        for s in r["sample"]:
            print(f"    e.g. {s}")
    Path(outdir).joinpath("pareto_plan.json").write_text(
        json.dumps({"total_layers": len(layers), **report}, indent=2, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
