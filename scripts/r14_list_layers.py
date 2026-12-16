#!/usr/bin/env python3
"""R14 · 从 AMCT 自动生成的 quant_config.json 提取层清单并按 yolov8 stage 分组。

用途：确定混合量化 Pareto 的层组边界（哪些层名属于 backbone P2/P3、P4/P5、neck、head）。
"""
import json
import re
import sys
from collections import defaultdict

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
layers = {k: v for k, v in cfg.items() if isinstance(v, dict) and "quant_enable" in v}
print(f"top-level keys: {[k for k in cfg if not isinstance(cfg[k], dict)]}")
print(f"quantizable layers: {len(layers)}")

groups = defaultdict(list)
for name in layers:
    m = re.search(r"/model\.(\d+)/", name)
    idx = int(m.group(1)) if m else -1
    if 0 <= idx <= 4:
        g = "backbone_P2P3(0-4)"
    elif 5 <= idx <= 9:
        g = "backbone_P4P5(5-9)"
    elif 10 <= idx <= 15:
        g = "neck_upsample(10-15)"
    else:
        g = "head(16-22)"
    groups[g].append((idx, name))

for g in sorted(groups):
    print(f"\n--- {g}: {len(groups[g])} layers")
    for idx, name in sorted(groups[g]):
        print(f"    {name}")
