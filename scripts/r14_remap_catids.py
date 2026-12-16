#!/usr/bin/env python3
"""R11 · 离线修正 det JSON 的 category_id（朴素 1..80 -> COCO 非连续官方 id）。

成因：板端 /root/epb/scripts/r13_map_infer.py 是修复前的旧版（`int(c)+1`），
r14_map_infer.py 导入的正是那份，导致本轮 12 个 det JSON 的类别 id 连续而非
官方表（缺 12/26/29/30/45…，无 81..90）。box / score 不受影响，因此可以纯重映射
修复，无需重跑 5000 图推理。

映射：naive n (1..80) = ultralytics 类索引 n-1 -> COCO_IDS[n-1]。
自检：person(1) 必须保持 1；映射后不得再出现官方表外的 id；最大 id 应为 90。

注：COCO_IDS **不在本文件里重新抄一份**（手抄易漏，实测少 2 个就会 IndexError），
而是从唯一权威源 r13_map_infer.py 里用正则 + ast 解析，并硬校验长度 == 80。

用法（WSL，内存友好，逐文件处理）:
    python3 r14_remap_catids.py <det-dir> <out-dir>
"""
import ast
import json
import re
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "r13_map_infer.py"
_m = re.search(r"COCO_IDS\s*=\s*(\[[^\]]*\])", _SRC.read_text(encoding="utf-8"), re.S)
if not _m:
    raise SystemExit(f"在 {_SRC} 里找不到 COCO_IDS 定义")
COCO_IDS = ast.literal_eval(_m.group(1))
assert len(COCO_IDS) == 80, f"COCO_IDS 长度 {len(COCO_IDS)} != 80"
assert len(set(COCO_IDS)) == 80 and COCO_IDS[0] == 1 and COCO_IDS[-1] == 90
VALID = set(COCO_IDS)


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("r14_coco_det_*.json"))
    if not files:
        raise SystemExit(f"no r14_coco_det_*.json under {src}")
    for p in files:
        dets = json.loads(p.read_text())
        naive = sum(1 for d in dets if 1 <= d["category_id"] <= 80)
        for d in dets:
            c = d["category_id"]
            if not 1 <= c <= 80:
                raise SystemExit(f"{p.name}: category_id {c} out of naive range")
            d["category_id"] = COCO_IDS[c - 1]
        ids = {d["category_id"] for d in dets}
        assert 1 in ids, "person lost"                       # person 必须仍在
        assert ids <= VALID, f"{p.name}: 出现官方表外 id"     # 自检
        assert max(ids) <= 90
        o = dst / p.name.replace("r14_coco_det_", "r14c_")
        o.write_text(json.dumps(dets))
        print(f"{p.name} -> {o.name}: n={len(dets)} naive_in_range={naive} "
              f"distinct_cat={len(ids)} max={max(ids)}", flush=True)
        del dets, ids
    print("R14_REMAP_DONE", len(files))


if __name__ == "__main__":
    main()
