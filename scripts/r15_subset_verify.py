# -*- coding: utf-8 -*-
"""R13 · 子集完整性校验：PIL verify 全量 20000 图，坏/缺文件自动重下并重验。

并行下载存在「计数齐但个别文件未落盘/半写」竞态，训练前必须过本校验。
"""
import json
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path("/root/data/coco/subset20k")
man = json.load(open("/root/r15/subset_manifest.json", encoding="utf-8"))["images"]


def bad_list():
    bad = []
    for m in man:
        p = ROOT / "images" / m["file_name"]
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            bad.append(m["file_name"])
    return bad


bad = bad_list()
print("FIRST_PASS_BAD", len(bad), flush=True)
for rnd in range(3):
    if not bad:
        break
    for fn in bad:
        url = "http://images.cocodataset.org/train2017/" + fn
        dst = ROOT / "images" / fn
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
    bad = bad_list()
    print(f"ROUND{rnd}_BAD", len(bad), flush=True)
if bad:
    raise SystemExit(f"SUBSET_STILL_BAD: {bad[:10]}")
print("SUBSET_VERIFY_OK", len(man), flush=True)