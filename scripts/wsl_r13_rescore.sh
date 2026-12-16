#!/bin/bash
# R13 · WSL 侧：类别映射修正 + 重评分 + 逐类 AP（后台可续跑）
set -e
S=/mnt/g/Git_repo/edge-perception-bench/scripts
mkdir -p /tmp/r13
for f in r13_remap_cat.py r13_map_score.py r13_map_perclass.py; do
  tr -d '\r' < "$S/$f" > "/tmp/r13/$f"
done

echo "=== [1] remap category_id ==="
python3 /tmp/r13/r13_remap_cat.py /root/data/coco/det /root/data/coco/det_fixed

echo "=== [2] rescore (fixed) ==="
python3 /tmp/r13/r13_map_score.py \
  --ann /root/data/coco/annotations/instances_val2017.json \
  --det-dir /root/data/coco/det_fixed \
  --json /mnt/g/Git_repo/edge-perception-bench/results/doc/r13_map_coco.json \
  2>&1 | tee /tmp/r13/score.log | grep -E "Average Precision|=====|summary" || true

echo "=== [3] per-class AP ==="
python3 /tmp/r13/r13_map_perclass.py \
  --gt /root/data/coco/annotations/instances_val2017.json \
  --det-dir /root/data/coco/det_fixed \
  --out /mnt/g/Git_repo/edge-perception-bench/results/doc/r13_map_perclass.json \
  2>&1 | tee /tmp/r13/perclass.log

echo "=== all done ==="
