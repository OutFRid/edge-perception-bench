#!/bin/bash
# R14 · WSL 侧 mAP 双口径评分（需先把板端 r14_coco_det_*.json 收到 results/doc/）
export HOME=/root
S=/mnt/g/Git_repo/edge-perception-bench/scripts
D=/mnt/g/Git_repo/edge-perception-bench/results/doc
mkdir -p /tmp/r14
tr -d '\r' < "$S/r14_map_score.py" > /tmp/r14/r14_map_score.py
ls "$D"/r14_coco_det_*.json | wc -l
python3 /tmp/r14/r14_map_score.py \
  --ann /root/data/coco/annotations/instances_val2017.json \
  --det-dir "$D" \
  --images /root/data/coco/val2017 \
  --calib-skip 300 \
  --json "$D/r14_map_coco.json" 2>&1 | grep -vE '^Loading|^Done|creating index' | tail -60
echo R14_SCORE_DONE
