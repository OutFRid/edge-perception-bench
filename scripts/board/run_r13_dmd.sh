#!/bin/bash
# R13 · DMD 一致性评估扩量：79 clip × 3 帧 = 237 帧（AMCT / modelslim 各一轮，独立进程）
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r8_board_eval.py

echo "=== DMD237 vs AMCT ==="
python3 scripts/r8_board_eval.py \
  --fp32 /mnt/e61/workspace/dmd/model/yolov8n.om \
  --int8 /root/epb/models/yolov8n_amct_int8.om \
  --n-frames 237 --frames-per-clip 3 \
  --json /root/epb/results/r13_dmd237_amct.json 2>&1 | tail -3

echo "=== DMD237 vs modelslim ==="
python3 scripts/r8_board_eval.py \
  --fp32 /mnt/e61/workspace/dmd/model/yolov8n.om \
  --int8 /root/epb/models/yolov8n_s3_int8.om \
  --n-frames 237 --frames-per-clip 3 \
  --json /root/epb/results/r13_dmd237_modelslim.json 2>&1 | tail -3
