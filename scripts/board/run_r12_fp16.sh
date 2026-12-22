#!/bin/bash
# R12 板端执行入口：FP16 档基准（延时 keep-raw + 内存峰值 + COCO 全量过图）
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_latency_v2.py scripts/r12_mem_peak.py scripts/r14_map_infer.py

OM=/root/epb/models/yolov8n_fp16.om
ls -lh "$OM"

echo "=== 1) latency (keep-raw) ==="
python3 scripts/r13_latency_v2.py --keep-raw \
  --oms "$OM:yolov8n_fp16" --json /root/epb/results/r13_lat_yolov8n_fp16.json

echo "=== 2) mem peak ==="
python3 scripts/r12_mem_peak.py --om "$OM" \
  --tag yolov8n_fp16 --iters 600 \
  --json /root/epb/results/r12_mem_yolov8n_fp16.json

echo "=== 3) COCO val2017 det ==="
mkdir -p /root/epb/results/r12_fp16_det
python3 scripts/r14_map_infer.py --images /root/epb/coco/val2017 \
  --models fp16="$OM" --out-dir /root/epb/results/r12_fp16_det/
echo R12_FP16_BOARD_DONE