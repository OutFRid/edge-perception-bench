#!/bin/bash
# R13 板端接力：COCO mAP 推理 → FP32/AMCT 功耗长跑（各10min）
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_map_infer.py scripts/r13_power_sustained.py

echo "=== [A] COCO val2017 map-infer start $(date) ==="
python3 scripts/r13_map_infer.py --images /root/epb/coco/val2017 --out-dir /root/epb/results/
echo "=== [A] done $(date) ==="

echo "=== [B] power sustained FP32 start $(date) ==="
python3 scripts/r13_power_sustained.py --seconds 600 \
  --oms /mnt/e61/workspace/dmd/model/yolov8n.om:yolov8n_fp32 \
  --json /root/epb/results/r13_power_yolov8n_fp32.json
echo "=== [B2] power sustained AMCT start $(date) ==="
python3 scripts/r13_power_sustained.py --seconds 600 \
  --oms /root/epb/models/yolov8n_amct_int8.om:yolov8n_int8_amct \
  --json /root/epb/results/r13_power_yolov8n_int8_amct.json
echo "=== [B] all done $(date) ==="
