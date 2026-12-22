#!/bin/bash
# R12 板端执行入口：CA-YOLOv8n 编译预检 OM 的延时 + 内存峰值
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_latency_v2.py scripts/r12_mem_peak.py

OM=/root/epb/models/yolov8n_ca_sppf.om
ls -lh "$OM"

python3 scripts/r13_latency_v2.py --keep-raw \
  --oms "$OM:yolov8n_ca_sppf" --json /root/epb/results/r13_lat_yolov8n_ca_sppf.json
python3 scripts/r12_mem_peak.py --om "$OM" \
  --tag yolov8n_ca_sppf --iters 600 \
  --json /root/epb/results/r12_mem_yolov8n_ca_sppf.json
echo R12_CA_BOARD_DONE