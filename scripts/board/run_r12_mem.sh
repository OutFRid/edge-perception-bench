#!/bin/bash
# R12 板端执行入口：内存峰值双口径补采（每 OM 独立进程）
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r12_mem_peak.py

mkdir -p results
python3 scripts/r12_mem_peak.py \
  --om /mnt/e61/workspace/dmd/model/yolov8n.om \
  --tag yolov8n_fp32 --iters 600 \
  --json /root/epb/results/r12_mem_yolov8n_fp32.json
python3 scripts/r12_mem_peak.py \
  --om /root/epb/models/yolov8n_amct_int8.om \
  --tag yolov8n_int8_amct --iters 600 \
  --json /root/epb/results/r12_mem_yolov8n_int8_amct.json
python3 scripts/r12_mem_peak.py \
  --om /root/epb/models/yolov8n_s3_int8.om \
  --tag yolov8n_int8_modelslim --iters 600 \
  --json /root/epb/results/r12_mem_yolov8n_int8_modelslim.json
echo R12_MEM_ALL_DONE