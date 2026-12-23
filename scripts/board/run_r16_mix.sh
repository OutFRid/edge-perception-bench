#!/bin/bash
# R14 T4 板端：贪心组合 h1h4 延时 keep-raw + 同轮全 INT8 参照 + COCO 5000 过图
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_latency_v2.py scripts/r14_map_infer.py
mkdir -p results/r16_mix_det
echo "=== latency r16h1h4 ==="
python3 scripts/r13_latency_v2.py --keep-raw \
  --oms /root/epb/models/r16_h1h4.om:r16h1h4 --json results/r16_lat_r16h1h4.json
echo "=== latency r16int8ref (same round) ==="
python3 scripts/r13_latency_v2.py --keep-raw \
  --oms /root/epb/models/r14_yolov8n_q12.om:r16int8ref --json results/r16_lat_r16int8ref.json
echo "=== det r16h1h4 ==="
python3 scripts/r14_map_infer.py --images /root/epb/coco/val2017 \
  --models r16h1h4=/root/epb/models/r16_h1h4.om --out-dir results/r16_mix_det/
echo R16_MIX_BOARD_DONE