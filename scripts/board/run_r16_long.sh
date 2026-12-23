#!/bin/bash
# R14 T2 板端：50 epochs 复核两臂（同轮延时 keep-raw + COCO 5000 过图）
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_latency_v2.py scripts/r14_map_infer.py
mkdir -p results/r16_long_det
for arm in longbase longca; do
  OM=/root/epb/models/r16_${arm}.om
  ls -lh "$OM"
  echo "=== latency r16${arm} ==="
  python3 scripts/r13_latency_v2.py --keep-raw --oms "$OM:r16${arm}" \
    --json results/r16_lat_r16${arm}.json
  echo "=== det r16${arm} ==="
  python3 scripts/r14_map_infer.py --images /root/epb/coco/val2017 \
    --models "r16${arm}=$OM" --out-dir results/r16_long_det/
done
echo R16_LONG_BOARD_DONE