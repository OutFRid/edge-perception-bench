#!/bin/bash
# R13 板端执行入口：训练对照两臂（r15base/r15ca）延时 keep-raw + COCO 5000 过图
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_latency_v2.py scripts/r14_map_infer.py
mkdir -p results/r15_ca_det

for arm in base ca; do
  OM=/root/epb/models/r15_${arm}.om
  ls -lh "$OM"
  echo "=== latency r15${arm} ==="
  python3 scripts/r13_latency_v2.py --keep-raw \
    --oms "$OM:r15${arm}" --json /root/epb/results/r15_lat_r15${arm}.json
  echo "=== det r15${arm} ==="
  python3 scripts/r14_map_infer.py --images /root/epb/coco/val2017 \
    --models r15${arm}="$OM" --out-dir /root/epb/results/r15_ca_det/
done
echo R15_CA_BOARD_DONE