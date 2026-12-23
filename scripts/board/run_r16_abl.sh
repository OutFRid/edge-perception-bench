#!/bin/bash
# R14 T1 板端：同轮五臂矩阵（base/casppf 复用 R13 OM 重测 + 消融三新臂）
# 每臂：延时 keep-raw + COCO 5000 过图；同轮消除轮间漂移
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_latency_v2.py scripts/r14_map_infer.py
mkdir -p results/r16_abl_det
for entry in \
  /root/epb/models/r15_base.om:r16base \
  /root/epb/models/r15_ca.om:r16casppf \
  /root/epb/models/r16_cap4.om:r16cap4 \
  /root/epb/models/r16_cap5.om:r16cap5 \
  /root/epb/models/r16_sesppf.om:r16sesppf ; do
  OM="${entry%%:*}"; tag="${entry##*:}"
  ls -lh "$OM"
  echo "=== latency $tag ==="
  python3 scripts/r13_latency_v2.py --keep-raw --oms "$OM:$tag" \
    --json results/r16_lat_${tag}.json
  echo "=== det $tag ==="
  python3 scripts/r14_map_infer.py --images /root/epb/coco/val2017 \
    --models "$tag=$OM" --out-dir results/r16_abl_det/
done
echo R16_ABL_BOARD_DONE