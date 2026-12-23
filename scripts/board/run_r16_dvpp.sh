#!/bin/bash
# R14 T3 板端：同 OM 同 clips 同节拍，cv 与 dvpp 预处理各跑 120s E2E
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r16_e2e_dvpp.py scripts/r16_dvpp_pre.py scripts/r7_dvpp_smoke.py \
  scripts/r14_e2e_stream.py scripts/infer_dms_pipeline.py
OM=/root/epb/models/r14_yolov8n_q12.om
ls -lh "$OM"
echo "=== E2E pre=cv ==="
python3 scripts/r16_e2e_dvpp.py --om "$OM" --pre cv --n-clips 2 --seconds 120 \
  --json results/r16_e2e_cv.json
echo "=== E2E pre=dvpp ==="
python3 scripts/r16_e2e_dvpp.py --om "$OM" --pre dvpp --n-clips 2 --seconds 120 \
  --json results/r16_e2e_dvpp.json
echo R16_DVPP_BOARD_DONE