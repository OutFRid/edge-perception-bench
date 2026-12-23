#!/bin/bash
# R14 T3 根因微基准入口：真实 clip 首帧组件拆分
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r16_pre_micro.py
CLIP=$(ls /mnt/e61/workspace/dmd/gA/*/*/*_mosaic.avi | head -1)
echo "clip: $CLIP"
python3 scripts/r16_pre_micro.py --clip "$CLIP" --json results/r16_pre_micro.json
echo R16_MICRO_DONE