#!/bin/bash
# R13 · 仅解析阶段（采集已完成，跳过 msprof）
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
for t in amct modelslim; do
  d=$(ls -d /root/epb/prof_r13_$t/PROF_* | head -1)
  python3 scripts/parse_r4.py "$d" /root/epb/results/prof_r13_$t 2>&1 | tail -2
done
