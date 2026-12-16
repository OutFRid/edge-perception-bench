#!/bin/bash
# R14 · 板端阶段 4：E2E 消费端并发 A/B（瓶颈归因，不依赖前序数据）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb || exit 1
OM=/root/epb/models/r14_yolov8n_q12.om
mkdir -p results

for n in 1 2 4; do
  for mode in serial mt; do
    python3 scripts/r14_e2e_mt.py --om "$OM" --n-clips "$n" --seconds 60 \
        --mode "$mode" --json results/r14_e2emt_${mode}_${n}way.json \
        > results/r14_e2emt_${mode}_${n}way.stdout 2>&1
    echo "[${mode} ${n}way] $(grep -o '"throughput_fps_total": [0-9.]*' results/r14_e2emt_${mode}_${n}way.json | head -1) $(grep -o '"drop_rate_pct": [0-9.]*' results/r14_e2emt_${mode}_${n}way.json | head -1)"
  done
done

# 附加一档：mt + OpenCV 单线程（排查 resize 抢核）
python3 scripts/r14_e2e_mt.py --om "$OM" --n-clips 4 --seconds 60 --mode mt \
    --cv2-threads 1 --json results/r14_e2emt_mt4_cv1.json \
    > results/r14_e2emt_mt4_cv1.stdout 2>&1
echo "[mt 4way cv2=1] $(grep -o '"throughput_fps_total": [0-9.]*' results/r14_e2emt_mt4_cv1.json | head -1)"
echo R14_PHASE4_DONE
