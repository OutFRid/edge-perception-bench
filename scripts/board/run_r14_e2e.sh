#!/bin/bash
# R14 · 板端 E2E 视频流矩阵：{FP32, AMCT INT8} x {1,2,4} 路，每格 60s
# 用法: bash run_r14_e2e.sh            （在 /root/epb 下执行）
# 不用 set -u：CANN set_env.sh 引用未定义变量会让非交互 shell 直接退出
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
cd /root/epb
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir -p results
FP=/mnt/e61/workspace/dmd/model/yolov8n.om
Q8=/root/epb/models/yolov8n_amct_int8.om
SEC=${SEC:-60}

for tag in fp32 int8; do
  if [ "$tag" = fp32 ]; then OM=$FP; else OM=$Q8; fi
  for n in 1 2 4; do
    echo "##### E2E $tag ${n}way ($(date +%H:%M:%S))"
    # 只落 JSON，stdout 丢弃：避开 ssh 管道缓冲导致的“看不到输出”误判
    python3 scripts/r14_e2e_stream.py --om "$OM" --n-clips "$n" \
      --seconds "$SEC" --target-fps 30 \
      --json "results/r14_e2e_${tag}_${n}way.json" > "results/r14_e2e_${tag}_${n}way.stdout" 2>&1
    echo "  -> $([ -f "results/r14_e2e_${tag}_${n}way.json" ] && echo ok || echo MISSING)"
    npu-smi info | sed -n '10p'
    sleep 5
  done
done
echo E2E_MATRIX_DONE
