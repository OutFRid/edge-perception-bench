#!/bin/bash
# R14 · 板端阶段 2：mobilenetv3 三方一致性 + 扩展延时矩阵（须在 mAP 全量推理结束后跑）
# 用法: bash run_r14_phase2.sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
cd /root/epb || exit 1
mkdir -p results

echo "=== 1) mnv3s 三方一致性（torch vs fp32.om vs int8.om）==="
python3 scripts/r14_mnv3_eval.py \
  --images /root/epb/coco/val2017 \
  --models fp32=/root/epb/models/mnv3s_fp32.om,int8=/root/epb/models/mnv3s_q12.om \
  --ref /root/epb/results/r14_mnv3_torch_ref.json \
  --ref-logits /root/epb/results/mnv3_torch_logits.npz \
  --limit 500 --json /root/epb/results/r14_mnv3_eval.json 2>&1 | tail -15

echo "=== 2) 扩展延时矩阵（11 个 OM，学术口径 5 轮 x200 + warmup50）==="
python3 scripts/r13_latency_v2.py --iters 200 --rounds 5 --warmup 50 \
  --json /root/epb/results/r14_latency_ext.json \
  --oms \
  /mnt/e61/workspace/dmd/model/yolov8n.om:v8n_fp32 \
  /root/epb/models/yolov8n_amct_int8.om:v8n_int8_dmd12 \
  /root/epb/models/r14_yolov8n_q12.om:v8n_int8_coco12 \
  /root/epb/models/r14_yolov8n_q32.om:v8n_int8_coco32 \
  /root/epb/models/r14_yolov8n_h1_head.om:v8n_h1_head \
  /root/epb/models/r14_yolov8n_h2_p5_head.om:v8n_h2_p5head \
  /root/epb/models/r14_yolov8n_h4_stem.om:v8n_h4_stem \
  /root/epb/models/r14_yolov8s_fp32.om:v8s_fp32 \
  /root/epb/models/r14_yolov8s_q12.om:v8s_int8_coco12 \
  /root/epb/models/mnv3s_fp32.om:mnv3s_fp32 \
  /root/epb/models/mnv3s_q12.om:mnv3s_int8 2>&1 | grep -E 'round 4|SKIP|saved'

echo R14_PHASE2_DONE
