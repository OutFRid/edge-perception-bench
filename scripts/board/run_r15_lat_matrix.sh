#!/bin/bash
# R13 板端执行入口：r14 十一模型矩阵补 raw 日志（每 OM 独立进程，--keep-raw）
# 目的：离线 Bootstrap CI 需要逐次样本；r14_latency_ext.json 只有轮级汇总
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_latency_v2.py
mkdir -p results

OMS="
/root/epb/models/mnv3s_fp32.om:mnv3s_fp32
/root/epb/models/mnv3s_q12.om:mnv3s_int8
/mnt/e61/workspace/dmd/model/yolov8n.om:v8n_fp32
/root/epb/models/r14_yolov8n_h1_head.om:v8n_h1_head
/root/epb/models/r14_yolov8n_h2_p5_head.om:v8n_h2_p5head
/root/epb/models/r14_yolov8n_h4_stem.om:v8n_h4_stem
/root/epb/models/r14_yolov8n_q12.om:v8n_int8_coco12
/root/epb/models/r14_yolov8n_q32.om:v8n_int8_coco32
/root/epb/models/yolov8n_amct_int8.om:v8n_int8_dmd12
/root/epb/models/r14_yolov8s_fp32.om:v8s_fp32
/root/epb/models/r14_yolov8s_q12.om:v8s_int8_coco12
"
for entry in $OMS; do
  tag="${entry##*:}"
  python3 scripts/r13_latency_v2.py --oms "$entry" --keep-raw \
    --iters 200 --rounds 5 --warmup 50 \
    --json /root/epb/results/r15_lat_${tag}.json
done
echo R15_LAT_MATRIX_DONE