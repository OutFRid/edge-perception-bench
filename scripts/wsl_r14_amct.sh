#!/bin/bash
# R14 · AMCT PTQ 量化（COCO300 标定集）：yolov8n 重标 + yolov8s 新模型
# 产物前缀 = --save_path（AMCT 把 save_path 当文件名前缀，不是目录）
set -e
export HOME=/root
export PATH=/root/miniconda3/envs/amct/bin:$PATH
CAL=/root/amct/calib_coco300
QA=/root/amct/quant

echo "########## [1/2] yolov8n (COCO300 标定，替换 R8 的 DMD12 口径) ##########"
rm -rf "$QA/r14_yolov8n_coco300"*
amct_onnx calibration \
  --model /root/quant/yolov8n_fp32.onnx \
  --save_path "$QA/r14_yolov8n_coco300" \
  --input_shape "images:1,3,640,640" \
  --data_dir "$CAL/" \
  --data_types "float32" \
  --batch_num 300 2>&1 | grep -viE 'device_discovery|warn' | tail -20

echo "########## [2/2] yolov8s ##########"
rm -rf "$QA/r14_yolov8s_coco300"*
amct_onnx calibration \
  --model /root/yolov8s.onnx \
  --save_path "$QA/r14_yolov8s_coco300" \
  --input_shape "images:1,3,640,640" \
  --data_dir "$CAL/" \
  --data_types "float32" \
  --batch_num 300 2>&1 | grep -viE 'device_discovery|warn' | tail -20

echo "=== 产物 ==="
ls -lh "$QA"/r14_* 2>/dev/null
echo R14_AMCT_DONE
