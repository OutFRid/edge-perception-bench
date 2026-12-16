#!/bin/bash
# R14 · 审计四个 deploy 模型的 quant/dequant 计数口径
export HOME=/root
ls /root/amct/quant/ | grep -E 'deploy_model.onnx$'
python3 /mnt/g/Git_repo/edge-perception-bench/scripts/r14_audit_hybrid.py \
  /root/amct/quant/r14_yolov8n_coco12_deploy_model.onnx \
  /root/amct/quant/r14_yolov8n_h1_head_deploy_model.onnx \
  /root/amct/quant/r14_yolov8n_h2_p5_head_deploy_model.onnx \
  /root/amct/quant/r14_yolov8n_h4_stem_deploy_model.onnx 2>&1 | tail -50
