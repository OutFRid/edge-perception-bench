#!/bin/bash
# R14 诊断：AMCT calibration 静默提前结束。三步定位——
#  a) 上次运行留下的工作目录里有什么
#  b) 用 R8 完全相同的命令复现（calib_12, batch_num 12）确认环境是否完好
#  c) 用 COCO300 但 batch_num 12 试跑，分离「数据量」与「数据集」变量
export HOME=/root
export PATH=/root/miniconda3/envs/amct/bin:$PATH
QA=/root/amct/quant

echo "=== a) 上次工作目录内容 ==="
for d in /mnt/g/Git_repo/27041_20261215223829 /mnt/g/Git_repo/12315_20261215223848; do
  echo "-- $d"; ls -lh "$d" 2>/dev/null
done

echo "=== b) 复现 R8 命令（calib_12 / batch_num 12），完整日志 ==="
rm -rf "$QA/diag_r8repro"*
amct_onnx calibration \
  --model /root/quant/yolov8n_fp32.onnx \
  --save_path "$QA/diag_r8repro" \
  --input_shape "images:1,3,640,640" \
  --data_dir /root/amct/calib_12/ \
  --data_types "float32" \
  --batch_num 12 > /root/r14/diag_b.log 2>&1
echo "EXIT=$?"
tail -30 /root/r14/diag_b.log
ls -lh "$QA"/diag_r8repro* 2>/dev/null

echo "=== c) COCO300 数据 + batch_num 12 ==="
rm -rf "$QA/diag_coco12"*
amct_onnx calibration \
  --model /root/quant/yolov8n_fp32.onnx \
  --save_path "$QA/diag_coco12" \
  --input_shape "images:1,3,640,640" \
  --data_dir /root/amct/calib_coco300/ \
  --data_types "float32" \
  --batch_num 12 > /root/r14/diag_c.log 2>&1
echo "EXIT=$?"
tail -30 /root/r14/diag_c.log
ls -lh "$QA"/diag_coco12* 2>/dev/null
echo DIAG_DONE
