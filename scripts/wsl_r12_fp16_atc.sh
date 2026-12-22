#!/bin/bash
# R12 · FP16 档 ATC 编译（开题 6.2.1 承诺的 FP16 基线，此前缺失）
# 环境配方沿用 wsl_r14_atc.sh（已验证）：devlib + stub 必须进 LD_LIBRARY_PATH
export HOME=/root
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
export PATH="${PATH:-}"
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:$LD_LIBRARY_PATH"
OUTDIR=/root/om_out
mkdir -p "$OUTDIR" /root/r12

echo "##### ATC yolov8n_fp16 ($(date +%H:%M:%S))"
atc --model=/root/quant/yolov8n_fp32.onnx --framework=5 \
    --output="$OUTDIR/yolov8n_fp16" --soc_version=Ascend310B3 \
    --input_format=NCHW --input_shape="images:1,3,640,640" \
    --precision_mode=force_fp16 --log=error \
    > /root/r12/atc_yolov8n_fp16.log 2>&1
if [ -f "$OUTDIR/yolov8n_fp16.om" ]; then
  ls -lh "$OUTDIR/yolov8n_fp16.om"
  echo R12_FP16_ATC_OK
else
  echo R12_FP16_ATC_FAILED
  tail -10 /root/r12/atc_yolov8n_fp16.log
fi