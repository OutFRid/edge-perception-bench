#!/bin/bash
# R14 · ATC 编译混合/跨模型 INT8 OM（基于 AMCT deploy_model）
# 注意：CANN set_env.sh 内部引用多个未导出变量，本脚本不能用 set -u
export HOME=/root
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
export PATH="${PATH:-}"
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:$LD_LIBRARY_PATH"
OUTDIR=/root/om_out
mkdir -p "$OUTDIR" /root/r14

compile() {  # $1=onnx $2=name
  echo "##### ATC $2 ($(date +%H:%M:%S))"
  atc --model="$1" --framework=5 --output="$OUTDIR/$2" \
      --soc_version=Ascend310B3 --input_format=NCHW \
      --input_shape="images:1,3,640,640" --log=error \
      > "/root/r14/atc_$2.log" 2>&1
  if [ -f "$OUTDIR/$2.om" ]; then
    ls -lh "$OUTDIR/$2.om"
  else
    echo "  FAILED $2:"; tail -6 "/root/r14/atc_$2.log"
  fi
}

compile /root/amct/quant/r14_yolov8n_coco12_deploy_model.onnx r14_yolov8n_q12
compile /root/amct/quant/r14_yolov8n_coco32_deploy_model.onnx r14_yolov8n_q32
compile /root/amct/quant/r14_yolov8s_coco12_deploy_model.onnx  r14_yolov8s_q12
echo R14_ATC_DONE
