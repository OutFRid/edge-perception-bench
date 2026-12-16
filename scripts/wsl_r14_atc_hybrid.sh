#!/bin/bash
# R14 · 补编三组混合量化 OM（标定已完成，只需 ATC）
# 关键：无驱动机器上 atc.bin 需要 devlib/stub 里的 libascend_hal.so，必须补 LD_LIBRARY_PATH
export HOME=/root
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:$LD_LIBRARY_PATH"
QA=/root/amct/quant
DOC=/mnt/g/Git_repo/edge-perception-bench/results/doc

for g in h1_head h2_p5_head h4_stem; do
  echo "##### ATC $g $(date +%H:%M:%S)"
  atc --model="$QA/r14_${g}_deploy_model.onnx" --framework=5 \
      --output=/root/om_out/r14_yolov8n_${g} --soc_version=Ascend310B3 \
      --input_format=NCHW --input_shape="images:1,3,640,640" --log=error \
      > "/root/r14/atc_${g}.log" 2>&1
  if [ -f "/root/om_out/r14_yolov8n_${g}.om" ]; then
    ls -lh "/root/om_out/r14_yolov8n_${g}.om"
    cp "/root/om_out/r14_yolov8n_${g}.om" "$DOC/"
  else
    echo "  FAILED"; tail -6 "/root/r14/atc_${g}.log"
  fi
done
echo R14_ATC_HYBRID_DONE
