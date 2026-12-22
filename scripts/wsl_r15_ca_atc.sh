#!/bin/bash
# R13 · 训练对照两臂 ONNX -> ATC FP32（与 R12 预检同参数，log=info 抓算子回退）
export HOME=/root
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
export PATH="${PATH:-}"
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:$LD_LIBRARY_PATH"
OUTDIR=/root/om_out
mkdir -p "$OUTDIR" /root/r15

for arm in base ca; do
  echo "##### ATC r15_${arm} ($(date +%H:%M:%S))"
  atc --model=/root/r15/onnx/r15_${arm}.onnx --framework=5 \
      --output="$OUTDIR/r15_${arm}" --soc_version=Ascend310B3 \
      --input_format=NCHW --input_shape="images:1,3,640,640" --log=info \
      > /root/r15/atc_r15_${arm}.log 2>&1
  if [ -f "$OUTDIR/r15_${arm}.om" ]; then
    ls -lh "$OUTDIR/r15_${arm}.om"
    echo "R15_ATC_OK ${arm}"
  else
    echo "R15_ATC_FAILED ${arm}"
    tail -10 /root/r15/atc_r15_${arm}.log
  fi
  echo "--- AI CPU fallback check ${arm} ---"
  grep -c -i aicpu /root/r15/atc_r15_${arm}.log
done
echo R15_ATC_CHECK_DONE