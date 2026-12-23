#!/bin/bash
# R14 · T1/T2 各臂 ONNX -> ATC FP32（与 R13 同参数，log=info 抓算子回退）
# 用法: bash r16_atc.sh cap4 cap5 sesppf
export HOME=/root
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:${LD_LIBRARY_PATH:-}"
OUTDIR=/root/om_out
mkdir -p "$OUTDIR" /root/r16
for arm in "$@"; do
  echo "##### ATC r16_${arm} ($(date +%H:%M:%S))"
  atc --model=/root/r16/onnx/r16_${arm}.onnx --framework=5 \
      --output="$OUTDIR/r16_${arm}" --soc_version=Ascend310B3 \
      --input_format=NCHW --input_shape="images:1,3,640,640" --log=info \
      > /root/r16/atc_r16_${arm}.log 2>&1
  if [ -f "$OUTDIR/r16_${arm}.om" ]; then
    ls -lh "$OUTDIR/r16_${arm}.om"
    echo "R16_ATC_OK ${arm}"
  else
    echo "R16_ATC_FAILED ${arm}"
    tail -10 /root/r16/atc_r16_${arm}.log
    exit 1
  fi
  echo "--- AI CPU fallback check ${arm}: $(grep -c -i aicpu /root/r16/atc_r16_${arm}.log)"
done
echo R16_ATC_CHECK_DONE