#!/bin/bash
# R12 · 研究内容一编译预检：CA-YOLOv8n ONNX -> ATC（log=info 抓算子回退）
export HOME=/root
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
export PATH="${PATH:-}"
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:$LD_LIBRARY_PATH"
OUTDIR=/root/om_out
mkdir -p "$OUTDIR" /root/r12

echo "##### ATC yolov8n_ca_sppf ($(date +%H:%M:%S))"
atc --model=/root/r12/yolov8n_ca_sppf.onnx --framework=5 \
    --output="$OUTDIR/yolov8n_ca_sppf" --soc_version=Ascend310B3 \
    --input_format=NCHW --input_shape="images:1,3,640,640" --log=info \
    > /root/r12/atc_yolov8n_ca.log 2>&1
if [ -f "$OUTDIR/yolov8n_ca_sppf.om" ]; then
  ls -lh "$OUTDIR/yolov8n_ca_sppf.om"
  echo R12_CA_ATC_OK
else
  echo R12_CA_ATC_FAILED
  tail -10 /root/r12/atc_yolov8n_ca.log
fi
echo "--- AI CPU fallback check ---"
grep -c -i aicpu /root/r12/atc_yolov8n_ca.log
grep -i -e "ai cpu" -e aicpu /root/r12/atc_yolov8n_ca.log | head -15
echo R12_CA_ATC_CHECK_DONE