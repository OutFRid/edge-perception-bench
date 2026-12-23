#!/bin/bash
# R14 · T4 贪心选中组合 h1h4_head_stem 的 AMCT 混合量化 + ATC + 摆 OM
# 与 R11 单组回退严格同口径：同标定集 calib_coco300、batch_num 12、monkey-patch 注入
set -e
export HOME=/root
export PATH=/root/miniconda3/envs/amct/bin:$PATH
S=/mnt/g/Git_repo/edge-perception-bench/scripts
QA=/root/amct/quant
mkdir -p /root/r16 /mnt/g/Git_repo/TestGround/r16_tmp
if [ ! -f "$QA/r16_h1h4_deploy_model.onnx" ]; then
  python3 "$S/r14_hybrid_quant.py" --group h1h4_head_stem \
    --out-prefix "$QA/r16_h1h4" --batch-num 12 > /root/r16/amct_h1h4.log 2>&1
  tail -5 /root/r16/amct_h1h4.log
fi
# atc 必须脱离 amct conda 环境（conda libstdc++/PATH 会致 GELib::InnerInitialize failed）
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:${LD_LIBRARY_PATH:-}"
atc --model="$QA/r16_h1h4_deploy_model.onnx" --framework=5 \
    --output=/root/om_out/r16_h1h4 --soc_version=Ascend310B3 \
    --input_format=NCHW --input_shape="images:1,3,640,640" --log=error \
    > /root/r16/atc_h1h4.log 2>&1
ls -lh /root/om_out/r16_h1h4.om
cp /root/om_out/r16_h1h4.om /mnt/g/Git_repo/TestGround/r16_tmp/
echo R16_MIX_OM_DONE