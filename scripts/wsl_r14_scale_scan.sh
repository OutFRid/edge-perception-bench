#!/bin/bash
# R14 · scale 敏感性扫描：图编辑 6 变体 → ATC 编译 → 收拢到 results/doc 供上板
# 不用 set -u/-e：CANN set_env.sh 引用未定义变量会让脚本直接退出
export HOME=/root
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:$LD_LIBRARY_PATH"
S=/mnt/g/Git_repo/edge-perception-bench/scripts
DOC=/mnt/g/Git_repo/edge-perception-bench/results/doc
QA=/root/amct/quant
SRC=$QA/r14_yolov8n_coco12_deploy_model.onnx
mkdir -p /root/scale_pert /root/om_out
tr -d '\r' < "$S/r14_scale_perturb.py" > /root/r14_scale_perturb.py
ls -lh "$SRC" || { echo "NO_SRC_DEPLOY"; exit 1; }

run_variant () {          # $1=tag  $2=mode  $3=factor
  local tag=$1 mode=$2 fac=$3
  local onnx=/root/scale_pert/${tag}_deploy_model.onnx
  python3 /root/r14_scale_perturb.py --in "$SRC" --out "$onnx" \
      --mode "$mode" --factor "$fac" || { echo "PERTURB_FAIL $tag"; return 1; }
  atc --model="$onnx" --framework=5 --output=/root/om_out/${tag} \
      --soc_version=Ascend310B3 --input_format=NCHW \
      --input_shape="images:1,3,640,640" --log=error > /root/om_out/${tag}.atc.log 2>&1
  if [ -f /root/om_out/${tag}.om ]; then
     cp /root/om_out/${tag}.om "$DOC/"
     echo "OK $tag $(du -h /root/om_out/${tag}.om | cut -f1)"
  else
     echo "ATC_FAIL $tag"; tail -6 /root/om_out/${tag}.atc.log
  fi
}

for v in "sc_id100 uniform 1.0" "sc_uni090 uniform 0.90" "sc_uni095 uniform 0.95" \
         "sc_uni105 uniform 1.05" "sc_uni110 uniform 1.10" "sc_jit005 jitter 0.05" \
         "sc_jit010 jitter 0.10"; do
  echo "=== $v ==="
  run_variant $v
  # 恒等往返失败 = 注入点仍不对，后面不必浪费 ATC 时间
  case "$v" in sc_id100*) [ -f "$DOC/sc_id100.om" ] || { echo "ABORT: identity roundtrip failed"; break; };; esac
done

ls -lh "$DOC"/sc_*.om 2>/dev/null
echo R14_SCALE_SCAN_DONE
