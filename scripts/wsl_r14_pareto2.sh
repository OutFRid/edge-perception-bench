#!/bin/bash
# R14 · 混合量化三组完整链：hq.py 注入 → ATC → 产物搬回仓库
export HOME=/root
export PATH="/root/miniconda3/envs/amct/bin:$PATH"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
QA=/root/amct/quant
DOC=/mnt/g/Git_repo/edge-perception-bench/results/doc
tr -d '\r' < /mnt/g/Git_repo/edge-perception-bench/scripts/r14_hybrid_quant.py > /root/r14/hq.py

for g in h1_head h2_p5_head h4_stem; do
  echo "########## [$g] calibration $(date +%H:%M:%S) ##########"
  rm -f "$QA/r14_${g}_deploy_model.onnx"
  python /root/r14/hq.py --group "$g" --out-prefix "$QA/r14_${g}" \
        > "/root/r14/hq_${g}.log" 2>&1
  ec=$?
  echo "  exit=$ec"
  grep -E '\[inject\]|\[result\]' "/root/r14/hq_${g}.log" | head -4
  if [ ! -f "$QA/r14_${g}_deploy_model.onnx" ]; then
    echo "  [$g] NO deploy_model -> tail log:"; tail -6 "/root/r14/hq_${g}.log"; continue
  fi
  # 核对图里量化节点数是否真的减少（基线 AscendQuant=59）
  python - "$QA/r14_${g}_deploy_model.onnx" <<'PY'
import sys, onnx, collections
m = onnx.load(sys.argv[1]); c = collections.Counter(n.op_type for n in m.graph.node)
i8 = len([i for i in m.graph.initializer if i.data_type == 3])
print(f"   graph: AscendQuant={c.get('AscendQuant',0)} AscendDequant={c.get('AscendDequant',0)} int8_weights={i8}")
PY
  echo "########## [$g] ATC $(date +%H:%M:%S) ##########"
  source /root/Ascend/ascend-toolkit/set_env.sh
  atc --model="$QA/r14_${g}_deploy_model.onnx" --framework=5 \
      --output=/root/om_out/r14_yolov8n_${g} --soc_version=Ascend310B3 \
      --input_format=NCHW --input_shape="images:1,3,640,640" --log=error \
      > "/root/r14/atc_${g}.log" 2>&1
  if [ -f "/root/om_out/r14_yolov8n_${g}.om" ]; then
    ls -lh "/root/om_out/r14_yolov8n_${g}.om"
    cp "/root/om_out/r14_yolov8n_${g}.om" "$DOC/"
  else
    echo "  ATC FAILED [$g]"; tail -8 "/root/r14/atc_${g}.log"
  fi
done
echo R14_PARETO2_DONE
