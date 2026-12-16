#!/bin/bash
# R14 · 混合量化 Pareto 链：config 生成 → AMCT calibration(带 config) → ATC 编 OM
export HOME=/root
export PATH=/root/miniconda3/envs/amct/bin:$PATH
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
BASE_CFG=/mnt/g/Git_repo/27041_20261215223829/quant_config.json
PO=/root/r14/pareto
CAL=/root/amct/calib_coco300
QA=/root/amct/quant
MODEL=/root/quant/yolov8n_fp32.onnx
mkdir -p "$PO"

echo "=== 1) 生成三组回退 config ==="
python3 /mnt/g/Git_repo/edge-perception-bench/scripts/r14_make_pareto_configs.py \
        "$BASE_CFG" "$PO" 12

for g in h1_head h2_p5_head h4_stem; do
  echo "=== 2) calibration [$g] ($(date +%H:%M:%S)) ==="
  rm -f "$QA/r14_${g}"_deploy_model.onnx
  amct_onnx calibration \
    --model "$MODEL" \
    --save_path "$QA/r14_${g}" \
    --input_shape "images:1,3,640,640" \
    --data_dir "$CAL/" \
    --data_types "float32" \
    --calibration_config "$PO/${g}_config.json" > "/root/r14/pareto_${g}.log" 2>&1
    # 注：不能同时传 --batch_num，AMCT 报 "batch num and calibration config are exclusive"；
    #     标定规模由 config 内的 batch_num 字段控制（生成 config 时已写为 12）。
  ec=$?
  if [ -f "$QA/r14_${g}_deploy_model.onnx" ]; then
    echo "  [$g] calib OK (exit=$ec)"
    # 量化层数核对：deploy_model 里 AscendQuant 节点数应随回退减少
    python3 - "$QA/r14_${g}_deploy_model.onnx" <<'PY'
import sys, onnx, collections
m = onnx.load(sys.argv[1])
c = collections.Counter(n.op_type for n in m.graph.node)
print("   AscendQuant=", c.get("AscendQuant", 0), " AscendDequant=", c.get("AscendDequant", 0),
      " int8_init=", len([i for i in m.graph.initializer if i.data_type == 3]))
PY
  else
    echo "  [$g] calib FAILED (exit=$ec)"; tail -8 "/root/r14/pareto_${g}.log"; continue
  fi

  echo "=== 3) ATC [$g] ==="
  source /root/Ascend/ascend-toolkit/set_env.sh
  atc --model="$QA/r14_${g}_deploy_model.onnx" --framework=5 \
      --output=/root/om_out/r14_yolov8n_${g} --soc_version=Ascend310B3 \
      --input_format=NCHW --input_shape="images:1,3,640,640" --log=error \
      > "/root/r14/atc_${g}.log" 2>&1
  if [ -f "/root/om_out/r14_yolov8n_${g}.om" ]; then
    ls -lh "/root/om_out/r14_yolov8n_${g}.om"
    cp "/root/om_out/r14_yolov8n_${g}.om" /mnt/g/Git_repo/edge-perception-bench/results/doc/
  else
    echo "  ATC FAILED [$g]"; tail -8 "/root/r14/atc_${g}.log"
  fi
done
cp "$PO"/*_config.json "$PO/pareto_plan.json" /mnt/g/Git_repo/edge-perception-bench/results/doc/ 2>/dev/null
echo R14_PARETO_DONE
