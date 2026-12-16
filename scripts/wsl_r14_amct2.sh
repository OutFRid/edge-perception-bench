#!/bin/bash
# R14 · AMCT 标定 batch_num 阈值定位 + 正式量化
# 策略：对每个模型从 100 起试，未产出 deploy_model 则降到 32、12；完整日志各自留档。
export HOME=/root
export PATH=/root/miniconda3/envs/amct/bin:$PATH
CAL=/root/amct/calib_coco300
QA=/root/amct/quant
LOG=/root/r14

run_one() {  # $1=model $2=prefix $3=batch_num $4=shape
  local mdl=$1 pre=$2 bn=$3 sh=$4
  rm -f "$QA/${pre}"_deploy_model.onnx
  amct_onnx calibration --model "$mdl" --save_path "$QA/$pre" \
    --input_shape "$sh" --data_dir "$CAL/" --data_types "float32" \
    --batch_num "$bn" > "$LOG/${pre}_b${bn}.log" 2>&1
  local ec=$?
  if [ -f "$QA/${pre}_deploy_model.onnx" ]; then
    echo "  [$pre] batch_num=$bn OK (exit=$ec)"; return 0
  fi
  echo "  [$pre] batch_num=$bn FAILED (exit=$ec)"; return 1
}

for spec in "yolov8n:/root/quant/yolov8n_fp32.onnx:images:1,3,640,640" \
            "yolov8s:/root/yolov8s.onnx:images:1,3,640,640"; do
  name=$(echo "$spec" | cut -d: -f1); mdl=$(echo "$spec" | cut -d: -f2)
  echo "########## $name ##########"
  for bn in 100 32 12; do
    if run_one "$mdl" "r14_${name}_coco$bn" "$bn" "images:1,3,640,640"; then
      echo "==> $name settled at batch_num=$bn"; break
    fi
    # 失败时打印日志中最后的有效信息用于定位
    grep -iE 'error|fail|exception|memory|Traceback|killed' "$LOG/r14_${name}_coco${bn}_b${bn}.log" 2>/dev/null | head -5
    tail -4 "$LOG/r14_${name}_coco${bn}_b${bn}.log" 2>/dev/null
  done
done
echo "=== 产物 ==="
ls -lh "$QA"/r14_* 2>/dev/null
echo R14_AMCT2_DONE
