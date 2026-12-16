#!/bin/bash
# R14 · 板端阶段 3：scale 敏感性扫描（在 phase2 之后自动接跑）
#  1) DMD 237 帧一致性：每个扰动 OM vs FP32 → cosine / matched-IoU（快速曲线）
#  2) COCO mAP 三点：id100(恒等对照) / uni090 / uni110（把敏感性换算成精度损失）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb || exit 1
FP32=/mnt/e61/workspace/dmd/model/yolov8n.om
M=/root/epb/models

echo "=== 3.1) DMD 237 帧一致性 ==="
for tag in id100 uni090 uni095 uni105 uni110 jit005 jit010; do
  om=$M/sc_${tag}.om
  [ -f "$om" ] || { echo "SKIP $tag (no om)"; continue; }
  python3 scripts/r8_board_eval.py --fp32 "$FP32" --int8 "$om" \
      --n-frames 79 --frames-per-clip 3 \
      --json /root/epb/results/r14_scale_${tag}.json > /root/epb/results/r14_scale_${tag}.log 2>&1
  echo "[$tag] $(grep -E 'cosine|matched' /root/epb/results/r14_scale_${tag}.log | tail -3 | tr '\n' ' ')"
done

echo "=== 3.2) COCO mAP 三点（id100/uni090/uni110）==="
python3 scripts/r14_map_infer.py \
  --images /root/epb/coco/val2017 \
  --models id100=$M/sc_id100.om,uni090=$M/sc_uni090.om,uni110=$M/sc_uni110.om \
  --out-dir /root/epb/results/ > /root/epb/results/r14_scale_map.log 2>&1
tail -6 /root/epb/results/r14_scale_map.log

ls -l /root/epb/results/r14_scale_*.json /root/epb/results/r14_coco_det_uni*.json \
      /root/epb/results/r14_coco_det_id100.json 2>/dev/null
echo R14_PHASE3_DONE
