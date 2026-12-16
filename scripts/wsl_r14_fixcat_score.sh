#!/bin/bash
# R11 · 修 category_id 后重评分（WSL）
#   1) 把本地已修复的 r13_map_infer.py 同步回板端（否则下次跑还是错的）
#   2) 离线重映射 12 份 det JSON 的 category_id（放 /tmp，不入库，避免仓库膨胀）
#   3) 用 r14_map_score.py 重新评分，覆盖 r14_map_coco.json，旧结果留档为 *_naivecat.json
set -x
S=/mnt/g/Git_repo/edge-perception-bench/scripts
D=/mnt/g/Git_repo/edge-perception-bench/results/doc
mkdir -p /tmp/r14/remapped

scp -q "$S/r13_map_infer.py" ascend-dk:/root/epb/scripts/r13_map_infer.py.new
ssh ascend-dk "tr -d '\r' < /root/epb/scripts/r13_map_infer.py.new > /root/epb/scripts/r13_map_infer.py; grep -n 'COCO_IDS\[int' /root/epb/scripts/r13_map_infer.py"

tr -d '\r' < "$S/r14_remap_catids.py" > /tmp/r14/r14_remap_catids.py
tr -d '\r' < "$S/r14_map_score.py"   > /tmp/r14/r14_map_score.py
# remap 脚本从同目录的 r13_map_infer.py 读 COCO_IDS 权威表，必须一并放过去
tr -d '\r' < "$S/r13_map_infer.py"   > /tmp/r14/r13_map_infer.py

python3 /tmp/r14/r14_remap_catids.py "$D" /tmp/r14/remapped 2>&1 | tail -20
n=$(ls /tmp/r14/remapped/r14c_*.json 2>/dev/null | wc -l)
echo "remapped files: $n"
[ "$n" -ge 10 ] || { echo "REMAP_FAIL，不进入评分"; exit 1; }
[ -f "$D/r14_map_coco_naivecat.json" ] || cp "$D/r14_map_coco.json" "$D/r14_map_coco_naivecat.json"

python3 /tmp/r14/r14_map_score.py \
  --ann /root/data/coco/annotations/instances_val2017.json \
  --det-dir /tmp/r14/remapped \
  --prefix r14c_ \
  --images /root/data/coco/val2017 \
  --calib-skip 300 \
  --json "$D/r14_map_coco.json" 2>&1 | tail -70
echo R14_FIXCAT_SCORE_DONE
