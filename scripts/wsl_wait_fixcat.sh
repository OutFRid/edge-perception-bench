#!/bin/bash
# R11 · 等 WSL 侧 r14_map_score.py 跑完并打印结果（最多等 12 分钟）
JSON=/mnt/g/Git_repo/edge-perception-bench/results/doc/r14_map_coco.json
for i in $(seq 1 36); do
  if ! pgrep -f map_score >/dev/null 2>&1; then
    echo "FINISHED_at_loop_$i"
    break
  fi
  sleep 20
done
echo "json_bytes=$(stat -c %s "$JSON")"
echo "--- log tail ---"
tail -40 /tmp/fixcat.log
