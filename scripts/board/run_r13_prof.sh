#!/bin/bash
# R13 · INT8 逐层 msprof profiling（对 AMCT / modelslim 两个 INT8 OM，R4 同口径）
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb

for pair in "amct:/root/epb/models/yolov8n_amct_int8.om" "modelslim:/root/epb/models/yolov8n_s3_int8.om"; do
  tag="${pair%%:*}"; om="${pair#*:}"
  OUT=/root/epb/prof_r13_$tag
  rm -rf "$OUT"; mkdir -p "$OUT"
  msprof \
    --output="$OUT" \
    --application="python3 scripts/bench_latency_acl.py --om $om --iters 40 --warmup 5 --tag ${tag}_prof" \
    --ai-core=on \
    --aic-mode=task-based \
    --task-time=on \
    --runtime-api=on \
    --ascendcl=on \
    --model-execution=on
  echo "=== $tag collection done ==="
  python3 scripts/parse_r4.py "$OUT" /root/epb/results/prof_r13_$tag 2>&1 | tail -2 || \
    echo "PARSE_FAIL $tag: check summary dir"
done
