#!/bin/bash
# R13 板端执行入口：冒烟 / 正式延时重测 / 功耗长跑
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /root/epb
sed -i 's/\r$//' scripts/r13_*.py

case "$1" in
  smoke)
    python3 scripts/r13_latency_v2.py --iters 20 --rounds 2 --warmup 5 \
      --oms /root/epb/models/yolov8n_amct_int8.om:smoke \
      --json /root/epb/results/r13_smoke.json
    python3 - <<'EOF'
import json
d = json.load(open('/root/epb/results/r13_smoke.json'))[0]
print('SMOKE_OK compute=', d['compute_ms'])
print('ENV_PRE=', json.dumps(d['rounds_detail'][0]['env_pre'])[:300])
EOF
    ;;
  latency)
    # 每个 OM 独立进程：同进程二次 acl.init 在板端会报 100002（context 残留）
    for spec in "${@:2}"; do
      om="${spec%%:*}"; tag="${spec##*:}"
      python3 scripts/r13_latency_v2.py --keep-raw \
        --oms "$om:$tag" --json "/root/epb/results/r13_lat_$tag.json"
    done
    ;;
  power)
    for spec in "${@:2}"; do
      om="${spec%%:*}"; tag="${spec##*:}"
      python3 scripts/r13_power_sustained.py --seconds 600 \
        --oms "$om:$tag" --json "/root/epb/results/r13_power_$tag.json"
    done
    ;;
  *)
    echo "usage: $0 smoke | latency <om:tag>... | power <om:tag>..."
    exit 1
    ;;
esac
