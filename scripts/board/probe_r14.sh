#!/bin/bash
# R11: 板端产物勘察（phase2 延时矩阵不全 + phase4 E2E 全 0 的根因）
cd /root/epb/results || exit 1
echo "===== 0) 全部 r14 产物清单 ====="
ls -l --time-style=+%m-%d_%H:%M r14_coco_det_*.json r14_latency_ext.json r14_mnv3_eval.json \
     r14_scale_*.json r14_e2emt_*.json 2>/dev/null
echo
echo "===== 1) phase2 完整日志 ====="
cat r14_phase2.log
echo
echo "===== 2) phase2 脚本里的 OMS 定义 ====="
grep -n "OMS\|latency_v2" /root/epb/scripts/board/run_r14_phase2.sh | head -20
echo
echo "===== 3) phase4 脚本调用行 ====="
grep -n "python3\|MODE\|WAY" /root/epb/scripts/board/run_r14_phase4.sh | head -20
echo
echo "===== 4) phase4 第一次运行完整日志（含 traceback）====="
head -45 r14_e2emt_serial_1way.log
echo
echo "===== 5) 一个 mt JSON 的字段 ====="
python3 - <<'PY'
import json, glob
for f in sorted(glob.glob("/root/epb/results/r14_e2emt_*.json"))[:2]:
    d = json.load(open(f))
    print(f.split("/")[-1], {k: d[k] for k in list(d)[:12]})
PY
