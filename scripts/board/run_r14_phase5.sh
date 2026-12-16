#!/bin/bash
# R11 · phase5 补采：修正 phase2 延时矩阵（一模型一进程）+ phase4 E2E A/B（线程 context 修复后）
# 背景（诚实记录）：
#   phase2 把 11 个 OM 一次传给 r13_latency_v2.py，但 bench_one() 收尾会 acl.finalize()，
#   第二个模型必然遇到单进程二次 acl.init 失败 → 只拿到 v8n_fp32。改回 R13 的一模型一进程。
#   phase4 消费线程没绑 ACL context → ACL 107002 → frames_done 全 0。已在 r14_e2e_mt.py 修好。
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
cd /root/epb || exit 1
mkdir -p results results/lat_parts

OMS=(
  /mnt/e61/workspace/dmd/model/yolov8n.om:v8n_fp32
  /root/epb/models/yolov8n_amct_int8.om:v8n_int8_dmd12
  /root/epb/models/r14_yolov8n_q12.om:v8n_int8_coco12
  /root/epb/models/r14_yolov8n_q32.om:v8n_int8_coco32
  /root/epb/models/r14_yolov8n_h1_head.om:v8n_h1_head
  /root/epb/models/r14_yolov8n_h2_p5_head.om:v8n_h2_p5head
  /root/epb/models/r14_yolov8n_h4_stem.om:v8n_h4_stem
  /root/epb/models/r14_yolov8s_fp32.om:v8s_fp32
  /root/epb/models/r14_yolov8s_q12.om:v8s_int8_coco12
  /root/epb/models/mnv3s_fp32.om:mnv3s_fp32
  /root/epb/models/mnv3s_q12.om:mnv3s_int8
)

echo "=== 1) 扩展延时矩阵：逐 OM 独立进程（5 轮 x200 + warmup50）==="
for spec in "${OMS[@]}"; do
  om="${spec%%:*}"; tag="${spec##*:}"
  if [ ! -f "$om" ]; then echo "SKIP missing $om"; continue; fi
  python3 scripts/r13_latency_v2.py --iters 200 --rounds 5 --warmup 50 \
      --oms "$om:$tag" --json "results/lat_parts/${tag}.json" \
      > "results/lat_parts/${tag}.log" 2>&1
  echo "[${tag}] $(tail -1 results/lat_parts/${tag}.log)"
done

echo "--- 合并 parts -> r14_latency_ext.json ---"
python3 - <<'PY'
import glob, json
out = []
for f in sorted(glob.glob("/root/epb/results/lat_parts/*.json")):
    try:
        d = json.load(open(f))
        out.extend(d if isinstance(d, list) else [d])
    except Exception as e:
        print("  bad part", f, e)
json.dump(out, open("/root/epb/results/r14_latency_ext.json", "w"),
          indent=2, ensure_ascii=False)
print(f"  merged {len(out)} models: {[e.get('tag') for e in out]}")
for e in out:
    print(f"  {e.get('tag'):>16} compute_p50={e['compute_ms']['p50']:>7} "
          f"total={e.get('total_infer_ms'):>7} fps={e.get('fps')}")
PY
echo R14_LAT_EXT_DONE

echo
echo "=== 2) E2E A/B 冒烟门（mt 1way 12s，必须真的消费到帧）==="
python3 scripts/r14_e2e_mt.py --om /root/epb/models/r14_yolov8n_q12.om \
    --n-clips 1 --seconds 12 --mode mt --json results/r14_e2emt_smoke.json \
    > results/r14_e2emt_smoke.stdout 2>&1
smoke=$(grep -o '"frames_done": [0-9]*' results/r14_e2emt_smoke.json | head -1 | tr -dc '0-9')
echo "smoke frames_done=${smoke}"
if [ "${smoke:-0}" -lt 50 ]; then
  echo "SMOKE_FAIL：消费端仍未工作，跳过 A/B 全量（stdout 见 results/r14_e2emt_smoke.stdout）"
  tail -20 results/r14_e2emt_smoke.stdout
  echo R14_PHASE5_E2E_SKIPPED
  exit 0
fi

echo "=== 3) E2E A/B 全量（1/2/4 路 x serial/mt，各 60s）==="
OM=/root/epb/models/r14_yolov8n_q12.om
for n in 1 2 4; do
  for mode in serial mt; do
    python3 scripts/r14_e2e_mt.py --om "$OM" --n-clips "$n" --seconds 60 \
        --mode "$mode" --json results/r14_e2emt_${mode}_${n}way.json \
        > results/r14_e2emt_${mode}_${n}way.stdout 2>&1
    echo "[${mode} ${n}way] $(grep -o '"throughput_fps_total": [0-9.]*' results/r14_e2emt_${mode}_${n}way.json | head -1) $(grep -o '"frames_done": [0-9]*' results/r14_e2emt_${mode}_${n}way.json | head -1) $(grep -o '"drop_rate_pct": [0-9.]*' results/r14_e2emt_${mode}_${n}way.json | head -1)"
  done
done
python3 scripts/r14_e2e_mt.py --om "$OM" --n-clips 4 --seconds 60 --mode mt \
    --cv2-threads 1 --json results/r14_e2emt_mt4_cv1.json \
    > results/r14_e2emt_mt4_cv1.stdout 2>&1
echo "[mt 4way cv2=1] $(grep -o '"throughput_fps_total": [0-9.]*' results/r14_e2emt_mt4_cv1.json | head -1)"
echo R14_PHASE5_DONE
