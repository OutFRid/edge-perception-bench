#!/bin/bash
# R11 勘察 #2：phase2 只跑 1 个 OM 的原因 + phase4 done=0 的 traceback
echo "===== A) 11 个 OM 是否在位 ====="
for f in /mnt/e61/workspace/dmd/model/yolov8n.om \
         /root/epb/models/yolov8n_amct_int8.om \
         /root/epb/models/r14_yolov8n_q12.om \
         /root/epb/models/r14_yolov8n_q32.om \
         /root/epb/models/r14_yolov8n_h1_head.om \
         /root/epb/models/r14_yolov8n_h2_p5_head.om \
         /root/epb/models/r14_yolov8n_h4_stem.om \
         /root/epb/models/r14_yolov8s_fp32.om \
         /root/epb/models/r14_yolov8s_q12.om \
         /root/epb/models/mnv3s_fp32.om \
         /root/epb/models/mnv3s_q12.om; do
  if [ -f "$f" ]; then echo "OK      $f"; else echo "MISSING $f"; fi
done

echo
echo "===== B) r14_latency_ext.json 键 ====="
python3 - <<'PY'
import json
d = json.load(open("/root/epb/results/r14_latency_ext.json"))
print("top keys:", list(d.keys()))
for k, v in d.items():
    if isinstance(v, dict):
        print("  ", k, list(v.keys())[:8])
PY

echo
echo "===== C) phase4 serial_1way stdout（前 45 行）====="
head -45 /root/epb/results/r14_e2emt_serial_1way.stdout
