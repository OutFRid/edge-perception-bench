#!/bin/bash
# R14 环境核查：ultralytics/AMCT py3.9 环境/已有模型产物/磁盘/CANN ATC
echo "=== python 主环境 ==="
python3 -V
python3 - <<'PY'
try:
    import ultralytics, torch
    print("ultralytics", ultralytics.__version__, "| torch", torch.__version__)
except Exception as e:
    print("ultralytics/torch 不可用:", e)
PY
echo "=== conda 环境（AMCT py3.9）==="
ls ~/miniconda3/envs 2>/dev/null || echo "无 miniconda3/envs"
~/miniconda3/envs/py39/bin/python -c "import amct_onnx, onnxruntime; print('amct ok, ort', onnxruntime.__version__)" 2>&1 | tail -2
echo "=== 已有模型/工作目录 ==="
ls -d ~/*amct* ~/work ~/epb 2>/dev/null | head
find /root -maxdepth 3 \( -name "yolov8s*" -o -name "mobilenetv3*" \) 2>/dev/null | head -10
ls -la /mnt/g/Git_repo/*.pt /mnt/g/Git_repo/*.onnx 2>/dev/null | head
echo "=== ATC / CANN ==="
which atc || ls /usr/local/Ascend/ascend-toolkit/latest/bin 2>/dev/null | head -5
echo "=== 磁盘 ==="
df -h / | tail -1
echo "=== 逐层退化剖面既有产物（R6/R7）==="
ls /mnt/g/Git_repo/edge-perception-bench/results/doc/ | grep -iE "layer|profil|quant|s7|s8" | head -20
