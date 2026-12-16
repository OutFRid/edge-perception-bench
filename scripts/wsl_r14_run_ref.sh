#!/bin/bash
# R14 · WSL 侧执行 PyTorch mobilenet_v3_small 参考输出（需与板端同预处理）
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
# torch/torchvision/cv2 装在系统 python3（conda 的 amct 环境只有 amct_onnx，无 torch）
export HOME=/root
mkdir -p /root/r14
cp /mnt/g/Git_repo/edge-perception-bench/scripts/wsl_r14_mnv3_torch_ref.py /root/r14/
tr -d '\r' < /root/r14/wsl_r14_mnv3_torch_ref.py > /root/r14/run_ref.py
python3 -c "import torch,torchvision,cv2;print('torch',torch.__version__,'tv',torchvision.__version__)"
cd /root/r14 && python3 run_ref.py 2>&1 | tail -20
echo R14_TORCH_REF_DONE
