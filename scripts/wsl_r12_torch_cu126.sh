#!/bin/bash
# R12 · 修 GPU 训练环境：torch cu126（配 Windows 驱动 12.6），WSL 内脱管下载
mkdir -p /root/r12
if pgrep -f "pip install --user torch" > /dev/null; then
  echo ALREADY_RUNNING
  exit 0
fi
nohup python3 -m pip install --user torch==2.14.1+cu126 \
  --index-url https://download.pytorch.org/whl/cu126 \
  > /root/r12/pip_torch.log 2>&1 &
echo "PIP_DETACHED_PID=$!"