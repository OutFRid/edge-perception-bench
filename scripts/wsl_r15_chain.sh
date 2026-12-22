#!/bin/bash
# R13 · WSL 后台链：等子集下载齐 → 两臂训练 → ONNX 导出 → ATC → OM 摆到 Windows 侧待传板
set -e
IMG=/root/data/coco/subset20k/images
for i in $(seq 1 240); do
  n=$(ls "$IMG" | wc -l)
  if [ "$n" -eq 20000 ]; then break; fi
  sleep 30
done
n=$(ls "$IMG" | wc -l)
echo "IMAGES=$n"
if [ "$n" -ne 20000 ]; then echo SUBSET_TIMEOUT; exit 1; fi
mkdir -p /root/r15
S=/mnt/g/Git_repo/edge-perception-bench/scripts
python3 "$S/r15_subset_verify.py"
python3 "$S/r15_ca_train.py" > /root/r15/train.log 2>&1
touch /root/r15/STAGE_TRAIN_DONE
echo STAGE_TRAIN_DONE
python3 "$S/r15_ca_export.py" > /root/r15/export.log 2>&1
touch /root/r15/STAGE_EXPORT_DONE
echo STAGE_EXPORT_DONE
bash "$S/wsl_r15_ca_atc.sh" > /root/r15/atc.log 2>&1
touch /root/r15/STAGE_ATC_DONE
echo STAGE_ATC_DONE
mkdir -p /mnt/g/Git_repo/TestGround/r15_tmp
cp /root/om_out/r15_base.om /root/om_out/r15_ca.om /mnt/g/Git_repo/TestGround/r15_tmp/
touch /root/r15/ALL_DONE
echo CHAIN_ALL_DONE