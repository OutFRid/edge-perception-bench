#!/bin/bash
# R14 · WSL 后台训练链：T1 消融三臂(15ep) -> 导出/ATC/摆 OM(T1 标记)
#        -> T2 复核两臂(50ep) -> 导出/ATC/摆 OM(T2 标记) -> ALL_DONE
# GPU 串行避免争抢；板端 T1 评测可在 T1_OMS_DONE 后与 T2 训练并行。
set -e
S=/mnt/g/Git_repo/edge-perception-bench/scripts
mkdir -p /root/r16 /mnt/g/Git_repo/TestGround/r16_tmp
python3 "$S/r16_abl_train.py" > /root/r16/train_abl.log 2>&1
touch /root/r16/STAGE_ABL_TRAIN_DONE
echo STAGE_ABL_TRAIN_DONE
python3 "$S/r16_export.py" --arms cap4 cap5 sesppf > /root/r16/export_abl.log 2>&1
bash "$S/r16_atc.sh" cap4 cap5 sesppf > /root/r16/atc_abl.log 2>&1
cp /root/om_out/r16_cap4.om /root/om_out/r16_cap5.om /root/om_out/r16_sesppf.om \
   /mnt/g/Git_repo/TestGround/r16_tmp/
touch /root/r16/T1_OMS_DONE
echo T1_OMS_DONE
python3 "$S/r16_long_train.py" > /root/r16/train_long.log 2>&1
touch /root/r16/STAGE_LONG_TRAIN_DONE
echo STAGE_LONG_TRAIN_DONE
python3 "$S/r16_export.py" --arms longbase longca > /root/r16/export_long.log 2>&1
bash "$S/r16_atc.sh" longbase longca > /root/r16/atc_long.log 2>&1
cp /root/om_out/r16_longbase.om /root/om_out/r16_longca.om /mnt/g/Git_repo/TestGround/r16_tmp/
touch /root/r16/T2_OMS_DONE
echo T2_OMS_DONE
touch /root/r16/ALL_DONE
echo CHAIN_ALL_DONE