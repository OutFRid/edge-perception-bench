#!/bin/bash
# R14 · mobilenetv3 全链：ATC FP32 → COCO 标定 bin(224/ImageNet 归一化) → AMCT INT8 → ATC
export HOME=/root
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:$LD_LIBRARY_PATH"
DOC=/mnt/g/Git_repo/edge-perception-bench/results/doc
mkdir -p /root/amct/calib_mnv3_12 /root/om_out

echo "=== 1) ATC FP32 mnv3s ==="
atc --model=/root/onnx_out/mnv3s.onnx --framework=5 --output=/root/om_out/mnv3s_fp32 \
    --soc_version=Ascend310B3 --input_format=NCHW --input_shape="input:1,3,224,224" \
    --log=error > /root/r14/atc_mnv3_fp32.log 2>&1
ls -lh /root/om_out/mnv3s_fp32.om 2>/dev/null || { echo FP32_FAIL; tail -8 /root/r14/atc_mnv3_fp32.log; }

echo "=== 2) 标定 bin（12 张 COCO 图，resize256→crop224，ImageNet 归一化）==="
python3 - <<'PY'
import glob
import cv2, numpy as np
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
files = sorted(glob.glob("/root/data/coco/val2017/*.jpg"))[::400][:12]
for i, p in enumerate(files):
    img = cv2.imread(p)
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
    img = img[16:240, 16:240]                      # center crop 224
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    x = np.transpose(x, (2, 0, 1))[None].copy()     # NCHW
    x.astype(np.float32).tofile(f"/root/amct/calib_mnv3_12/{i:04d}.bin")
print("mnv3 calib bins written")
PY
ls /root/amct/calib_mnv3_12 | wc -l

echo "=== 3) AMCT calibration ==="
PATH=/root/miniconda3/envs/amct/bin:$PATH amct_onnx calibration \
  --model /root/onnx_out/mnv3s.onnx \
  --save_path /root/amct/quant/r14_mnv3_coco12 \
  --input_shape "input:1,3,224,224" \
  --data_dir /root/amct/calib_mnv3_12/ \
  --data_types "float32" \
  --batch_num 12 > /root/r14/mnv3_calib.log 2>&1
tail -4 /root/r14/mnv3_calib.log
ls -lh /root/amct/quant/r14_mnv3_coco12_deploy_model.onnx 2>/dev/null || echo "NO_DEPLOY_MODEL"

echo "=== 4) ATC INT8 mnv3s ==="
atc --model=/root/amct/quant/r14_mnv3_coco12_deploy_model.onnx --framework=5 \
    --output=/root/om_out/mnv3s_q12 --soc_version=Ascend310B3 --input_format=NCHW \
    --input_shape="input:1,3,224,224" --log=error > /root/r14/atc_mnv3_int8.log 2>&1
ls -lh /root/om_out/mnv3s_q12.om 2>/dev/null || { echo INT8_FAIL; tail -10 /root/r14/atc_mnv3_int8.log; }

cp /root/om_out/mnv3s_fp32.om /root/om_out/mnv3s_q12.om "$DOC/" 2>/dev/null
ls -lh "$DOC"/mnv3s*.om 2>/dev/null
echo R14_MNV3_DONE
