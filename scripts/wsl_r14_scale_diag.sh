#!/bin/bash
# R14 · scale 扰动失败归因：恒等往返(factor=1.0) + 张量元数据对比
export HOME=/root
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
TK=/root/Ascend/ascend-toolkit
source "$TK/set_env.sh"
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib:$ASCEND_TOOLKIT_HOME/runtime/lib64/stub:$ASCEND_TOOLKIT_HOME/runtime/lib64:$LD_LIBRARY_PATH"
SRC=/root/amct/quant/r14_yolov8n_coco12_deploy_model.onnx

echo "=== A) 张量元数据对比（原始 vs 扰动后 sc_uni110）==="
python3 - <<'PY'
import onnx, numpy as np
from onnx import numpy_helper
TGT = "/model.22/cv2.2/cv2.2.0/conv/Conv.dequant.param"
for tag, p in (("ORIG", "/root/amct/quant/r14_yolov8n_coco12_deploy_model.onnx"),
               ("PERT", "/root/scale_pert/sc_uni110_deploy_model.onnx")):
    m = onnx.load(p)
    init = {i.name: i for i in m.graph.initializer}
    t = init.get(TGT)
    if t is None:
        print(tag, "TGT MISSING"); continue
    a = numpy_helper.to_array(t)
    print(f"{tag}: data_type={t.data_type} dims={list(t.dims)} dtype={a.dtype} "
          f"nbytes={len(t.raw_data) if t.raw_data else -1} "
          f"first5={np.round(a.ravel()[:5], 6)} max={a.max():.6g} min={a.min():.6g}")
    # 该 dequant 节点的输入/输出连接是否还在
    for n in m.graph.node:
        if n.name == "/model.22/cv2.2/cv2.2.0/conv/Conv.dequant":
            print("   node:", n.op_type, "in=", list(n.input), "out=", list(n.output),
                  "attrs=", [(x.name, x.type) for x in n.attribute])
PY

echo "=== B) 恒等往返编译（factor=1.0，只走一遍我的读写路径）==="
python3 /root/r14_scale_perturb.py --in "$SRC" \
    --out /root/scale_pert/sc_id100_deploy_model.onnx --mode uniform --factor 1.0
atc --model=/root/scale_pert/sc_id100_deploy_model.onnx --framework=5 \
    --output=/root/om_out/sc_id100 --soc_version=Ascend310B3 --input_format=NCHW \
    --input_shape="images:1,3,640,640" --log=error > /root/om_out/sc_id100.atc.log 2>&1
if [ -f /root/om_out/sc_id100.om ]; then
    echo "IDENTITY_ROUNDTRIP_OK -> 说明失败源于 scale 数值破坏融合，而非图编辑本身"
else
    echo "IDENTITY_ROUNDTRIP_FAIL -> 说明我的 initializer 重写本身让 ATC 认不出算子"
    grep -m4 -E "AscendDequant|ERROR|failed" /root/om_out/sc_id100.atc.log
fi
echo R14_SCALE_DIAG_DONE
