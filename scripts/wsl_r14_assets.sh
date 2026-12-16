#!/bin/bash
# R14 资产细查：yolov8s onnx 输入输出、mobilenetv3 可用性、AMCT 产物、torchvision
export HOME=/root
echo "=== WSL 模型目录清单 ==="
ls -lh /root/onnx_out/ /root/om_out/ /root/quant/ 2>/dev/null | head -30
echo "=== AMCT 已有产物 ==="
ls -lh /root/amct/quant/ 2>/dev/null | head -10
echo "=== yolov8s.onnx 输入/输出名与形状 ==="
python3 - <<'PY'
import onnx
for p in ["/root/yolov8s.onnx", "/root/onnx_out/yolov8s.onnx"]:
    try:
        m = onnx.load(p)
        ins = [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]
        outs = [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
        print(f"{p}\n   in {ins}\n   out {outs}  nodes={len(m.graph.node)}")
    except Exception as e:
        print(p, "ERR", type(e).__name__, str(e)[:80])
PY
echo "=== 分类模型可用性（mobilenetv3）==="
python3 - <<'PY'
try:
    import torchvision, torch
    print("torchvision", torchvision.__version__)
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    print("mobilenet_v3_small 可构建（有官方权重可下载？）")
except Exception as e:
    print("torchvision 不可用:", type(e).__name__, str(e)[:100])
try:
    import timm
    print("timm", timm.__version__)
except Exception as e:
    print("timm 不可用")
PY
echo "=== amct 环境里的 quantization 子命令（层组回退要用）==="
/root/miniconda3/envs/amct/bin/amct_onnx quantization --help 2>&1 | head -30
