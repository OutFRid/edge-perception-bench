#!/bin/bash
# R14 · 导出 mobilenetv3（第三个拓扑：分类模型，depthwise+SE，非检测）
# 产物：/root/onnx_out/mnv3s.onnx（1,3,224,224）+ 归一化参数记录
export HOME=/root
mkdir -p /root/onnx_out /root/r14
python3 - <<'PY'
import torch, json
from pathlib import Path
try:
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights as W
    m = mobilenet_v3_small(weights=W.IMAGENET1K_V1).eval()
    print("loaded imagenet-pretrained mobilenet_v3_small")
except Exception as e:
    print("pretrained 下载失败，退回随机初始化（只能做一致性，不能报 Top-1）:", type(e).__name__, str(e)[:120])
    from torchvision.models import mobilenet_v3_small
    m = mobilenet_v3_small(weights=None).eval()

dummy = torch.randn(1, 3, 224, 224)
out = "/root/onnx_out/mnv3s.onnx"
try:
    # torch 2.14 默认走 dynamo 导出器，需 onnxscript；优先用 legacy 路径
    torch.onnx.export(m, dummy, out, input_names=["input"], output_names=["logits"],
                      opset_version=13, do_constant_folding=True, dynamo=False)
except Exception as e1:
    print("legacy export failed:", type(e1).__name__, str(e1)[:100])
    import subprocess
    subprocess.run(["pip", "install", "-q", "onnxscript"], check=False)
    torch.onnx.export(m, dummy, out, input_names=["input"], output_names=["logits"],
                      opset_version=13, do_constant_folding=True)
print("exported", out, Path(out).stat().st_size // 1024, "KB")

import onnx
mm = onnx.load(out)
print("in :", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in mm.graph.input])
print("out:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in mm.graph.output])
print("nodes:", len(mm.graph.node))
PY
ls -lh /root/onnx_out/mnv3s.onnx
echo MNV3_EXPORT_DONE
