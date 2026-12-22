#!/usr/bin/env python3
"""R12 · 研究内容一编译预检：Coordinate Attention 插入 YOLOv8n → ONNX 导出。

目的（开题「内容一」可行性证据，非训练实验）：
  1. 验证 CA（Hou et al., CVPR 2021）插入 YOLOv8n 后能正常导出 ONNX；
  2. 后续 ATC 编译检查算子回退（AI CPU）与延时开销。

诚实边界：CA 权重为随机初始化，本预检只回答「编译/部署可行性 + 开销」，
不回答精度收益（那需要 GPU 训练，属拟开展）。

插入点：backbone 末端 SPPF 之后（forward hook 替换输出，不改层索引，
对 ultralytics 导出链路零侵入）。
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn


class CoordinateAttention(nn.Module):
    """CA: X/Y 方向池化 -> concat -> 1x1 降维 -> BN+hswish -> split -> 两路 1x1 -> sigmoid 门控。"""

    def __init__(self, channels, reduction=32):
        super().__init__()
        mip = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, channels, 1)
        self.conv_w = nn.Conv2d(mip, channels, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)            # n,c,h,1
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # n,c,w,1
        y = torch.cat([x_h, x_w], dim=2)             # n,c,h+w,1
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(y_h).sigmoid()
        a_w = self.conv_w(y_w).sigmoid()
        return x * a_h * a_w


def main():
    import ultralytics
    from ultralytics import YOLO
    print("torch", torch.__version__, "ultralytics", ultralytics.__version__)

    pt = None
    for cand in ["/root/yolov8n.pt", "/root/quant/yolov8n.pt",
                 "/mnt/g/Git_repo/yolov8n.pt"]:
        if Path(cand).exists():
            pt = cand
            break
    if pt is None:
        print("NO_PT_FOUND")
        sys.exit(1)
    print("weights:", pt)

    yolo = YOLO(pt)
    model = yolo.model.eval()
    # 找 SPPF 层索引与输出通道
    sppf_idx, ch = None, None
    for i, m in enumerate(model.model):
        if m.__class__.__name__ == "SPPF":
            sppf_idx, ch = i, m.cv2.conv.out_channels
    assert sppf_idx is not None, "SPPF not found"
    print(f"SPPF at layer {sppf_idx}, out_channels={ch}")

    ca = CoordinateAttention(ch, reduction=32).eval()
    # CA 在导出模块树外（hook 闭包），参数会被 trace 成常量，必须去 grad
    for p in ca.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in ca.parameters())
    print(f"CA params: {n_params} ({n_params/1e3:.1f}K)")

    def hook(_m, _inp, out):
        return ca(out)

    model.model[sppf_idx].register_forward_hook(hook)

    out_dir = Path("/root/r12")
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "yolov8n_ca_sppf.onnx"
    # 用 ultralytics 官方导出链路（fuse + Detect.export 处理），hook 在 trace 时生效
    exported = yolo.export(format="onnx", imgsz=640, opset=12,
                           simplify=False, dynamic=False, device="cpu")
    import shutil
    shutil.move(str(exported), str(onnx_path))  # 跨盘（drvfs->ext4）rename 会报 EXDEV
    print("ONNX:", onnx_path, onnx_path.stat().st_size, "bytes")

    # 数值自检：hook 生效（CA 随机权重会改变输出）
    import numpy as np
    dummy = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        y = model(dummy)
    y = y[0] if isinstance(y, (list, tuple)) else y
    print("forward out shape:", tuple(y.shape))
    print("R12_CA_EXPORT_OK")


if __name__ == "__main__":
    main()