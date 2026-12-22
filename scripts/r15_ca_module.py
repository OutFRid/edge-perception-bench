# -*- coding: utf-8 -*-
"""R13 · CA 插入模块（可 pickle：训练 checkpoint 与导出加载都依赖本模块可 import）。

SPPFCA = 原 SPPF + Coordinate Attention 串联包装，替换 model.model[9]。
相比 R12 预检的 forward hook 方案：CA 进入模块树 → 参数可训练、可入 checkpoint、
导出 trace 时非常量化。插入点/通道与 R12 预检完全一致（SPPF 后，256ch，reduction=32）。
"""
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
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(y_h).sigmoid()
        a_w = self.conv_w(y_w).sigmoid()
        return x * a_h * a_w


class SPPFCA(nn.Module):
    def __init__(self, sppf, ca):
        super().__init__()
        self.sppf = sppf
        self.ca = ca

    def forward(self, x):
        return self.ca(self.sppf(x))


def ca_hook(m, inp, out):
    """模块级 hook（可 pickle）：读挂载在 SPPF 上的 ca 子模块。"""
    return m.ca(out)


def make_ca_trainer():
    """定制 trainer：ultralytics 会按 yaml 重建模型（engine/model.py train()），
    训练前注入的模块替换会被丢弃；故在 setup_model 之后、optimizer/EMA 之前挂载 CA。"""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class CATrainer(DetectionTrainer):
        def setup_model(self):
            ckpt = super().setup_model()
            m = self.model
            idx = next(i for i, mm in enumerate(m.model)
                       if mm.__class__.__name__ == "SPPF")
            sppf = m.model[idx]
            if not hasattr(sppf, "ca"):
                sppf.ca = CoordinateAttention(sppf.cv2.conv.out_channels, 32)
                sppf.register_forward_hook(ca_hook)
                n = sum(p.numel() for p in sppf.ca.parameters())
                print(f"[CATrainer] CA attached at layer {idx}, params={n}", flush=True)
            return ckpt

    return CATrainer