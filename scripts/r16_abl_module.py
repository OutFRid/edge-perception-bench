# -*- coding: utf-8 -*-
"""R14 · 插入位置/模块消融的通用挂载 trainer（T1）。

复用 R13 的 CATrainer 机制（setup_model 后挂载 + 模块级 hook 可 pickle），
泛化为 (layer_idx, kind)：kind=ca 用 R15 CoordinateAttention(reduction=32)，
kind=se 用 SE(reduction=16)。位置：6=C2f P4(128ch)、8=C2f P5(256ch)、9=SPPF(256ch)。
对照臂 ca_sppf 即 R13 r15ca（同协议已训），本脚本不重训。
"""
import torch.nn as nn

from r15_ca_module import CoordinateAttention


class SE(nn.Module):
    """Squeeze-Excitation：全局池化 -> 1x1 降维 ReLU -> 1x1 升维 sigmoid 门控。"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        mip = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mip, 1)
        self.fc2 = nn.Conv2d(mip, channels, 1)

    def forward(self, x):
        s = x.mean(dim=(2, 3), keepdim=True)
        s = self.fc2(nn.functional.relu(self.fc1(s))).sigmoid()
        return x * s


def att_hook(m, inp, out):
    """模块级 hook（可 pickle）：读挂载在目标层上的 att 子模块。"""
    return m.att(out)


def make_attach_trainer(layer_idx, kind):
    from ultralytics.models.yolo.detect import DetectionTrainer

    class AttachTrainer(DetectionTrainer):
        def setup_model(self):
            ckpt = super().setup_model()
            m = self.model
            tgt = m.model[layer_idx]
            if not hasattr(tgt, "att"):
                ch = tgt.cv2.conv.out_channels
                tgt.att = (CoordinateAttention(ch, 32) if kind == "ca"
                           else SE(ch, 16))
                tgt.register_forward_hook(att_hook)
                n = sum(p.numel() for p in tgt.att.parameters())
                print(f"[AttachTrainer] {kind} attached at layer {layer_idx}, "
                      f"ch={ch}, params={n}", flush=True)
            return ckpt

    return AttachTrainer