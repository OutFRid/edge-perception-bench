# -*- coding: utf-8 -*-
"""R13 · 研究内容一精度裁决：CA 插入 vs 基线 同协议 fine-tune 对照（WSL GPU）。

协议（两臂完全一致，唯一变量 = SPPF 后是否插 CA）：
  权重起点 ultralytics 官方 yolov8n.pt；数据 COCO train2017 排序前 20000 子集
  （与 val2017 不相交，板端 5000 评分无泄漏）；epochs=15, imgsz=640, batch=16,
  seed=0, cos_lr, warmup 1 epoch, AMP, val=False（终裁在板端 COCO 5000）；
  optimizer=auto 实际选中 AdamW(lr≈1.19e-4)，两臂一致。
CA 臂：自定义 CATrainer 在 setup_model 后给 SPPF 挂 ca 子模块 + forward hook
  （r15_ca_module.make_ca_trainer；trainer 会按 yaml 重建模型，训练前手动替换会被丢弃）。
产出：/root/r15/runs/<arm>/weights/best.pt → 复制 /root/r15/weights_<arm>.pt
诚实边界：子集 fine-tune 的 mAP 绝对值低于全量训练，对照差值（CA−base）才是证据。
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from r15_ca_module import make_ca_trainer
from ultralytics import YOLO

DATA = "/root/data/coco/subset20k/data.yaml"
N_IMG = 20000
EPOCHS, BATCH, SEED = 15, 16, 0


def find_pt():
    for cand in ["/root/yolov8n.pt", "/root/quant/yolov8n.pt", "/mnt/g/Git_repo/yolov8n.pt"]:
        if Path(cand).exists():
            return cand
    raise SystemExit("NO_PT_FOUND")


def main():
    n = len(list(Path("/root/data/coco/subset20k/images").glob("*.jpg")))
    if n != N_IMG:
        raise SystemExit(f"SUBSET_NOT_READY: {n}/{N_IMG} images")
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0), flush=True)
    pt = find_pt()
    arms = sys.argv[1:] or ["base", "ca"]
    for arm in arms:
        y = YOLO(pt)
        kw = {}
        if arm == "ca":
            # CA 由 CATrainer.setup_model 挂载（trainer 会按 yaml 重建模型，训练前注入会被丢弃）
            kw["trainer"] = make_ca_trainer()
        y.train(data=DATA, epochs=EPOCHS, imgsz=640, batch=BATCH, seed=SEED,
                workers=8, device=0, val=False, lr0=0.001, cos_lr=True,
                warmup_epochs=1.0, project="/root/r15/runs", name=arm,
                exist_ok=True, verbose=True, **kw)
        best = Path(f"/root/r15/runs/{arm}/weights/best.pt")
        dst = Path(f"/root/r15/weights_{arm}.pt")
        shutil.copyfile(best, dst)
        print(f"ARM_DONE {arm} -> {dst}", flush=True)
    print("R15_TRAIN_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()