#!/bin/bash
# R14 · 定位 full/h4 里 5 个「dequant 无配对 quant」的具体节点（验证是否全在 model.22）
python3 - <<'PY'
import onnx, collections
P = "/root/amct/quant/r14_yolov8n_coco12_deploy_model.onnx"
g = onnx.load(P).graph
q_names = [n.name for n in g.node if n.op_type == "AscendQuant"]
d_nodes = [n for n in g.node if n.op_type == "AscendDequant"]
# 约定：quant 节点名 = <tensor>.quant，dequant 名 = <tensor>.dequant
q_base = {n[:-6] for n in q_names} if all(n.endswith(".quant") for n in q_names) else set()
print("quant nodes:", len(q_names), " dequant nodes:", len(d_nodes))
print("all quant names end with .quant:", bool(q_base) or not q_base)
orphan = [n.name for n in d_nodes if n.name[:-8] not in q_base]
print(f"\ndequant whose same-path tensor has NO quant: {len(orphan)}")
for o in sorted(orphan):
    print("   ", o)
print("\nper-layer orphan count:",
      dict(collections.Counter(seg for o in orphan for seg in o.split("/") if seg.startswith("model."))))
# 反过来：quant 无配对 dequant
d_base = {n.name[:-8] for n in d_nodes}
print("quant without paired dequant:", len([n for n in q_names if n[:-6] not in d_base]))
PY
echo R14_ORPHAN_DONE
