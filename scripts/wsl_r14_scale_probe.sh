#!/bin/bash
# R14 · 勘察 deploy 模型中量化 scale 的存放位置（属性 or initializer），为敏感性扫描定注入点
python3 - <<'PY'
import onnx, collections
p = "/root/amct/quant/r14_yolov8n_coco12_deploy_model.onnx"
m = onnx.load(p)
g = m.graph
cnt = collections.Counter()
for n in g.node:
    if n.op_type.startswith("Ascend"):
        cnt[n.op_type] += 1
print("op counts:", dict(cnt))
# 打印每类 Ascend 算子的属性名与类型
seen = set()
for n in g.node:
    if n.op_type.startswith("Ascend") and n.op_type not in seen:
        seen.add(n.op_type)
        print("\n---", n.op_type, "name=", n.name, "inputs=", len(n.input))
        for a in n.attribute:
            v = a.i if a.type == 2 else (a.f if a.type == 1 else
                (a.s.decode() if a.type == 3 else
                 (list(a.ints)[:4] if a.type == 7 else
                  (a.t.dims if a.type == 4 else "<other>"))))
            print("   attr", a.name, "type", a.type, "value", v)
# initializer 是否有 scale 类命名
names = [i.name for i in g.initializer]
print("\n#init:", len(names))
scl = [n for n in names if "scale" in n.lower() or "quant" in n.lower()]
print("scale-ish initializers:", len(scl), scl[:6])
PY
echo R14_SCALE_PROBE_DONE
