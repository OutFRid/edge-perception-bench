#!/bin/bash
# R11 勘察 #3：pyACL 是否提供跨线程绑定 context 的 API + 延时矩阵实际条目
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
echo "===== A) acl.rt 里与 context 相关的 API ====="
python3 - <<'PY'
import acl
names = [n for n in dir(acl.rt) if "context" in n.lower() or "Context" in n]
print("acl.rt context APIs:", names)
print("acl.mdl load APIs:", [n for n in dir(acl.mdl) if "load" in n.lower()])
PY

echo
echo "===== B) r14_latency_ext.json 条目 ====="
python3 - <<'PY'
import json
d = json.load(open("/root/epb/results/r14_latency_ext.json"))
print("type:", type(d).__name__, "len:", len(d))
if isinstance(d, list):
    for e in d:
        if isinstance(e, dict):
            tag = e.get("tag") or e.get("name") or e.get("om")
            s = e.get("summary", e)
            print(f"  tag={tag} keys={list(e.keys())[:10]}")
            print(f"      p50={s.get('compute_p50') or s.get('compute', {}).get('p50')} "
                  f"total={s.get('total_p50')} rounds={len(e.get('rounds', []))}")
PY

echo
echo "===== C) r13_latency_v2.py 主循环打印逻辑（200-230 行）====="
sed -n '200,235p' /root/epb/scripts/r13_latency_v2.py
