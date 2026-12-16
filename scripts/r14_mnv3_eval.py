#!/usr/bin/env python3
"""R14 · mobilenet_v3_small 板端一致性评测（第三个拓扑：分类 / depthwise+SE）。

三方对照，逐层分离误差来源：
    PyTorch float（WSL 端参考，同预处理） vs 板端 FP32 OM vs 板端 INT8 OM
指标：
    top1 一致率（pairwise）、logits 逐元素 abs 误差（mean/p95/max）、
    logits cosine 相似度、top5 集合重叠率、置信 margin 分布
用法（板端，先 source set_env.sh）:
    python3 r14_mnv3_eval.py --ref /root/epb/results/r14_mnv3_torch_ref.json \
        --ref-logits /root/epb/results/mnv3_torch_logits.npz \
        --json /root/epb/results/r14_mnv3_eval.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_dms_pipeline import AclContext, AclExecutor  # noqa

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path):
    """与 WSL 端 torch 参考严格一致：BGR->RGB, resize256, center crop 224, ImageNet 归一化。"""
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
    img = img[16:240, 16:240]
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return np.transpose(x, (2, 0, 1))[None].copy()


def pair_stats(name_a, name_b, la, lb):
    """两组 logits 的一致性指标（la/lb: [N,1000]）。"""
    ta = la.argmax(1)
    tb = lb.argmax(1)
    agree = float((ta == tb).mean()) * 100
    diff = np.abs(la - lb)
    cos = (la * lb).sum(1) / (np.linalg.norm(la, axis=1) * np.linalg.norm(lb, axis=1) + 1e-12)
    k = 5
    oa = np.argsort(-la, 1)[:, :k]
    ob = np.argsort(-lb, 1)[:, :k]
    overlap = np.mean([len(set(a) & set(b)) for a, b in zip(oa, ob)])
    return {
        "pair": f"{name_a} vs {name_b}",
        "n": int(len(la)),
        "top1_agree_pct": round(agree, 2),
        "top5_overlap_mean": round(float(overlap), 3),
        "logits_abs_err_mean": round(float(diff.mean()), 4),
        "logits_abs_err_p95": round(float(np.percentile(diff, 95)), 4),
        "logits_abs_err_max": round(float(diff.max()), 4),
        "logits_cosine_mean": round(float(cos.mean()), 5),
        "logits_cosine_min": round(float(cos.min()), 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="/root/epb/coco/val2017")
    ap.add_argument("--models", default="fp32=/root/epb/models/mnv3s_fp32.om,"
                                        "int8=/root/epb/models/mnv3s_q12.om")
    ap.add_argument("--ref", default="", help="WSL 端 torch 参考 json（含 image/top1）")
    ap.add_argument("--ref-logits", default="", help="WSL 端 torch logits npz")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--json", default="/root/epb/results/r14_mnv3_eval.json")
    args = ap.parse_args()

    files = sorted(Path(args.images).glob("*.jpg"))[:args.limit]
    assert files, f"no images under {args.images}"

    spec = []
    for item in args.models.split(","):
        tag, _, path = item.partition("=")
        spec.append((tag.strip(), path.strip()))

    ctx = AclContext()
    execs = {}
    for tag, om in spec:
        if not Path(om).exists():
            print(f"[skip missing] {tag}: {om}", flush=True)
            continue
        execs[tag] = AclExecutor(ctx, om)
        print(f"loaded {tag} out_dims={execs[tag].out_dims}", flush=True)

    per_tag = {t: [] for t in execs}
    image_ids = []
    t0 = time.perf_counter()
    n_bad = 0
    for i, f in enumerate(files):
        x = preprocess(str(f))
        if x is None:
            n_bad += 1
            continue
        image_ids.append(int(f.stem))
        for tag, m in execs.items():
            outputs, _ = m.execute([x])
            per_tag[tag].append(np.asarray(outputs[0]).reshape(1, -1)[0].astype(np.float32))
        if (i + 1) % 100 == 0:
            print(f"[{i + 1}/{len(files)}] {time.perf_counter() - t0:.0f}s", flush=True)
    el = time.perf_counter() - t0

    for t, m in execs.items():
        m.destroy()
    ctx.destroy()

    arrays = {t: np.stack(v) for t, v in per_tag.items() if len(v)}
    result = {
        "n_images": len(image_ids),
        "n_unreadable": n_bad,
        "elapsed_s": round(el, 1),
        "ms_per_image_all_models": round(el * 1000 / max(len(image_ids), 1), 2),
        "tags": list(arrays.keys()),
        "pairs": [],
        "top1_hist": {},
    }

    keys = list(arrays.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            result["pairs"].append(pair_stats(a, b, arrays[a], arrays[b]))
    for k in keys:
        result["top1_hist"][k] = arrays[k].argmax(1)[:50].tolist()

    # 与 WSL 端 torch 参考对齐（按 image_id 取交集，注意跳过不可读图造成的错位）
    if args.ref_logits and Path(args.ref_logits).exists():
        ref = np.load(args.ref_logits)["arr_0"]
        if args.ref and Path(args.ref).exists():
            ref_rows = json.loads(Path(args.ref).read_text(encoding="utf-8"))
            idx = {r["image_id"]: n for n, r in enumerate(ref_rows)}
            tref = [r["top1"] for r in ref_rows]
            mask = [n for n, iid in enumerate(image_ids) if iid in idx]
            ref_al = ref[[idx[image_ids[n]] for n in mask]]
            tref_al = np.array([tref[idx[image_ids[n]]] for n in mask])
            print(f"ref alignment: board {len(image_ids)} / torch {len(ref_rows)} "
                  f"/ matched {len(mask)}", flush=True)
            for k, v in arrays.items():
                vb = v[mask]
                result["pairs"].append(pair_stats("torch", k, ref_al, vb))
                result.setdefault("top1_vs_torch", {})[k] = round(
                    100 * float((vb.argmax(1) == tref_al).mean()), 2)
        else:
            for k, v in arrays.items():
                result["pairs"].append(pair_stats("torch", k, ref[:len(v)], v))

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    for p in result["pairs"]:
        print(f"{p['pair']:24} top1={p['top1_agree_pct']:6.2f}%  "
              f"cos={p['logits_cosine_mean']:.5f}  "
              f"absERR mean/p95/max={p['logits_abs_err_mean']}/{p['logits_abs_err_p95']}/"
              f"{p['logits_abs_err_max']}", flush=True)
    print("wrote", out)
    print("R14_MNV3_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
