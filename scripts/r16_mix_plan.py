# -*- coding: utf-8 -*-
"""R14 · T4 混合精度启发式搜索（贪心，离线决策；板端只验证选中组合）。

输入全部为已实测证据（不新造数字）：
  mAP：results/doc/r14_map_coco.json（full_5000 / all，R11 板端）
  延时：results/doc/r15_bootstrap_ci.json（R13 同轮 raw bootstrap p50）
贪心规则：按单组 mAP 恢复量降序候选；边际恢复 = 本组恢复 − 已选真子集的最大恢复
（h2 ⊃ h1，故 h2|h1 边际为负→跳过）；disjoint 组假设恢复加和；成本加和；
h4 的 R13 p50 低于全 INT8 属轮间漂移（R11 结论≈持平），成本按 0 计并显式标注。
预算：相对全 INT8 的 p50 开销 <= 7.0%（h1 单组 6.78% 已占大部分）。
输出：results/doc/r16_mix_plan.json（决策表 + 选中组合 + 加和预测，供板端验证对照）
"""
import json
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "results" / "doc"
BUDGET_PCT = 7.0
# 组 -> (mAP tag, 延时 tag, 层组包含关系 superset_of)
GROUPS = {
    "h1_head": ("h1", "v8n_h1_head", None),
    "h2_p5_head": ("h2", "v8n_h2_p5head", "h1_head"),
    "h4_stem": ("h4", "v8n_h4_stem", None),
}


def main():
    maps = json.loads((DOC / "r14_map_coco.json").read_text(encoding="utf-8"))
    ci = json.loads((DOC / "r15_bootstrap_ci.json").read_text(encoding="utf-8"))
    m = {r["tag"]: r["mAP_50_95"] for r in maps
         if r["scope"] == "full_5000" and r["classes"] == "all"}
    p50 = {t: v["point"]["p50"] for t, v in ci["models"].items()}
    base_int8, base_fp32 = m["q12"], m["fp32"]
    loss = round(base_fp32 - base_int8, 2)
    table = {}
    for g, (mt, lt, sup) in GROUPS.items():
        rec = round(m[mt] - base_int8, 2)
        cost_raw = round(100 * (p50[lt] - p50["v8n_int8_coco12"])
                         / p50["v8n_int8_coco12"], 2)
        cost = max(0.0, cost_raw)   # h4 负值=轮间漂移，按 0 计
        table[g] = {"mAP": m[mt], "recovery": rec,
                    "recovery_pct_of_loss": round(100 * rec / loss, 1),
                    "p50_ms": p50[lt], "cost_pct_raw": cost_raw,
                    "cost_pct_used": cost, "superset_of": sup,
                    "drift_note": ("R13 p50 低于全 INT8 属轮间漂移，成本按 0 计"
                                   if cost_raw < 0 else None)}
    # 贪心：恢复降序；边际恢复扣除已选真子集；成本加和受预算约束
    selected, sel_rec, sel_cost = [], 0.0, 0.0
    for g in sorted(table, key=lambda k: -table[k]["recovery"]):
        t = table[g]
        marg = t["recovery"]
        if t["superset_of"] in selected:
            marg = round(t["recovery"] - table[t["superset_of"]]["recovery"], 2)
        if marg <= 0:
            t["greedy"] = f"skip: marginal={marg}"
            continue
        if sel_cost + t["cost_pct_used"] > BUDGET_PCT:
            t["greedy"] = f"skip: budget {sel_cost}+{t['cost_pct_used']}>{BUDGET_PCT}"
            continue
        selected.append(g)
        sel_rec = round(sel_rec + marg, 2)
        sel_cost = round(sel_cost + t["cost_pct_used"], 2)
        t["greedy"] = f"select: marginal={marg}"
    plan = {
        "method": "greedy over measured single-group sensitivity (R11 mAP + R13 CI p50)",
        "baseline": {"full_int8_mAP": base_int8, "fp32_mAP": base_fp32,
                     "int8_loss": loss, "int8_p50_ms": p50["v8n_int8_coco12"]},
        "budget_pct": BUDGET_PCT, "table": table, "selected": selected,
        "predicted_mAP": round(base_int8 + sel_rec, 2),
        "predicted_cost_pct": sel_cost,
        "verify_combo": "h1h4_head_stem" if selected == ["h1_head", "h4_stem"]
                        else "+".join(selected),
        "additivity_assumption": "disjoint 组恢复加和；板端实测裁决该假设",
    }
    p = DOC / "r16_mix_plan.json"
    p.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    print("saved ->", p)


if __name__ == "__main__":
    main()