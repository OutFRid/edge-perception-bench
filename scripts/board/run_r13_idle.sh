#!/bin/bash
# R13 · 板级静态功耗基线：空载 60s 内每 5s 采一次 npu-smi 原始行，
# 用于判定「推理期 9.6W」里有多少是静态底噪（量化不省电的假设检验）。
OUT=/root/epb/results/r13_idle_baseline.txt
: > "$OUT"
for i in $(seq 1 13); do
  echo "--- t=${i} (5s step)" >> "$OUT"
  npu-smi info | grep -E "310B" >> "$OUT"
  sleep 5
done
cat "$OUT"
