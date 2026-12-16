#!/bin/bash
# R14 · 定位 AMCT 混合量化（per-layer quant_enable）的注入点
PKG=/root/miniconda3/envs/amct/lib/python3.9/site-packages/amct_onnx

echo "=== 1) 包内/解压目录的 .cfg 模板 ==="
find "$PKG" /root/amct/extract -name '*.cfg' 2>/dev/null | head -10

echo "=== 2) calibration_function 后半段（量化执行入口） ==="
sed -n '95,140p' "$PKG/cmd_line_tools/command.py"

echo "=== 3) command.py 顶部 import（可用 API 名） ==="
sed -n '1,40p' "$PKG/cmd_line_tools/command.py" | grep -nE 'import|from'

echo "=== 4) quant_enable 在库里被谁消费 ==="
grep -rn 'quant_enable' "$PKG" --include=*.py 2>/dev/null | head -12

echo "=== 5) parse_quant_config 定义位置 ==="
grep -rn 'def parse_quant_config' "$PKG" --include=*.py 2>/dev/null | head -3

echo "=== 6) 是否有 create_quant_config 之后复用已有 config 的分支 ==="
grep -rn 'exists' "$PKG/cmd_line_tools/command.py" | head -8
