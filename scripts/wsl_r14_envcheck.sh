#!/bin/bash
# R14 · WSL 侧评分环境自检 + 脚本语法检查
python3 -c "import pycocotools; print('pycocotools ok')"
python3 -c "from pycocotools.coco import COCO; print('COCO import ok')"
ls -l /root/data/coco/annotations/instances_val2017.json
for f in r14_map_score.py r14_mnv3_eval.py r14_e2e_report.py; do
    python3 -m py_compile /mnt/g/Git_repo/edge-perception-bench/scripts/$f \
        && echo "COMPILE_OK $f" || echo "COMPILE_FAIL $f"
done
echo R14_ENVCHECK_DONE
