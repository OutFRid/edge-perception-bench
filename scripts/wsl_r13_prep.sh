#!/bin/bash
# R13 WSL 侧数据准备：解压 COCO、装 pycocotools、把 val2017 图片打包传板
set -e
cd ~/data/coco
echo "[1/3] unzip val2017 images + instances_val2017.json"
python3 - <<'EOF'
import zipfile
zipfile.ZipFile("val2017.zip").extractall(".")
zipfile.ZipFile("annotations.zip").extract("annotations/instances_val2017.json", ".")
EOF
ls val2017/*.jpg | wc -l
echo "[2/3] pycocotools check/install"
python3 -c "import pycocotools, sys; print('pycocotools OK', sys.version.split()[0])" \
  || pip install -q pycocotools
echo "[3/3] done. ann json:"
ls -la annotations/instances_val2017.json
