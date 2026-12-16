#!/bin/bash
set -e
cd /root/epb/coco
python3 - <<'EOF'
import zipfile
zipfile.ZipFile("val2017.zip").extractall(".")
EOF
ls /root/epb/coco/val2017/*.jpg | wc -l
