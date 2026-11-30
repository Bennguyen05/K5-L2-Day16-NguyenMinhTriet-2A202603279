#!/usr/bin/env bash
# Chạy lại toàn bộ bài làm đề A. CPU là đủ (~30 giây cho bước phát hiện).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data models
if [ ! -d data/coco128 ]; then
  curl -L -o data/coco128.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
  echo "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e  data/coco128.zip" | sha256sum -c -
  unzip -q data/coco128.zip -d data
fi
if [ ! -f models/yolox_s.onnx ]; then
  curl -L -o models/yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
  echo "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063  models/yolox_s.onnx" | sha256sum -c -
fi
IMG=data/coco128/images/train2017
LBL=data/coco128/labels/train2017
python src/detect.py --images $IMG --model models/yolox_s.onnx        # 1. dự đoán, không đọc nhãn
python src/select_images.py --images $IMG                             # 2. chọn K ảnh và khóa danh sách
python src/verify.py --images $IMG --labels $LBL                      # 3. kiểm khóa rồi mới mở nhãn
python src/make_figures.py --images $IMG --labels $LBL \
  --extra "000000000389:BO LO (hang 14): nguoi 8x10px, chi 1 khung vang"   # 4. ảnh minh họa
python src/make_manifest.py --images $IMG                             # 5. manifest
