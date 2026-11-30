"""Hàm dùng chung: chia tập, đọc dự đoán, đọc nhãn, xác minh lỗi mục tiêu."""
import csv, hashlib, os
from collections import defaultdict
import cv2

SMALL_H = 32      # người nhỏ: cao < 32 px trên ảnh gốc
CONF = 0.30       # ngưỡng tin cậy để coi là "đã phát hiện"
IOU = 0.50        # ngưỡng IoU để ghép dự đoán với nhãn
DEV_MOD = 4       # sha1(image_id) % 4 == 0 -> dev, còn lại -> pool


def split_of(image_id):
    """Chia tất định theo ảnh (COCO: mỗi ảnh là một cảnh Flickr riêng)."""
    return "dev" if int(hashlib.sha1(image_id.encode()).hexdigest(), 16) % DEV_MOD == 0 else "pool"


def image_ids(images_dir):
    return sorted(f.rsplit(".", 1)[0] for f in os.listdir(images_dir) if f.endswith(".jpg"))


def load_preds(path):
    preds = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            preds[r["image_id"]].append([float(r[k]) for k in ("x1", "y1", "x2", "y2", "score")])
    return preds


def load_gt_persons(labels_dir, images_dir, image_id):
    """ĐỌC NHÃN — chỉ gọi sau khi đã khóa danh sách (hoặc trên tập dev)."""
    h, w = cv2.imread(os.path.join(images_dir, image_id + ".jpg")).shape[:2]
    boxes = []
    p = os.path.join(labels_dir, image_id + ".txt")
    if os.path.exists(p):
        for line in open(p):
            c, cx, cy, bw, bh = line.split()
            if int(c) == 0:
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
    return boxes, (w, h)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def missed_small(gt, preds):
    """Trả về danh sách người nhỏ bị bỏ sót.
    Ghép tham lam theo điểm (như PASCAL/COCO): mỗi dự đoán conf>=CONF chỉ ghép một nhãn."""
    dets = sorted([p for p in preds if p[4] >= CONF], key=lambda p: -p[4])
    matched = set()
    for d in dets:
        best, bj = IOU, -1
        for j, g in enumerate(gt):
            if j not in matched and iou(d, g) >= best:
                best, bj = iou(d, g), j
        if bj >= 0:
            matched.add(bj)
    return [g for j, g in enumerate(gt) if j not in matched and (g[3] - g[1]) < SMALL_H]
