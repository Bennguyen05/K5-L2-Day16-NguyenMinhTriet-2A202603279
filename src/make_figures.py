"""Bước 4: vẽ ảnh minh họa (chỉ sau khi đã xác minh).
Đỏ = người nhỏ bị bỏ sót (nhãn), xanh dương = nhãn người khác,
xanh lá = dự đoán conf>=0.30, vàng = khung nhỏ conf 0.05–0.30 (tín hiệu của cách đề xuất).
"""
import argparse, os, sys
import cv2
sys.path.insert(0, os.path.dirname(__file__))
from common import CONF, load_gt_persons, load_preds, missed_small
from select_images import PROP_H, PROP_HI, PROP_LO


def draw(img_dir, lbl_dir, preds, image_id, title, out):
    img = cv2.imread(os.path.join(img_dir, image_id + ".jpg"))
    gt, _ = load_gt_persons(lbl_dir, img_dir, image_id)
    miss = missed_small(gt, preds[image_id])
    for p in preds[image_id]:
        b = tuple(int(v) for v in p[:4])
        if p[4] >= CONF:
            cv2.rectangle(img, b[:2], b[2:], (0, 200, 0), 1)
        elif p[4] >= PROP_LO and p[3] - p[1] < PROP_H:
            cv2.rectangle(img, b[:2], b[2:], (0, 220, 255), 1)
    for g in gt:
        col = (0, 0, 255) if g in miss else (255, 120, 0)
        cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), col, 2 if g in miss else 1)
    bar = cv2.copyMakeBorder(img, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(bar, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out, bar)


CASES = [
    ("000000000149", "DUNG proposed#2: 10/12 nguoi nho bi bo sot"),
    ("000000000641", "DUNG proposed#4: 8/8 nguoi nho bi bo sot"),
    ("000000000257", "SAI proposed#3: nhieu khung vang nhung nguoi deu >=32px"),
    ("000000000094", "SAI proposed#11: khong co nguoi, khung vang la vat khac"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="image_id:title")
    a = ap.parse_args()
    preds = load_preds("outputs/predictions.csv")
    os.makedirs("evidence/figures", exist_ok=True)
    cases = CASES + [tuple(e.split(":", 1)) for e in a.extra]
    for iid, title in cases:
        out = f"evidence/figures/{iid}.jpg"
        draw(a.images, a.labels, preds, iid, title, out)
        print("->", out)
