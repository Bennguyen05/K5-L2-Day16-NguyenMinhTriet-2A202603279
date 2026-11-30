"""Bước 1: chạy YOLOX-S (ONNX) trên mọi ảnh, chỉ lưu dự đoán lớp person.
Không đọc nhãn. Đầu ra: outputs/predictions.csv
Chạy: python src/detect.py --images data/coco128/images/train2017 --model models/yolox_s.onnx
"""
import argparse, csv, os
import cv2
import numpy as np
import onnxruntime as ort

INPUT = 640
PERSON = 0  # COCO class 0


def preprocess(img):
    h, w = img.shape[:2]
    r = min(INPUT / h, INPUT / w)
    resized = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
    pad = np.full((INPUT, INPUT, 3), 114, dtype=np.uint8)
    pad[: resized.shape[0], : resized.shape[1]] = resized
    return pad.transpose(2, 0, 1)[None].astype(np.float32), r


def decode(out):
    grids, strides = [], []
    for s in (8, 16, 32):
        n = INPUT // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    grids = np.concatenate(grids)
    strides = np.concatenate(strides)
    out[:, :2] = (out[:, :2] + grids) * strides
    out[:, 2:4] = np.exp(out[:, 2:4]) * strides
    return out


def nms(boxes, scores, thr=0.45):
    idx = cv2.dnn.NMSBoxes(
        [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
        scores.tolist(), 0.0, thr)
    return np.array(idx).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="outputs/predictions.csv")
    ap.add_argument("--min_conf", type=float, default=0.01)
    a = ap.parse_args()
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    rows = []
    files = sorted(f for f in os.listdir(a.images) if f.endswith(".jpg"))
    for f in files:
        img = cv2.imread(os.path.join(a.images, f))
        x, r = preprocess(img)
        out = decode(sess.run(None, {name: x})[0][0].copy())
        scores = out[:, 4] * out[:, 5 + PERSON]
        keep = scores >= a.min_conf
        b, s = out[keep, :4], scores[keep]
        if len(s) == 0:
            continue
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) / r
        h, w = img.shape[:2]
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        for i in nms(xyxy, s):
            rows.append([f.rsplit(".", 1)[0], *[round(float(v), 1) for v in xyxy[i]], round(float(s[i]), 4)])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image_id", "x1", "y1", "x2", "y2", "score"])
        wr.writerows(rows)
    print(f"{len(files)} ảnh, {len(rows)} khung person (conf>={a.min_conf}) -> {a.out}")


if __name__ == "__main__":
    main()
