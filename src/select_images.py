"""Bước 2: chọn K ảnh từ kho pool cho hai cách, KHÔNG đọc nhãn, rồi khóa danh sách.
Đầu ra: outputs/selection_locked.csv, outputs/selection_lock.sha256, outputs/proposed_scores.csv
"""
import argparse, csv, hashlib, random, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import image_ids, load_preds, split_of

# Cấu hình chốt trên tập dev (xem README, mục Đối chứng)
K = 12
SEED = 16
PROP_H = 48        # chiều cao khung dự đoán coi là "nhỏ"
PROP_LO = 0.05     # điểm tin cậy thấp: [0.05, 0.30)
PROP_HI = 0.30


def proposed_score(preds):
    low = [p for p in preds if PROP_LO <= p[4] < PROP_HI and (p[3] - p[1]) < PROP_H]
    return len(low), round(sum(p[4] for p in low), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--preds", default="outputs/predictions.csv")
    a = ap.parse_args()
    preds = load_preds(a.preds)
    pool = [i for i in image_ids(a.images) if split_of(i) == "pool"]

    baseline = random.Random(SEED).sample(pool, K)
    scores = {i: proposed_score(preds[i]) for i in pool}
    proposed = sorted(pool, key=lambda i: (-scores[i][0], -scores[i][1], i))[:K]

    with open("outputs/proposed_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id", "n_small_lowconf", "sum_lowconf"])
        for i in sorted(pool, key=lambda i: (-scores[i][0], -scores[i][1], i)):
            w.writerow([i, *scores[i]])
    with open("outputs/selection_locked.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "rank", "image_id"])
        for m, lst in (("baseline", baseline), ("proposed", proposed)):
            for r, i in enumerate(lst, 1):
                w.writerow([m, r, i])
    digest = hashlib.sha256(open("outputs/selection_locked.csv", "rb").read()).hexdigest()
    open("outputs/selection_lock.sha256", "w").write(digest + "  outputs/selection_locked.csv\n")
    print(f"pool={len(pool)}, K={K}. Đã khóa danh sách, sha256={digest[:16]}…")
    print("overlap baseline∩proposed:", sorted(set(baseline) & set(proposed)))


if __name__ == "__main__":
    main()
