"""Bước 3: kiểm mã khóa, rồi mới mở nhãn để xác minh từng ảnh đã chọn.
Đầu ra: evidence/selected.csv, outputs/verification_details.csv, outputs/results.json
"""
import argparse, csv, hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import CONF, IOU, SMALL_H, image_ids, load_gt_persons, load_preds, missed_small, split_of
from select_images import K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--preds", default="outputs/predictions.csv")
    a = ap.parse_args()

    want = open("outputs/selection_lock.sha256").read().split()[0]
    got = hashlib.sha256(open("outputs/selection_locked.csv", "rb").read()).hexdigest()
    assert want == got, "Danh sách đã bị sửa sau khi khóa!"

    sel = list(csv.DictReader(open("outputs/selection_locked.csv")))
    preds = load_preds(a.preds)
    pool = [i for i in image_ids(a.images) if split_of(i) == "pool"]

    info = {}
    for i in pool:  # mở nhãn toàn kho SAU khi khóa, để báo tỉ lệ nền và chạy lại đối chứng
        gt, _ = load_gt_persons(a.labels, a.images, i)
        m = missed_small(gt, preds[i])
        info[i] = dict(n_person=len(gt), n_small=sum(1 for g in gt if g[3] - g[1] < SMALL_H),
                       n_missed_small=len(m), verified=len(m) > 0)

    os.makedirs("evidence", exist_ok=True)
    with open("evidence/selected.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "rank", "sample_id", "verified", "reference"])
        for r in sel:
            w.writerow([r["method"], r["rank"], "img-" + r["image_id"],
                        str(info[r["image_id"]]["verified"]).lower(), "outputs/verification_details.csv"])
    with open("outputs/verification_details.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "rank", "sample_id", "n_person_gt", "n_small_gt", "n_missed_small", "verified"])
        for r in sel:
            d = info[r["image_id"]]
            w.writerow([r["method"], r["rank"], "img-" + r["image_id"], d["n_person"], d["n_small"],
                        d["n_missed_small"], str(d["verified"]).lower()])

    hits = {m: sum(info[r["image_id"]]["verified"] for r in sel if r["method"] == m) for m in ("baseline", "proposed")}
    base_rate = sum(d["verified"] for d in info.values())
    # Độ dao động của đối chứng ngẫu nhiên: lặp 10 000 seed
    sims = [sum(info[i]["verified"] for i in random.Random(s).sample(pool, K)) for s in range(10000)]
    p_ge = sum(x >= hits["proposed"] for x in sims) / len(sims)
    res = dict(
        k=K, pool_size=len(pool), pool_images_with_target_failure=base_rate,
        baseline=dict(hits=hits["baseline"], k=K, rate=round(hits["baseline"] / K, 4)),
        proposed=dict(hits=hits["proposed"], k=K, rate=round(hits["proposed"] / K, 4)),
        diff_percentage_points=round(100 * (hits["proposed"] - hits["baseline"]) / K, 1),
        random_10000_seeds=dict(mean_hits=round(sum(sims) / len(sims), 2), min=min(sims), max=max(sims),
                                share_seeds_reaching_proposed=p_ge),
        upper_bound_hits=min(K, base_rate),
        missed_small_persons_found=dict(
            baseline=sum(info[r["image_id"]]["n_missed_small"] for r in sel if r["method"] == "baseline"),
            proposed=sum(info[r["image_id"]]["n_missed_small"] for r in sel if r["method"] == "proposed")),
        config=dict(small_h_px=SMALL_H, conf=CONF, iou=IOU),
    )
    json.dump(res, open("outputs/results.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
