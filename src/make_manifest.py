"""Bước 5: ghi data_manifest.csv cho toàn bộ 128 ảnh (dev + pool)."""
import argparse, csv, hashlib, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import image_ids, split_of

SRC = dict(
    source_name="COCO128 (Ultralytics; 128 anh dau cua COCO train2017)",
    source_url="https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
    source_version="v0.0.0",
    access_date="2026-11-30",
    license_ref="COCO: nhan CC BY 4.0; anh theo Flickr Terms of Use va giay phep CC rieng tung anh; goi COCO128 kem GPL-3.0",
    rights_status="allowed",
    approved_use="hoc tap phi thuong mai - lab Day16",
    rights_checked_on="2026-11-30",
    rights_checked_by="Nguyen Minh Triet",
    share_allowed="review",
    transformations="none",
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); a = ap.parse_args()
    cols = ["sample_id", "source_name", "source_url", "source_version", "source_item_id", "access_date",
            "license_ref", "rights_status", "approved_use", "rights_checked_on", "rights_checked_by",
            "share_allowed", "transformations", "checksum", "role", "group_id"]
    with open("data_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader()
        for i in image_ids(a.images):
            sha = hashlib.sha256(open(os.path.join(a.images, i + ".jpg"), "rb").read()).hexdigest()
            w.writerow(dict(SRC, sample_id="img-" + i, source_item_id=f"images/train2017/{i}.jpg",
                            checksum="sha256:" + sha, role=split_of(i), group_id="coco-" + i))
    print("data_manifest.csv ghi xong")
