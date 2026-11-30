# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

**Nhóm 2A202603279**: 
- Nguyễn Minh Triết (2A202603279)
- Đào Bình An (2A202603264)
- Nguyễn Hồ Bắc (2A202603351)
- Phạm Đình Lực (2A202603287)

**Kết quả chính:** với cùng kho 84 ảnh và cùng K = 12, chọn ngẫu nhiên tìm được **0/12** ảnh có lỗi mục tiêu. Cách của nhóm tìm được **8/12** ảnh. Chênh lệch là **+66,7 điểm phần trăm**. Vì đối chứng bằng 0, nhóm chỉ báo chênh lệch, không báo tỉ lệ gấp bao nhiêu lần.

## Cấu trúc bài nộp

| Tệp | Nội dung |
| --- | --- |
| `submission.json` | Cấu hình thử nghiệm |
| `data_manifest.csv` | 128 ảnh (44 `dev`, 84 `pool`), nguồn, quyền, checksum |
| `evidence/selected.csv` | 12 ảnh mỗi cách, kết quả xác minh |
| `evidence/figures/` | 5 ảnh minh họa: 2 đúng, 2 sai, 1 bị bỏ lỡ |
| `outputs/` | Dự đoán, điểm xếp hạng, danh sách đã khóa và mã sha256, chi tiết xác minh, `results.json` |
| `src/` | Mã chạy, `run_all.sh` chạy lại toàn bộ |

## Vấn đề và nghiên cứu

**Phạm vi.** Nhóm mô hình báo rằng detector hay bỏ sót người ở xa hoặc nhỏ. Bài này trả lời câu hỏi: trong kho chưa gán nhãn, làm sao chọn ra những ảnh có khả năng chứa đúng loại lỗi này để ưu tiên gán nhãn?

**Định nghĩa lỗi mục tiêu.** Một ảnh có lỗi khi có ít nhất một người (nhãn COCO lớp `person`) cao **dưới 32 px** trên ảnh gốc mà detector **không phát hiện** được. Một người được coi là đã phát hiện khi có dự đoán lớp person với điểm tin cậy **≥ 0,30** và **IoU ≥ 0,50** với khung nhãn. Việc ghép dùng cách tham lam theo điểm, mỗi dự đoán chỉ ghép một nhãn, giống cách chấm của PASCAL/COCO.

**Giả thuyết.** Khi detector "thấy" một người nhỏ nhưng chưa đủ tự tin, nó thường để lại khung có điểm thấp (dưới ngưỡng 0,30). Vì vậy, ảnh có nhiều khung người nhỏ điểm thấp sẽ có khả năng chứa người nhỏ bị bỏ sót cao hơn ảnh chọn ngẫu nhiên. Cách này không cần nhãn, nên dùng được trên kho chưa gán nhãn.

**Tài liệu đã đọc**
- Lin và cộng sự, *Microsoft COCO: Common Objects in Context*, ECCV 2014. Bộ đánh giá COCO coi vật thể nhỏ là có diện tích dưới 32² px. Nhóm dùng chiều cao dưới 32 px, vì người là vật thể đứng và chiều cao phản ánh khoảng cách tốt hơn.
- Ge và cộng sự, *YOLOX: Exceeding YOLO Series in 2021*, arXiv:2107.08430. Đây là detector nhóm dùng; điểm của nó là tích của objectness và xác suất lớp.
- Settles, *Active Learning Literature Survey*, 2009. Chọn mẫu theo độ không chắc chắn (uncertainty sampling) là ý tưởng gốc của cách đề xuất. Ở đây nhóm thu hẹp vào khung **nhỏ** để nhắm đúng loại lỗi.

**Lý do chọn phương pháp.** So với tìm theo embedding hay bất đồng giữa hai mô hình, cách này chỉ cần một detector chạy trên CPU, giải thích được từng ảnh (đếm khung vàng trong hình minh họa) và chạy xong trong 30 giây.

## Dữ liệu và quyền sử dụng

**Dữ liệu.** COCO128 của Ultralytics, bản `v0.0.0`: 128 ảnh đầu của COCO train2017 kèm nhãn dạng YOLO (sha256 tệp zip: `61e5e302…aeb8e`). Nhóm chọn bộ này vì nhẹ (7 MB), có nhãn người, và có nhiều cảnh ngoài trời với người ở xa.

**Chia tập.** Mỗi ảnh COCO là một ảnh Flickr riêng, nên nhóm coi mỗi ảnh là một cảnh (`group_id = coco-<id>`). Chia tất định: `sha1(image_id) % 4 == 0` vào `dev` (44 ảnh), còn lại vào `pool` (84 ảnh).
- `dev` chỉ dùng để kiểm tra detector và chọn tham số cho cách đề xuất. Trên `dev`, detector phát hiện được 29/30 người lớn (cao ≥ 96 px), tức 96,7%. `dev` có 7/44 ảnh chứa lỗi mục tiêu.
- `pool` là kho ứng viên. Cả hai cách chỉ chọn từ đây. Nhãn của `pool` chỉ được mở sau khi danh sách đã khóa.

**Quyền**

| Thành phần | Giấy phép / điều khoản | Ghi chú |
| --- | --- | --- |
| Nhãn COCO | CC BY 4.0 | Ghi nguồn COCO Consortium |
| Ảnh COCO | Flickr Terms of Use, mỗi ảnh có giấy phép Creative Commons riêng | COCO không sở hữu bản quyền ảnh |
| Gói COCO128 | GPL-3.0 (tệp `LICENSE` trong gói) | Áp dụng cho phần đóng gói của Ultralytics |
| Mô hình YOLOX-S | Apache-2.0 (repo Megvii-BaseDetection/YOLOX) | Bản ONNX `0.1.1rc0`, sha256 `c5c2d13e…98063` |

`rights_status=allowed` cho mục đích học tập phi thương mại. `share_allowed=review` cho mọi ảnh, vì nhóm chưa tra giấy phép riêng của từng ảnh Flickr. Một số giấy phép CC không cho phép tạo tác phẩm phái sinh, mà ảnh vẽ khung có thể bị coi là phái sinh. Vì vậy, các ảnh trong `evidence/figures/` chỉ dùng để giảng viên chấm bài, không phát tán thêm. Repo **không** chứa ảnh gốc hay mô hình: `run_all.sh` tự tải về và kiểm sha256.

**Giới hạn của dữ liệu**
- COCO128 lấy từ **tập huấn luyện** của COCO, và YOLOX-S cũng được huấn luyện trên tập này. Do đó detector bỏ sót ít hơn so với ảnh mới, và kết quả có thể khác khi chạy trên `val2017` hoặc dữ liệu dự án.
- Kho nhỏ: `pool` chỉ có **9** ảnh chứa lỗi mục tiêu, nên số trúng tối đa với K = 12 là 9.
- Việc xác minh dựa vào nhãn COCO. Nếu COCO thiếu nhãn người ở xa, ca đó sẽ không được đếm.

## Cài đặt và chạy lại

Môi trường đã chạy: Python 3.13, numpy 2.5.3, opencv 5.0.0, onnxruntime 1.29.0, chỉ dùng CPU (2 nhân).

```bash
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` làm 5 bước theo thứ tự:

| Bước | Lệnh | Đọc nhãn? |
| --- | --- | --- |
| 1 | `src/detect.py`: chạy YOLOX-S (đầu vào 640, NMS 0,45), lưu mọi khung person có điểm ≥ 0,01 vào `outputs/predictions.csv` | Không |
| 2 | `src/select_images.py`: chọn 12 ảnh cho mỗi cách, ghi `outputs/selection_locked.csv` và mã sha256 | Không |
| 3 | `src/verify.py`: kiểm sha256, sau đó mới mở nhãn, ghi `evidence/selected.csv` và `outputs/results.json` | Có |
| 4 | `src/make_figures.py`: vẽ ảnh minh họa | Có |
| 5 | `src/make_manifest.py`: ghi `data_manifest.csv` | Không |

Nhóm đã chạy lại toàn bộ trong một thư mục sạch. Các tệp `predictions.csv`, `selection_locked.csv`, `results.json` và `selected.csv` giống hệt nhau từng byte.

**Bước chạy lại khi demo.** Sửa một dòng trong `outputs/selection_locked.csv`, rồi chạy `python src/verify.py --images data/coco128/images/train2017 --labels data/coco128/labels/train2017`. Chương trình sẽ dừng với lỗi "Danh sách đã bị sửa sau khi khóa!". Điều này cho thấy danh sách không thể chỉnh sau khi đã thấy nhãn.

## Đối chứng và kết quả

**Điều kiện so sánh.** Cùng kho (`pool`, 84 ảnh), cùng K = 12, cùng quy tắc xác minh, cùng detector.
- **Đối chứng:** `random.Random(16).sample(pool, 12)`.
- **Cách đề xuất:** điểm của mỗi ảnh là số khung person có chiều cao dưới 48 px và điểm tin cậy trong khoảng [0,05; 0,30). Hòa điểm thì xếp theo tổng điểm tin cậy, rồi theo mã ảnh. Lấy 12 ảnh điểm cao nhất.

**Chọn tham số trên `dev`.** Nhóm thử chiều cao 32/48/64 px và ngưỡng dưới 0,02/0,05/0,10. Trong 10 ảnh đầu, mọi cấu hình dùng khung điểm thấp đều trúng 5–6/7 ảnh lỗi. Cách chỉ đếm khung nhỏ điểm cao chỉ trúng 4–5/7. Ngưỡng 32 px nhỉnh hơn một chút trong 7 ảnh đầu (6 so với 5), nhưng nhóm chọn 48 px để tránh chỉnh quá khớp với `dev`. Khung dự đoán và khung nhãn cũng có thể lệch nhau vài pixel về chiều cao.

**Kết quả trên `pool`** (đơn vị đếm: ảnh)

| Cách | Ảnh có lỗi / K | Tỉ lệ | Người nhỏ bị bỏ sót trong các ảnh đã chọn |
| --- | --- | --- | --- |
| Đối chứng (ngẫu nhiên, seed 16) | 0/12 | 0% | 0 |
| Cách đề xuất | **8/12** | **66,7%** | **28** |
| Chênh lệch | | **+66,7 điểm phần trăm** | |

Toàn `pool` có 9/84 ảnh chứa lỗi (10,7%). Cách đề xuất tìm được 8/9 ảnh này.

**Đối chứng có bị xui không?** Seed 16 cho 0/12. Nhóm chạy lại đối chứng với 10 000 seed: trung bình trúng 1,27/12, cao nhất 6/12, và **không seed nào** đạt 8/12. Vậy khoảng cách không phải do chọn seed.

**Bằng chứng**
- `evidence/selected.csv`: kết quả từng ảnh.
- `outputs/verification_details.csv`: số người, số người nhỏ và số người nhỏ bị bỏ sót trong từng ảnh.
- `outputs/results.json`: số liệu tổng hợp.

## Phân tích lỗi và bước tiếp theo

| Ảnh | Ca | Giải thích |
| --- | --- | --- |
| `figures/000000000149.jpg` | Đúng, hạng 2 | Bãi cỏ thả diều. 10/12 người nhỏ bị bỏ sót (khung đỏ), và rất nhiều khung vàng điểm thấp nằm đúng chỗ họ đứng. |
| `figures/000000000641.jpg` | Đúng, hạng 4 | Cả 8/8 người nhỏ đều bị bỏ sót. |
| `figures/000000000257.jpg` | **Sai**, hạng 3 | Có 15 khung vàng nhưng không người nào dưới 32 px. Phần lớn khung vàng chồng lên đám đông người cỡ vừa (đã có nhãn, phần lớn đã được phát hiện), tức là khung trùng hoặc khung một phần cơ thể. |
| `figures/000000000094.jpg` | **Sai**, hạng 11 | Ảnh phố không có người. Khung vàng nằm trên một thùng màu vàng, tức detector nhầm vật khác thành người nhỏ. |
| `figures/000000000389.jpg` | **Bỏ lỡ**, hạng 14 | Có một người chỉ 8 × 10 px bị bỏ sót, nhưng chỉ có một khung vàng điểm 0,12, nên ảnh xếp hạng 14, ngay ngoài K = 12. |

Chú thích màu: đỏ là người nhỏ bị bỏ sót (nhãn), xanh dương là nhãn người khác, xanh lá là dự đoán có điểm ≥ 0,30, vàng là khung nhỏ điểm 0,05–0,30.

**Giới hạn của phương pháp**
- Chỉ đếm số khung, nên ảnh đông người cỡ vừa (ca 257) bị đẩy lên cao.
- Người cực nhỏ đôi khi không để lại khung nào, kể cả khung điểm thấp (ca 389). Cách này không thể tìm thấy những ca đó.

**Bước tiếp theo**
1. Bỏ các khung vàng trùng (IoU > 0,5) với khung xanh lá đã phát hiện, để sửa ca 257. Phải chỉnh và kiểm lại trên `dev`, không chỉnh trên `pool`.
2. Thêm một tín hiệu thứ hai: chạy detector trên ảnh phóng to hoặc cắt ô (tiling), rồi đếm khung nhỏ chỉ xuất hiện ở bản phóng to.
3. Chạy lại với ảnh mà detector chưa thấy khi huấn luyện (COCO `val2017` hoặc dữ liệu dự án), với kho lớn hơn và K lớn hơn.

## Demo và đóng góp

> Phân công dưới đây là bản đề xuất theo 4 vai trò của kế hoạch 120 phút. Nhóm sửa lại theo thực tế trước khi nộp.

| Thành viên | Vai trò | Việc |
| --- | --- | --- |
| Nguyễn Minh Triết | Triển khai | `detect.py`, `select_images.py`, `run_all.sh` |
| Đào Bình An | Nghiên cứu | Đọc tài liệu, định nghĩa lỗi mục tiêu, chọn tham số trên `dev` |
| Nguyễn Hồ Bắc | Dữ liệu | Tải dữ liệu, kiểm quyền, chia tập, `data_manifest.csv` |
| Phạm Đình Lực | Kiểm chứng | `verify.py`, đối chứng 10 000 seed, ảnh minh họa, phân tích lỗi |

**Kịch bản demo (khoảng 3 phút)**
1. Chạy `./run_all.sh` và cho thấy bước 1–2 không đọc nhãn.
2. Cho xem bảng kết quả: 0/12 so với 8/12.
3. Sửa danh sách đã khóa để thấy bước xác minh từ chối.
4. Giải thích ca sai 000000000094: detector nhầm thùng vàng thành người nhỏ có điểm thấp, nên cách đề xuất chọn nhầm ảnh không có người.
