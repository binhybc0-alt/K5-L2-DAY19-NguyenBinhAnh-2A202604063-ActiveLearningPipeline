# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (huấn luyện 50 epochs, `imgsz=640`, `batch=8`, đóng băng backbone `freeze=23`, tối ưu hóa `AdamW`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh với tổng cộng 92 box (`car`: 76, `truck`: 9, `pedestrian`: 7).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng chiến lược lấy mẫu phân tầng cố định (`al.py init --seed 42`) để chọn 20 ảnh trải đều qua các đoạn ghi. Cách chọn này giúp dữ liệu khởi tạo bao quát đa dạng bối cảnh đường sá, ánh sáng và mật độ phương tiện, tránh tình trạng dồn mẫu vào một đoạn video ngắn gây quá khớp (overfitting) ngay từ đầu.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Loại bỏ hoàn toàn xe buýt, xe shuttle cỡ lớn và phần rơ-moóc/khung lưới kéo phía sau xe khác (ví dụ trường hợp rơ-moóc khung lưới ở `round1`).
  - Chỉ vẽ khung bao phần nhìn thấy được khi vật thể bị che khuất một phần; bỏ qua các vật thể bị che gần hết hoặc có chiều cao khung nhỏ hơn `16 px`.
  - Phân định nhất quán giữa `car` và `truck`: xe bán tải (pickup) thùng thấp và xe van có cửa kính hông xếp vào `car`; xe tải thùng kín và xe tải hạng trung/nặng xếp vào `truck`.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.608 | 0.684 | 0.728 | 0.705 | 0.781 | 0.189 | 0.855 |
| round0 | 20 | 0.620 | 0.756 | 0.739 | 0.747 | 0.802 | 0.289 | 0.768 |
| round1 | 35 | 0.689 | 0.826 | 0.772 | 0.798 | 0.870 | 0.403 | 0.794 |
| round2 | 50 | 0.721 | 0.793 | 0.793 | 0.793 | 0.868 | 0.423 | 0.872 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 37 / 15 / 1 / 16 / 8 | `d19_086.jpg` (độ bất định `0.9507`), `d19_250.jpg` (`0.9132`): khung cảnh nhiều phương tiện nối đuôi và che khuất một phần; model sau vòng 0 chưa tự tin ranh giới box và dễ nhầm xe bán tải/xe lớn với `truck`. |
| round2 | 15 / 15 | 22 / 9 / 0 / 14 / 5 | `d19_263.jpg` (`0.7217`), `d19_012.jpg` (`0.7112`): chứa nhiều phương tiện ở khoảng cách xa sát ngưỡng kích thước `16 px` và các xe bị che khuất bởi vật cản ven đường khiến điểm tin cậy phân tán. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau 2 vòng Active Learning (50 ảnh huấn luyện), `mAP50` tăng từ `0.608` lên `0.721` (+0.113), `F1` tăng từ `0.705` lên `0.793`. Cả 3 lớp đều cải thiện rõ rệt so với baseline: `car` tăng từ `0.781` lên `0.868`, `truck` tăng từ `0.189` lên `0.423`, và `pedestrian` tăng từ `0.855` lên `0.872`.
- **Lớp cải thiện nhiều nhất và kém nhất:**
  - *Cải thiện nhiều nhất:* `truck` tăng tới `+0.234` AP50 (gấp 2,24 lần baseline; Precision tăng từ `0.200` lên `0.429`, giảm FP từ 12 xuống 4) do mô hình loại bỏ được thói quen nhận nhầm xe buýt/rơ-moóc từ trọng số COCO gốc và học được đặc trưng xe tải thực tế qua các mẫu khó ở vòng 1 và vòng 2.
  - *Kém nhất:* Vẫn là `truck` (`AP50 = 0.423`, `Recall = 0.333`, chỉ bắt đúng 3/9 box test) vì số lượng mẫu `truck` trong dữ liệu huấn luyện rất ít (4 box ở vòng 0, 4 box ở vòng 1) trong khi kiểu dáng xe tải đa dạng và dễ nhầm với `car` cỡ lớn.
- **Lỗi theo ID ảnh:**
  - *Ví dụ nhận nhầm (FP):* Ảnh `d19_024.jpg` — tại cùng một vị trí xe `(x1≈116–119, y1≈123–147, x2≈144–164, y2≈164–169)`, model dự đoán chồng chéo 3 box (`truck` độ tin cậy `0.7402`, `car` `0.4391`, và `truck` `0.4246`). Giả thuyết: phương tiện ở khoảng cách trung bình bị che khuất một phần tạo ra đặc trưng trung gian giữa `car` và `truck`, khiến bước hậu xử lý không triệt tiêu hết các box trùng khác lớp.
  - *Ví dụ bỏ sót (FN):* Tập test vòng 2 còn `FN = 19` (11 `car`, 6 `truck`, 2 `pedestrian`), tiêu biểu như các xe ở xa trong ảnh `d19_042.jpg` và `d19_070.jpg` (model chỉ phát hiện các xe lớn ở tiền cảnh với độ tin cậy `0.68–0.86` và bỏ sót các xe nhỏ ở hậu cảnh). Giả thuyết: khi thu phóng về `imgsz=640`, các đối tượng sát ngưỡng `16 px` bị mất chi tiết biên nên xác suất dự đoán rơi xuống dưới ngưỡng phát hiện.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ảnh vòng 0 được lấy mẫu ngẫu nhiên phân tầng nên có nhiều khung hình thoáng, mật độ phương tiện thấp (trung bình ~1,95 box/ảnh: 39 box trên 20 ảnh).
  - Ngược lại, ảnh model chọn theo độ bất định ở vòng 1 và vòng 2 tập trung vào các cảnh giao thông dày đặc, nhiều che khuất và nhiều đối tượng nhỏ (vòng 1 có tới 69 box trên 15 ảnh, trung bình ~4,6 box/ảnh) — đánh trúng các vùng dữ liệu khó mà mô hình đang yếu nhất.

## 5. Giới hạn

- **Giới hạn từ bộ test 30 ảnh:** Kích thước tập test nhỏ, đặc biệt lớp `truck` chỉ có 9 box và `pedestrian` chỉ có 7 box, nên chỉ một vài dự đoán đúng/sai cũng làm AP50 và Recall biến động mạnh (mỗi box `truck` chiếm tới ~11,1% Recall). Bên cạnh đó, 3 đoạn ghi chưa bao quát các điều kiện thời tiết xấu, ban đêm hoặc góc máy khác nên kết quả `0.721` chủ yếu phản ánh mức độ thích nghi trên miền dữ liệu hiện tại.
- **Điểm dừng và hướng mở rộng nếu có thêm 2 giờ:** Tôi dừng ở **vòng 2** (50 ảnh train) vì `mAP50` đã cải thiện rõ rệt (+11,3% so với baseline), các chỉ số Precision/Recall đạt trạng thái cân bằng (`0.793`) và đáp ứng đầy đủ mục tiêu bài thực hành. Nếu có thêm 2 giờ, tôi sẽ chạy tiếp **vòng 3** ưu tiên chọn thêm mẫu chứa `truck` và `pedestrian` để khắc phục mất cân bằng lớp, rà soát lại các lỗi chồng box trên `results/round2/preview.jpg`, đồng thời thử nghiệm mở đóng băng một phần các tầng cuối của backbone để tăng khả năng phân biệt đặc trưng xe tải.