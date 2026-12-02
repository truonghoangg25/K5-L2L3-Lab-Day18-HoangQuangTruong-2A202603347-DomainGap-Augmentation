# Báo cáo Day 18

Mã số: 2A202603347

Link fork GitHub: https://github.com/truonghoangg25/K5-L2L3-Lab-Day18-HoangQuangTruong-2A202603347-DomainGap-Augmentation

Nơi train và thiết bị (CPU/GPU): Ubuntu WSL, NVIDIA GeForce RTX 3050 Laptop GPU 4 GB, CUDA; Python 3.12.16, PyTorch 2.11.0+cu128, Ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

Bài thực hành phát hiện car và person bằng YOLO26n. Dữ liệu gồm 30 ảnh thật train, 24 ảnh thật test, 448 ảnh CARLA train và 24 ảnh CARLA test; kích thước gốc 480 × 300 pixel. Kết quả từ lệnh labels như sau:

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | Car | Person |
|---|---:|---:|---:|---:|---:|---:|
| test_real | 143 | 0 | 2 | 0 | 112 | 33 |
| real_train | 163 | 0 | 10 | 14 | 161 | 12 |

Audit cho thấy nhãn sơ bộ bỏ sót person ở r011.jpg và car ở r029.jpg. Tại r047.jpg, một box car được thêm và hai box lớn sát đáy ảnh được loại. Trường hợp cần cân nhắc là r058.jpg: một box person cũ được thay bằng hai box riêng biệt; việc phân biệt hai người và phạm vi nhìn thấy của từng người cần được kiểm tra kỹ. Một số box sát đáy ảnh còn cần xem xét tính nhất quán về ngữ nghĩa.

Hai XML có 330 box thô nhưng script chỉ sử dụng 318 box: 12 box diện tích dưới 144 pixel vuông bị loại, gồm 3 box test và 9 box train. Tập train thật có 161 car và 12 person, nên việc bổ sung người đi bộ từ synthetic là một hướng đáng thử. Minh chứng: results/test_labels.jpg và results/train_labels.jpg. Label hash thống nhất: 850ea0db6369.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 62.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 53.8 | 61.4 | 46.2 | 74.2 |
| synth_only | 34.7 | 37.6 | 31.8 | 97.3 |

Hai baseline dùng cùng trọng số pretrained YOLO26n, seed 0, ngân sách 400 iterations, imgsz 480 và freeze 10; không augmentation. Domain gap của synth_only là 97.3 - 34.7 = 62.6 điểm. Precision thật đạt 85.0 nhưng Recall chỉ 23.4, cho thấy nhiều đối tượng bị bỏ sót.

Ở r011.jpg, ground truth có person tại (222, 149, 231, 171) nhưng danh sách dự đoán synth_only không có person. Thu4 có dự đoán gần vị trí này với confidence 0.2132, vẫn thấp hơn ngưỡng 0.25 dùng để tính Precision/Recall. Ảnh batch thật thể hiện đường phố nhiều xe ở xa và bóng cây, còn nhiều ảnh CARLA có bố cục người đứng cạnh xe buýt với mật độ vật thể thấp hơn. Sự khác biệt về bố cục, kích thước vật thể và ánh sáng có thể góp phần gây domain gap. Minh chứng: results/synth_only_misses.jpg và results/thu4_batch.jpg.

## 3. Quá trình thử nghiệm

Tất cả lượt dùng Training Protocol 2, seed 0, iterations yêu cầu 400, imgsz 480, freeze 10, batch 8. Hai baseline, script lab.py, augment.py và nhãn simulator được giữ nguyên. Thu1–thu4 là chuỗi thử nghiệm; thu5–thu8 là các nhánh so sánh riêng với thu4.

### Thu1: phối trộn 200 ảnh synthetic

Giả thuyết là ảnh mô phỏng bổ sung đa dạng cho 30 ảnh thật. Thêm 200 ảnh synth, không augmentation, thu được AP50 thật 59.7 (+5.9 so với real_only). Tiếp theo giảm tỷ trọng synthetic để kiểm tra ảnh hưởng của tỷ lệ phối trộn.

### Thu2: giảm còn 100 ảnh synthetic

Giả thuyết giảm tỷ trọng synthetic giúp hạn chế phụ thuộc miền mô phỏng. Giữ 30 ảnh thật, giảm synth xuống 100, AP50 thật đạt 61.5 (+1.8 so với thu1). Giữ tỷ lệ này để thử augmentation.

### Thu3: lật ngang

Thêm fliplr=0.5 vào thu2 để tăng đa dạng hướng xuất hiện của vật thể. AP50 đạt 64.4 (+2.9), person tăng từ 56.4 lên 61.1. Giữ flip và thử Mosaic.

### Thu4: Mosaic

Thêm mosaic=0.5 vào thu3 với giả thuyết tăng đa dạng kích thước và vị trí vật thể. AP50 đạt 68.7 (+4.3), person tăng 9.4 điểm lên 70.5 nhưng car giảm 0.8 điểm. Trong results/thu4_batch.jpg, ô r046.jpg có cảnh đường thật ghép với vùng đường mô phỏng; các box lớp 1 (car) vẫn nằm quanh xe nhỏ. Ô Mosaic phía trên trái có cả box lớp 0 (person) và lớp 1, với đường ghép rõ và vật thể bị cắt. Đây là minh chứng trực quan cho biến đổi, đồng thời cho thấy biên ghép có thể thiếu tự nhiên. Chọn thu4 làm tham chiếu cho các nhánh tiếp theo.

### Thu5: tăng repeat ảnh thật

Tăng real từ 1 lên 2 để tăng tỷ trọng miền thật: 60 lượt ảnh từ 30 ảnh thật duy nhất và 100 synth. AP50 đạt 67.2 (-1.5 so với thu4), car tăng lên 68.3 nhưng person giảm còn 66.0. Không giữ repeat=2 trong cấu hình cuối.

### Thu6: lọc synthetic ban ngày

Đặt night=0, chọn 100 ảnh để thử giảm khác biệt chiếu sáng. AP50 đạt 60.3 (-8.4 so với thu4). Tập lọc đồng thời không còn ảnh sương mù, nên không thể quy mức giảm chỉ cho yếu tố ngày đêm. Không giữ bộ lọc này.

### Thu7: lọc ảnh có cả car và person

Đặt min_car=1 và min_person=1, chọn 100 ảnh với giả thuyết tăng mật độ vật thể. AP50 đạt 60.8 (-7.9 so với thu4). Số car synthetic tăng từ 62 lên 117 nhưng person giảm từ 104 xuống 103; AP50 person giảm còn 54.1. Không giữ bộ lọc này.

### Thu8: HSV

Thêm hsv_h=0.015, hsv_s=0.4, hsv_v=0.3 vào thu4 để tăng đa dạng màu và độ sáng. AP50 đạt 67.7 (-1.0 so với thu4); car và person đều 67.7. Không giữ HSV vì chưa chứng minh cải thiện AP50 chung. Dừng thử nghiệm và chọn thu4.

### Thống kê lựa chọn synthetic

Toàn bộ 448 ảnh synthetic có 276 car, 459 person theo metadata; 224 ảnh ngày, 224 ảnh đêm, 224 ảnh mưa và 112 ảnh sương mù. Công cụ chính thức chọn ảnh theo cấu hình và seed cố định.

| Thử nghiệm | Synth | Ngày | Đêm | Mưa | Sương mù | Car | Person |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| thu4, thu5, thu8 | 100 | 46 | 54 | 46 | 29 | 62 | 104 |
| thu6 | 100 | 100 | 0 | 44 | 0 | 61 | 104 |
| thu7 | 100 | 52 | 48 | 45 | 26 | 117 | 103 |

Kết quả ủng hộ việc giữ đa dạng điều kiện và tỷ lệ phối trộn phù hợp hơn là chỉ tăng số ảnh hoặc mật độ car. Các kết quả chỉ mang tính thực nghiệm trên một seed; chưa đủ để kết luận nhân quả. Các ảnh batch và misses được lưu trong results. Không sử dụng test_real làm dữ liệu train hoặc nguồn tham chiếu augmentation.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 53.8 | 61.4 | 46.2 | 53.8 | 75.0 | 74.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.7 | 37.6 | 31.8 | 23.4 | 85.0 | 97.3 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 68.7 | 66.9 | 70.5 | 56.6 | 75.9 | 100.0 |
| thu8 | 30+100+0 | 400 | 480 | 10 | 67.7 | 67.7 | 67.7 | 55.9 | 77.9 | 100.0 |
| thu5 | 60+100+0 | 400 | 480 | 10 | 67.2 | 68.3 | 66.0 | 57.2 | 76.1 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 64.4 | 67.7 | 61.1 | 55.2 | 80.8 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 61.5 | 66.5 | 56.4 | 54.5 | 76.0 | 100.0 |
| thu7 | 30+100+0 | 400 | 480 | 10 | 60.8 | 67.6 | 54.1 | 50.3 | 73.7 | 99.8 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 60.3 | 66.6 | 54.1 | 51.0 | 79.6 | 99.2 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 59.7 | 64.5 | 54.9 | 51.7 | 70.8 | 99.8 |

Chọn thu4: 30 ảnh thật, 100 synthetic, fliplr=0.5, mosaic=0.5, không offline augmentation, seed 0, imgsz 480, freeze 10 và 24 epoch. AP50 thật đạt 68.7, cao nhất trong 10 lượt; tăng 14.9 điểm so với real_only (53.8), tương đương 27.7% tương đối. Car tăng 5.5 điểm và person tăng 24.3 điểm. Recall tăng từ 53.8 lên 56.6, Precision từ 75.0 lên 75.9. Khoảng cách AP50 giữa hai miền của thu4 là 31.3 điểm, so với 62.6 của synth_only. AP50 synth bằng 100.0 không đồng nghĩa với nhận diện hoàn hảo ở mọi ngưỡng hoặc mọi môi trường.

Tổng thời gian train ghi trong các JSON là 654 giây. Các lượt dùng cùng label hash và protocol 2. Kết quả cho thấy phối trộn dữ liệu thật với synthetic và augmentation phù hợp có thể cải thiện hiệu quả phát hiện, đặc biệt lớp person; thêm biến đổi hoặc lọc mạnh hơn không nhất thiết tốt hơn.

Giới hạn chính là chọn cấu hình tốt nhất trên cùng 24 ảnh test_real, có thể gây thiên lệch lựa chọn. Chưa có đánh giá nhiều seed hay tập thật độc lập. Tập train nhỏ, mất cân bằng lớp và nhãn còn có thể thiếu nhất quán. Cần kiểm tra các nhãn nghi vấn, thử nhiều seed và đánh giá bằng tập độc lập trong nghiên cứu tiếp theo. Mức tăng 14.9 điểm chỉ xác nhận trên tập công khai, chưa có kết quả trên tập chấm riêng của Coach.

Báo cáo sử dụng AI hỗ trợ tổng hợp số liệu và trình bày từ kết quả thực nghiệm; các nhận xét về quyết định rà nhãn cần được người thực hiện xác nhận trước khi nộp.
