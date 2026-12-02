# Báo cáo Day 18

Mã số: 2A202603065
Link fork GitHub: https://github.com/dieu-cay-15/K5-L2L3-Lab-Day18-DANGHOANGGIA-2A202603065-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab · GPU Tesla T4 (device 0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả từ lệnh `python scripts/lab.py labels` trên hai tập ảnh thật sau khi rà thủ công toàn bộ khung hình:

- `test_real` (24 ảnh): `104 car`, `25 person` · so với nhãn gán sẵn của YOLO26x: **giữ nguyên 111, chỉnh 9, thêm 9, xóa 23** (tệp [results/test_labels.xml](results/test_labels.xml) và ảnh kiểm tra [results/test_labels.jpg](results/test_labels.jpg)).
- `real_train` (30 ảnh): `138 car`, `15 person` · so với nhãn gán sẵn của YOLO26x: **giữ nguyên 144, chỉnh 1, thêm 8, xóa 32** (tệp [results/train_labels.xml](results/train_labels.xml) và ảnh kiểm tra [results/train_labels.jpg](results/train_labels.jpg)).

Tập `real_train` bị mất cân bằng lớp nghiêm trọng (`138 car` so với chỉ `15 person`, tỉ lệ hơn 9:1), trong khi `test_real` có mật độ người đi bộ cao hơn (`25 person`). Khi rà nhãn gán sẵn của YOLO26x, có ba lỗi lặp lại rõ nhất:

1. **Gán nhầm phần mui/phản chiếu kính của xe gắn camera**: Ở mép dưới khung hình (`y ≈ 268–300`), model gán sẵn thường vẽ 1–2 box `car` giả lên phần nắp capo phản chiếu của chính xe quay phim (xảy ra trên hàng loạt ảnh như `r045.jpg`, `r047.jpg`, `r058.jpg`, `r061.jpg` ở `real_train`, và `r019.jpg`, `r030.jpg` ở `test_real`), nên phải xóa tổng cộng hơn 30 box sai loại này.
2. **Bỏ sót người đi bộ nhỏ dưới bóng cây hoặc khuất một phần**: Ví dụ ở `r058.jpg` (`real_train`), model gán sẵn bỏ sót 4 `person` đứng trên vỉa hè bên phải dưới tán cây, hay ở `r015.jpg` (`test_real`) bỏ sót 2 `person` nhỏ đi bộ ở lề trái.
3. **Gán nhầm người đang đi xe đạp vào lớp `person`**: Trên các ảnh như `r012.jpg`, `r014.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg` (`test_real`), YOLO26x gán `person` cho người đang chạy xe đạp trên làn đường, buộc phải xóa theo quy tắc chỉ giữ người đi bộ hoặc đứng.

**Trường hợp khó quyết định**: Ở các ảnh `r029.jpg` (`test_real`) hoặc `r034.jpg` và `r028.jpg`, nhiều xe đỗ nối đuôi xa hoặc bị tán cây/xe trước che phần lớn thân xe, cùng với người đi xe ở rìa đường nhìn từ phía sau khiến ranh giới giữa "đang đi xe" hay "đứng sát vỉa hè", cũng như ngưỡng kích thước tối thiểu `12×12` pixel, rất sát nhau. Cần phóng to kiểm tra tư thế chân/bánh xe và chỉ giữ box ôm sát phần nhìn thấy rõ ràng, còn các cụm chấm mờ dưới `12×12` pixel thì loại bỏ để tránh nhiễu nhãn.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.3 | 65.8 | 32.8 | 83.3 |
| synth_only | 30.4 | 40.6 | 20.1 | 95.5 |

Mô hình `synth_only` (chỉ học trên 448 ảnh CARLA) đạt **95.5** AP50 trên tập kiểm tra mô phỏng `test_synth` nhưng tụt xuống chỉ còn **30.4** AP50 trên 24 ảnh thật `test_real` (chênh lệch **65.1 điểm AP50**), với Recall trên ảnh thật chỉ đạt **25.6%** (`tp = 33/129`). Ngược lại, `real_only` chỉ học trên 30 ảnh thật đạt **49.3** AP50 trên ảnh thật (`car 65.8`, `person 32.8`).

Quan sát [results/synth_only_misses.jpg](results/synth_only_misses.jpg) cho thấy `synth_only` bỏ sót nặng nhất trên ảnh `r028.jpg` (bỏ sót toàn bộ **15/15** vật thể gồm 11 `car` và 4 `person`, kể cả chiếc SUV trắng cỡ lớn ở góc phải và hàng xe đỗ dưới bóng râm cây tối), ảnh `r015.jpg` (sót **11/12** vật thể dọc vỉa hè và sát mép phải), ảnh `r020.jpg` (sót **10/13** ô tô ở xa), và ảnh `r011.jpg` (sót **9/10** vật thể, trong đó có cả xe tải thùng lớn có chữ trên đường). Trong khi đó, [results/real_only_misses.jpg](results/real_only_misses.jpg) lại bỏ sót 2 người đi bộ cỡ rất lớn ngay trước đầu xe ở `r024.jpg` vì toàn bộ 15 nhãn `person` trong `real_train` đều là người đứng xa có kích thước nhỏ (`18–46` px chiều cao).

**Khác biệt chính giữa ảnh thật và ảnh mô phỏng CARLA**: (1) **Ánh sáng và độ tương phản** — toàn bộ ảnh thật đều chụp ban ngày có dải sáng và độ tương phản cao (độ lệch chuẩn kênh màu ~65–81, ánh sáng ngả xanh tự nhiên của bầu trời), trong khi 224/448 ảnh `synth` là ban đêm và nhiều ảnh có mưa/sương mù (độ lệch chuẩn chỉ ~26–35, bề mặt đường ướt phản chiếu giả và độ tương phản phẳng); (2) **Phân bố kích thước và kết cấu vật thể** — người đi bộ trong `synth` có chiều cao trung vị tới ~70 px (lớn gấp ~2.6 lần ảnh thật), còn xe thật đa dạng kiểu dáng (xe tải thùng, SUV khuất bóng, biển số làm mờ) khác xa bề mặt mượt đồng nhất của mô hình 3D trong CARLA.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Toàn bộ các thử nghiệm đều giữ nguyên quy trình chuẩn (`TRAIN_PROTOCOL = 2`, `seed = 0`, `scripts/augment.py` không sửa đổi) và tuân thủ nguyên tắc mỗi lượt chỉ thay đổi một yếu tố chính trước khi kết hợp:

### Nhóm 1: Chọn lọc và cân bằng dữ liệu trộn (`thu1`, `thu2_mix100`, `thu3_day_clean`, `thu4_real3`)
- **`thu1`** (`30+200+0`, 400 bước): *Giả thuyết*: thêm 200 ảnh synth ngẫu nhiên sẽ bổ sung dữ liệu người và xe. *Kết quả*: AP50 thật tăng nhẹ từ `49.3 → 51.0` nhờ `car` tăng `65.8 → 72.8` (bắt được `r024.jpg`), nhưng `person` lại giảm `32.8 → 29.2` do 200 ảnh synth (nhiều ảnh đêm/mưa, người lớn hơn) áp đảo 30 ảnh thật. *Quyết định*: giảm lượng ảnh synth xuống 100 ở lượt sau.
- **`thu2_mix100`** (`30+100+0`, 400 bước): *Thay đổi*: giảm `synth.count` từ `200 → 100`. *Kết quả*: AP50 lên `52.0`, `person` hồi phục về `32.8`, `car` đạt `71.2`. *Quyết định*: thay vì trộn ngẫu nhiên cả ảnh đêm/mưa và ảnh lỗi box, lọc chọn miền gần ảnh thật hơn.
- **Lọc dữ liệu mô phỏng (`experiments/synth_exclude.txt`)**: Rà nhãn và thống kê `data/labels/synth/` cho thấy có **27 ảnh mô phỏng chứa box lỗi** (gồm 3 ảnh `mix-s-04-0023`, `train-s-03-0054`, `val-s-01-0001` gán mui/kính xe gắn camera ở đáy khung rộng 400–480 px thành `car`, và 24 ảnh có box `car` dạng dải mảnh cao ≤ 10 px lộ bánh xe dưới gầm xe buýt như `train-s-03-0009`, `train-s-03-0011`). Đã đưa toàn bộ 27 ảnh này vào [experiments/synth_exclude.txt](experiments/synth_exclude.txt) và kết hợp bộ lọc `night=0, rain=0, fog=0` (giữ lại **102 ảnh** ban ngày quang đãng sạch, rút ra **90 ảnh** mỗi lượt).
- **`thu3_day_clean`** (`30+90+0`, 400 bước): *Thay đổi*: dùng 90 ảnh synth ban ngày sạch đã lọc ở trên. *Kết quả*: đạt `51.4` AP50 (`car 70.9`, `person 31.8`) — ít hơn chỉ 10 ảnh so với `thu2_mix100` nhưng không tạo lợi thế ngay khi `real` vẫn chỉ bằng `1` (ảnh thật chỉ chiếm 1/4 số mẫu mỗi epoch). *Quyết định*: tăng lặp ảnh thật để cân bằng tỷ lệ thật/mô phỏng.
- **`thu4_real3`** (`90+90+0`, 400 bước): *Thay đổi*: tăng `real` từ `1 → 3` (tạo tỷ lệ 1:1 giữa 90 lượt ảnh thật và 90 ảnh synth sạch). *Kết quả*: AP50 lên `52.0`, đáng chú ý `person` tăng lên **`34.4`** (vượt mốc `real_only`). *Quyết định*: chốt nền trộn `real=3, synth=90` (ngày sạch) cho toàn bộ các lượt augmentation tiếp theo.

### Nhóm 2: Augmentation đơn giản riêng (`thu5_fliplr`, `thu6_simple`)
- **`thu5_fliplr`** (`90+90+0`, 400 bước): *Giả thuyết & Thay đổi*: từ `thu4_real3`, chỉ bật lật ngang `fliplr=0.5` để tăng gấp đôi hướng xuất hiện của xe và người. *Kết quả*: AP50 tăng `52.0 → 52.8`, riêng `person` tăng `+2.2` (`34.4 → 36.6`), Recall đạt `58.9%`. *Quyết định*: giữ `fliplr=0.5` và mở rộng thêm biến đổi màu sắc + hình học nhẹ.
- **`thu6_simple`** (`90+90+0`, 400 bước): *Giả thuyết & Thay đổi*: bổ sung `hsv_h=0.015, hsv_s=0.4, hsv_v=0.4, scale=0.3, translate=0.1` nhằm thu hẹp chênh lệch độ sáng/tương phản và tỉ lệ kích thước nhỏ. *Kết quả*: tạo bước nhảy lớn **`+6.7` điểm AP50** lên **`59.5`** (`car 72.7`, `person 46.3`). Soát [results/thu6_simple_batch.jpg](results/thu6_simple_batch.jpg) xác nhận các ảnh thật (`r060`, `r063`, `r069`, `r077`) và ảnh synth sau thu phóng/đổi sáng vẫn giữ nguyên hình dạng vật thể rõ nét và box ôm sát đúng người/xe, không bị cắt mất nhãn nhỏ. *Quyết định*: dùng `thu6_simple` làm nền thử các kỹ thuật augmentation nâng cao.

### Nhóm 3: Augmentation nâng cao (`thu7_paste`, `thu8_fda`, `thu9_mosaic`, `thu12_hist`)
- **`thu7_paste`** (`90+90+60`, 400 bước): *Giả thuyết & Thay đổi*: dùng `offline` (`copies=2, apply_to="real", paste_person=3, paste_car=1`) để dán thêm người và xe từ `data/objects` lên nền ảnh thật, bù trực tiếp tình trạng thiếu hụt mẫu `person` trên `real_train`. *Kết quả*: AP50 tăng lên **`61.7`** (`car 73.9`, `person` vọt lên **`49.4`**). Kiểm tra [results/thu7_paste_augmented.jpg](results/thu7_paste_augmented.jpg) và [results/thu7_paste_batch.jpg](results/thu7_paste_batch.jpg) cho thấy người và xe dán đặt đúng mặt đường theo phối cảnh đường chân trời, viền ghép mềm tự nhiên và box nhãn khớp hoàn toàn với vật thể mới dán. *Quyết định*: chọn nhánh copy-paste làm hướng chính để tinh chỉnh tiếp.
- **`thu8_fda`** (`90+90+90`, 400 bước): *Giả thuyết & Thay đổi*: thử đổi phong cách bằng Fourier Domain Adaptation (`offline` `copies=1, apply_to="synth", style="fda"`) trên `thu6_simple`. *Kết quả*: `car` tăng lên `76.2` và Recall đạt `65.1%`, nhưng AP50 chung giảm xuống `57.5` (`person` tụt còn `38.8`, Precision tụt về `71.2%`). Soát [results/thu8_fda_augmented.jpg](results/thu8_fda_augmented.jpg) phát hiện FDA trao đổi biên độ tần số thấp từ bầu trời sáng gắt sang nền xám CARLA gây **quầng sáng cầu vồng và vệt lóa lớn** trên mặt đường/bầu trời, làm nhiễu biên người đi bộ nhỏ.
- **`thu12_hist`** (`90+90+90`, 400 bước): *Giả thuyết & Thay đổi*: thay `style="fda"` bằng `style="hist"` (histogram matching theo từng kênh trên `synth`). *Kết quả*: AP50 phục hồi lên `59.1` (`car 75.4`, `person 42.7`), cao hơn `thu8_fda` (+1.6 điểm). Soát [results/thu12_hist_augmented.jpg](results/thu12_hist_augmented.jpg) thấy nền đường CARLA trở nên đậm màu, bầu trời xanh và độ tương phản khớp ảnh thật tự nhiên hơn hẳn FDA, không bị quầng cầu vồng.
- **`thu9_mosaic`** (`90+90+0`, 400 bước): *Giả thuyết & Thay đổi*: từ `thu6_simple`, bật `mosaic=0.8, mixup=0.1` để ghép 4 ảnh thu nhỏ kích thước vật thể synth. *Kết quả*: đạt Precision cao nhất nhóm đầu (`81.1%`, `car 75.2`), nhưng AP50 chung tụt xuống `54.0` (`person` giảm mạnh `46.3 → 32.9`). Kiểm tra [results/thu9_mosaic_batch.jpg](results/thu9_mosaic_batch.jpg) thấy `mixup` tạo hiệu ứng bóng ma chồng ảnh (ví dụ trên `r063.jpg` và `m087.jpg`) làm nhòe người đi bộ mảnh, khiến mô hình bỏ sót nhiều người nhỏ. *Quyết định*: loại bỏ `mosaic/mixup` và tập trung tối ưu trên nhánh `thu7_paste`.

### Nhóm 4: Tinh chỉnh hội tụ, độ phân giải và tham số train (`thu10_iter800`, `thu11_imgsz640`, `thu13_freeze0`, `thu14_paste_all`, `thu15_hist_all`, `thu16_iter1200`)
- **`thu10_iter800`** (`90+90+60`, 800 bước, `imgsz=480`): *Thay đổi*: tăng `iterations` `400 → 800` (từ 14 lên 27 epoch) để model học kỹ hơn tập 240 ảnh có vật thể dán. *Kết quả*: Recall tăng `57.4% → 65.9%`, `car` tăng lên `74.3`, nhưng ở độ phân giải thấp `480`, việc train lâu hơn lại làm `person` tụt về `36.6` (AP50 còn `55.5`) vì chi tiết người nhỏ bị mất khi thu nhỏ đầu vào. *Quyết định*: giữ `800` bước nhưng tăng độ phân giải đầu vào lên `imgsz=640`.
- **`thu11_imgsz640`** (`90+90+60`, 800 bước, `imgsz=640`, `freeze=10`): *Thay đổi*: tăng `imgsz` từ `480 → 640`. *Kết quả*: bứt phá lên **`68.4` AP50** (**`car = 84.1`**, **`person = 52.8`**, Recall `69.8%`, Precision `76.3%`). Soát [results/thu11_imgsz640_misses.jpg](results/thu11_imgsz640_misses.jpg) so với `thu7_paste_misses.jpg` cho thấy hầu hết xe cỡ trung bình, xe tải thùng `r011.jpg`, và đa số người đi bộ ở `r020.jpg`, `r026.jpg`, `r028.jpg` đều đã được nhận diện đúng (khung xanh), chỉ còn sót một số ô tô cực nhỏ ở rất xa. Ảnh [results/thu11_imgsz640_batch.jpg](results/thu11_imgsz640_batch.jpg) xác nhận ảnh đầu vào và box sạch, rõ nét.
- **`thu13_freeze0`** (`90+90+60`, 800 bước, `imgsz=640`, `freeze=0`): *Thay đổi*: mở khóa toàn bộ backbone (`freeze=0`). *Kết quả*: AP50 tụt mạnh `-6.5` điểm xuống `61.9` (`car 72.8`, `person 51.0`). Chứng tỏ với 30 ảnh thật ít ỏi, việc giữ `freeze=10` (đóng băng 10 tầng đầu đã học trên COCO) rất quan trọng để chống quá khớp.
- **`thu14_paste_all`** (`90+90+240`, 800 bước, `imgsz=640`): *Thay đổi*: đổi `offline.apply_to` từ `"real"` → `"all"` để dán thêm vật thể lên cả ảnh synth. *Kết quả*: đạt `68.0` AP50 (kỷ lục `car = 86.0`, Recall `74.4%`), nhưng `person` giảm nhẹ `52.8 → 50.0` và Precision còn `74.4%`. Kiểm tra [results/thu14_paste_all_augmented.jpg](results/thu14_paste_all_augmented.jpg) thấy việc dán thêm ô tô vào trước các xe buýt CARLA đôi khi làm mép xe dán đè sát bánh xe buýt, gây thêm dự đoán dư.
- **`thu15_hist_all`** (`90+90+240`, 800 bước, `imgsz=640`): *Thay đổi*: bật thêm `style="hist"` trên `thu14_paste_all`. *Kết quả*: AP50 giảm còn `65.9` (`person 47.3`, Precision `72.4%`). Ảnh [results/thu15_hist_all_augmented.jpg](results/thu15_hist_all_augmented.jpg) cho thấy khi áp dụng `hist` lên cả ảnh `real_train`, việc khớp histogram chéo giữa các khung hình thật trời xanh làm vùng bầu trời bị gãy dải màu (posterization).
- **`thu16_iter1200`** (`90+90+60`, 1200 bước, `imgsz=640`): *Thay đổi*: tăng `iterations` từ `800 → 1200` (40 epoch) trên `thu11_imgsz640`. *Kết quả*: AP50 giảm nhẹ về `66.6` (`car 80.5`, `person 52.7`), cho thấy quá 800 bước mô hình bắt đầu quá khớp nhẹ lên tập lặp lại.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

Bảng tổng hợp toàn bộ các lượt chạy từ `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.3 | 65.8 | 32.8 | 58.1 | 75.0 | 83.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.4 | 40.6 | 20.1 | 25.6 | 78.6 | 95.5 |
| thu11_imgsz640 | 90+90+60 | 800 | 640 | 10 | 68.4 | 84.1 | 52.8 | 69.8 | 76.3 | 99.9 |
| thu14_paste_all | 90+90+240 | 800 | 640 | 10 | 68.0 | 86.0 | 50.0 | 74.4 | 74.4 | 99.8 |
| thu16_iter1200 | 90+90+60 | 1200 | 640 | 10 | 66.6 | 80.5 | 52.7 | 65.9 | 77.3 | 97.2 |
| thu15_hist_all | 90+90+240 | 800 | 640 | 10 | 65.9 | 84.6 | 47.3 | 75.2 | 72.4 | 99.8 |
| thu13_freeze0 | 90+90+60 | 800 | 640 | 0 | 61.9 | 72.8 | 51.0 | 66.7 | 76.1 | 99.5 |
| thu7_paste | 90+90+60 | 400 | 480 | 10 | 61.7 | 73.9 | 49.4 | 57.4 | 76.3 | 100.0 |
| thu6_simple | 90+90+0 | 400 | 480 | 10 | 59.5 | 72.7 | 46.3 | 58.1 | 78.1 | 99.5 |
| thu12_hist | 90+90+90 | 400 | 480 | 10 | 59.1 | 75.4 | 42.7 | 58.9 | 72.4 | 99.8 |
| thu8_fda | 90+90+90 | 400 | 480 | 10 | 57.5 | 76.2 | 38.8 | 65.1 | 71.2 | 99.4 |
| thu10_iter800 | 90+90+60 | 800 | 480 | 10 | 55.5 | 74.3 | 36.6 | 65.9 | 73.3 | 99.7 |
| thu9_mosaic | 90+90+0 | 400 | 480 | 10 | 54.0 | 75.2 | 32.9 | 56.6 | 81.1 | 100.0 |
| thu5_fliplr | 90+90+0 | 400 | 480 | 10 | 52.8 | 68.9 | 36.6 | 58.9 | 78.4 | 99.8 |
| thu2_mix100 | 30+100+0 | 400 | 480 | 10 | 52.0 | 71.2 | 32.8 | 58.9 | 74.5 | 99.8 |
| thu4_real3 | 90+90+0 | 400 | 480 | 10 | 52.0 | 69.5 | 34.4 | 55.8 | 79.1 | 99.8 |
| thu3_day_clean | 30+90+0 | 400 | 480 | 10 | 51.4 | 70.9 | 31.8 | 55.0 | 74.7 | 99.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.0 | 72.8 | 29.2 | 54.3 | 79.5 | 99.8 |

**Cấu hình được chọn**: **`thu11_imgsz640`** ([experiments/thu11_imgsz640.json](experiments/thu11_imgsz640.json)), kết hợp lọc 90 ảnh mô phỏng ban ngày sạch (đã loại 27 ảnh box lỗi), lặp ảnh thật `real=3`, augmentation đơn giản (`fliplr=0.5, hsv_h=0.015, hsv_s=0.4, hsv_v=0.4, scale=0.3, translate=0.1`), dán vật thể offline lên ảnh thật (`copies=2, apply_to="real", paste_person=3, paste_car=1`), `iterations=800`, `imgsz=640` và `freeze=10`. Cấu hình này đạt **68.4 AP50** trên tập thật — **tăng +19.1 điểm AP50** so với `real_only` (`49.3 → 68.4`), trong đó `car` tăng **+18.3 điểm** (`65.8 → 84.1`) và `person` tăng **+20.0 điểm** (`32.8 → 52.8`).

**Giới hạn của bằng chứng**: Thứ nhất, toàn bộ 18 lượt chạy đều được đánh giá và lựa chọn trên cùng một tập **24 ảnh `test_real`** (với tổng cộng `104 car` và chỉ `25 person`); việc dùng chung một tập nhỏ lặp đi lặp lại để chọn cấu hình dễ tạo thiên lệch chọn lọc (*selection bias*) — chẳng hạn mỗi 1 người đi bộ nhận đúng hay sót tương đương ~4% tổng mẫu `person`, nên chênh lệch nhỏ giữa `thu11_imgsz640` (`68.4`) và `thu14_paste_all` (`68.0`) có thể bị chi phối bởi dao động ngẫu nhiên của một vài khung hình ở `seed=0`. Thứ hai, cả `real_train` lẫn `test_real` đều là ảnh đường phố ban ngày trời sáng, nên việc lọc `night=0, rain=0, fog=0` tối ưu mạnh cho kịch bản ban ngày nhưng chưa kiểm chứng được hiệu năng nếu tập chấm riêng của Coach có ảnh ban đêm hoặc thời tiết xấu.
