# RoboTaxi Data Centric — Guideline gán nhãn Instance Segmentation

**Phiên bản:** v1.0-draft | **Ngày:** 27/11/2026 | **Trạng thái:** Đề xuất thống nhất nội bộ, chờ đối chiếu guideline chính thức của BTC.

## 1. Mục tiêu và phạm vi

Gán nhãn instance segmentation cho 11 lớp đối tượng giao thông. Mỗi instance có một mask riêng, bám sát vùng nhìn thấy của đối tượng. Dữ liệu thật phải tuân thủ cùng taxonomy và cách xử lý biên như dữ liệu mẫu. Không dùng bounding box thay cho mask. Repo đội nêu mô hình cố định `yolo26n-seg`, kích thước đầu vào 640 và chỉ số mask mAP@[.50:.95]; mục tiêu của guideline là giảm sai lớp, thiếu instance và sai đường biên.

Căn cứ: 10 cặp `sample_01`–`sample_10` (ảnh 960×540 và nhãn YOLO polygon) được cung cấp; quy ước hiện có của đội tại `docs/guideline.md`. Trang cuộc thi không trả nội dung guideline có thể đọc được và Claude Artifact không truy cập được trong lần soạn này. Khi có quy định chính thức khác với tài liệu này, ưu tiên quy định của BTC. Các quy tắc ghi **[Cần xác nhận]** không được coi là quy định chính thức.

## 2. Taxonomy (không thay đổi class ID)

| ID | Tên lớp | Định nghĩa và phạm vi mask | Không bao gồm |
|---:|---|---|---|
| 0 | Car | Ô tô chở khách thông thường: sedan, hatchback, SUV; thân, kính, bánh, gương nhìn thấy. | Người ngoài xe, bóng đổ; xe tải, xe buýt. |
| 1 | Bus | Xe buýt, xe khách; thân, kính, bánh và bộ phận nhìn thấy thuộc xe. | Vật thể che trước xe; mặt đường. |
| 2 | Truck | Xe tải chở hàng có cabin và thùng/sàn hàng; bao phủ các phần nhìn thấy của cùng xe, kể cả bánh. | Xe thuộc Other vehicle; hàng hoặc bộ phận không xác định là của xe. |
| 3 | Other vehicle | Các phương tiện khác ngoài các lớp đã định nghĩa; theo quy ước đội: xích lô, ba gác, xe lôi, xe ba bánh, xe đẩy, xe chuyên dụng. | Không dùng làm lớp mặc định cho vật thể mơ hồ. Pickup, xe tải nhẹ, rơ-moóc/container cần thống nhất với BTC. |
| 4 | Motorcycle | Xe máy, mô tô, xe tay ga không có người đang ngồi/lái trên xe; bao gồm bánh, thân, yên, tay lái. | Người đứng cạnh; xe có người ngồi trên xe thuộc lớp 5. |
| 5 | Motorcyclist | Một instance gồm xe máy và tất cả người đang ngồi/lái trên cùng xe; theo quy ước đội gồm hàng đang chở. | Người đứng cạnh không ở trên xe; không tạo thêm mask lớp 4 hoặc 8 cho thành phần đã gộp. |
| 6 | Bicycle | Xe đạp không có người đang ngồi/lái; gồm bánh, khung, yên, tay lái nhìn thấy. | Người đứng cạnh; xe có người ngồi/lái thuộc lớp 7. |
| 7 | Cyclist | Một instance gồm xe đạp và tất cả người đang ngồi/lái trên cùng xe. | Không tạo thêm mask lớp 6 hoặc 8 cho thành phần đã gộp. |
| 8 | Pedestrian | Người đi bộ hoặc đứng độc lập; phần cơ thể, quần áo, giày dép nhìn thấy. | Người đang ngồi/lái trên xe hai bánh; ảnh người trên poster/màn hình (đề xuất). |
| 9 | Sign | Mặt biển báo giao thông, bao gồm viền và vùng ký hiệu trên biển. | Cột đỡ, bóng đổ, biển quảng cáo không phải biển giao thông (đề xuất). |
| 10 | Traffic light | Toàn bộ cụm vỏ đèn tín hiệu và các ô đèn, kể cả ô không sáng. | Cột, tay cần, dây điện; không tách từng bóng thành từng instance. |

**[Cần xác nhận]** Phân loại pickup, van/minibus, xe tải nhỏ, xe đầu kéo và rơ-moóc, xe đạp điện, xe máy điện; quy tắc vật thể mang theo đối với người đi bộ và xe đạp. Không tự đổi ID, không thêm class `person`, `rider`, `road`, `pole`, `sky`, `building` hoặc `background`.

## 3. Cây quyết định cho người gán nhãn

1. Là biển báo hay đèn tín hiệu? → Sign (9) hoặc Traffic light (10); bỏ cột.
2. Là người độc lập không ngồi/lái xe hai bánh? → Pedestrian (8).
3. Là xe hai bánh? Xác định loại xe bằng hình dáng, không dựa vào việc đang chạy hay đứng yên.
   - Xe máy không người → Motorcycle (4); có người trên xe → Motorcyclist (5).
   - Xe đạp không người → Bicycle (6); có người trên xe → Cyclist (7).
4. Là phương tiện còn lại? → Car (0), Bus (1), Truck (2) hoặc Other vehicle (3). Nếu khó phân biệt, ghi log và chuyển reviewer; không đoán lớp chỉ theo kích thước.

### 3.1. Trạng thái người và xe

| Tình huống | Quyết định |
|---|---|
| Một xe máy, một người lái | Một Motorcyclist |
| Một xe máy, hai người trở lên ngồi trên xe | Một Motorcyclist, gộp cả những người ngồi trên cùng xe |
| Hai xe máy chạy sát nhau | Hai Motorcyclist nếu cả hai có người |
| Xe máy dừng đèn đỏ, người vẫn ngồi trên yên | Một Motorcyclist |
| Xe đạp có người đang đạp hoặc ngồi trên yên | Một Cyclist |
| Xe máy/xe đạp không có người trên xe, người đứng bên cạnh | Hai instance: Motorcycle/Bicycle và Pedestrian nếu đủ điều kiện gán |
| Người dắt xe, không ngồi trên xe | Đề xuất tách Pedestrian và Motorcycle/Bicycle; cần xác nhận BTC |
| Chỉ thấy người trên xe do xe bị che | Gán lớp ghép nếu vẫn xác định được người đang ngồi/lái xe; mask phần thấy, không dựng lại xe |
| Không thể biết người đang đứng hay ngồi trên xe | Đánh dấu ca khó để reviewer quyết định |

## 4. Quy tắc hình học mask

### 4.1. Instance và đường viền

- Một đối tượng vật lý độc lập tương ứng một instance, trừ quy tắc gộp người + xe hai bánh. Không gộp hai xe chỉ vì chạm nhau; không tách bánh, cabin, thùng xe hay từng người ngồi trên cùng xe thành instance mới.
- Vẽ polygon sát mép nhìn thấy, thêm điểm tại các góc, đường cong, chỗ lõm và tiếp giáp vật che. Không đặt số điểm tối đa cứng; tránh điểm thừa nhưng không đơn giản hóa mất biên.
- Giữ bánh, kính, gương, tay lái và các chi tiết nhận diện được thuộc đối tượng. Không lấy bóng, mặt đường, nền giữa các bộ phận hoặc vật thể khác nếu có thể biểu diễn đúng.
- Đề xuất sai lệch biên không quá 1–2 pixel ở ảnh đã resize về chiều dài cạnh 640 đối với mép rõ; đây là mục tiêu QC nội bộ, không phải ngưỡng chính thức.
- Kiểm tra ở độ phóng đại 100–300%; ảnh đêm có thể tăng sáng hiển thị để kiểm tra, không thay đổi ảnh gốc.

### 4.2. Che khuất (occlusion)

Gán visible mask, không suy diễn toàn bộ hình dạng phía sau vật che. Vật phía trước có mask riêng nếu thuộc 11 lớp. Nếu phần nhìn thấy bị chia thành nhiều mảnh, duy trì một instance trong dữ liệu gốc. Định dạng YOLO-seg dùng một chuỗi tọa độ polygon mỗi dòng; khi cần nối mảnh, ưu tiên phép chuyển đổi có cầu nối hẹp và kiểm tra mask raster sau export. Không tạo nhiều dòng cho cùng một instance chỉ vì bị che.

Ví dụ: `sample_01`: bus vàng bị truck đỏ che; `sample_08`: xe trắng che phần dưới xe máy có hai người; `sample_09`: biển báo che một phần xe tải trắng.

### 4.3. Cắt biên (truncation)

Chỉ gán phần nằm trong ảnh nếu đủ bằng chứng nhận diện lớp. Khép đường polygon theo mép ảnh tại vị trí bị cắt; tọa độ chuẩn hóa 0 và 1 đều hợp lệ. Không ước lượng phần ngoài khung. Ví dụ `sample_02` bus trắng sát biên trái, `sample_04` truck sát biên phải, `sample_06` xe máy sát biên trái/phải.

### 4.4. Lỗ rỗng và vùng rời

Theo quy ước hiện tại của đội, nhãn đích là polygon đơn, không có lỗ nội bộ độc lập. Đối với bánh xe đạp, khung xe và phần rỗng giữa tay/chân, giữ đường bao và chỗ lõm có thể biểu diễn; không mở rộng mask thành hình chữ nhật hay convex hull. Có thể giữ mask chính xác trong CVAT rồi chuyển đổi sang polygon YOLO bằng phương pháp nhất quán. Kiểm tra overlay để hạn chế nền bị lấp và ghi log các ca cần xấp xỉ. **[Cần xác nhận]** cách xử lý lỗ lớn, mảnh rời và phép rasterize dùng khi chấm.

### 4.5. Đối tượng nhỏ, mờ, ở xa

Repo đội quy định ngưỡng tham chiếu diện tích mask 64 pixel ở scale 640. Đây chưa phải ngưỡng chính thức đã xác minh trực tiếp. Tạm dùng diện tích foreground sau resize giữ tỷ lệ (không dùng diện tích bbox): `A_scaled ≈ A_original × (640 / max(W,H))²`. Với ảnh 960×540, ngưỡng xấp xỉ 144 px² gốc. Ảnh 1920×1080 tương ứng 576 px² gốc. Đây là diện tích, không phải bắt buộc cả chiều rộng và chiều cao ≥ 8 px.

- Nhìn rõ và đạt ngưỡng: gán đầy đủ. Nhỏ hơn nhưng nhận diện được: có thể gán, không bắt buộc xóa nhãn đã có chỉ vì nhỏ.
- Không nhận diện chắc chắn: đưa vào QC; tránh tạo nhãn ngẫu nhiên. Không bỏ đối tượng lớn do khó vẽ.
- `sample_07` có một polygon Motorcyclist có diện tích hình học khoảng 45.3 px² ở scale 640; điều này cho thấy mẫu vẫn có thể chứa nhãn dưới 64 px. Cần xác minh cách BTC tính diện tích và ignore.
- Không loại bỏ một đối tượng chỉ do ảnh tối hoặc có che khuất.

## 5. Ví dụ từ 10 ảnh mẫu

| Ảnh | Tình huống tham chiếu | Bài học |
|---|---|---|
| sample_01 | Xe máy bên trái có hai người; bus vàng sau truck đỏ; biển tam giác bên trái. | Gộp người + xe; visible mask; chỉ gán mặt biển. |
| sample_02 | Bus trắng cắt biên; dải bus xanh lộ phía sau bus trắng; hai đèn tín hiệu; xe máy hai người ở biên phải. | Gán phần nhìn thấy; đèn lấy vỏ, bỏ cột; không tách hành khách khỏi xe máy. |
| sample_03 | Người đi bộ áo xanh; xe đạp và xe máy không người ở phía trước; xe tải xanh cabin + thùng xám. | Phân biệt phương tiện trống với phương tiện có người; lớp 3 của xe nhỏ chỉ bao phần thùng trong nhãn mẫu, cần kiểm tra. |
| sample_04 | Hai xe đạp có người; truck vàng lớn che ô tô trắng. | Cyclist là mask ghép; không suy diễn phần ô tô bị che. |
| sample_05 | Hai ô tô xanh chồng hình; hai xe đạp không người và người đạp xe phía sau. | Tách instance cùng lớp, phân biệt Bicycle/Cyclist. |
| sample_06 | Xe máy hai người trước thùng xe đỏ; biển vuông xanh; người áo cam đứng độc lập. | Gộp nhiều người trên cùng xe; biển bỏ cột; người đứng là Pedestrian. |
| sample_07 | Nhiều xe máy sát nhau; bus xanh lớn; biển tam giác che vật thể. | Không gộp hai xe riêng; gán phần nhìn thấy; chú ý vật thể rất nhỏ. |
| sample_08 | Cảnh ban đêm; người trên xe máy bị ô tô trắng che; đèn đỏ. | Không bỏ vật thể vì ảnh tối; không thêm phần bị che. |
| sample_09 | Bus vàng che một phần truck phía sau; biển tròn che truck trắng. | Chỉ gán vùng thấy; ghi chú lớp Other vehicle tại xe đỏ nhỏ sát biên trái. |
| sample_10 | Hai truck/xe thùng chồng nhau; người đi bộ phía trước; xe đạp và xe máy không người gần nhau. | Mỗi xe riêng; phân biệt lớp 2/3; gán phần nhìn thấy của xe hai bánh. |

### 5.1. Những điểm chưa thống nhất trong mẫu

- `sample_03`: polygon ID 2 của xe tải cabin xanh bao cả cabin và thùng xám (dòng 4); polygon ID 3 của xe nhỏ màu xanh/nâu chỉ bao phần thùng và bánh phía sau (dòng 1). Không suy ra rằng lớp Truck chỉ gán thùng. Cần BTC giải thích ranh giới lớp 3 và mask của xe nhỏ.
- `sample_06`, `sample_09`, `sample_10`: ID 3 xuất hiện ở xe thùng/trailer hoặc xe nhỏ cắt biên. Các mẫu không đủ để khẳng định mọi xe bán tải hoặc trailer đều thuộc ID 3.
- Một số người, xe, biển/đèn ở rất xa không có nhãn trong mẫu. Không lấy các omission đó làm quy tắc bỏ qua vô điều kiện; xem §4.5.

## 6. Thực hiện trên CVAT

1. Tạo project 2D, nhập 11 lớp đúng tên, giữ bảng mapping ID tại §2. CVAT ID nội bộ không nhất thiết bằng YOLO ID; kiểm tra danh sách lớp khi export.
2. Tạo task theo batch và phân công annotator/reviewer. Dùng Polygon hoặc Mask nếu cấu hình hỗ trợ xuất đúng instance segmentation. Không dùng Rectangle thay mask.
3. Gán từ đối tượng gần/lớn đến xa/nhỏ; kiểm tra từng vùng ảnh. Xử lý vật che theo §4.2, dùng một instance cho nhóm người + xe.
4. Có thể prelabel bằng công cụ được BTC cho phép, nhưng bắt buộc sửa nhãn và review thủ công trước khi duyệt.
5. Export định dạng Ultralytics YOLO Segmentation (nếu có trên phiên bản CVAT); kiểm tra lại class mapping, tọa độ, số instance và overlay. Nếu xuất qua COCO, cần chuyển đổi đúng 11 ID và giữ quy tắc gộp người + xe.
6. Không sửa nhãn mẫu BTC gốc; lưu bản sửa và log riêng nếu thử nghiệm.

## 7. Định dạng YOLO segmentation

Mỗi dòng: `class_id x1 y1 x2 y2 ... xn yn` với tọa độ chuẩn hóa theo chiều rộng/cao của ảnh gốc, không phải `cx cy w h`. ID là số nguyên 0–10; tối thiểu 3 điểm phân biệt; số tọa độ chẵn; mọi giá trị hữu hạn trong [0,1]; polygon có diện tích dương, không tự cắt ngoài trường hợp biểu diễn cầu nối đã thống nhất. Không lặp điểm vô ích. Không thêm confidence, occluded hay track ID vào dòng nhãn.

```yaml
names:
  0: Car
  1: Bus
  2: Truck
  3: Other vehicle
  4: Motorcycle
  5: Motorcyclist
  6: Bicycle
  7: Cyclist
  8: Pedestrian
  9: Sign
  10: Traffic light
```

Ví dụ một mặt biển hình chữ nhật (tọa độ minh họa, không phải nhãn thật):

```text
9 0.20 0.30 0.25 0.30 0.25 0.36 0.20 0.36
```

Cấu trúc đề xuất:

```text
dataset/
  images/train/
  images/val/
  labels/train/
  labels/val/
  data.yaml
```

Ảnh và `.txt` có cùng basename. Ảnh không có đối tượng hợp lệ có thể dùng file `.txt` rỗng; phân biệt với ảnh chưa được gán. Dữ liệu chia train/val theo cảnh/video để tránh các frame gần giống nhau rơi vào cả hai tập. Không đưa ảnh validation/test vào training trái với thể lệ.

## 8. Kiểm tra chất lượng (QC)

**Lượt 1 — Annotator:** kiểm hết ảnh, đối chiếu lớp, đếm instance, xem overlay, sửa đường biên và cắt biên. **Lượt 2 — Reviewer:** ưu tiên ảnh đêm, che khuất, vật thể nhỏ, xe sát nhau và các cặp lớp 2/3, 4/5, 6/7. **Lượt 3 — QC tự động:** kiểm schema, cặp ảnh-nhãn, class mapping, polygon lỗi, nhãn trùng và thống kê độ phủ lớp.

| Mã lỗi | Mô tả | Cách xử lý |
|---|---|---|
| missing | Bỏ sót instance đủ điều kiện | Bổ sung mask |
| extra | Mask không thuộc đối tượng cần gán | Xóa hoặc sửa lớp |
| wrong_class | Sai ID hoặc nhầm lớp | Đối chiếu taxonomy |
| split_instance | Tách sai một đối tượng thành nhiều instance | Gộp thành một instance |
| merged_instances | Gộp sai các đối tượng độc lập | Tách từng instance |
| boundary | Biên lỏng, thiếu bánh/chi tiết hoặc lấy nền | Sửa đường viền |
| occlusion | Gán cả phần bị che hoặc bỏ phần thấy | Sửa visible mask |
| truncation | Vượt ảnh hoặc suy diễn ngoài ảnh | Cắt theo khung ảnh |
| pole_included | Gán cột của biển/đèn | Bỏ cột |
| invalid_polygon | Tọa độ lỗi, thiếu điểm, tự cắt, diện tích bằng 0 | Sửa và kiểm tra export |

**Tiêu chí duyệt nội bộ đề xuất:** 0 lỗi cấu trúc; không còn lỗi sai class, thiếu/nhãn thừa hoặc gộp/tách instance đã phát hiện; review 100% ca khó và ít nhất 10% ảnh còn lại theo mẫu ngẫu nhiên; tăng review khi phát hiện lỗi hệ thống. Hai annotator thử độc lập trên cùng 10–20 ảnh thật, đối chiếu từng instance và mask IoU, thống nhất trước khi gán hàng loạt. Không dùng các ngưỡng nội bộ như tiêu chí chính thức của BTC.

Chạy công cụ của repo đội (từ thư mục gốc, sau khi cài package):

```bash
python -m robotaxi_data.check_labels data/processed/<nguon>
```

Mẫu nhật ký: `image_id, object_id, issue_code, proposed_label, reason, reviewer, decision, status`.

## 9. Thống kê kiểm tra 10 file mẫu

Đếm các dòng nhãn không rỗng trong 10 file `.txt`: tổng 105 polygon, có đủ 11 class ID. Kiểm tra số điểm tối thiểu, cặp tọa độ, phạm vi [0,1] và diện tích hình học dương: không phát hiện lỗi ở các tiêu chí này. Chưa kiểm tra toàn diện tự giao, độ chính xác pixel hay sự đầy đủ của ground truth.

| ID | Class | Số polygon |
|---:|---|---:|
| 0 | Car | 18 |
| 1 | Bus | 7 |
| 2 | Truck | 8 |
| 3 | Other vehicle | 4 |
| 4 | Motorcycle | 13 |
| 5 | Motorcyclist | 22 |
| 6 | Bicycle | 6 |
| 7 | Cyclist | 5 |
| 8 | Pedestrian | 7 |
| 9 | Sign | 8 |
| 10 | Traffic light | 7 |
| | **Tổng** | **105** |

Đây là số nhãn hiện có, không phải số lượng tất cả đối tượng thực tế trong ảnh. Chỉ dùng ảnh mẫu để minh họa cách gán và kiểm tra định dạng, không mặc định coi chúng là dữ liệu train thật. Khi thu thập dữ liệu Việt Nam, chú ý bổ sung các lớp ít gặp như Other vehicle, Cyclist và Bicycle, đồng thời đa dạng hóa ban ngày/đêm, khoảng cách, che khuất và góc nhìn.

## 10. Nguồn và quản lý phiên bản

- Trang cuộc thi: https://competition.antco.ai/ (truy cập được trang nhưng chưa đọc được nội dung guideline).
- Quy ước hiện có của đội: https://github.com/11thanh2233/robotaxi-data-centric/blob/main/docs/guideline.md
- Repo đội: https://github.com/11thanh2233/robotaxi-data-centric
- Claude Artifact: https://claude.ai/artifact/U1JUKvn21jSDwBLB1kF7G3 (không truy cập được nội dung).
- 10 ảnh và 10 file nhãn mẫu do người dùng cung cấp.

Mọi sửa đổi quy tắc cần ghi phiên bản, lý do, ảnh minh chứng và người duyệt. Trước khi chốt v1.0 chính thức, xác nhận phạm vi Other vehicle, tiêu chí vật thể nhỏ/ignore, quy tắc lỗ và mảnh rời, các trường hợp dắt xe và hàng mang theo; cập nhật toàn bộ annotator, converter và QC theo cùng quyết định.
