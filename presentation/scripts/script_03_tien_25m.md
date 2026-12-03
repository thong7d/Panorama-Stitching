# Kịch bản Thuyết trình Video 25 phút — Lượt 3: Nguyễn Lê Tấn Tiến (`23120369`)

- **Slide phụ trách:** `Slide 12 → Slide 17` (trong `Group19_Presentation_25m.pptx`)
- **Thời lượng mục tiêu:** `08 phút 30 giây` (`16:30 – 25:00`, gồm ~1,5 phút chuyển sang terminal/Colab cho phần Demo Slide 15)
- **Vai trò trong video:** Tổng hợp tăng tốc toàn hệ thống, phân tích giới hạn truyền tải theo Định luật Amdahl, báo cáo kiểm chứng đúng đắn & hình ảnh, chạy demo ngắn và kết thúc.

---

## Phần 1: Lời thoại chi tiết theo từng Slide

### [Slide 12 | 16:30 – 17:50] Tổng hợp Hiệu năng V0 → V3 trên Tesla T4
> "Cảm ơn phần phân tích rất chi tiết của Tuấn. Sau đây, mình xin tổng hợp bức tranh hiệu năng toàn hệ thống từ V0 đến V3 trên trung bình 5 bộ ảnh.
>
> Như thấy ở biểu đồ đường bên trái và bảng số liệu bên phải:
> - Ở kích thước **Small (720p)**: End-to-End giảm từ **217,4 ms** xuống **6,59 ms** (tăng tốc **33,01 lần**).
> - Ở kích thước **Medium (1080p)**: giảm từ **381,0 ms** xuống **11,12 ms** (tăng tốc **34,27 lần**).
> - Ở kích thước **Large (4K UHD)**: giảm từ **1268,3 ms** (hơn 1,2 giây) xuống chỉ còn **35,97 ms** — tương đương tăng tốc **35,26 lần** End-to-End (riêng cảnh chính `site2_outdoor` đạt **36,25 lần**).
>
> Đặc biệt, nếu tách riêng phần thời gian tính toán của các GPU Kernel ở độ phân giải 4K, ta thấy thời gian xử lý đã giảm từ **1265,9 ms trên CPU xuống chỉ còn 7,86 ms trên GPU** — tức là riêng phần tính toán song song đã tăng tốc tới **161,13 lần**! Vậy câu hỏi đặt ra là: vì sao Kernel nhanh gấp 161 lần mà tổng thời gian End-to-End chỉ đạt khoảng 35 lần?"

---

### [Slide 13 | 17:50 – 19:20] Phân tích Giới hạn PCIe theo Định luật Amdahl
> "Câu trả lời nằm trọn vẹn trong **Định luật Amdahl** và nút thắt băng thông truyền tải qua khe PCIe ở độ phân giải 4K.
>
> Quan sát biểu đồ cột chồng ở nửa trên màn hình: ở Small và Medium, phần Kernel (màu cam) còn chiếm tỷ trọng khá đáng kể. Nhưng khi bước lên **4K (`3840×2160`)**, hai khối màu xanh dương (**H2D Transfer: 14,40 ms**) và màu đỏ (**D2H Transfer: 13,47 ms**) phình to ra rất nhanh, cộng lại mất **27,86 ms** — tức là chiếm tới **77,5%** tổng thời gian End-to-End **35,97 ms** của V3, trong khi cả 6 GPU kernel cộng lại chỉ tốn **7,86 ms** (21,8%).
>
> Áp dụng Định luật Amdahl: giả sử chúng ta viết code siêu tối ưu đưa toàn bộ 6 kernel về **0 ms**, thì tổng thời gian vẫn kẹt ở `28,1 ms` truyền tải và đồng bộ, tức speedup End-to-End tối đa chỉ tăng thêm được **1,28 lần** nữa mà thôi. Điều này giải thích tại sao mọi tối ưu thuần túy trong nhân kernel ở 4K (như V2 hay V3) đều bị che lấp bởi dao động của PCIe. Muốn bứt phá tiếp ở V4+, hướng đi đúng phải là **Pinned Host Memory** và **CUDA Streams** để chồng lấp việc chép dữ liệu với tính toán."

---

### [Slide 14 | 19:20 – 21:15] Kiểm chứng Tính đúng đắn & Visual Audit
> "Song song với tốc độ, yếu tố bắt buộc của đồ án là độ chính xác và an toàn bộ nhớ, được kiểm tra bằng script tự động `validate_cpu_gpu.py` trước khi lập bảng speedup:
> - Về **đúng đắn hình học và giá trị điểm ảnh**: cả 3 phiên bản GPU V1, V2, V3 đều đạt **15/15 PASS** khi đối chiếu với CPU V0: sai số lưới tọa độ `grid_rmse = 0.000000 px`, chỉ số tương đồng cấu trúc **`SSIM >= 0.999959`**, và độ phủ khung hình `coverage IoU = 1.0000`. Với bộ ảnh `synthetic` có nghiệm chuẩn, sai số Ground Truth chỉ dưới **0,5 pixel** (nằm xa dưới ngưỡng 0,1% đường chéo).
> - Về **an toàn bộ nhớ**: công cụ **Compute Sanitizer** (gồm `memcheck`, `racecheck`, `synccheck`) vượt qua **7/7 bài kiểm tra** với 0 lỗi truy cập và 0 bytes rò rỉ.
>
> Về mặt hình ảnh trực quan, các bạn có thể xem bảng tổng hợp 15 cấu hình bên trái và 2 ảnh phóng đại vùng chồng lấn bên phải:
> - Trên bộ `synthetic/large`, bản đồ sai khác `|A - B|` gần như đen tuyệt đối, độ lệch dư trung vị chỉ **0,17 pixel**.
> - Đồng thời, nhóm báo cáo trung thực một trường hợp biên là **`site3_custom/large`**: cả CPU V0 lẫn GPU V1–V3 đều trả về trạng thái `LOW_CONFIDENCE` do chỉ có 8 inlier (dưới ngưỡng 12), khiến crop 1:1 xuất hiện hiện tượng bóng đôi. Thực tế ở 12 cấu hình ảnh thật, do bộ kiểm tra hình học bảo thủ của baseline V0 loại bỏ một số homography góc rộng nên hệ thống tự động lùi về `translation_fallback` — và toàn bộ GPU V1, V2, V3 đều tái lập nhất quán hành vi này của V0."

---

### [Slide 15 | 21:15 – 23:20] Quy trình Tái lập & Demo Thực tế
> *(Trên Slide 15 có khung Terminal chuẩn bị sẵn; khi quay video trên Google Meet, Tiến có thể trình bày ngắn khung lệnh trên slide rồi chuyển cửa sổ sang Colab / terminal chạy sẵn khoảng 1 phút để cho thấy thực tế)*
>
> "Để mọi kết quả đều có thể tái lập 100%, nhóm đóng gói toàn bộ quy trình biên dịch, kiểm thử và đánh giá vào một phiên duy nhất trong `Group19_Final.ipynb` và `benchmark_final.py`.
>
> Như trên terminal minh họa:
> 1. Biên dịch sạch bằng `nvcc -O3 -arch=sm_75` với **0 warning**.
> 2. Chạy trọn bộ unit test C++ (`make test`), CUDA (`./test_cuda` Test 1–13 với 0 test bị skip) và Compute Sanitizer 7/7.
> 3. Thực thi một phiên benchmark liên tiếp cho đủ 60 cấu hình `V0..V3` rồi chạy `validate_cpu_gpu.py` để xác nhận kết quả.
>
> *(Chuyển sang màn hình Colab Notebook `Group19_Final.ipynb` hoặc terminal đã chạy sẵn để lướt nhanh bảng kết quả & ảnh panorama vừa xuất — giữ phần demo gọn trong ~60–90 giây rồi quay lại Slide 16)*"

---

### [Slide 16 | 23:20 – 24:45] Kết luận & Hướng phát triển (V4+)
> "Để khép lại phần nội dung kỹ thuật, nhóm 19 rút ra **4 bài học cốt lõi về Lập trình Song song**:
> 1. **Profiling luôn dẫn dắt tối ưu:** Không tối ưu theo cảm tính; chính `nsys` đã giúp nhóm phát hiện kernel `<<<1,1>>>` ở Stage 5 để tăng tốc gần 2,8 lần ở V2.
> 2. **Kiến trúc bộ nhớ quyết định độ tin cậy:** Thiết kế `CudaWorkspace` RAII giúp loại bỏ hoàn toàn nhiễu `cudaMalloc` và đảm bảo không rò rỉ VRAM.
> 3. **Hiểu rõ vi kiến trúc phần cứng:** Thực nghiệm V3 cho thấy Shared Memory không phải lúc nào cũng thắng L1/TEX Cache 90% của Turing nếu phát sinh 2-way bank conflict và chi phí đồng bộ.
> 4. **Giới hạn của Định luật Amdahl:** Ở 4K, băng thông PCIe chiếm 77,5% thời gian, khóa trần tăng tốc phần tính toán ở mức 1,28×.
>
> Trong tương lai (bản V4+), nhóm đề xuất ba hướng mở rộng trực tiếp: sử dụng **Pinned Host Memory + CUDA Streams** để gối đầu truyền H2D/D2H với tính toán; thêm **padding `s_tile[20][21]`** (hoặc Separable 1D blur) để xóa triệt để bank conflict ở Stage 1; và nới lỏng tiêu chí kiểm tra hình học homography ở Stage 5 cho các cặp ảnh thật góc rộng."

---

### [Slide 17 | 24:45 – 25:00] Thank You
> *(Chuyển sang Slide 17 — chỉ hiển thị `Thank You`)*
>
> "Phần trình bày của Nhóm 19 đến đây là kết thúc. Cảm ơn thầy/cô và các bạn đã lắng nghe!"

---

## Phần 2: Giải thích Thuật ngữ & Phần kỹ thuật khó hiểu

| Thuật ngữ / Khái niệm | Giải thích ngắn gọn, dễ hiểu |
|---|---|
| **Định luật Amdahl (Amdahl's Law)** | Định luật kinh điển của tính toán song song: mức tăng tốc tối đa của toàn chương trình bị giới hạn bởi **phần không thể song song hóa** (ở đây là thời gian truyền dữ liệu qua PCIe chiếm 77,5%). |
| **Pinned Host Memory (`cudaMallocHost`)** | Vùng nhớ RAM trên CPU được khóa cứng (page-locked), không bị hệ điều hành tráo ra ổ đĩa (swap), cho phép bộ điều khiển DMA của GPU chép trực tiếp với tốc độ PCIe tối đa (~gấp đôi bộ nhớ `malloc` thường). |
| **CUDA Streams (Bất đồng bộ)** | Cho phép chia tác vụ thành nhiều luồng thực thi độc lập trên GPU để **chồng lấp (overlap)** việc truyền H2D của dữ liệu mới trong khi nhân GPU đang xử lý dữ liệu cũ. |
| **Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`)** | Bộ công cụ kiểm lỗi chính thức của NVIDIA: `memcheck` bắt lỗi tràn mảng/rò rỉ VRAM; `racecheck` bắt xung đột ghi đồng thời vào shared memory; `synccheck` kiểm tra lỗi đặt `__syncthreads()` sai nhánh rẽ gây treo warp. |
| **SSIM, Grid RMSE & Coverage IoU** | 3 thước đo kiểm chứng ảnh GPU so với CPU V0: `grid_rmse` đo độ lệch tọa độ khi chiếu lưới điểm qua ma trận `H` (0 px = khớp hình học tuyệt đối); `SSIM` đo độ giống nhau cấu trúc ảnh (1.0 = giống hệt); `IoU` đo tỷ lệ trùng vùng hiển thị của Panorama. |
| **`translation_fallback` vs `LOW_CONFIDENCE`** | Nếu ma trận phối cảnh 8 bậc tự do (Homography) không qua được kiểm tra hình học của baseline V0, thuật toán tự động chuyển sang mô hình dịch chuyển thuần túy (`translation_fallback`) để không làm rách canvas. Nếu số điểm khớp tốt quá ít (`inliers < 12`), hệ thống đánh dấu cảnh báo `LOW_CONFIDENCE`. |

---

## Phụ lục: Checklist nhanh khi quay Video trên Google Meet Pro
1. **Chia sẻ màn hình:** Dùng tính năng *Present -> A Window* chọn đúng cửa sổ PowerPoint đang bật chế độ **Slide Show (16:9)**; lúc sang Slide 15 chuyển nhanh sang cửa sổ Colab/Terminal đã mở sẵn.
2. **Bố cục Meet Pro:** Ghim (Spotlight) người đang nói hoặc bật lưới nhỏ bên cạnh slide; chỉ **1 người nói bật mic**, 2 người còn lại mute để âm thanh trong, không dội.
3. **Canh thời gian:**
   - Thông kết thúc Slide 6 ở mốc **~08:30**
   - Tuấn kết thúc Slide 11 ở mốc **~16:30**
   - Tiến kết thúc Slide 17 ở mốc **~24:30 – 25:30** (nằm gọn trong yêu cầu 20–30 phút).
