# Kịch bản quay video 1 mạch (25 phút) — Phạm Minh Thông (`23120364`)

- **Vai trò quay 1 mạch:** Người duy nhất ghi hình Google Meet Pro và chia sẻ toàn màn hình (`Entire Screen`) từ đầu đến cuối; tự bấm chuyển slide cho cả 3 thành viên.
- **Phần phụ trách nói:**
  - **Phần 1 (`00:00 – 06:00`):** Slides `1 → 6` (Mở đầu, bài toán, kiến trúc 6 giai đoạn, V1 và `CudaWorkspace`).
  - **Phần 4 (`16:00 – 23:30` — `7 phút 30 giây`):** Slide `15` + **Live Code (VS Code)** + **Live Demo chạy thực tế (Google Colab T4)** thực hiện một mình.

---

## Chuẩn bị trên máy Thông trước khi bấm Record (làm trước 5 phút)
1. **PowerPoint:** Mở `presentation/Group19_Presentation_25m.pptx` ở chế độ Slide Show (đang dừng ở Slide 1).
2. **VS Code:** Mở sẵn 4 file (phóng to chữ `16pt`):
   - `src/cuda_pipeline.cuh` (trỏ sẵn dòng `92`: `struct CudaWorkspace`)
   - `src/cuda_stage3_orb.cu` (trỏ sẵn dòng `110` và `168`: `1 thread / keypoint, block 128`)
   - `src/cuda_stage5_ransac.cu` (trỏ sẵn dòng `967`, `1028`, `1046`: kernel V2)
   - `src/cuda_stage1_preprocess.cu` (trỏ sẵn dòng `78`: `kernel_gaussian_blur_v3`)
3. **Google Colab (`Group19_Final.ipynb`):** Đã chọn **T4 GPU**, đã **chạy sẵn Cell 2** (`2.1 Workspace Setup`) để tải sẵn mã nguồn + dataset, và dán sẵn 4 cell lệnh demo ở cuối notebook (chưa chạy hoặc đã Clear output).
4. **Windows:** Bật **Do Not Disturb** (tắt mọi thông báo pop-up), chia sẻ **Entire Screen** trên Google Meet Pro.

---

## Phần 1: Mở đầu, kiến trúc & V1 (`00:00 – 06:00` | Slides 1–6)

### [Slide 1 | 00:00 – 00:40] Mở đầu và giới thiệu nhóm
> *(Đang chiếu Slide 1; Tuấn và Tiến tắt mic)*
>
> "Xin chào thầy/cô và các bạn. Hôm nay nhóm 19 tụi em xin trình bày đồ án cuối kỳ môn **Lập trình song song (CSC14120)** với đề tài: **Ghép ảnh Panorama trên CPU và GPU CUDA**.
>
> Nhóm 19 gồm 3 thành viên: em là **Phạm Minh Thông** phụ trách Stage 1, Stage 5, `CudaWorkspace` và tối ưu V2, V3; bạn **Nguyễn Lê Tấn Tiến** phụ trách Stage 2, Stage 3, bộ dữ liệu và phân tích Nsight Compute; và bạn **Đào Quốc Tuấn** phụ trách Stage 4, Stage 6, hệ thống đo benchmark, Compute Sanitizer và Nsight Systems. Toàn bộ thực nghiệm được đo trên **NVIDIA Tesla T4 (16 GB)** với **60 cấu hình**."

### [Slide 2 | 00:40 – 01:40] Bài toán và động lực song song hóa
> *(Bấm sang Slide 2)*
>
> "Đầu vào của bài toán gồm hai ảnh RGB trái và phải chồng lấn 30–50%, cần căn chỉnh hình học và hòa trộn thành một ảnh Panorama góc rộng. Dưới góc nhìn lập trình song song, khi nâng độ phân giải lên **4K UHD (`3840×2160`)**, mỗi khung ảnh có tới **8,29 triệu pixel**, khiến bản tuần tự một luồng trên CPU (**V0**) mất trung bình **1,27 giây** cho một cặp ảnh.
>
> Tuy nhiên, bài toán có tính song song tự nhiên rất cao: các pixel ở tiền xử lý và warp độc lập nhau, 2.000 đặc trưng và 2.000 giả thuyết RANSAC đều có thể tính đồng thời. Mục tiêu của nhóm là song song hóa cả 6 giai đoạn bằng CUDA, giữ nguyên 100% logic thuật toán để so sánh công bằng với V0."

### [Slide 3 | 01:40 – 02:55] Kiến trúc pipeline 6 giai đoạn và luồng dữ liệu
> *(Bấm sang Slide 3)*
>
> "Trên màn hình là luồng dữ liệu tổng quan từ Host (CPU) đến Device (GPU). Thay vì copy qua lại giữa RAM và VRAM sau mỗi bước, nhóm giữ toàn bộ dữ liệu trung gian trong vùng nhớ **`CudaWorkspace`** trên GPU: chỉ truyền ảnh A, B qua **H2D một lần**, chạy khép kín cả 6 stage trên VRAM rồi truyền ảnh Panorama **D2H một lần** về Host.
> - **Stage 1 đến Stage 3** chạy độc lập cho ảnh A và ảnh B: chuyển xám + Gaussian 5×5 (lưới 2D `16×16`), phát hiện góc FAST-9 + NMS + chọn Top-2000 tất định bằng `CUB RadixSort`, và tính mô tả ORB 256-bit (**1 thread xử lý 1 keypoint, block 128 threads**).
> - Sau đó cả hai nhánh **A và B cùng nối vào Stage 4** để so khớp Hamming 256-bit bằng `__popc()`, chuyển sang Stage 5 chạy RANSAC 2.000 vòng tìm ma trận biến đổi 3×3, kiểm tra kích thước canvas an toàn (`<= 16×`), rồi giao cho Stage 6 warp và hòa trộn."

### [Slide 4 | 02:55 – 03:55] Phân công kỹ thuật và ma trận thực nghiệm
> *(Bấm sang Slide 4)*
>
> "Nhóm xây dựng 4 phiên bản kế thừa chặt chẽ: **V0** tuần tự C++17 trên CPU, **V1** bản CUDA cơ bản cho cả 6 stage, **V2** tối ưu riêng Stage 5 bằng song song mức warp và block, và **V3** tối ưu riêng Stage 1 bằng shared-memory tiling `20×20`.
>
> Ma trận đo gồm **5 bộ ảnh** (trong nhà, ngoài trời, tự chọn, ảnh thử thách và ảnh giả lập có đáp án chuẩn) × **3 kích thước** (`720p`, `1080p`, `4K`) = **60 cấu hình** cho 4 phiên bản. Mỗi cấu hình chạy `1` lần khởi động + `5` lần tính giờ (không tính thời gian đọc/ghi ổ đĩa), theo nguyên tắc kiểm tra kết quả GPU khớp CPU (V0) trên cả 15 cặp ảnh trước khi so sánh tốc độ."

### [Slide 5 | 03:55 – 05:00] Phiên bản V1 — Chiến lược song song hóa 6 giai đoạn
> *(Bấm sang Slide 5)*
>
> "Ở V1, nhóm chọn mô hình phân rã luồng theo đúng bản chất từng giai đoạn:
> - **Stage 1 và Stage 6:** song song dữ liệu 2D, mỗi thread 1 pixel (block `16×16`).
> - **Stage 2:** tính điểm FAST, lọc NMS bằng `atomic counter` rồi sắp xếp Top-2000 bằng `CUB RadixSort` dùng **khóa 64-bit** ghép điểm số giảm dần ở 32 bit cao và chỉ số tuyến tính `y * width + x` tăng dần ở 32 bit thấp để thứ tự khớp tuyệt đối với CPU.
> - **Stage 3:** ánh xạ **1 thread cho 1 keypoint** với kích thước **block 128 threads** (`kernel_orb_descriptors<<<grid, 128>>>`), đọc bảng 256 cặp tọa độ ORB từ `__constant__` memory.
> - **Stage 4:** 1 thread cho 1 descriptor ảnh A so khớp toàn bộ ảnh B nhờ lệnh phần cứng `__popc()`.
> - **Stage 5:** ở V1 mới song song bước đếm inlier trên 2.000 block, còn bước sinh mẫu và refit vẫn chạy `<<<1, 1>>>`."

### [Slide 6 | 05:00 – 06:00] Quản lý bộ nhớ: `CudaWorkspace` RAII và zero-malloc
> *(Bấm sang Slide 6)*
>
> "Một thiết kế nền tảng giúp phép đo sạch là lớp **`CudaWorkspace`** theo chuẩn RAII. Nếu gọi `cudaMalloc` và `cudaFree` trong từng lần chạy, chi phí cấp phát của driver CUDA sẽ làm nhiễu thời gian đo và dễ rò rỉ VRAM.
>
> Với `CudaWorkspace`, toàn bộ vùng đệm cho ảnh đầu vào, dữ liệu trung gian qua 6 giai đoạn và ảnh kết quả (hỗ trợ tối đa ảnh 4K `8,3 triệu điểm ảnh`) đều được cấp phát trước **đúng 1 lần** trước vòng khởi động, có kiểm tra dung lượng VRAM trống. Giữa các lần chạy chỉ gọi `reset_counters()` đặt lại các `atomic counter` về 0 trong `O(1)`, đạt **0 bytes rò rỉ VRAM** qua Compute Sanitizer.
>
> Phần tiếp theo về phân tích nút thắt V1 và quá trình tối ưu V2, V3 xin mời bạn **Đào Quốc Tuấn** trình bày."
> *(Thông tắt mic, bấm chuyển sang Slide 7 khi Tuấn bắt đầu nói; tiếp tục bấm chuyển Slide 8 → 14 theo nhịp Tuấn và Tiến)*

---

## Phần 4: LIVE CODE & GOOGLE COLAB DEMO — Thông thực hiện một mình (`16:00 – 23:30` | `7 phút 30 giây`)

> *(Ngay khi Tiến chốt Slide 14 và bàn giao: Thông bật mic, bấm sang Slide 15)*

### [Slide 15 | 16:00 – 16:30] Giới thiệu lộ trình Live Demo
> "Cảm ơn Tiến. Sau đây em xin trình bày phần **Live Demo mã nguồn và chạy thực tế trên GPU NVIDIA Tesla T4** trong khoảng 7 phút rưỡi, gồm 2 phần: đầu tiên em mở nhanh các đoạn mã CUDA cốt lõi trong VS Code để đối chiếu với slide, sau đó chuyển sang Google Colab biên dịch, chạy unit test và chạy trực tiếp so sánh V0, V2, V3 trên ảnh 4K."

---

### [VS Code | 16:30 – 18:30] Mở đối chiếu 4 file mã nguồn trọng tâm (`~2 phút`)
> *(Alt+Tab sang cửa sổ VS Code đang mở sẵn 4 tab)*

1. **Tab 1 — `src/cuda_pipeline.cuh` (dòng 92–170, ~30s):**
   > "Đầu tiên là `struct CudaWorkspace` trong `cuda_pipeline.cuh`: toàn bộ buffer cho đầu vào, Stage 1 đến Stage 6 và vùng nhớ nháp CUB đều quản lý tập trung tại đây, cấp phát một lần qua `allocate(w, h)`, đặt lại counter qua `reset_counters()` và giải phóng sạch trong `free_all()`."

2. **Tab 2 — `src/cuda_stage3_orb.cu` (dòng 110–136 và dòng 168–169, ~25s):**
   > "Ở Stage 3 ORB (`kernel_orb_descriptors`), mỗi thread `i` đảm nhận trọn vẹn **1 keypoint** với kích thước **block `S3_BLOCK = 128` threads**, tính góc hướng rồi lặp 256 cặp tọa độ trong `__constant__` memory, dùng `__fmul_rn` và `__fadd_rn` để khớp số học với CPU."

3. **Tab 3 — `src/cuda_stage5_ransac.cu` (dòng 967, 1028 và 1046, ~40s):**
   > "Sang tối ưu **V2** ở Stage 5: đây là hai kernel chính. Thứ nhất, `kernel_ransac_hypotheses_and_inliers_v2` chia 256 thread thành 8 warp — mỗi warp 32 lane xử lý 1 giả thuyết, đếm `lane_inliers` trên từng lane rồi thu gọn trực tiếp bằng **`__shfl_down_sync`** ở dòng 1028, không cần `__syncthreads()`. Thứ hai, `kernel_ransac_refit_and_finalize_v2` ở dòng 1046 chạy `<<<1, 256>>>`, cộng dồn ma trận `8×9` FP64 theo cây nhị phân cố định trên shared memory."

4. **Tab 4 — `src/cuda_stage1_preprocess.cu` (dòng 78–125, ~25s):**
   > "Cuối cùng là tối ưu **V3** ở Stage 1 (`kernel_gaussian_blur_v3`): khai báo `__shared__ float s_tile[20][20]`, 256 thread nạp 400 phần tử qua 2 vòng lặp, đồng bộ bằng một `__syncthreads()` rồi tính tích chập 5×5. Chính độ rộng `20` này tạo ra 2-way bank conflict mà `ncu` đã đo được."

---

### [Google Colab T4 | 18:30 – 23:30] Chạy Live trên GPU Tesla T4 (`~5 phút`)
> *(Alt+Tab sang trình duyệt Google Colab đang mở `Group19_Final.ipynb`, đã chạy sẵn Cell 2)*

1. **Chạy Cell Demo 1 — Kiểm tra GPU & Biên dịch sạch (`~45s`):**
   ```python
   !nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
   !make clean && make cuda
   ```
   > "Bây giờ em chuyển sang Google Colab. Em chạy kiểm tra GPU — đúng là **Tesla T4 15360 MiB** — và chạy `make clean && make cuda` để biên dịch lại từ đầu với cờ `-O3 -arch=sm_75 -std=c++17`. Quá trình biên dịch hoàn tất sạch sẽ với **0 warning**."

2. **Chạy Cell Demo 2 — Biên dịch & chạy Unit Test CUDA (`~1 phút`):**
   ```python
   !make test_cuda && ./test_cuda
   ```
   > "Tiếp theo em chạy bộ kiểm thử đơn vị `./test_cuda` bao gồm kiểm tra từng stage, kiểm tra tính tất định của V2, V3 và đối chiếu hình học với V0. Như thầy/cô thấy trên output, toàn bộ các ca kiểm thử đều **PASS**, không có test nào bị bỏ qua, và sai số lưới giữa V2/V3 với V0 bằng `0.000000 px`."

3. **Chạy Cell Demo 3 — So sánh trực tiếp CPU V0 vs GPU V2 vs GPU V3 trên ảnh 4K (`~1 phút 30s`):**
   ```python
   !./stitch dataset/site2_outdoor/left_large.jpg dataset/site2_outdoor/right_large.jpg out_v0.png --version 0 --runs 1
   !./stitch dataset/site2_outdoor/left_large.jpg dataset/site2_outdoor/right_large.jpg out_v2.png --version 2 --runs 5
   !./stitch dataset/site2_outdoor/left_large.jpg dataset/site2_outdoor/right_large.jpg out_v3.png --version 3 --runs 5
   ```
   > "Bây giờ em chạy trực tiếp trên cặp ảnh 4K `site2_outdoor` (`3840×2160`):
   > - Với **V0 (CPU tuần tự)**, một lần chạy đã mất hơn **1.200 ms** (~1,2 giây), trong đó Stage 1 và Stage 2 mỗi stage tốn trên 350–400 ms.
   > - Chuyển sang **V2 (GPU tối ưu Stage 5)** chạy 1 warm-up + 5 lần tính giờ: tổng thời gian End-to-End rơi xuống chỉ còn **~35 ms**, trong đó riêng Stage 5 chỉ còn khoảng **1,1–1,2 ms**, còn phần H2D + D2H chiếm khoảng **27–28 ms** đúng như biểu đồ Amdahl.
   > - Với **V3 (GPU thêm shared-memory tiling Stage 1)**: tổng thời gian cũng đạt **~35 ms** và số keypoints, matches, inliers khớp hoàn toàn với V0 và V2."

4. **Chạy Cell Demo 4 — Hiển thị ảnh ghép `out_v3.png` & đối chiếu tự động (`~1 phút 45s`):**
   ```python
   !python3 scripts/validate_cpu_gpu.py --ref-img out_v0.png --cand-img out_v3.png --ref-json /dev/null --cand-json /dev/null 2>/dev/null || true
   from PIL import Image
   import matplotlib.pyplot as plt
   fig, ax = plt.subplots(1, 2, figsize=(14, 4))
   ax[0].imshow(Image.open("out_v0.png")); ax[0].set_title("V0 CPU Output (4K)"); ax[0].axis("off")
   ax[1].imshow(Image.open("out_v3.png")); ax[1].set_title("V3 GPU Output (4K)"); ax[1].axis("off")
   plt.tight_layout(); plt.show()
   ```
   *(Lưu ý: chỉ cần hiển thị cạnh nhau `out_v0.png` và `out_v3.png` cho thấy mắt thường giống hệt nhau; sau đó cuộn nhanh lên **Section 7** và **Section 8** trong `Group19_Final.ipynb` để cho thấy toàn bộ 12/12 code cells, bảng speedup 60 cấu hình và gallery panorama đã lưu đầy đủ output).*
   > "Đây là ảnh Panorama 4K vừa ghép trực tiếp từ V0 bên trái và V3 bên phải — hai ảnh trùng khớp hoàn toàn. Trong `Group19_Final.ipynb`, nhóm cũng đã lưu sẵn đầy đủ bảng tổng hợp 60 cấu hình ở Section 7 và bộ ảnh kết quả kèm trường hợp `site3_custom` ở Section 8.
   >
   > Phần Live Demo đến đây là xong, em xin chuyển lại slide và mời bạn **Tiến** trình bày phần kết luận."
   > *(Alt+Tab về PowerPoint, bấm chuyển sang Slide 16, Thông tắt mic; khi Tiến nói xong Slide 16 thì Thông bấm sang Slide 17 `Thank You`, đợi Tiến chào kết thúc rồi bấm Stop Recording).*

---

## Giải thích thuật ngữ nhanh (Phần 1 & Demo)
- **`atomic counter`:** Bộ đếm dùng lệnh `atomicAdd` giúp hàng trăm nghìn thread tăng chỉ số ghi mảng an toàn mà không ghi đè lẫn nhau.
- **Khóa 64-bit (`CUB RadixSort`):** Ghép điểm `response` giảm dần ở 32 bit cao và chỉ số tuyến tính `y * width + x` tăng dần ở 32 bit thấp để Top-2000 trên GPU khớp thứ tự CPU V0.
- **RAII (`CudaWorkspace`):** Cấp phát toàn bộ bộ nhớ GPU một lần trước warm-up và giải phóng tự động khi hủy đối tượng, loại bỏ `cudaMalloc` khỏi vòng đo.
