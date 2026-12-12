# Kịch bản vấn đáp 10 phút — Nhóm 19 (`Group19_QA_10m.pptx`)

- **Người trình bày:** `[Tên người trình bày]` — **1 người nói trọn mạch 10 slide**
- **Thời lượng mục tiêu:** `09 phút 00 giây – 09 phút 30 giây` (trước khi bước vào hỏi đáp; trung bình ~1 phút/slide)
- **Nguyên tắc đồng bộ:** Mọi số liệu và ý chính trong lời thoại đều bám sát 1-1 nội dung hiển thị trực tiếp trên từng slide tương ứng của `Group19_QA_10m.pptx`.

---

## Phần 1: Lời thoại chi tiết theo từng slide

### [Slide 1 | 00:00 – 00:50] Mở đầu và giới thiệu đề tài
> "Em xin chào thầy/cô. Em đại diện **Nhóm 19** — gồm Phạm Minh Thông, Nguyễn Lê Tấn Tiến và Đào Quốc Tuấn — xin trình bày tóm tắt đồ án môn **Lập trình song song (CSC14120)**: **Ghép ảnh Panorama trên CPU và GPU CUDA**.
>
> Trong đồ án này, nhóm xây dựng kiến trúc pipeline 6 giai đoạn, thiết kế quản lý bộ nhớ RAII và thực hiện tối ưu hóa dựa trên profiling từ phiên bản tuần tự **V0** đến các phiên bản GPU **V1, V2, V3**. Toàn bộ thực nghiệm được đo trên **NVIDIA Tesla T4 (16 GB)**, CUDA 13.0 với **60 cấu hình** (4 phiên bản × 5 bộ ảnh × 3 kích thước)."

---

### [Slide 2 | 00:50 – 01:55] Kiến trúc pipeline 6 giai đoạn và luồng dữ liệu Host ↔ Device
> "Trên slide là luồng dữ liệu tổng quan từ Host (CPU) đến Device (GPU). Dữ liệu ảnh A và ảnh B (từ `1280×720` lên tới `4K`) chỉ truyền **H2D một lần** vào vùng nhớ GPU `CudaWorkspace`, thực thi liên tiếp cả 6 giai đoạn trên VRAM rồi mới truyền ảnh Panorama **D2H một lần** về Host:
> - **Stage 1 đến Stage 3** có thể xử lý độc lập trên từng ảnh; bản hiện tại gọi tuần tự trên cùng stream: chuyển xám + Gaussian 5×5 (block `16×16`), FAST-9 + NMS + Top-2000 bằng CUB, rồi ORB 256-bit (**1 thread/keypoint, block 128 threads**).
> - **Stage 4 đến Stage 6** gộp hai nhánh: so khớp Hamming 256-bit bằng lệnh `__popc()` với ngưỡng Lowe `0.75`, chạy RANSAC `2.000` giả thuyết (`seed = 42`) và tinh chỉnh ma trận biến đổi `3×3`, kiểm tra kích thước canvas an toàn (`<= 16×`), rồi warp song tuyến tính và hòa trộn biên trên toàn bộ canvas."

---

### [Slide 3 | 01:55 – 02:55] Quản lý bộ nhớ: `CudaWorkspace` RAII và zero-malloc trong vòng đo
> "Để phép đo hiệu năng sạch và không bị nhiễu bởi chi phí cấp phát hệ thống, nhóm thiết kế **`CudaWorkspace`** theo chuẩn RAII trong C++.
>
> Như so sánh ở nửa trên slide: thay vì gọi `cudaMalloc` và `cudaFree` lặp đi lặp lại trong mỗi lần chạy, toàn bộ 6 nhóm vùng đệm của 6 Stage (từ ảnh nguồn, mảng grayscale/blur, bộ nhớ nháp CUB, keypoint/descriptor, bảng giả thuyết RANSAC đến vùng đệm panorama hỗ trợ tối đa ảnh 4K `8,29 triệu pixel`) đều được cấp phát **một lần duy nhất** trước vòng `warm-up (1x)` và tái sử dụng cho cả `5` lần đo tính giờ.
>
> Giữa các lượt đo, hệ thống chỉ gọi `reset_counters()` để đặt lại các **`atomic counter`** về 0 trong `O(1)`, sau cùng giải phóng trọn bộ trong `free_all()`, đạt trạng thái **0 bytes rò rỉ VRAM** qua Compute Sanitizer."

---

### [Slide 4 | 02:55 – 04:00] Đánh giá V0 → V1 và phát hiện nút thắt Stage 5 (`36.49%` gộp Medium+Large)
> "Khi chuyển toàn bộ 6 giai đoạn từ CPU tuần tự V0 sang bản CUDA cơ bản V1, tốc độ End-to-End trung bình trên 5 bộ ảnh tăng mạnh: ở Small giảm từ `217,4` xuống `8,06 ms` (**27,0×**), ở Medium từ `381,0` xuống `13,70 ms` (**27,8×**), và ở 4K Large giảm từ `1268,3 ms` (~1,27 giây) xuống còn `37,49 ms` (**33,8×**).
>
> Trong phiên `v3p3-20261201T073733Z`, Stage 5 chiếm **52,12%** kernel ở 1080p và **26,64%** ở 4K. Tỷ trọng gộp theo tổng thời gian hai cỡ là **36,49%**; đây không phải trung bình cộng hai tỷ lệ.
>
> Dùng **Nsight Systems (`nsys`)**, nhóm xác định kernel gây nghẽn chính là `kernel_ransac_refit_and_finalize` chạy với cấu hình **`<<<1, 1>>>`**, chiếm tới **57,8%** thời gian GPU ở 1080p — tức chỉ **1 trên 2.560 nhân CUDA** làm việc tuần tự trên ma trận `8×9` kiểu **FP64** (vốn chỉ đạt tốc độ bằng 1/32 FP32 trên T4), cộng thêm `2.000` block đếm inlier phải gọi `__syncthreads()` liên tục. Do đó nhóm chọn Stage 5 làm mục tiêu tối ưu cho **V2**."

---

### [Slide 5 | 04:00 – 05:05] Tối ưu V2 (Stage 5): song song mức warp và refit 256 thread
> "Trên slide là so sánh trực tiếp cấu trúc Stage 5 giữa V1 và V2. Nhóm giữ nguyên cơ chế sinh mẫu LCG `seed = 42` nhưng thay đổi triệt để cả 3 bước:
> - Bước sinh mẫu giữ 4 chỉ số trong thanh ghi `chosen[4]`, chỉ ghi ra Global Memory đúng 1 lần thay vì đọc/ghi liên tục.
> - Bước đánh giá `2.000` giả thuyết chuyển sang cấu hình **`<<<250, 256>>>`** (`8` warp mỗi block, vừa đúng `1` warp `32` thread cho mỗi giả thuyết), cộng tổng inlier trực tiếp qua thanh ghi bằng **`__shfl_down_sync()`** mà không cần `__syncthreads()`.
> - Bước refit cuối nâng từ `<<<1, 1>>>` lên **`<<<1, 256>>>`**, chia việc tích lũy ma trận `8×9` FP64 cho 256 thread theo **cây nhị phân cố định thứ tự** trên shared memory nên vừa nhanh vừa **khớp từng bit** với CPU V0.
>
> Kết quả ở dòng tổng kết bên dưới: riêng **Stage 5** giảm từ `3,090 ms` xuống **`1,118 ms`** (nhanh hơn **2,76×** ở 1080p) và từ `2,504 ms` xuống **`1,269 ms`** (**1,97×** ở 4K)."

---

### [Slide 6 | 05:05 – 06:20] Tối ưu V3 (Stage 1): shared-memory tiling `20×20` và phân tích `ncu`
> "Như dòng dẫn ở đầu slide, sau khi V2 giải quyết xong Stage 5, **Stage 1 (`Gaussian blur 5×5`)** trở thành điểm nghẽn chính ở ảnh 4K với nghẽn nạp dữ liệu `LG Throttle = 15,75` chu kỳ/lệnh (như cột V2 trong bảng bên phải).
>
> Vì vậy ở **V3**, nhóm thử áp dụng kỹ thuật **shared-memory tiling `20×20`** (khung trên bên trái): mỗi block `16×16` (`256` thread) nạp hợp tác khối `20×20` gồm viền halo 2 pixel (`400` phần tử `float`, tốn `1,6 KB` shared memory/block) qua 2 vòng nạp vào `s_tile[20][20]`, giảm số lần đọc Global từ `25` xuống `1,56` lần/pixel.
>
> Bảng **Nsight Compute (`ncu`)** bên phải cho thấy kết quả thực tế rất đáng chú ý:
> - Số yêu cầu đọc Global giảm đúng **93,5%** (`6,48 triệu → 421.200`) và nghẽn `LG Throttle` giảm về gần `0`.
> - Tuy nhiên, thời gian kernel blur 4K lại chậm nhẹ (**`1,363 → 1,383 ms`**, `+1,5%`) vì hai lý do phần cứng trên Tesla T4: thứ nhất, V2 vốn đã đạt **tỷ lệ trúng cache L1/TEX tới `90,3%`**; thứ hai, độ rộng hàng `stride = 20` khiến 1 warp phủ 2 hàng đụng độ trên 4 bank `0..3` (`6,48 triệu` **xung đột bank 2-way**), làm nghẽn chuyển sang **`MIO Throttle` (`15,87`) + `Barrier` (`3,73`)**, kéo số chu kỳ/lệnh tăng từ `22,5` lên `30,6`."

---

### [Slide 7 | 06:20 – 07:35] Tổng hợp hiệu năng (`35,3×`) và nút thắt PCIe ở 4K (`77,5%`)
> "Nhìn tổng thể quá trình từ V0 đến V3 ở hai biểu đồ phía trên và hai khung tổng kết bên dưới (trung bình 5 bộ ảnh):
> - Tốc độ End-to-End đạt **33,01×** ở Small (`217,4 → 6,59 ms`), **34,27×** ở Medium (`381,0 → 11,12 ms`) và **35,26×** ở 4K (`1268,3 → 35,97 ms`).
> - Đáng chú ý, nếu chỉ tính riêng thời gian **GPU kernel** ở 4K thì đã tăng tốc tới **161,1×** (chỉ còn `7,86 ms`, chiếm `21,8%` tổng thời gian).
>
> Biểu đồ phân rã bên phải giải thích khoảng cách giữa `161×` (kernel) và `35,3×` (E2E) theo **định luật Amdahl**: ở 4K, riêng việc sao chép dữ liệu **H2D + D2H qua bus PCIe mất `27,86 ms`**, chiếm tới **77,5%** tổng thời gian! Ngay cả khi toàn bộ 6 kernel giảm về `0 ms`, tốc độ E2E ở 4K cũng chỉ tăng thêm tối đa **1,28×**. Vì vậy bước tiếp theo (V4+) phải dùng **Pinned Memory + CUDA Streams** để chồng lấp sao chép và tính toán."

---

### [Slide 8 | 07:35 – 08:35] Kiểm chứng tính đúng đắn CPU ≡ GPU và kết quả hình ảnh
> "Về kiểm chứng tính đúng đắn, cả 3 bản GPU V1, V2, V3 đều **tái lập chính xác đầu ra của CPU V0 trên cả 15/15 cặp ảnh (5 cảnh × 3 kích thước)**: sai số lưới tọa độ bằng `0.000 px`, chỉ số tương đồng cấu trúc `SSIM >= 0.999959`, độ phủ khung hình `IoU = 1.000`. Trên bộ ảnh giả lập `synthetic` có nghiệm chuẩn, sai số đạt `0,496 / 0,319 / 0,238 px` (nhỏ hơn ngưỡng `0,1%` đường chéo ảnh). Đồng thời **Compute Sanitizer** (`memcheck`, `racecheck`, `synccheck`) xác nhận 0 lỗi truy cập bộ nhớ, 0 rò rỉ VRAM và 0 xung đột đồng bộ.
>
> Về mặt hình ảnh: bộ ảnh giả lập `synthetic` (4K) ghép rất khít với độ lệch vùng nối chỉ `0,17 px`; còn ảnh hành lang lưới lặp `site3_custom` (4K) chỉ có `8/15` inlier hợp lệ (`< 12`) nên xuất hiện bóng đôi và được gắn nhãn độ tin cậy thấp. Ở 12 cấu hình của 4 cảnh chụp thực tế, do bộ lọc hình học bảo thủ của baseline V0 nên hệ thống dùng phương án dự phòng tịnh tiến — và V1, V2, V3 đều tái lập đồng nhất hành vi này."

---

### [Slide 9 | 08:35 – 09:15] Kết luận và hướng phát triển tiếp theo (V4+)
> "Tóm lại, nhóm rút ra 4 bài học chính về lập trình song song: profiling (`nsys`) giúp xác định đúng nút thắt `<<<1,1>>>` để tăng tốc Stage 5 tới `2,76×`; quản lý bộ nhớ `CudaWorkspace` RAII giúp phép đo sạch và không rò rỉ VRAM; tối ưu bộ nhớ chia sẻ cần kiểm chứng bằng chỉ số phần cứng `ncu` để tránh bank conflict; và định luật Amdahl cho thấy PCIe chiếm `77,5%` ở 4K.
>
> Hướng phát triển tiếp theo (V4+) gồm 3 điểm: dùng **Pinned Host Memory + CUDA Streams** để giảm nút thắt PCIe; thêm cột đệm **`s_tile[20][48]`** (hoặc block `32×8` và bộ lọc tách 1D) để xóa xung đột bank ở Stage 1; và mở rộng ngưỡng diện tích hợp lệ ở Stage 5 cho ảnh chụp thực tế góc rộng."

---

### [Slide 10 | 09:15 – 09:25] Thank You
> *(Chuyển sang Slide 10 — chỉ hiển thị `Thank You`)*
>
> "Em xin cảm ơn thầy/cô đã lắng nghe và sẵn sàng trả lời các câu hỏi vấn đáp ạ!"

---

## Phần 2: Thuật ngữ cốt lõi và câu hỏi vấn đáp dự kiến

### A. Thuật ngữ cần nói trôi chảy
- **`atomic counter`:** Bộ đếm dùng lệnh `atomicAdd` để hàng trăm nghìn thread tăng chỉ số ghi mảng an toàn mà không ghi đè lẫn nhau.
- **`__shfl_down_sync`:** Cộng gọn giá trị trực tiếp giữa 32 thread trong cùng 1 warp qua thanh ghi, nhanh hơn shared memory và bỏ được `__syncthreads()`.
- **Xung đột bank 2-way (2-way bank conflict):** Hai địa chỉ shared memory trong cùng warp rơi vào cùng bank (`địa chỉ mod 32`), buộc GPU phục vụ tuần tự thành 2 wavefront → giảm đôi băng thông.
- **`LG Throttle` vs `MIO Throttle`:** Nghẽn hàng đợi truy xuất Global Memory chuyển thành nghẽn hàng đợi Shared Memory IO.
- **Pinned memory và CUDA streams:** Khóa trang RAM (`cudaMallocHost`) để DMA qua PCIe nhanh tối đa và chạy chồng lấp về mặt thời gian giữa truyền dữ liệu (`H2D/D2H`) với thực thi kernel.

### B. Bộ 6 câu hỏi vấn đáp dự kiến và gợi ý trả lời ngắn (30–45s/câu)

1. **Hỏi: Tại sao kết quả V3 chậm hơn hoặc ngang V2 mà nhóm vẫn giữ trong báo cáo? Có phải code V3 bị sai?**
   - *Đáp:* Không sai về thuật toán (ảnh PNG đầu ra khớp từng bit với V2, `SSIM = 1.000000` và Compute Sanitizer không báo lỗi nào). Kết quả âm/trung tính ở V3 là hệ quả tất yếu của phần cứng T4 mà nhóm chứng minh được bằng `ncu`: V2 đã trúng `90.3%` L1/TEX cache, trong khi `s_tile[20][20]` có stride 20 gây xung đột bank 2-way (`6,48 triệu` lần) và thêm barrier/chia chỉ số. Báo cáo trung thực kết quả đo và phân tích gốc rễ bằng profiler là chuẩn mực kỹ thuật của đồ án.

2. **Hỏi: Sửa bank conflict ở V3 như thế nào?**
   - *Đáp:* Có 2 cách: (1) Khai báo padding `__shared__ float s_tile[20][48];` để `stride = 48` (`48 mod 32 = 16`), khi đó hàng đầu dùng bank `0..15` còn hàng sau trong cùng warp dùng đúng bank `16..31`, lệch nhau hoàn toàn; hoặc (2) Đổi kích thước block từ `16×16` sang `32×8` để 1 warp 32 thread nằm gọn trên cùng 1 hàng (32 cột liên tiếp luôn rơi vào 32 bank khác nhau).

3. **Hỏi: Tại sao ở 4K các bạn chỉ đạt 35× E2E dù kernel đạt 161×? Sao không dùng CUDA Streams ngay?**
   - *Đáp:* Theo định luật Amdahl, ở 4K phần H2D + D2H qua PCIe mất `27.86 ms` (`77.5%` E2E). Trong khuôn khổ các phiên bản V0→V3, nhóm tách bạch từng phiên bản chỉ mang **1 tối ưu duy nhất trên kernel** (`V2` tối ưu Stage 5, `V3` tối ưu Stage 1) để đo đạc khoa học đóng góp của từng ý tưởng, tránh trộn nhiều kỹ thuật cùng lúc. `Pinned Memory + CUDA Streams` là bước ưu tiên #1 cho V4+.

4. **Hỏi: Làm sao đảm bảo tính xác định (bit-exact) khi hàng ngàn thread CUDA chạy song song ở Stage 2 và Stage 5?**
   - *Đáp:* Có 3 điểm khóa: (1) Ở Stage 2 Top-K, dùng khóa 64-bit ghép `(response giảm dần ở 32 bit cao, chỉ số tuyến tính y * width + x tăng dần ở 32 bit thấp)` với `CUB DeviceRadixSort` để các điểm bằng điểm không bị xáo trộn; (2) Ở Stage 5 sinh mẫu RANSAC, giữ nguyên chuỗi LCG `seed = 42` tạo bảng `2000×4` cố định; (3) Ở bước Refit FP64, **không dùng `atomicAdd` số thực** mà dùng cây nhị phân cố định thứ tự cộng trên shared memory, nên ma trận `H` hoàn toàn bất biến giữa mọi lần chạy.

5. **Hỏi: Vì sao 12 cấu hình ảnh thật đều dùng `translation_fallback` thay vì `homography`?**
   - *Đáp:* Nhóm có 5 bộ ảnh × 3 kích thước = 15 cấu hình (3 cấu hình `synthetic` dùng `homography`, 12 cấu hình của 4 cảnh chụp thật dùng `translation_fallback`). Lý do là hàm kiểm tra hình học (`homography_geometry_plausible`) của baseline V0 đặt ngưỡng diện tích khắt khe (`area_scale <= 3.0`), nên loại các ma trận phối cảnh của ảnh chụp thực tế góc rộng và chuyển sang mô hình tịnh tiến dự phòng. Vì yêu cầu V1–V3 phải tái lập chính xác logic và đầu ra CPU V0 trên cả 15 cặp ảnh, cả 3 bản GPU giữ nguyên cơ chế này.

6. **Hỏi: Nếu ảnh đầu vào lớn hơn 4K thì `CudaWorkspace` xử lý thế nào?**
   - *Đáp:* `CudaWorkspace` khóa trần kích thước tối đa an toàn ở mức `MAX_IMG_W = 3840, MAX_IMG_H = 2160` (và canvas tối đa `16×` số pixel gốc) kèm bước kiểm tra VRAM thực tế trước khi cấp phát. Điều này ngăn tràn VRAM hoặc cấp phát vô hạn khi homography bị méo, và sẽ trả về mã lỗi sạch nếu vượt ngưỡng thiết kế.
