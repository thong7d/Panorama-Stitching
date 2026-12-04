# Kịch bản vấn đáp 10 phút — Nhóm 19 (`Group19_QA_10m.pptx`)

- **Người trình bày:** `[Tên người trình bày]` — **1 người nói trọn mạch 10 slide**
- **Thời lượng mục tiêu:** `09 phút 00 giây – 09 phút 30 giây` (trước khi bước vào hỏi đáp; trung bình ~1 phút/slide)
- **Tính đồng bộ:** Rút gọn trực tiếp 1-1 từ bộ 25 phút, dùng chung toàn bộ biểu đồ, sơ đồ kiến trúc và số liệu đo thực tế trên Tesla T4.

---

## Phần 1: Lời thoại chi tiết theo từng slide

### [Slide 1 | 00:00 – 00:50] Mở đầu và giới thiệu đề tài
> "Em xin chào thầy/cô. Em đại diện **Nhóm 19** (gồm Phạm Minh Thông, Nguyễn Lê Tấn Tiến và Đào Quốc Tuấn) xin trình bày tóm tắt đồ án môn **Lập trình song song (CSC14120)**: **Ghép ảnh Panorama trên CPU và GPU CUDA**.
>
> Về bài toán: khi ghép hai ảnh chồng lấn ở độ phân giải **4K (8,29 triệu pixel)**, phiên bản tuần tự một luồng trên CPU (**V0**) mất trung bình tới **1,27 giây** cho một cặp ảnh. Mục tiêu của nhóm là song song hóa toàn bộ pipeline lên GPU **NVIDIA Tesla T4**, giữ nguyên logic thuật toán để kiểm chứng tăng tốc công bằng qua các phiên bản **V1, V2, V3**."

---

### [Slide 2 | 00:50 – 01:55] Kiến trúc pipeline 6 giai đoạn và ma trận thực nghiệm
> "Trên slide là sơ đồ luồng dữ liệu 6 giai đoạn giữa Host và Device. Dữ liệu ảnh A và B chỉ truyền **H2D một lần** vào vùng nhớ GPU, chạy khép kín cả 6 Stage rồi truyền ảnh Panorama **D2H một lần** về Host:
> - **Stage 1–3** (chuyển xám/làm mượt Gaussian 5×5, phát hiện góc FAST-9 + NMS + Top-2000, tạo mô tả ORB 256-bit) chạy song song độc lập cho từng ảnh.
> - **Stage 4–6** đối chiếu khoảng cách Hamming bằng lệnh `__popc()`, chạy RANSAC 2.000 vòng tìm ma trận Homography 3×3 rồi warp/hòa trộn lên toàn bộ canvas.
>
> Nhóm đánh giá trên **60 cấu hình** (4 phiên bản × 5 bộ ảnh × 3 kích thước `720p`, `1080p`, `4K`), đo 1 warm-up + 5 lần tính giờ và bắt buộc GPU phải **tái lập chính xác kết quả CPU** trước khi đo tăng tốc."

---

### [Slide 3 | 01:55 – 02:55] Quản lý bộ nhớ: `CudaWorkspace` RAII và zero-malloc
> "Điểm nền tảng ở bản V1 là thiết kế **`CudaWorkspace`** theo nguyên tắc RAII. Thay vì gọi `cudaMalloc` và `cudaFree` trong từng lần chạy — gây nhiễu thời gian và đồng bộ ngầm — toàn bộ 6 nhóm vùng đệm của 6 Stage được cấp phát **một lần duy nhất** trước vòng warm-up (có kiểm tra giới hạn VRAM an toàn cho ảnh tới 4K).
>
> Giữa các lượt đo, hệ thống chỉ gọi `reset_counters()` để đặt lại các biến đếm nguyên tử trong O(1), giúp loại bỏ hoàn toàn chi phí cấp phát khỏi đường đo và đạt **0 bytes rò rỉ VRAM** qua kiểm tra Compute Sanitizer."

---

### [Slide 4 | 02:55 – 03:55] Kết quả V1 và phát hiện nút thắt Stage 5 (`38.09%`)
> "Khi chuyển từ CPU V0 sang GPU V1, tốc độ End-to-End đã tăng mạnh từ **27× đến 33,8×** (ảnh 4K giảm từ 1268 ms còn 37,5 ms).
>
> Tuy nhiên, profiling trên Tesla T4 cho thấy **Stage 5 (RANSAC + Refit)** chiếm tỷ trọng lớn nhất trong thời gian kernel của V1: tới **49,58% ở 1080p** và trung bình **38,09%**. Soi bằng **Nsight Systems (`nsys`)**, nhóm phát hiện hai kernel trong Stage 5 — đặc biệt là `kernel_ransac_refit_and_finalize` — đang chạy ở cấu hình **`<<<1, 1>>>`**: chỉ **1 trong 2.560 nhân CUDA** làm việc tuần tự trên ma trận FP64 (vốn chỉ đạt 1/32 tốc độ FP32 trên T4). Đây là mục tiêu tối ưu cho phiên bản V2."

---

### [Slide 5 | 03:55 – 05:05] Tối ưu V2: song song mức warp và refit 256 thread
> "Ở **V2**, nhóm giữ nguyên cơ chế sinh mẫu LCG seed 42 để khớp V0 nhưng thay đổi triệt để hai phần nặng nhất của Stage 5:
> - Bước đánh giá 2.000 giả thuyết dùng cấu hình `<<<250, 256>>>`, tức **1 warp (32 thread) / giả thuyết**, cộng tổng inlier trực tiếp trong thanh ghi bằng **`__shfl_down_sync`** mà không cần `__syncthreads()`.
> - Bước Refit cuối nâng cấp từ `<<<1, 1>>>` lên **`<<<1, 256>>>`**, dùng 256 thread tích lũy ma trận hệ phương trình 8×9 FP64 theo **cây nhị phân cố định thứ tự** trên shared memory — vừa nhanh, vừa **khớp từng bit** với CPU vì không dùng `atomicAdd` số thực.
>
> Nhờ đó, riêng **Stage 5 tăng tốc 2,0× đến 2,8×**, đưa E2E đạt 32,6×–34,7× so với V0."

---

### [Slide 6 | 05:05 – 06:20] Tối ưu V3: shared-memory tiling `20×20` và bài học `ncu`
> "Sau V2, profiling `nsys` trên V2 ở ảnh 4K chỉ ra **Stage 1 (`kernel_gaussian_blur`)** leo lên đứng **#1** với **22,0% thời gian GPU**, kèm nghẽn `LG Throttle = 15,75` do mỗi pixel đọc lặp 25 lần từ Global Memory.
>
> Ở **V3**, nhóm cô lập đúng 1 ý tưởng tối ưu: mỗi block `16×16` nạp hợp tác khối tile **`20×20` (`1,6 KB` shared memory, kèm halo 2px)** một lần vào `s_tile[20][20]`, giảm số lần đọc Global lý thuyết xuống 16 lần.
>
> Kết quả thực đo rất đáng chú ý: dưới **Nsight Compute (`ncu`)**, số yêu cầu đọc Global giảm đúng **93,5%** và hết `LG Throttle`, nhưng thời gian kernel blur 4K lại chậm nhẹ (**1,363 → 1,383 ms**). Nguyên nhân có 2 điểm phần cứng:
> 1. Trên T4, bản V2 đã đạt **tỷ lệ trúng cache L1/TEX tới 90,3%** nên việc đọc lân cận vốn đã rất rẻ.
> 2. Tile rộng 20 cột (`stride = 20`) làm một warp phủ 2 hàng gây ra **6,48 triệu xung đột bank 2-way** trên 4 bank (`b` đụng `b+20 mod 32`), chuyển nút thắt sang **`MIO Throttle` (15,87 chu kỳ/lệnh)** cộng thêm rào cản đồng bộ."

---

### [Slide 7 | 06:20 – 07:35] Tổng hợp hiệu năng `35,3×` và nút thắt PCIe `77,5%`
> "Nhìn tổng thể từ V0 đến V3 trên 5 bộ ảnh: thời gian End-to-End đạt mức tăng tốc **33,01× (720p)**, **34,27× (1080p)** và **35,26× (4K)** — trong khi riêng thời gian GPU kernel ở 4K giảm từ 1265,9 ms xuống chỉ còn **7,86 ms (nhanh gấp 161,13×)**.
>
> Khoảng cách giữa 161× (kernel) và 35× (E2E) được giải thích bởi **định luật Amdahl** ở biểu đồ bên phải: tại độ phân giải 4K, thời gian chép dữ liệu **H2D + D2H qua bus PCIe mất 27,86 ms**, chiếm tới **77,5%** tổng thời gian chạy! Dù có tối ưu toàn bộ 6 kernel về 0 ms thì tốc độ E2E 4K cũng chỉ tăng thêm tối đa **1,28×**."

---

### [Slide 8 | 07:35 – 08:35] Kiểm chứng tính đúng đắn và kết quả hình ảnh
> "Về tính đúng đắn, cả 3 bản GPU V1, V2, V3 đều **tái lập chính xác kết quả CPU V0 trên toàn bộ 15 cặp ảnh thử nghiệm**: sai số hình học `grid_rmse = 0.000000 px`, `SSIM >= 0.999959`, `coverage IoU = 1.0000`, sai số trên bộ ảnh `synthetic` có nghiệm chuẩn nhỏ hơn 0,5 px; đồng thời kiểm tra **Compute Sanitizer** trên 7 kịch bản (memcheck, racecheck, synccheck) đều cho 0 lỗi và 0 rò rỉ VRAM.
>
> Về mặt hình ảnh, bộ `synthetic` ghép rất khít (lệch dư 0,17 px), còn trường hợp ít đặc trưng `site3_custom` ở 4K được ghi nhận trung thực là độ tin cậy thấp (`LOW_CONFIDENCE`, chỉ 8/15 cặp khớp hợp lệ < 12 ở cả CPU và GPU do bộ lọc hình học bảo thủ của baseline V0)."

---

### [Slide 9 | 08:35 – 09:15] Kết luận và hướng mở rộng (V4+)
> "Tóm lại, đồ án đã áp dụng thành công quy trình tối ưu hóa dựa trên profiling trong lập trình song song, xây dựng pipeline 6 giai đoạn không rò rỉ VRAM đạt tốc độ >35× ở 4K, đồng thời lý giải tường tận cả tối ưu dương (V2) lẫn tối ưu trung tính (V3) ở mức chỉ số phần cứng.
>
> Hướng phát triển tiếp theo (V4+) của nhóm là dùng **Pinned Memory + CUDA Streams** để phá nút thắt PCIe 77,5% và thêm **padding `s_tile[20][21]`** để xóa xung đột bank ở Stage 1."

---

### [Slide 10 | 09:15 – 09:25] Thank You
> *(Chuyển sang Slide 10 — chỉ hiển thị `Thank You`)*
>
> "Em xin cảm ơn thầy/cô đã lắng nghe và sẵn sàng trả lời các câu hỏi vấn đáp ạ!"

---

## Phần 2: Thuật ngữ cốt lõi và câu hỏi vấn đáp dự kiến

### A. Thuật ngữ cần nói trôi chảy
- **`__shfl_down_sync`:** Cộng gọn giá trị trực tiếp giữa 32 thread trong cùng 1 warp qua thanh ghi, nhanh hơn shared memory và bỏ được `__syncthreads()`.
- **Xung đột bank 2-way (2-way bank conflict):** Hai địa chỉ shared memory trong cùng warp rơi vào cùng bank (`mod 32`), buộc GPU phục vụ tuần tự thành 2 wavefront → giảm đôi băng thông.
- **`LG Throttle` vs `MIO Throttle`:** Nghẽn hàng đợi truy xuất Global Memory chuyển thành nghẽn hàng đợi Shared Memory IO.
- **Pinned memory và CUDA streams:** Khóa trang RAM để DMA qua PCIe nhanh tối đa và chạy chồng lấp việc chép ảnh với thực thi kernel.

### B. Bộ 6 câu hỏi vấn đáp dự kiến và gợi ý trả lời ngắn (30–45s/câu)

1. **Hỏi: Tại sao kết quả V3 chậm hơn hoặc ngang V2 mà nhóm vẫn giữ trong báo cáo? Có phải code V3 bị sai?**
   - *Đáp:* Không sai về thuật toán (ảnh PNG đầu ra khớp từng bit với V2, `SSIM = 1.000000` và Compute Sanitizer không báo lỗi nào). Kết quả âm/trung tính ở V3 là hệ quả tất yếu của phần cứng T4 mà nhóm chứng minh được bằng `ncu`: V2 đã trúng `90.3%` L1/TEX cache, trong khi `s_tile[20][20]` có stride 20 gây xung đột bank 2-way (6,48 triệu lần) và thêm barrier/chia chỉ số. Báo cáo trung thực kết quả đo và phân tích gốc rễ bằng profiler là chuẩn mực kỹ thuật của đồ án.

2. **Hỏi: Sửa bank conflict ở V3 như thế nào?**
   - *Đáp:* Chỉ cần thêm 1 cột đệm (**padding**) khai báo `__shared__ float s_tile[20][21];` để `stride = 21` (khi đó `21 mod 32 = 21`, 16 cột đầu và 16 cột sau thuộc hai hàng trong warp sẽ rơi vào các bank hoàn toàn lệch nhau, không đụng 4 bank `0..3`), hoặc đổi kích thước block từ `16×16` sang `32×8` để 1 warp chỉ nằm gọn trên 1 hàng.

3. **Hỏi: Tại sao ở 4K các bạn chỉ đạt 35× E2E dù kernel đạt 161×? Sao không dùng CUDA Streams ngay?**
   - *Đáp:* Theo định luật Amdahl, ở 4K phần H2D + D2H qua PCIe mất `27.86 ms` (`77.5%` E2E). Trong khuôn khổ các phiên bản V0→V3, nhóm tách bạch từng phiên bản chỉ mang **1 tối ưu duy nhất trên kernel** (`V2` tối ưu Stage 5, `V3` tối ưu Stage 1) để đo đạc khoa học xem đóng góp của từng ý tưởng là bao nhiêu, tránh trộn nhiều kỹ thuật cùng lúc. `Pinned Memory + CUDA Streams` là bước ưu tiên #1 cho V4+.

4. **Hỏi: Làm sao đảm bảo tính xác định (bit-exact) khi hàng ngàn thread CUDA chạy song song ở Stage 2 và Stage 5?**
   - *Đáp:* Có 3 điểm khóa: (1) Ở Stage 2 Top-K, dùng khóa 64-bit `(score, -y, -x)` với `CUB DeviceRadixSort` để các điểm bằng điểm không bị xáo trộn; (2) Ở Stage 5 sinh mẫu RANSAC, giữ nguyên chuỗi LCG `seed=42` tạo bảng `2000×4` cố định; (3) Ở bước Refit FP64, **không dùng `atomicAdd` số thực** mà dùng cây nhị phân cố định thứ tự cộng trên shared memory, nên ma trận `H` hoàn toàn bất biến giữa mọi lần chạy.

5. **Hỏi: Vì sao 12 cấu hình ảnh thật đều dùng `translation_fallback` thay vì `homography`?**
   - *Đáp:* Do hàm kiểm tra hợp lệ hình học (`homography_geometry_plausible`) của baseline V0 đặt ngưỡng khắt khe (`area_scale <= 3.0`), nên loại các ma trận phối cảnh của ảnh chụp thực tế góc hơi rộng và lùi về mô hình tịnh tiến `translation_fallback`. Vì yêu cầu V1–V3 phải giữ nguyên logic và khớp đầu ra CPU V0 trên cả 15 cặp ảnh thử nghiệm, cả 3 bản GPU đều tái lập chính xác cơ chế này; thay đổi ngưỡng đó thuộc phần cải tiến thuật toán về sau chứ không nằm trong phần tối ưu song song.

6. **Hỏi: Nếu ảnh đầu vào lớn hơn 4K thì `CudaWorkspace` xử lý thế nào?**
   - *Đáp:* `CudaWorkspace` khóa trần kích thước tối đa an toàn ở mức `MAX_IMG_W = 3840, MAX_IMG_H = 2160` (và canvas tối đa `16×` số pixel gốc) kèm bước kiểm tra VRAM thực tế trước khi cấp phát. Điều này ngăn tràn VRAM hoặc cấp phát vô hạn khi homography bị méo, và sẽ trả về mã lỗi sạch nếu vượt ngưỡng thiết kế.
