# Kịch bản Thuyết trình Video 25 phút — Lượt 2: Đào Quốc Tuấn (`23120392`)

- **Slide phụ trách:** `Slide 7 → Slide 11` (trong `Group19_Presentation_25m.pptx`)
- **Thời lượng mục tiêu:** `08 phút 00 giây` (`08:30 – 16:30`, tốc độ nói tự nhiên ~135 từ/phút)
- **Vai trò trong video:** Phân tích điểm nghẽn dựa trên profiling (`nsys`, `ncu`), trình bày quá trình tối ưu V2 (Stage 5) và V3 (Stage 1) cùng bài học vi kiến trúc Turing.

---

## Phần 1: Lời thoại chi tiết theo từng Slide

### [Slide 7 | 08:30 – 10:00] Hiệu năng V0 → V1 & Phát hiện Nút thắt Stage 5 (`38.09%`)
> "Cảm ơn phần giới thiệu của Thông. Tiếp theo, mình xin trình bày kết quả của bản GPU cơ bản V1 và cách nhóm dùng công cụ profiling để tìm ra hai vòng tối ưu V2 và V3.
>
> Nhìn vào biểu đồ phân rã thời gian tính toán ở bên trái: từ **V0 trên CPU** sang **V1 trên GPU**, tổng thời gian End-to-End đã giảm mạnh — cụ thể ở ảnh 4K giảm từ **1268 ms xuống còn 37,5 ms**, tương đương tăng tốc **33,8 lần**.
>
> Tuy nhiên, khi đo thời gian từng stage trên **kernel_total** của V1 bằng CUDA events, nhóm phát hiện **Stage 5 (RANSAC + Refit)** lại là stage chậm nhất, chiếm tới **49,58%** ở ảnh 1080p và trung bình **38,09%** trên Medium và Large.
>
> Nhóm tiếp tục dùng **NVIDIA Nsight Systems (`nsys`)** soi xuống mức kernel thì thấy kernel gây nghẽn chính là `kernel_ransac_refit_and_finalize` chạy với cấu hình **`<<<1, 1>>>`**, chiếm tới **57,8%** tổng thời gian GPU ở 1080p! Trên Tesla T4 có 2.560 nhân CUDA nhưng lúc đó chỉ có **1 nhân duy nhất** chạy lặp qua toàn bộ tập match, cộng thêm phép tích lũy số thực chính xác kép FP64 mà phần cứng T4 chỉ đạt tốc độ bằng 1/32 so với FP32. Đồng thời, kernel đếm inlier dùng 2.000 block nhỏ và phải gọi `__syncthreads()` liên tục. Đây chính là lý do nhóm chọn Stage 5 làm mục tiêu tối ưu cho **V2**."

---

### [Slide 8 | 10:00 – 11:40] Tối ưu V2 (Stage 5): Warp-per-Hypothesis & Tree Refit
> "Ở phiên bản **V2**, ý tưởng cốt lõi của nhóm là xóa bỏ hoàn toàn nút thắt 1-thread và giảm đồng bộ mức block bằng kỹ thuật song song mức **Warp** và **Binary Tree Reduction**:
> - Thứ nhất, ở bước sinh 4 điểm mẫu (`generate_samples_v2`), dù vẫn giữ vòng lặp sinh số ngẫu nhiên LCG `seed=42` để khớp 100% tập mẫu của CPU, nhóm đưa 4 chỉ số đang chọn vào thanh ghi `chosen[4]` thay vì đọc/ghi liên tục ra Global Memory.
> - Thứ hai, ở bước đánh giá 2.000 giả thuyết (`hypotheses_and_inliers_v2`), thay vì phóng 2.000 block rời rạc, nhóm gom **8 warp trong 1 block 256 thread** (tổng cộng chỉ 250 block). Mỗi **warp 32 thread** chịu trách nhiệm trọn vẹn một giả thuyết; 32 thread chia nhau chấm điểm các match và cộng tổng inlier trực tiếp trong thanh ghi bằng lệnh **`__shfl_down_sync`**, loại bỏ hoàn toàn `__syncthreads()` và shared memory reduction ở bước này.
> - Thứ ba — và quan trọng nhất — kernel `refit_and_finalize_v2` được nâng cấp từ **`<<<1, 1>>>` lên `<<<1, 256>>>`**. Cả 256 thread cùng tham gia chuẩn hóa Hartley và cộng dồn ma trận hệ phương trình 8×9 FP64 theo **cây nhị phân cố định thứ tự** trên shared memory. Vì không dùng `atomicAdd` số thực — vốn dễ sai số dấu phẩy động khi thứ tự cộng thay đổi — kết quả ma trận H ở V2 **khớp từng bit (bit-exact)** với V0 qua mọi lần chạy."

---

### [Slide 9 | 11:40 – 13:10] Kết quả V2 & Profiling bước tiếp theo (`nsys` ở 4K)
> "Kết quả thực nghiệm ở biểu đồ bên trái khẳng định chiến lược V2 đi đúng hướng: riêng **Stage 5 đã tăng tốc 2,04 lần ở Small, 2,76 lần ở Medium và 1,97 lần ở Large**. Nhờ đó, tốc độ End-to-End của V2 tăng lên **32,6x đến 34,7x** so với CPU V0.
>
> Sau khi Stage 5 được giải phóng, nhóm quay lại vòng lặp profiling trên V2 để chọn mục tiêu tiếp theo cho **V3**. Như bảng phân bổ ở bên dưới: ở kích thước Medium và 4K, **Stage 1 (Grayscale + Gaussian Blur)** vươn lên đứng **#1** với tỷ trọng trung bình **24,35%**, riêng tại 4K lên tới **28,7%** thời gian kernel.
>
> Khi chạy `nsys` trên ảnh 4K, đúng một kernel duy nhất là **`kernel_gaussian_blur`** đứng đầu toàn bộ pipeline với **22,0%** GPU time. Mở tiếp **Nsight Compute (`ncu`)** để soi sâu vào phần cứng, nhóm thấy kernel này bị nghẽn hàng đợi truy xuất bộ nhớ (`LG Throttle` lên tới **15,75 chu kỳ/lệnh**) vì mỗi pixel khi tích chập 5×5 phải đọc lặp 25 giá trị `float` trực tiếp từ Global Memory, dù các pixel kề nhau chia sẻ phần lớn dữ liệu đầu vào. Từ bằng chứng này, nhóm đặt giả thuyết tối ưu cho **V3** là áp dụng Shared-Memory Tiling."

---

### [Slide 10 | 13:10 – 14:35] Tối ưu V3 (Stage 1): Thiết kế Shared-Memory Tiling `20×20`
> "Ở phiên bản **V3**, để kết quả đo đánh giá được chính xác tác động của kỹ thuật này, nhóm tuân thủ kỷ luật **cô lập đúng một biến duy nhất**: giữ nguyên Stage 2 đến Stage 6 của V2, và chỉ thay đổi `kernel_gaussian_blur` sang cơ chế **Shared-Memory Tiling 20×20**.
>
> Cụ thể, mỗi block `16×16` (256 threads) cần tính đầu ra cho 256 pixel, cộng thêm viền **halo 2 pixel** ở mỗi cạnh cho bộ lọc 5×5, tạo thành một khối tile **`20×20 = 400` phần tử `float`** (`1,6 KB` shared memory trên mỗi block).
>
> Cả 256 thread hợp tác nạp 400 phần tử từ Global Memory vào mảng `__shared__ float s_tile[20][20]` qua 2 vòng lặp (vòng một 256 phần tử, vòng hai 144 phần tử), đồng bộ bằng đúng một rào cản `__syncthreads()`, rồi mới đọc 25 lân cận từ Shared Memory để tính tích chập.
>
> Về mặt lý thuyết, số lượt truy cập Global Memory trên mỗi pixel giảm tới **16 lần** (từ 25 xuống còn 400/256 ≈ **1,56 lần**), trong khi `1,6 KB` shared memory rất nhỏ nên không làm giảm occupancy của Tesla T4."

---

### [Slide 11 | 14:35 – 16:30] Kết quả Thực tế V3 & Phân tích Hardware Counter (`ncu`)
> "Tuy nhiên, điểm thú vị nhất về mặt kỹ thuật máy tính lại nằm ở kết quả đo thực tế của V3: mặc dù khối lượng truy cập Global Memory giảm đúng như kỳ vọng, thời gian của Stage 1 trên thực tế lại **không nhanh hơn, thậm chí hơi chậm nhẹ** (1,363 ms ở V2 so với 1,383 ms ở V3 dưới `ncu`, và trung bình E2E chỉ ngang V2 trong sai số).
>
> Thay vì giấu kết quả âm này, nhóm dùng **Nsight Compute (`ncu`)** giải mã tận gốc lý do ở mức vi kiến trúc Tesla T4, tóm tắt trong bảng bên phải:
> - Thứ nhất, phần tối ưu **đã làm đúng việc của nó**: số `Global Load Requests` giảm **93,5%** (từ 6,48 triệu xuống còn 421 nghìn), làm nghẽn `LG Throttle` rớt từ **15,75 về gần 0**.
> - Thứ hai, tại sao V2 vốn đã chạy rất nhanh? Nhìn chỉ số **L1/TEX Cache Hit Rate**: phiên bản V2 đạt tới **90,3% cache hit**! Các warp đọc lân cận của V2 thực ra đã trúng L1 Cache cực nhanh của kiến trúc Turing, nên shared memory tiling vô tình thay thế những lần đọc L1 vốn đã rẻ.
> - Thứ ba — nguyên nhân trực tiếp làm V3 chậm lại — là **2-way Bank Conflict** trên Shared Memory. Do block rộng 16 cột mà tile rộng 20 cột (`stride = 20`), một warp 32 thread phủ 2 hàng liên tiếp sẽ khiến 4 thread cuối đụng đúng `bank 0..3` của 4 thread đầu (`b + 20 mod 32`). `ncu` đo được **6,48 triệu lần xung đột bank**, khiến số wavefront tăng gấp đôi và nghẽn dịch chuyển từ `LG Throttle` sang **`MIO Throttle` (15,87 chu kỳ/lệnh)**, cộng thêm chi phí barrier `3,73` và phép chia `idx / 20`.
>
> Đây là một minh chứng rất rõ ràng trong Lập trình Song song: một tối ưu đúng về mặt lý thuyết vẫn cần kiểm chứng bằng hardware counter để hiểu rõ kiến trúc phần cứng thực tế. Tiếp theo, xin mời bạn **Nguyễn Lê Tấn Tiến** tổng kết hiệu năng toàn hệ thống, phân tích nút thắt PCIe và trình bày kết quả kiểm chứng."

---

## Phần 2: Giải thích Thuật ngữ & Phần kỹ thuật khó hiểu

| Thuật ngữ / Khái niệm | Giải thích ngắn gọn, dễ hiểu |
|---|---|
| **Warp & `__shfl_down_sync`** | Một **Warp** là nhóm 32 thread thực thi đồng bộ (lockstep) trên GPU NVIDIA. `__shfl_down_sync` cho phép 32 thread trao đổi dữ liệu trực tiếp qua **thanh ghi (register)** với nhau để tính tổng (reduction) mà không cần ghi vào Shared Memory hay chờ `__syncthreads()`. |
| **FP64 (1/32 FP32 trên T4)** | Số thực chính xác kép 64-bit (`double`). Kiến trúc Turing của Tesla T4 tối ưu cho AI/đồ họa FP32/FP16 nên số lượng đơn vị tính FP64 chỉ bằng 1/32 FP32 — đẩy 1 thread làm FP64 tuần tự sẽ cực chậm. |
| **Fixed Binary-Tree Reduction** | Cộng dồn mảng 256 phần tử theo cấu trúc cây nhị phân cố định (bước 128, 64, 32...) dựa trên chỉ số thread cố định. Vì phép cộng dấu phẩy động không có tính kết hợp tuyệt đối (`(a+b)+c != a+(b+c)`), cây cố định đảm bảo kết quả giống nhau 100% ở mọi lần chạy, khác với `atomicAdd` có thứ tự ngẫu nhiên. |
| **Occupancy (`94.7%`)** | Tỷ lệ số warp đang hoạt động trên một Streaming Multiprocessor (SM) so với giới hạn phần cứng tối đa. Occupancy cao giúp GPU che giấu độ trễ truy cập bộ nhớ bằng cách chuyển sang warp khác sẵn sàng. |
| **Shared-Memory Bank Conflict (2-way)** | Shared Memory trên GPU chia thành **32 bank** rộng 4 byte. Nếu hai thread trong cùng một warp đọc hai địa chỉ khác nhau rơi vào **cùng 1 bank** (`địa chỉ mod 32` giống nhau), phần cứng phải tách thành **2 lượt truy cập tuần tự (2 wavefront)** → giảm một nửa băng thông đọc. |
| **LG Throttle vs MIO Throttle (`ncu`)** | `LG Throttle` là warp bị đình trệ vì hàng đợi tải/lưu **Global/Local Memory** bị đầy. `MIO Throttle` là warp bị đình trệ vì hàng đợi bộ nhớ nội bộ (**Shared Memory / Instruction IO**) bị nghẽn — ở V3, tắc nghẽn không biến mất mà chuyển từ đường Global sang đường Shared. |
| **L1/TEX Cache Hit Rate (`90.3%`)** | Trên kiến trúc Turing (Tesla T4), bộ nhớ đệm L1 và Texture Cache được hợp nhất và rất lớn/nhanh. Các pixel cạnh nhau đọc chung vùng `5×5` tự nhiên nằm sẵn trong L1 Cache của GPU nên V2 ít phải xuống tận DRAM. |
