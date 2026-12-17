# Kịch bản quay video 1 mạch (25 phút) — Đào Quốc Tuấn (`23120392`)

- **Phần phụ trách nói:** **Phần 2 (`06:00 – 11:30` — `5 phút 30 giây`):** Slides `7 → 11` (Đánh giá V1, tối ưu V2, tối ưu V3 và phân tích Nsight Compute).
- **Phối hợp khi quay:** Thông là người bấm chuyển slide; Tuấn chỉ cần bật mic khi Thông kết thúc Slide 6, nói xong mỗi slide dừng nhẹ 1 giây để Thông bấm sang slide kế, và tắt mic sau khi chuyển lượt cho Tiến ở cuối Slide 11.

---

## Phần 2: Tối ưu V2 & V3 dựa trên Profiling (`06:00 – 11:30` | Slides 7–11)

### [Slide 7 | 06:00 – 07:05] Đánh giá V0 → V1 và phát hiện nút thắt Stage 5 (`38.09%`)
> *(Bật mic ngay khi Thông chuyển sang Slide 7)*
>
> "Cảm ơn phần trình bày của Thông. Tiếp theo mình xin trình bày kết quả bản CUDA cơ bản V1 và cách nhóm dùng profiling để tối ưu lên V2 và V3.
>
> Trên khung bên dưới, chuyển từ CPU V0 sang GPU V1 đã giúp tốc độ End-to-End tăng mạnh: từ **27,0×** ở Small, **27,8×** ở Medium đến **33,8×** ở 4K (`1268,3 ms` giảm còn `37,49 ms`).
>
> Tuy nhiên, nhìn biểu đồ phân rã thời gian của **V1** ở bên trái, phần màu đỏ của **Stage 5 (RANSAC)** chiếm tỷ trọng rất lớn: tới **49,58%** thời gian kernel ở 1080p, **26,60%** ở 4K và trung bình **38,09%** (#1 toàn pipeline). Khi đo bằng **Nsight Systems (`nsys`)**, nhóm xác định kernel gây nghẽn chính là `kernel_ransac_refit_and_finalize` chạy cấu hình **`<<<1, 1>>>`** — chiếm **57,8%** thời gian GPU ở 1080p vì chỉ **1/2.560 nhân CUDA** thực thi tuần tự phép tính ma trận `8×9` kiểu **FP64** (vốn chỉ đạt tốc độ bằng `1/32` FP32 trên T4). Cộng thêm `2.000` block đếm inlier dùng `__syncthreads()`, Stage 5 trở thành mục tiêu tối ưu cho **V2**."

### [Slide 8 | 07:05 – 08:15] Tối ưu V2 (Stage 5): song song mức warp và refit 256 thread
> *(Đợi Thông bấm sang Slide 8)*
>
> "Ở phiên bản **V2**, nhóm giữ nguyên chuỗi sinh mẫu LCG `seed = 42` để khớp V0 nhưng tối ưu triệt để cả 3 kernel của Stage 5:
> - Thứ nhất, `kernel_ransac_generate_samples_v2` giữ 4 chỉ số mẫu trong thanh ghi `chosen[4]`, chỉ ghi ra Global Memory đúng 1 lần.
> - Thứ hai, **`kernel_ransac_hypotheses_and_inliers_v2`** chuyển sang cấu hình **`<<<250, 256>>>`** (`8` warp mỗi block, đúng `1` warp `32` thread cho mỗi giả thuyết). Mỗi lane tự đếm số inlier của mình rồi thu gọn tổng trực tiếp qua thanh ghi bằng **`__shfl_down_sync()`**, loại bỏ hoàn toàn `__syncthreads()`.
> - Thứ ba, **`kernel_ransac_refit_and_finalize_v2`** nâng từ `<<<1, 1>>>` lên **`<<<1, 256>>>`**, chia việc cộng dồn ma trận `8×9` FP64 cho 256 thread theo **cây nhị phân cố định thứ tự** trên shared memory — vừa nhanh vừa khớp tuyệt đối với V0 vì không dùng `atomicAdd` số thực."

### [Slide 9 | 08:15 – 09:15] Kết quả V2 và profiling xác định mục tiêu V3 ở 4K
> *(Đợi Thông bấm sang Slide 9)*
>
> "Biểu đồ bên trái cho thấy V2 đạt hiệu quả rất rõ: riêng **Stage 5 tăng tốc 2,04× ở Small, 2,76× ở Medium và 1,97× ở Large**, đưa tốc độ End-to-End đạt `32,6×–34,7×` so với V0.
>
> Sau khi giải phóng Stage 5, nhóm đo `nsys` lại trên V2 để chọn mục tiêu tiếp theo cho **V3**. Như bảng phân bổ bên dưới: ở kích thước Medium và 4K, **Stage 1 (chuyển xám + Gaussian blur)** vươn lên đứng **#1** với tỷ trọng trung bình **24,35%**, riêng ở 4K chiếm **28,7%** thời gian kernel — trong đó `kernel_gaussian_blur` đứng #1 toàn pipeline (`22,0%` thời gian GPU). Đo sâu bằng **Nsight Compute (`ncu`)** cho thấy kernel này nghẽn hàng đợi tải dữ liệu (`LG Throttle = 15,75` chu kỳ/lệnh) do mỗi pixel đọc lặp `25` lần từ Global Memory."

### [Slide 10 | 09:15 – 10:15] Thiết kế V3 (Stage 1): shared-memory tiling `20×20`
> *(Đợi Thông bấm sang Slide 10)*
>
> "Để đánh giá chính xác tác động của một kỹ thuật duy nhất, **V3** giữ nguyên Stage 2 đến Stage 6 của V2 và chỉ đổi `kernel_gaussian_blur` sang **shared-memory tiling `20×20`**.
>
> Mỗi block `16×16` (`256` threads) hợp tác nạp khối tile `20×20` gồm viền halo 2 pixel (`400` phần tử `float`, tương đương `1,6 KB` shared memory/block) qua 2 vòng lặp vào `__shared__ float s_tile[20][20]`, đồng bộ bằng đúng một `__syncthreads()` rồi tính tích chập 5×5. Về mặt lý thuyết, số lượt đọc Global Memory giảm **16 lần** (từ `25` xuống `1,56` lần/pixel) trong khi occupancy trên T4 vẫn đạt tới `94,7%`."

### [Slide 11 | 10:15 – 11:30] Kết quả thực tế V3 và phân tích phần cứng bằng Nsight Compute
> *(Đợi Thông bấm sang Slide 11)*
>
> "Điểm rất giá trị ở thực nghiệm V3 là: dù số yêu cầu đọc Global giảm đúng **93,5%** (`6,48 triệu → 421.200`) và nghẽn `LG Throttle` rớt từ `15,75` về gần `0`, thời gian kernel blur 4K dưới `ncu` lại chậm nhẹ từ **`1,363 ms` lên `1,383 ms`** (`+1,5%`).
>
> Bảng **Nsight Compute** bên phải lý giải hai nguyên nhân ở mức vi kiến trúc Tesla T4:
> - Thứ nhất, bản V2 vốn đã đạt **tỷ lệ trúng cache L1/TEX lên tới `90,3%`**, nên việc đọc 25 pixel lân cận trên kiến trúc Turing vốn đã rất rẻ.
> - Thứ hai, với block rộng `16` cột và tile rộng `20` cột (`stride = 20`), một warp 32 thread phủ 2 hàng khiến 4 lane cuối đụng đúng 4 bank `0..3` của 4 lane đầu (`b + 20 mod 32`), gây ra **6,48 triệu xung đột bank 2-way**. Nút thắt vì thế chuyển từ `LG Throttle` sang **`MIO Throttle` (`15,87`) + `Barrier` (`3,73`)**, làm số chu kỳ/lệnh tăng từ `22,5` lên `30,6`.
>
> Phần tổng hợp hiệu năng toàn hệ thống, phân tích nút thắt PCIe và kiểm chứng kết quả xin mời bạn **Nguyễn Lê Tấn Tiến** trình bày."
> *(Tắt mic)*

---

## Giải thích thuật ngữ nhanh (Phần 2)
- **`__shfl_down_sync`:** Cộng gọn giá trị trực tiếp giữa 32 lane trong cùng 1 warp qua thanh ghi, không cần shared memory hay `__syncthreads()`.
- **Cây nhị phân cố định FP64:** Cộng mảng 256 phần tử theo thứ tự tầng cố định để tránh sai số làm tròn dấu phẩy động ngẫu nhiên như `atomicAdd`.
- **2-way bank conflict (`stride = 20`):** Hai thread trong cùng warp truy cập hai địa chỉ khác nhau rơi vào cùng bank (`mod 32`), buộc phần cứng chia thành 2 lượt đọc tuần tự → gây nghẽn `MIO Throttle`.
