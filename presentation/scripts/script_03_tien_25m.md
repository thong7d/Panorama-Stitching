# Kịch bản quay video 1 mạch (25 phút) — Nguyễn Lê Tấn Tiến (`23120369`)

- **Phần phụ trách nói:**
  - **Phần 3 (`11:30 – 16:00` — `4 phút 30 giây`):** Slides `12 → 14` (Tổng hợp hiệu năng V0→V3, định luật Amdahl/PCIe và kiểm chứng đúng đắn).
  - **Phần 5 (`23:30 – 25:30` — `2 phút`):** Slides `16 → 17` (Kết luận, hướng phát triển V4+ và `Thank You` sau khi Thông hoàn tất phần Live Demo).
- **Phối hợp khi quay:** Thông là người bấm chuyển slide; Tiến bật mic khi Tuấn kết thúc Slide 11, tắt mic khi bàn giao cho Thông ở cuối Slide 14, rồi bật mic lại khi Thông quay về Slide 16.

---

## Phần 3: Tổng hợp hiệu năng, định luật Amdahl & kiểm chứng (`11:30 – 16:00` | Slides 12–14)

### [Slide 12 | 11:30 – 12:45] Tổng hợp hiệu năng V0 → V3 trên Tesla T4
> *(Bật mic ngay khi Thông chuyển sang Slide 12)*
>
> "Cảm ơn phần phân tích của Tuấn. Sau đây mình xin tổng hợp bức tranh hiệu năng toàn hệ thống từ V0 đến V3 trên trung bình 5 bộ ảnh:
> - Ở **Small (720p)**: thời gian End-to-End giảm từ `217,4 ms` xuống `6,59 ms` (**33,01×**).
> - Ở **Medium (1080p)**: giảm từ `381,0 ms` xuống `11,12 ms` (**34,27×**).
> - Ở **Large (4K UHD)**: giảm từ `1268,3 ms` xuống còn `35,97 ms` (**35,26×**; riêng cảnh chính `site2_outdoor` đạt **36,25×**).
>
> Điểm đáng chú ý là nếu tách riêng thời gian tính toán của 6 **GPU kernel** ở 4K, thời gian xử lý đã giảm từ `1265,9 ms` trên CPU xuống chỉ còn **`7,86 ms`** trên GPU — tức tăng tốc tới **161,13×**. Vậy vì sao tổng End-to-End chỉ dừng quanh mức 35×?"

### [Slide 13 | 12:45 – 14:15] Định luật Amdahl ở 4K: truyền tải PCIe chiếm `77.5%`
> *(Đợi Thông bấm sang Slide 13)*
>
> "Câu trả lời nằm ở **định luật Amdahl** và giới hạn truyền tải dữ liệu qua khe cắm PCIe.
>
> Nhìn biểu đồ cột chồng ở nửa trên: khi lên đến độ phân giải **4K (`3840×2160`)**, hai phần sao chép **H2D (`14,40 ms`)** và **D2H (`13,47 ms`)** cộng lại mất tới **`27,86 ms`** — chiếm **77,5%** tổng thời gian End-to-End (`35,97 ms`), trong khi toàn bộ 6 GPU kernel chỉ tốn `7,86 ms` (`21,8%`).
>
> Theo định luật Amdahl, ngay cả khi ta tối ưu cả 6 kernel giảm về `0 ms`, tốc độ End-to-End ở 4K cũng chỉ tăng thêm tối đa **1,28×** (và nếu chỉ tối ưu riêng Stage 1 thì tối đa **1,07×**). Đây là lý do ở 4K, các tối ưu thuần túy bên trong kernel bị che lấp bởi chi phí PCIe; muốn tăng tốc thêm phải dùng **Pinned Host Memory** và **CUDA Streams**."

### [Slide 14 | 14:15 – 16:00] Kiểm chứng tính đúng đắn CPU ≡ GPU và kết quả hình ảnh
> *(Đợi Thông bấm sang Slide 14)*
>
> "Trước khi công bố các số liệu tốc độ trên, nhóm đều kiểm chứng bắt buộc về độ chính xác và an toàn bộ nhớ:
> - Cả 3 bản GPU V1, V2, V3 đều **tái lập chính xác đầu ra CPU V0 trên cả 15/15 cặp ảnh (5 cảnh × 3 cỡ)**: sai số lưới tọa độ bằng **`0.000 px`**, `SSIM >= 0.999959`, độ phủ khung hình `IoU = 1.000`. Trên bộ ảnh giả lập `synthetic` có nghiệm chuẩn, sai số đạt `0,496 / 0,319 / 0,238 px` (nhỏ hơn ngưỡng `0,1%` đường chéo ảnh).
> - Công cụ **Compute Sanitizer** (`memcheck`, `racecheck`, `synccheck`) xác nhận **0 lỗi truy cập bộ nhớ, 0 rò rỉ VRAM và 0 xung đột đồng bộ**.
>
> Về hình ảnh trực quan: bộ `synthetic` 4K ghép rất khít với độ lệch vùng nối chỉ **`0,17 px`**. Đồng thời, nhóm ghi nhận trung thực trường hợp ảnh hành lang lưới lặp **`site3_custom` (4K)** chỉ tìm được `8/15` inlier (`< 12`) nên có bóng đôi và được gắn nhãn độ tin cậy thấp; ở 12 cấu hình ảnh chụp thật, hệ thống kích hoạt phương án dự phòng tịnh tiến theo bộ lọc hình học bảo thủ của V0 — và V1, V2, V3 tái lập đồng nhất hành vi này.
>
> Tiếp theo, xin mời bạn **Thông** mở mã nguồn và chạy **Live Demo trực tiếp trên Google Colab GPU T4**."
> *(Tắt mic; chờ Thông hoàn tất phần Live Demo `~7p30` và chuyển lại Slide 16)*

---

## Phần 5: Kết luận & Thank You (`23:30 – 25:30` | Slides 16–17)

### [Slide 16 | 23:30 – 25:10] Kết luận và hướng phát triển tiếp theo (V4+)
> *(Bật mic khi Thông quay lại Slide 16)*
>
> "Cảm ơn phần demo trực tiếp của Thông. Để tổng kết bài báo cáo, nhóm 19 rút ra **4 bài học cốt lõi về lập trình song song**:
> 1. **Profiling dẫn dắt tối ưu:** Chính Nsight Systems đã giúp phát hiện kernel `<<<1,1>>>` ở Stage 5 để V2 tăng tốc Stage 5 lên tới `2,76×`.
> 2. **Quản lý bộ nhớ quyết định độ tin cậy:** Thiết kế `CudaWorkspace` RAII loại bỏ nhiễu cấp phát động và giữ 0 rò rỉ VRAM.
> 3. **Kiểm chứng bằng chỉ số phần cứng (`ncu`):** Shared memory không mặc định nhanh hơn L1/TEX cache `90,3%` của Turing nếu phát sinh xung đột bank 2-way và chi phí đồng bộ.
> 4. **Giới hạn định luật Amdahl ở 4K:** Chi phí truyền tải PCIe chiếm `77,5%` nên khóa trần tối ưu compute ở `1,28×`.
>
> Trong hướng phát triển tiếp theo (**V4+**), nhóm đề xuất 3 cải tiến: dùng **Pinned Host Memory (`cudaMallocHost`) + CUDA Streams** để chồng lấp truyền H2D/D2H với tính toán; thêm cột đệm **`s_tile[20][48]`** (`stride ≡ 16 mod 32`) hoặc đổi block **`32×8`** kết hợp bộ lọc tách 1D để xóa xung đột bank ở Stage 1; và mở rộng ngưỡng diện tích hợp lệ ở Stage 5 cho các cặp ảnh chụp góc rộng."

### [Slide 17 | 25:10 – 25:30] Thank You
> *(Thông bấm sang Slide 17 chỉ hiển thị `Thank You`)*
>
> "Phần trình bày của Nhóm 19 đến đây là kết thúc. Cảm ơn thầy/cô và các bạn đã lắng nghe!"

---

## Giải thích thuật ngữ nhanh (Phần 3 & 5)
- **Định luật Amdahl:** Mức tăng tốc tối đa của toàn chương trình bị chặn bởi phần không thể rút ngắn (ở 4K là `77,5%` thời gian truyền PCIe).
- **Pinned Memory + CUDA Streams:** Khóa trang RAM để DMA chạy tối đa tốc độ PCIe và chồng lấp thời gian sao chép dữ liệu với thực thi kernel.
- **Padding `s_tile[20][48]` (`stride ≡ 16 mod 32`):** Làm 2 hàng trong cùng warp của block `16×16` rơi vào bank `0..15` và `16..31`, lệch nhau hoàn toàn (0 bank conflict).
