# Kịch bản thuyết trình video 25 phút — Lượt 1: Phạm Minh Thông (`23120364`)

- **Slide phụ trách:** `Slide 1 → Slide 6` (trong `Group19_Presentation_25m.pptx`)
- **Thời lượng mục tiêu:** `08 phút 30 giây` (`00:00 – 08:30`, tốc độ nói tự nhiên ~135 từ/phút)
- **Phạm vi trình bày:** Mở đầu, đặt bài toán song song hóa, kiến trúc tổng quan, ánh xạ baseline GPU và quản lý bộ nhớ `CudaWorkspace`.

---

## Phần 1: Lời thoại chi tiết theo từng slide

### [Slide 1 | 00:00 – 00:50] Mở đầu và giới thiệu nhóm
> *(Chia sẻ toàn màn hình PowerPoint, bật mic rõ ràng, hai người còn lại tắt mic)*
>
> "Xin chào thầy/cô và các bạn. Hôm nay nhóm 19 tụi em xin trình bày đồ án cuối kỳ môn **Lập trình song song (CSC14120)** với đề tài: **Ghép ảnh Panorama trên CPU và GPU CUDA**, tập trung vào thiết kế kiến trúc pipeline, quản lý bộ nhớ và quá trình tối ưu hóa dựa trên profiling từ phiên bản V0 đến V3.
>
> Nhóm 19 gồm: em là **Phạm Minh Thông** — phụ trách Stage 1, Stage 5, thiết kế `CudaWorkspace` và các tối ưu V2, V3; bạn **Nguyễn Lê Tấn Tiến** — phụ trách Stage 2, Stage 3, bộ dữ liệu và phân tích phần cứng Nsight Compute; và bạn **Đào Quốc Tuấn** — phụ trách Stage 4, Stage 6, hệ thống đo benchmark, Compute Sanitizer và Nsight Systems.
>
> Toàn bộ thực nghiệm của nhóm được đo kiểm thống nhất trên GPU **NVIDIA Tesla T4 (16 GB)** với CUDA 13.0 trên 60 cấu hình dữ liệu thực tế."

---

### [Slide 2 | 00:50 – 02:10] Bài toán và động lực song song hóa
> "Đầu tiên về bài toán: đầu vào gồm hai ảnh RGB trái và phải có vùng chồng lấn khoảng 30–50%, hệ thống cần căn chỉnh hình học và hòa trộn thành một ảnh Panorama góc rộng. Dưới góc nhìn **lập trình song song**, thách thức lớn nhất nằm ở khối lượng dữ liệu tăng theo bình phương độ phân giải.
>
> Khi nâng kích thước lên **4K UHD (3840×2160)**, mỗi ảnh chứa tới **8,29 triệu điểm ảnh**. Trên phiên bản **CPU tuần tự một luồng (V0)**, việc duyệt từng pixel qua 6 giai đoạn khiến thời gian chạy trung bình mất tới **1,27 giây** cho một cặp ảnh 4K.
>
> Tuy nhiên, cấu trúc dữ liệu của bài toán lại có **tính song song tự nhiên rất cao**: các pixel ở giai đoạn tiền xử lý và hòa trộn gần như độc lập nhau; hàng nghìn đặc trưng ORB hay hàng nghìn giả thuyết RANSAC có thể đánh giá đồng thời. Vì vậy, mục tiêu của nhóm là chuyển toàn bộ 6 giai đoạn lên GPU CUDA, giữ nguyên 100% logic thuật toán so với V0 để so sánh tăng tốc một cách công bằng tuyệt đối."

---

### [Slide 3 | 02:10 – 03:45] Kiến trúc pipeline 6 giai đoạn và luồng dữ liệu
> "Trên màn hình là **kiến trúc tổng quan luồng dữ liệu 6 giai đoạn** giữa Host (CPU) và Device (GPU).
>
> Thay vì mỗi stage lại copy dữ liệu qua lại giữa RAM và VRAM — vốn rất tốn thời gian qua bus PCIe — nhóm thiết kế một vùng nhớ GPU dùng chung gọi là `CudaWorkspace`. Dữ liệu ảnh A và ảnh B chỉ truyền **một lần từ Host sang Device (H2D)** ở đầu pipeline, sau đó toàn bộ 6 stage chạy liên tiếp ngay trên VRAM, và cuối cùng chỉ truyền ảnh Panorama đầu ra ngược về Host (**D2H**).
>
> Luồng đi chia làm hai nhánh rõ rệt:
> - **Giai đoạn trích xuất độc lập (Stage 1 đến Stage 3):** Ảnh A và ảnh B chạy song song các bước chuyển xám và làm mượt Gaussian 5×5, phát hiện góc FAST-9 kèm lọc Top-2000, và tạo bộ mô tả nhị phân ORB 256-bit.
> - **Giai đoạn đối chiếu và dựng ảnh (Stage 4 đến Stage 6):** Hai nhánh gộp lại để so khớp khoảng cách Hamming ở Stage 4, chạy RANSAC ước lượng ma trận phối cảnh 3×3 ở Stage 5, kiểm tra kích thước khung hình an toàn (tối đa 16× số pixel gốc), rồi giao cho Stage 6 warp và hòa trộn trên toàn bộ canvas."

---

### [Slide 4 | 03:45 – 05:10] Phân công kỹ thuật và ma trận thực nghiệm
> "Để tránh tối ưu cảm tính, nhóm xây dựng **4 phiên bản kế thừa chặt chẽ**:
> - **V0:** Phiên bản C++17 tuần tự trên CPU làm chuẩn đúng đắn.
> - **V1:** Phiên bản CUDA cơ bản đầu tiên cho cả 6 Stage.
> - **V2:** Chỉ tối ưu riêng Stage 5 bằng kỹ thuật mức warp và block trên cơ sở V1.
> - **V3:** Chỉ tối ưu riêng Stage 1 bằng shared-memory tiling trên cơ sở V2.
>
> Ma trận đo kiểm gồm **5 bộ ảnh** (`site2_outdoor` là cảnh chính, `site1_indoor`, `site3_custom`, `challenging` và `synthetic` có nghiệm giải tích chính xác) nhân với **3 độ phân giải chuẩn 16:9** (`720p`, `1080p`, `4K`) — tổng cộng **60 cấu hình**.
>
> Mọi cấu hình đều áp dụng kỷ luật đo khắt khe: chạy 1 lần warm-up để ổn định GPU rồi mới đo trung bình 5 lần chạy có tính giờ; bước đọc/ghi file ảnh từ ổ đĩa nằm ngoài phép đo. Quan trọng nhất là quy tắc **đúng trước, nhanh sau**: phiên bản GPU phải tái lập chính xác đầu ra của CPU V0 trên cả 15 cặp ảnh thử nghiệm (5 cảnh × 3 kích thước) trước khi được ghi nhận tốc độ."

---

### [Slide 5 | 05:10 – 06:45] Phiên bản V1 — Chiến lược song song hóa 6 giai đoạn lên GPU CUDA
> "Ở phiên bản V1, thách thức thiết kế chính là **chọn mô hình phân rã luồng (thread mapping)** phù hợp cho bản chất tính toán khác nhau của từng giai đoạn:
> - Với **Stage 1 và Stage 6**, mỗi pixel đầu ra độc lập nên nhóm dùng mô hình **song song dữ liệu 2D**, chia lưới theo từng block **16×16 threads**.
> - Với **Stage 2**, sau khi lọc cực đại địa phương (NMS) bằng bộ đếm atomic, một vấn đề hay gặp trên GPU là khi nhiều keypoint có điểm số bằng nhau, thứ tự sắp xếp có thể bị xáo trộn giữa các lần chạy. Nhóm giải quyết bằng cách đóng gói khóa 64-bit kết hợp `(score, -y, -x)` và gọi **CUB RadixSort** để giữ danh sách Top-2000 **tất định (deterministic)** giống hệt CPU.
> - Với **Stage 3**, mỗi block 256 thread đảm nhận trọn vẹn 1 keypoint để tính 256 bit mô tả song song.
> - Với **Stage 4**, mỗi thread so khớp 1 descriptor của ảnh A với toàn bộ ảnh B nhờ lệnh phần cứng `__popc()` đếm bit 1 trực tiếp trong 1 chu kỳ.
> - Còn ở **Stage 5**, bản V1 mới song song hóa bước đếm inlier cho 2000 giả thuyết, nhưng hai bước sinh mẫu và tinh chỉnh cuối (`Refit`) vẫn chạy trên **đúng 1 thread `<<<1,1>>>`** — đây chính là điểm nghẽn sẽ được Tuấn phân tích ngay sau đây."

---

### [Slide 6 | 06:45 – 08:30] Quản lý bộ nhớ: `CudaWorkspace` RAII và zero-malloc trong vòng đo
> "Trước khi sang phần tối ưu kernel, có một quyết định kiến trúc rất quan trọng là lớp **`CudaWorkspace`** theo chuẩn RAII trong C++.
>
> Nếu thiết kế thông thường — tức là mỗi lần gọi hàm ghép ảnh lại gọi `cudaMalloc` rồi `cudaFree` hàng loạt buffer — thì chi phí cấp phát hệ thống sẽ xen vào phép đo và dễ gây phân mảnh hoặc rò rỉ VRAM.
>
> Với `CudaWorkspace`, toàn bộ 6 nhóm vùng đệm từ ảnh nguồn, mảng grayscale/blur, vùng nhớ nháp của CUB RadixSort, danh sách keypoint, bảng giả thuyết RANSAC cho tới vùng đệm Panorama đầu ra đều được **cấp phát trước đúng 1 lần** trước vòng warm-up, có kiểm tra dung lượng VRAM khả dụng trước khi xin cấp phát. Giữa các lần chạy benchmark, chương trình chỉ gọi `reset_counters()` để đặt lại các biến đếm về 0 trong thời gian hằng số O(1) mà hoàn toàn **không cấp phát lại (zero-malloc)**. Nhờ thiết kế này, toàn bộ pipeline đạt trạng thái **0 bytes rò rỉ VRAM** khi kiểm tra bằng Compute Sanitizer.
>
> Phần tiếp theo về phân tích điểm nghẽn của V1 và cách nhóm tối ưu V2, V3 xin mời bạn **Đào Quốc Tuấn** trình bày."

---

## Phần 2: Giải thích thuật ngữ và phần kỹ thuật khó hiểu (dùng khi tự ôn hoặc trả lời hỏi đáp)

| Thuật ngữ / khái niệm | Giải thích ngắn gọn, dễ hiểu |
|---|---|
| **Song song dữ liệu (data parallelism)** | Cùng một phép toán (như tính độ xám, làm mờ, biến đổi pixel) được áp dụng đồng thời lên hàng triệu phần tử dữ liệu độc lập bởi hàng triệu CUDA thread khác nhau. |
| **Host vs Device / H2D và D2H** | **Host** là CPU và RAM chính; **Device** là GPU và VRAM. **H2D** (Host-to-Device) là chép dữ liệu từ RAM vào VRAM qua khe cắm PCIe; **D2H** là chiều ngược lại. |
| **RAII (`CudaWorkspace`)** | *Resource Acquisition Is Initialization*: kỹ thuật C++ gắn vòng đời tài nguyên GPU vào một đối tượng. Cấp phát khi khởi tạo (`allocate`), tự động giải phóng an toàn khi kết thúc (`free_all`), tránh rò rỉ bộ nhớ dù có lỗi giữa chừng. |
| **Zero-malloc trong vòng đo** | Loại bỏ hoàn toàn `cudaMalloc`/`cudaFree` khỏi vòng lặp đo hiệu năng. Các hàm cấp phát của driver CUDA rất chậm và đồng bộ hóa ngầm GPU; tách chúng ra ngoài giúp đo đúng năng lực tính toán và truyền tải thực tế. |
| **Top-K tất định (CUB RadixSort 64-bit)** | Trên GPU, các luồng hoàn thành theo thứ tự ngẫu nhiên. Nếu nhiều điểm góc có cùng độ mạnh, cách sắp xếp thông thường sẽ lấy ngẫu nhiên. Nhóm ghép thêm tọa độ `(-y, -x)` vào bit thấp của khóa `uint64_t` để phá vỡ hòa điểm giống hệt thứ tự quét hàng-cột của CPU. |
| **`__popc()` (Population Count)** | Lệnh nội tại của phần cứng GPU đếm số bit `1` trong một số nguyên 32-bit chỉ bằng một chỉ thị phần cứng cực nhanh, lý tưởng để tính khoảng cách Hamming của chuỗi mô tả ORB 256-bit (8 lần `__popc()`). |
