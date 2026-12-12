<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Ghi chú phân tích chi phí truy cập bộ nhớ Stage 2 ở 4K — task V2-T3
      (project_plan.md Mục 9 D1–D3, 25.2, 25.4, 25.6.2, 25.8.4)
Author: Nguyen Le Tan Tien (23120369)
Reviewer (chưa ký): Pham Minh Thong (23120364)
Phạm vi: chỉ phân tích, không sửa kernel Stage 2 hay bất kỳ file nào trong src/.
-->

# V2-T3 — Chi phí truy cập bộ nhớ của Stage 2 (FAST-9 + NMS + Top-K) ở 4K

## 0. Tóm tắt

| Câu hỏi | Trả lời ngắn |
|---|---|
| Stage 2 ở 4K tốn gì? | Mỗi ảnh (nsys V2 4K): `kernel_fast_response` **0.829 ms (60 %)**, `kernel_nms_compact` **0.370 ms (27 %)**, CUB sort + build keys + scatter **≈ 0.175 ms (13 %)**. Ngoài kernel còn ≈ `0.28 ms`/cặp ảnh cho memcpy và đồng bộ host. |
| Có memory-bound không? | **Không đồng nhất — ncu (30/11/2026) cho thấy mỗi kernel bị giới hạn khác nhau.** `kernel_fast_response` **bị giới hạn bởi tính toán (ALU)**: ALU pipe `67.6 %`, Compute `67.6 %` so với Memory `33.7 %`, stall chờ bộ nhớ chỉ `0.66` chu kỳ/lệnh. `kernel_nms_compact` **bị giới hạn bởi độ trễ bộ nhớ**: `51 %` warp stall long-scoreboard, L2 hit ≈ `3 %`. Băng thông hiệu dụng thấp (FAST `80 GB/s`, NMS `90 GB/s`) vì vậy **không** đồng nghĩa với nghẽn băng thông DRAM. **[ncu]** |
| Vì sao FAST chậm hơn lý tưởng 4×? | Chủ yếu do **khối lượng lệnh số nguyên/ALU mỗi pixel** (tính địa chỉ 16 điểm vòng tròn, chia/lấy dư chỉ số, so sánh), cộng phân kỳ warp. Giả thuyết cũ về bộ nhớ **không được xác nhận**: sector/request đo `3.98` (dự đoán `4.5–5`), lưu lượng L2→SM `103 MB` ≈ `3.1×` dữ liệu (ước lượng cũ `7×`, `232 MB`). Việc nạp đủ 16 điểm trước shortcut vẫn đúng **[Đo từ code]**, nhưng phần lớn được L1/L2 hấp thụ (L2 hit `76 %`). **[ncu]** |
| Stage 2 có phụ thuộc dữ liệu không? | **Có, mạnh.** `n_cand` từ `912` đến `76 056` mỗi ảnh 4K; warp có lane vào nhánh nặng từ `0.8 %` đến `36 %`. S2 4K của `site3_custom` (lưới lặp) là `3.89 ms`, so với `1.69 ms` ở `synthetic`. ncu xác nhận: FAST ảnh phải `site3_custom` `1.7 ms` so với `0.8 ms` ở `synthetic`; thread hoạt động/lệnh giảm `27.5 → 19.1`. |
| So với Stage 1? | `kernel_gaussian_blur` còn xa lý tưởng hơn: **49 GB/s (15 % đỉnh)**, nạp logic `100 B/pixel` (829 MB), `1.347 ms`/ảnh. ncu xác nhận nút cổ chai nằm ở **đường nạp bộ nhớ**: stall chính là **LG Throttle `15.7`** chu kỳ/lệnh (hàng đợi load/store đầy), sector/request `5.59`, ncu ước lượng tăng tốc cục bộ tối đa `~70 %`. **[ncu]** |
| Khuyến nghị cho V3 | **Ứng viên D3 — Gaussian shared-memory tiling (Stage 1)**, nay có thêm bằng chứng ncu: blur nghẽn đúng ở đường nạp mà tiling giải quyết. Stage 2 xếp thứ hai, nhưng **shared-memory tiling cho FAST (S2-a) không còn là ý tưởng tốt nhất** vì FAST nghẽn ALU (§5). Kết luận cuối cùng do cả nhóm chốt tại `G2.md` §5 (xem §6 về hai tiêu chí xếp hạng đang cho kết quả khác nhau). |

> Nhãn độ tin cậy: **[Đo]** = số đo T4 có trong evidence; **[ncu]** = đo bằng Nsight Compute trên T4 ngày 30/11/2026 (`evidence/reviews/v2_t3_stage2_memory/ncu_20261130/`); **[Tính]** = suy ra bằng số học từ code và số đo; **[Ước lượng]** = suy luận về hành vi phần cứng, chưa có ncu xác nhận.

---

## 1. Nguồn số liệu

| Nguồn | Đường dẫn (nhánh `feat/tuan-v2-harness`) | Dùng cho |
|---|---|---|
| nsys V2 4K, V1 4K, V2 1080p (`synthetic`, `--runs 1`: warm-up + 1 run = 2 lần gọi pipeline, 4 lần gọi S2) | `evidence/profiles/v2p2-20261130-b/nsys/stats-{v2-large,v1-large,v2-medium}_cuda_gpu_kern_sum.csv` | thời gian từng kernel |
| Benchmark sạch 45 cấu hình (không profiler, 5 timed runs) | `evidence/optimizations/v2p2-20261130-b/aggregate.csv` | thời gian S1/S2 theo case |
| Thống kê truy cập theo dữ liệu (30 ảnh) | `evidence/reviews/v2_t3_stage2_memory/stage2_access_stats.json` (tool: `.../tools/stage2_access_stats.py`) | shortcut, góc, `n_cand`, phân kỳ warp |
| Mã nguồn | `src/cuda_stage2_fast_nms_topk.cu`, `src/cuda_stage1_preprocess.cu` @ `390b881` | mô hình truy cập |
| Nsight Compute (ncu 2025.3.1, Tesla T4, driver 580.82.07, commit `89a4c62`, V2, `--runs 1`, 6 lần gọi kernel đầu tiên = lần warm-up của ảnh A và B) | `evidence/reviews/v2_t3_stage2_memory/ncu_20261130/` (nhánh này): `{synthetic,site3_custom}-large.{ncu-rep,raw.csv}` (metric chọn lọc), `synthetic-large-sol.{ncu-rep,txt}` (Speed of Light, Warp State, Memory Workload) | xác nhận/bác bỏ các mục [Ước lượng] |

Thông số T4 dùng để tính: băng thông DRAM đỉnh `320 GB/s`, 40 SM, L2 `4 MB`, L1/shared `96 KB`/SM (`sm_75`).

**Hai cảnh báo khi đọc số:**

1. **nsys làm chậm pipeline.** Dưới nsys, S2 4K (stdout) là `3.033 ms`; benchmark sạch của `synthetic/large/V2` là `1.691 ms`. Số nsys chỉ dùng để so **tỷ lệ** giữa các kernel, không dùng làm thời gian tuyệt đối.
2. **Dao động giữa các lần profile ≈ ±18 %.** Cùng mã kernel S1/S2 nhưng nsys V1 4K đo `kernel_fast_response = 0.699 ms`, còn nsys V2 4K đo `0.829 ms` (V2 không sửa S1/S2). Mọi so sánh S1 với S2 dưới đây lấy trong **cùng một** file nsys.

---

## 2. Luồng dữ liệu Stage 2 (mỗi ảnh)

```
d_blur (float, w×h, từ Stage 1)
  │  kernel_fast_response  <<<ceil(w·h/256), 256>>>   đọc 17 float/pixel, ghi d_resp (float, w×h)
  ▼
d_resp
  │  kernel_nms_compact    <<<ceil(w·h/256), 256>>>   đọc 1 float/pixel (+8 nếu r>0), atomicAdd d_ncand, ghi Keypoint 16 B
  ▼
d_cand[n_cand], d_ncand
  │  cudaEventSynchronize + cudaMemcpy D2H n_cand     ← điểm đồng bộ host #1 (ngoài vùng đo S2)
  │  kernel_build_sort_keys (khoá 64-bit = ~ordered(response) ‖ linear_index)
  │  cub::DeviceRadixSort::SortPairs (8 lượt × 8 bit ở 4K: Onesweep; 1080p: SingleTile)
  │  kernel_scatter_topk (K = min(2000, n_cand))
  │  cudaMemcpy H2D d_nkp                              ← điểm đồng bộ host #2 (trong vùng đo S2)
  ▼
d_kp[≤2000]
```

Mỗi lần gọi S2 còn tạo và huỷ 4 `cudaEvent` và gọi `cudaEventSynchronize` 2 lần.

---

## 3. Mô hình truy cập và băng thông hiệu dụng

### 3.1 Bảng kernel (4K, `3840×2160 = 8 294 400` pixel; 1 mặt phẳng float = `33.18 MB`)

| Kernel | Stage | t/ảnh **[Đo]** nsys V2 4K | DRAM tối thiểu **[Tính]** | t lý tưởng @320 GB/s | BW hiệu dụng | % đỉnh | Nạp global logic/pixel → tổng 4K |
|---|---|---:|---:|---:|---:|---:|---:|
| `kernel_rgb_to_gray` | S1 | 0.381 ms | 66.4 MB (đọc uchar4 + ghi float) | 0.207 ms | 174 GB/s | 54 % | 4 B → 33 MB |
| `kernel_gaussian_blur` | S1 | **1.347 ms** | 66.4 MB | 0.207 ms | **49 GB/s** | **15 %** | 100 B → **829 MB** |
| `kernel_fast_response` | S2 | **0.829 ms** | 66.4 MB | 0.207 ms | **80 GB/s** | **25 %** | 68 B → **564 MB** |
| `kernel_nms_compact` | S2 | 0.370 ms | 33.2 MB (đọc; ghi không đáng kể) | 0.104 ms | 90 GB/s | 28 % | 4 B (+32 B ở ≤ 4 % pixel) |
| CUB sort + keys + scatter | S2 | ≈ 0.175 ms | phụ thuộc `n_cand` | — | — | — | — |

Ở 1080p (nsys V2 medium), cùng thứ tự: gray 67 %, blur 23 %, FAST 33 %, NMS 33 % đỉnh. Các kernel S1/S2 càng xa lý tưởng khi độ phân giải tăng. Điều này khớp với việc S1 + S2 chiếm tỷ trọng lớn nhất ở 4K.

"BW hiệu dụng" = (DRAM tối thiểu) / (thời gian đo). Đây là **cận dưới** của lưu lượng thật. Nếu kernel nạp lại dữ liệu từ DRAM (L2 miss), lưu lượng DRAM thật sẽ cao hơn.

### 3.1b Số đo ncu (4K, V2, mỗi ảnh) **[ncu]**

| Kernel | Case | DRAM đọc / ghi | DRAM % đỉnh | L2 hit | L1 hit | L2→SM (đọc) | Sector/request (load global) | Occupancy | Thread hoạt động/lệnh | Stall long-scoreboard (% warp) | Giới hạn chính (SOL + Warp State, `synthetic`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `kernel_gaussian_blur` | synthetic | 53.5 / 39.9 MB | 21.4 % | 78.8 % | 90.3 % | 83 MB | **5.59** | 85 % | 32.0 | 1.9 % | **Đường nạp (LSU):** Memory `49.6 %`, LSU `45.5 %`, stall **LG Throttle `15.7`** chu kỳ/lệnh |
| `kernel_fast_response` | synthetic | 47.0 / 39.0 MB | 33.7 % | 76.0 % | 41.7 % | 103 MB | **3.98** | 74 % | 27.5 | 7.2 % | **ALU:** Compute `67.6 %` (ALU pipe `67.6 %`, issue active `61 %`), Memory `33.7 %` |
| `kernel_fast_response` | site3_custom (ảnh phải) | 71.5 / 39.8 MB | 20.9 % | 78.8 % | 55.6 % | 155 MB | 3.68 | 77 % | **19.1** | 3.5 % | (không chạy SOL) |
| `kernel_nms_compact` | synthetic | 39.8 / 1.4 MB | 40.7 % | 3.6 % | 6.3 % | 33 MB | 3.48 | 72 % | 30.2 | **51.0 %** | **Độ trễ bộ nhớ** (đọc tuần tự, không tái sử dụng) |
| `kernel_nms_compact` | site3_custom (ảnh phải) | 43.2 / 2.9 MB | 24.9 % | 29.7 % | 38.9 % | 43 MB | 2.33 | 66 % | 20.1 | 49.7 % | (không chạy SOL) |

- ncu khoá xung nhịp ở mức base và xoá cache trước mỗi kernel, nên thời gian tuyệt đối của ncu không dùng để so với benchmark.
- Cột "Giới hạn chính" lấy từ lần chạy riêng `synthetic-large-sol` (3 kernel đầu: blur A, blur B, FAST A). NMS không nằm trong 3 kernel đó; kết luận cho NMS dựa trên stall long-scoreboard ở lần chạy metric chọn lọc.

### 3.2 `kernel_fast_response` — nguồn tốn kém

> **Cập nhật sau ncu:** kernel này **bị giới hạn bởi ALU**, không phải bộ nhớ (§3.1b). Các mục 2 và 3 dưới đây là giả thuyết ban đầu và **không được ncu xác nhận**; giữ lại để thấy lập luận đã được kiểm. Mục 1 (nạp thừa) đúng về code nhưng ảnh hưởng thời gian nhỏ vì cache hấp thụ. Mục 4 (phân kỳ) và mục 6 (chi phí tính chỉ số) là các yếu tố phù hợp hơn với kết quả ALU-bound.

1. **Shortcut không tiết kiệm bộ nhớ [Đo từ code].** Vòng `for (i = 0; i < 16; i++) circle[i] = d_blur[...]` (dòng 63–68) nạp **cả 16 điểm** trước khi kiểm tra 4 điểm cardinal (dòng 72–83). Theo §4, chỉ `1.1–19.5 %` pixel 4K qua shortcut. Như vậy với `80–99 %` pixel, `12/17` lệnh nạp là thừa: dữ liệu được nạp nhưng không bao giờ dùng.
2. **Tái sử dụng dọc đi qua L2 [Ước lượng — ncu: chỉ đúng một phần; L2→SM đo `103 MB` ≈ `3.1×`, không phải `7×`].** Lưới 1D, block 256 thread = 256 pixel liên tiếp trên **một** hàng (3840 chia hết cho 256: 15 block/hàng). Vòng tròn trải 7 hàng `y−3..y+3`. Mỗi hàng của `d_blur` được 7 block khác nhau (7 hàng ảnh) nạp lại, các block này thường chạy trên SM khác nhau. Do đó tái sử dụng dọc không nằm trong L1 của một SM mà phải qua L2. Lưu lượng L2→SM khoảng `7×` dữ liệu thật (≈ 232 MB), so với 33 MB.
   - Tái sử dụng ngang (`dx ∈ [−3, 3]`) nằm trong cùng warp/block nên L1 bắt được phần lớn.
3. **Nạp lệch dòng cache [Tính — ncu: không xác nhận; sector/request đo `3.98`].** Một warp = 32 pixel liền nhau trong một hàng, tức 128 B. Với `dx ≠ 0`, đoạn 128 B lệch khỏi biên dòng cache nên chạm **5 sector** thay vì 4 (+25 % sector cho 14/16 điểm vòng tròn có `dx ≠ 0`).
4. **Phân kỳ warp [Đo, §4].** Nhánh full-arc (31 vòng) và tính score chỉ chạy cho lane qua shortcut, nhưng warp phải chờ lane chậm nhất. Ở 4K, `6–56 %` warp có ít nhất 1 lane qua shortcut.
5. **Ghi toàn mặt phẳng `d_resp` [Tính].** 33 MB ghi, kể cả giá trị 0. Đây là ghi bắt buộc vì NMS đọc lại, trừ khi gộp FAST + NMS.
6. Phép `idx % w`, `idx / w` (chia nguyên 32-bit) và tính địa chỉ 16 điểm vòng tròn cho mỗi thread. Ban đầu đánh giá là chi phí nhỏ; **ncu cho thấy ALU pipe bận `67.6 %`**, nên tổng chi phí tính chỉ số/địa chỉ/so sánh mỗi pixel nhiều khả năng là nút cổ chai chính. Chưa có số đo tách riêng từng lệnh (cần ncu source-level / PC sampling).

### 3.3 `kernel_nms_compact`

- Mọi thread đọc `d_resp[idx]` (33 MB, coalesced) rồi thoát ngay nếu `r ≤ 0`. Ở 4K, `95.7–99.9 %` pixel thoát ở đây.
- Chỉ `0.8–36 %` warp đi tiếp vào vòng 8 láng giềng. Phần đọc thêm này nhỏ.
- `atomicAdd` trên **một** bộ đếm toàn cục: `912–76 056` phép/ảnh. Ở mức này, tranh chấp atomic tốn cỡ vài chục µs **[Ước lượng]**, không phải nguồn chính của `0.370 ms`.
- Kernel chỉ đọc tuần tự 33 MB mà vẫn chỉ đạt 28 % đỉnh. **ncu xác nhận giới hạn bởi độ trễ bộ nhớ:** `51 %` warp stall long-scoreboard (chờ load), L2 hit chỉ `3.6 %` (dữ liệu đọc một lần), DRAM `40.7 %` đỉnh **[ncu]**.

### 3.4 Sort và chi phí ngoài kernel

- CUB Onesweep ở 4K: 8 lượt × `18.6 µs` ≈ `0.149 ms`/ảnh, cộng histogram `14.6 µs`, exclusive-sum `3.4 µs`, build keys `3.7 µs` và scatter `4.4 µs`, tổng ≈ **`0.175 ms`/ảnh [Đo]**.
  - Khoá 64-bit buộc 8 lượt radix. Phần chỉ số tuyến tính chỉ cần 23 bit ở 4K (`8 294 400 < 2^23`), nhưng phần response 32 bit cần giữ nguyên để tie-break đúng V0.
- Tổng kernel S2 trong nsys là `2 × 1.374 = 2.748 ms`/cặp ảnh. S2 stdout cùng phiên là `3.033 ms`. Khoảng **`0.285 ms` (≈ 9 %)** còn lại là H2D `d_nkp`, khoảng trống giữa các event và overhead launch.
  - Lần đồng bộ D2H `n_cand` nằm **ngoài** vùng đo S2 (giữa `ev_stop` và `ev_sort_start`) nhưng vẫn tính vào E2E.

---

## 4. Thống kê phụ thuộc dữ liệu (`stage2_access_stats.json`) [Đo trên CPU, bản sao S1+S2]

Ảnh 4K (trái / phải):

| Case | Qua shortcut | Góc FAST | `n_cand` sau NMS | Warp có ≥1 lane qua shortcut | Warp có ≥1 góc | S2 V2 4K benchmark sạch (cặp) |
|---|---:|---:|---:|---:|---:|---:|
| synthetic | 1.8 % / 1.6 % | 0.35 % / 0.29 % | 5 464 / 4 423 | 8.6 % / 8.4 % | 3.6 % / 3.0 % | **1.691 ms** |
| challenging | 2.8 % / 1.1 % | 0.27 % / 0.07 % | 4 271 / 912 | 13.4 % / 6.0 % | 3.0 % / 0.8 % | 2.270 ms |
| site2_outdoor | 5.0 % / 4.5 % | 0.61 % / 0.79 % | 8 545 / 11 334 | 17.8 % / 17.6 % | 5.9 % / 7.3 % | 2.348 ms |
| site1_indoor | 2.0 % / 2.8 % | 0.21 % / 0.33 % | 2 835 / 5 743 | 11.1 % / 14.7 % | 2.4 % / 3.9 % | 2.663 ms |
| site3_custom | 7.8 % / **19.5 %** | 1.12 % / **4.28 %** | 19 546 / **76 056** | 35.6 % / **56.1 %** | 11.5 % / **36.3 %** | **3.887 ms** |

Nhận xét:

- **Phần lớn pixel bị loại ở shortcut**, nhưng chi phí nạp bộ nhớ cho chúng vẫn đủ 17 lần (§3.2 mục 1). Đây là lãng phí lớn nhất của FAST và không phụ thuộc dữ liệu.
- **Ca nặng nhất là ảnh có texture lặp** (`site3_custom` phải, lưới chắn): `n_cand` lớn hơn 7–80 lần các ảnh khác, 56 % warp phân kỳ ở FAST, 36 % warp vào vòng 8 láng giềng ở NMS. CUB sort cũng phải xếp nhiều khoá hơn. Kết quả là S2 4K của case này dài gấp `2.3×` `synthetic`.
- Thứ tự theo `n_cand` gần khớp thời gian S2 (trừ cặp site1/site2 đảo nhau). Vậy biến thiên S2 giữa các case chủ yếu đến từ dữ liệu, còn chi phí nền (FAST đọc 17 float/pixel) là phần không đổi.
- Kiểm chéo bản sao: ở các ảnh có `n_cand < 2000`, `n_cand` khớp `keypoints_a/b` của V0 trong ±3 (ví dụ `site1_indoor/small` trái `1092 = 1092`).

---

## 5. Các hướng tối ưu Stage 2 khả thi (mỗi hướng là **một** ý tưởng, chưa thực hiện)

| # | Ý tưởng | Thay đổi | Lợi tối đa ước lượng ở 4K | Rủi ro / test cần có |
|---|---|---|---|---|
| S2-a | **Shared-memory tiling cho FAST** | Block 2D (ví dụ 32×8) nạp tile `(32+6)×(8+6)` float vào shared một lần, rồi 17 lần đọc lấy từ shared | ~~FAST `0.829 → ~0.30–0.40 ms`/ảnh~~ — **ước lượng cũ không còn giá trị**: ncu cho thấy FAST bị giới hạn bởi ALU, không phải bộ nhớ (§3.1b), nên tiling khó đem lại lợi lớn. Block 2D có thể giảm phép chia/lấy dư chỉ số (lợi phụ), chưa định lượng được **[Ước lượng]** | Kết quả bit-exact dễ giữ vì cùng phép so sánh float; test Suite 11 hiện có đủ để bắt sai |
| S2-b | Hoãn nạp vòng tròn sau shortcut | Nạp tâm + 4 điểm cardinal, chỉ nạp 12 điểm còn lại cho lane qua shortcut | Nạp logic `68 → ~22 B/pixel`; lợi phụ thuộc mức phân kỳ (6–56 % warp vẫn nạp) | Đơn giản; nhưng nếu làm cùng S2-a thì thành hai ý tưởng, vi phạm quy tắc "một tối ưu/version" |
| S2-c | Gộp FAST + NMS | Tính response cho tile có halo 1 trong shared, NMS ngay trong block, bỏ ghi/đọc `d_resp` | Bỏ 66 MB lưu lượng + 1 launch; ≈ `0.4–0.5 ms`/ảnh **[Ước lượng]** | Phức tạp, phải tính lại response ở halo; thứ tự `atomicAdd` thay đổi nhưng Top-K vẫn tất định nhờ sort |
| S2-d | Bỏ đồng bộ host giữa NMS và sort | Dùng `n_cand` trên device + sort với kích thước tối đa có giới hạn | ≈ `0.1–0.3 ms`/cặp (đa phần nằm ngoài vùng đo S2, chỉ thấy ở E2E) | Ảnh hưởng cấp phát workspace CUB |

---

## 6. So sánh với Stage 1 cho quyết định V3

### 6.1 Dư địa tuyệt đối (nsys V2 4K, cùng phiên)

| | Stage 1 — D3 Gaussian tiling | Stage 2 — S2-a FAST tiling |
|---|---|---|
| Kernel mục tiêu | `kernel_gaussian_blur` 1.347 ms/ảnh, 15 % đỉnh | `kernel_fast_response` 0.829 ms/ảnh, 25 % đỉnh |
| Nạp logic/pixel | 100 B (25 lần đọc) | 68 B (17 lần đọc) |
| Dư địa đến lý tưởng | **1.14 ms/ảnh → 2.28 ms/cặp** | 0.62 ms/ảnh → 1.24 ms/cặp |
| Phụ thuộc dữ liệu | Không | Có (`site3` nặng gấp 2.3×) |
| Đặc tả trong plan | Có sẵn (Mục 9 D3: tile 16×16, halo 2, 20×20 float) | Chưa có; cần viết mới |
| Rủi ro correctness | Thấp: cùng phép cộng theo cùng thứ tự `ky, kx` nếu giữ vòng lặp | Thấp |
| Giới hạn chính theo ncu | **Đường nạp (LSU, LG Throttle)**: đúng loại nghẽn mà tiling giải quyết | **ALU**: tiling bộ nhớ không nhắm đúng nghẽn |

Thêm một điểm cho Stage 1: blur dùng block 16×16. Mỗi warp phủ 16 pixel × 2 hàng, nên mỗi lần nạp chỉ dùng 64 B của dòng cache 128 B. ncu đo sector/request của blur là `5.59`, cao hơn FAST (`3.98`), khớp với giải thích này **[ncu]**; tiling sẽ sửa luôn vấn đề đó.

### 6.2 Hai tiêu chí xếp hạng đang cho kết quả khác nhau

| Tiêu chí | Kết quả V2 | Nguồn |
|---|---|---|
| Mục 9 D1: tỷ trọng **trung bình Medium + Large** (benchmark sạch, 5 case) | S5 `23.75 %` > **S2 `22.47 %`** > S1 `21.55 %` > S4 `11.86 %` > S3 `11.62 %` > S6 `8.74 %` | `aggregate.csv` |
| Chỉ Large 4K (benchmark sạch) | **S1 `28.8 %`** > S2 `27.1 %` > S5 `16.1 %` | `aggregate.csv` |
| nsys V2 4K (`synthetic`) | **S1 `30.2 %`** > S2 `23.6 %` > S5 `15.8 %` (Mục 25.8.4, `notebooks/v2_check.ipynb`); session `v2p2-20261130-b`: S1 `30.1 %` > S2 `24.2 %` > S5 `17.1 %` | `project_plan.md` 25.8.4; `stats-v2-large_cuda_gpu_kern_sum.csv` |

- Nếu áp **đúng nguyên văn** Mục 9 D1, Stage 5 vẫn đứng đầu. Ở 1080p, `kernel_ransac_generate_samples_v2<<<1,1>>>` (1 thread) vẫn chiếm `20.9 %` GPU time nsys, cao nhất trong mọi kernel. Đây là chi phí S5 mà V2 chưa tháo, nằm ngoài phạm vi V2-T3, nhưng nhóm cần biết khi chốt V3.
- Giữa S1 và S2 (phạm vi của ghi chú này), hai tiêu chí cùng kết luận: **dư địa bộ nhớ của S1 lớn hơn** (2.28 so với 1.24 ms/cặp ở 4K). S2 chỉ nhỉnh hơn S1 về tỷ trọng ở Medium, và chênh lệch nhỏ (`17.8 %` so với `14.3 %`).

### 6.3 Khuyến nghị (để nhóm quyết định tại `G2.md` §5)

1. Nếu nhóm chọn V3 trong nhóm S1/S2 theo profile 4K, như Mục 25.5 chặng 4 đã định hướng: chọn **D3 — Gaussian shared-memory tiling**.
2. Với Stage 2: **không** đề xuất S2-a (tiling cho FAST) làm ứng viên số 2 nữa, vì ncu cho thấy FAST nghẽn ALU. Nếu cần ứng viên Stage 2, hướng đáng xét hơn là giảm lệnh ALU mỗi pixel của FAST (ví dụ block 2D bỏ phép chia/lấy dư, tính địa chỉ gọn hơn) hoặc S2-c/S2-d. Cần đo lại trước khi chọn.
3. Nếu nhóm áp nguyên văn Mục 9 D1 (trung bình Medium/Large), cần thảo luận riêng phương án tối ưu `kernel_ransac_generate_samples_v2` trước khi bỏ qua S5.

---

## 7. Giới hạn và việc cần làm để xác nhận

- **Đã chạy `ncu` ngày 30/11/2026** (§1, §3.1b). Kết quả so với kỳ vọng ghi trước khi đo:

  | Kỳ vọng | Kết quả | Kết luận |
  |---|---|---|
  | `dram__bytes_read` của FAST gần 33 MB, L2 hit cao | `47.0 MB`, L2 hit `76 %` | Đúng một phần (DRAM nạp ≈ `1.4×` dữ liệu) |
  | Sector/request của FAST khoảng 4.5–5 | `3.98` | **Sai** |
  | Blur có sector/request cao hơn FAST | `5.59 > 3.98` | Đúng |
  | NMS giới hạn bởi độ trễ | `51 %` warp stall long-scoreboard | Đúng |
  | FAST memory-bound (ngầm định ở §0 cũ) | Compute `67.6 %` > Memory `33.7 %`, ALU-bound | **Sai** |

- **Chưa đo:** chi phí `atomicAdd` của NMS (§3.3) và phân rã lệnh ALU của FAST theo dòng mã (cần PC sampling / source view). Các mục này vẫn là **[Ước lượng]**.
- Lệnh đã dùng (metric chọn lọc; lần chạy SOL dùng `--section SpeedOfLight --section WarpStateStats --section MemoryWorkloadAnalysis --launch-count 3`). Lệnh đề xuất ban đầu:

```bash
ncu --kernel-name regex:"kernel_fast_response|kernel_nms_compact|kernel_gaussian_blur" --launch-skip 0 --launch-count 3 \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,smsp__thread_inst_executed_per_inst_executed.ratio,\
smsp__average_warp_latency_issue_stalled_long_scoreboard \
    ./stitch dataset/synthetic/left_large.jpg dataset/synthetic/right_large.jpg out.png --version 2 --runs 1
```

  Kỳ vọng để xác nhận ghi chú:
  - `dram__bytes_read` của FAST gần 33 MB và L2 hit rate cao: nút cổ chai là lưu lượng L2→SM và độ trễ, chưa phải DRAM.
  - Sector/request của FAST khoảng 4.5–5.
  - Blur có sector/request cao hơn FAST.
- Thống kê §4 tính trên bản sao CPU (float32, thứ tự cộng có thể khác 1 ULP). Số đếm sai lệch ≤ 0.2 % so với V0.
- Thời gian tuyệt đối trong §3 lấy từ nsys (bị phóng đại). Chỉ tỷ lệ và phép so sánh S1 với S2 trong cùng phiên là đáng tin.

---

## 8. Ký xác nhận

| Vai trò | Người | Kết luận | Ngày |
|---|---|---|---|
| Author V2-T3 | Nguyễn Lê Tấn Tiến (23120369) | Đã lập ghi chú (ký khi commit bằng tài khoản Git của Tiến) | 2026-11-30 |
| Reviewer | Phạm Minh Thông (23120364) | **PASS** — Xác nhận phân tích `ncu` & đồng thuận chọn `D3` (Gaussian 5×5 Shared-Memory Tiling, Stage 1) làm **V3** (xem `evidence/reviews/G2.md` §3 & §5) | 2026-11-30 |
