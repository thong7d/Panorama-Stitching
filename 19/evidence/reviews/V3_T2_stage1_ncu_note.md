<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: So sánh Nsight Compute kernel blur Stage 1 V2 với V3 ở 4K — task V3-T2
      (project_plan.md Mục 26.3, 26.5 Chặng 2B; tiếp nối V2_T3_stage2_memory_note.md)
Author: Nguyen Le Tan Tien (23120369)
Reviewer (chưa ký): Pham Minh Thong (23120364)
External sources: NVIDIA Nsight Compute documentation (tên metric, ý nghĩa stall reason).
Phạm vi: chỉ đo và phân tích, không sửa kernel hay bất kỳ file nào trong src/.
-->

# V3-T2 — `kernel_gaussian_blur` (V2) và `kernel_gaussian_blur_v3` (V3) ở 4K trên Tesla T4

## 0. Tóm tắt

| Câu hỏi | Trả lời ngắn |
|---|---|
| V3 có nhanh hơn V2 không? | **Không.** Dưới ncu, blur 4K mỗi ảnh: V2 `1.363 ms`, V3 `1.383 ms` (**chậm hơn 1.5 %**). Khớp benchmark sạch của Thông (Mục 26.6): Stage 1 4K `0.93×`. **[ncu]** |
| Tiling có gỡ được nghẽn cũ không? | **Có.** Stall LG Throttle giảm từ `15.75` xuống `~0` chu kỳ/lệnh. Số global load request giảm `15.4×` (`6.48 M → 0.42 M`), sector giảm `13×` (`36.2 M → 2.79 M`). **[ncu]** |
| Vì sao vẫn không nhanh hơn? | Nghẽn **chuyển sang pipe shared memory (MIO)**: stall MIO Throttle `15.87` chu kỳ/lệnh, cộng long scoreboard `4.53` và barrier `3.73`. Tổng chu kỳ/lệnh tăng `22.5 → 30.6`. **[ncu]** |
| Có bank conflict không? | **Có, 2-way trên mọi lệnh nạp shared.** `12.96 M` wavefront cho `6.48 M` request (đúng `2×`); ncu báo `6 480 000` wavefront thừa, ước lượng tăng tốc nếu sửa `48 %`. Nguyên nhân tính được từ code (§3.2). **[ncu] [Tính]** |
| Đầu ra có đổi không? | **Không.** PNG V2 và V3 trùng SHA-256 trên cả 2 cặp 4K đã đo; Test 13 (V3-T1) cho blur V3 = V1 bit-exact. **[Đo]** |
| Kết luận | Kết quả V3 là **âm/trung tính có giải thích được**. Không phải lỗi correctness. Hướng sửa thuộc phạm vi Thông (§5); nhánh này không sửa `src/`. |

> Nhãn độ tin cậy: **[ncu]** = Nsight Compute trên T4 phiên `v3t2-20261201T070719Z`; **[Đo]** = số đo T4 khác có trong evidence; **[Tính]** = suy ra bằng số học từ code và số đo; **[Ước lượng]** = suy luận chưa có số đo xác nhận.

---

## 1. Nguồn số liệu và cách đo

| Mục | Giá trị |
|---|---|
| Phiên | `v3t2-20261201T070719Z`, Tesla T4, driver `580.82.07`, CUDA `13.0`, ncu `2025.3.1` |
| Commit | `89fdc31` (nhánh `feat/tien-v3-verify`, `src/` giống `main` `b03c7eb`) |
| Notebook | `evidence/reviews/v3_stage1_audit/v3_t2_ncu_check.ipynb` |
| Lệnh | `./stitch dataset/<case>/left_large.jpg dataset/<case>/right_large.jpg out.png --version {2,3} --runs 1` |
| Lọc kernel | `--kernel-name regex:kernel_gaussian_blur --launch-skip 0 --launch-count 2` = 2 lần gọi blur đầu tiên (ảnh A và ảnh B, 3840×2160) |
| Cặp ảnh | `synthetic/large`, `site3_custom/large` (cùng 2 cặp V2-T3 đã đo, để so được) |
| Evidence | `evidence/reviews/v3_stage1_audit/ncu/v3t2-20261201T070719Z/`: `*.raw.csv` (metric chọn lọc), `*.ncu-rep` (SpeedOfLight, MemoryWorkloadAnalysis, WarpStateStats, Occupancy, LaunchStats, SourceCounters), `*.details.csv`, `*.stalls_raw.csv`, `synthetic-large-v3.rules.txt`, `summary.json` |

**Cảnh báo khi đọc số:** ncu khoá xung nhịp và xoá cache trước mỗi kernel, nên thời gian tuyệt đối chỉ dùng để so V2 với V3 trong cùng phiên. Hai cặp ảnh cho số gần như giống hệt nhau (chênh `< 0.2 %`), vì blur không phụ thuộc nội dung ảnh. Bảng dưới lấy `synthetic/large`, trung bình 2 ảnh.

---

## 2. Bảng so sánh (4K, mỗi ảnh) **[ncu]**

| Metric | V2 `kernel_gaussian_blur` | V3 `kernel_gaussian_blur_v3` | Thay đổi |
|---|---:|---:|---|
| Thời gian kernel | `1.363 ms` | `1.383 ms` | **+1.5 %** (chậm hơn) |
| DRAM throughput (% đỉnh) | `21.5 %` | `20.4 %` | ≈ |
| DRAM đọc / ghi | `53.6 MB` / `39.9 MB` | `50.8 MB` / `39.5 MB` | đọc `−5 %` |
| Global load request | `6 480 000` | `421 200` | **`−93.5 %`** |
| Global load sector | `36 227 877` | `2 789 740` | **`−92.3 %`** |
| Sector / request | `5.59` | `6.62` | tệ hơn (§3.3) |
| L1/TEX hit rate | `90.3 %` | `9.1 %` | mất tái sử dụng L1 (dự kiến) |
| L2 hit rate | `78.9 %` | `81.1 %` | ≈ |
| Shared load wavefront | `0` | `12 960 000` | mới |
| Shared bank conflict (load) | `0` | `6 480 000` | **2-way trên mọi lệnh** |
| Shared bank conflict (store) | `0` | `0` | |
| Warp cycles / issued instruction | `22.5` | `30.6` | **+36 %** |
| Stall chính (chu kỳ/lệnh) | LG Throttle `15.75` | MIO Throttle `15.87` | nghẽn đổi chỗ |
| Stall long scoreboard | `0.40` | `4.53` | tăng |
| Stall barrier | `0` | `3.73` | mới (`__syncthreads`) |
| Achieved occupancy | `85.0 %` | `94.7 %` | tốt hơn |
| Registers / thread | `42` | `31` | tốt hơn |
| Static shared / block | `0` | `1.6 KB` | `20×20` float |
| Compute (SM) throughput | `45.5 %` | `50.1 %` | |
| L1/TEX cache throughput | `99.2 %` | `96.4 %` | cả hai sát trần |

Stall lấy từ `smsp__average_warps_issue_stalled_*_per_issue_active.ratio` (đơn vị: chu kỳ trên mỗi lệnh phát). V2 `15.75` khớp số V2-T3 đã đo (`15.7`).

---

## 3. Phân tích

### 3.1 Tiling làm đúng việc của nó

V2 đọc 25 giá trị từ global cho mỗi pixel, nên hàng đợi load/store (LSU) đầy và warp chờ ở LG Throttle. V3 nạp tile một lần vào shared memory: mỗi block đọc `20×20 = 400` float thay vì `256 × 25 = 6400` lượt đọc. Số đo khớp với tính toán **[Tính]**:

- Request global của V3: block có 256 thread nạp 400 phần tử trong 2 vòng. Vòng 1 dùng 8 warp, vòng 2 còn 144 phần tử nên dùng 5 warp: `13` request/block. Số block `240 × 135 = 32 400` → `421 200` request, **khớp đúng số ncu**.
- Request global của V2: `259 200` warp × `25` lần đọc = `6 480 000`, **khớp đúng**.

LG Throttle biến mất. Giả thuyết của V2-T3 (blur nghẽn ở đường nạp global) là đúng.

### 3.2 Bank conflict 2-way trên mọi lệnh nạp shared

Block `16×16` nên một warp (32 lane) phủ **2 hàng** của tile: lane `0..15` ở hàng `ty`, lane `16..31` ở hàng `ty+1`. Địa chỉ shared của một lần đọc là `(ty + 2 + ky) * 20 + (tx + 2 + kx)`. Với 32 bank 4 byte, bank = địa chỉ mod 32 **[Tính]**:

- Lane `0..15`: bank `b, b+1, …, b+15`.
- Lane `16..31`: lệch thêm stride hàng `20`, tức bank `b+20, …, b+35` ≡ `b+20, …, b+31, b, …, b+3`.
- 4 lane cuối đụng bank với 4 lane đầu, nên mỗi lệnh cần **2 wavefront**.

Mỗi pixel có 25 lệnh nạp shared: `259 200` warp × `25` = `6 480 000` request, ra `12 960 000` wavefront và `6 480 000` conflict, **khớp đúng số ncu**. ncu ước lượng sửa được phần này tăng tốc cục bộ `48 %`.

Stride `20` là con số không tránh được với tile `20` cột và block 16 cột. Muốn hết conflict thì 2 hàng trong một warp phải lệch nhau 16 bank (stride ≡ 16 mod 32), hoặc mỗi warp chỉ phủ 1 hàng (block rộng 32).

### 3.3 Pha nạp tile kém coalesced và tạo barrier stall

- Vòng lặp nạp dùng `idx / 20` và `idx % 20`. 32 lane liên tiếp phủ khoảng 1.6 hàng tile, nên một request chạm 2 đoạn hàng không thẳng hàng 128 B: sector/request `6.62` (V2 là `5.59`). ncu báo `1 288 448` sector thừa (33 %), ước lượng tăng tốc `27 %`.
- Vòng 2 chỉ có 144 thread làm việc. 112 thread còn lại chờ ở `__syncthreads()`: stall barrier `3.73`.
- Phép chia/dư 32-bit và tính chỉ số là thêm lệnh số nguyên trên mỗi phần tử nạp.

### 3.4 Vì sao V2 không tệ như tưởng

V2 có L1 hit `90 %`: các block lân cận đọc chồng vùng 5×5 và L1 giữ được phần lớn. Tiling vì vậy chỉ thay một nguồn dữ liệu đã nhanh (L1) bằng shared memory, đổi lại thêm barrier, bank conflict và lệnh tính chỉ số. Đây cũng là giải thích trong ghi chú của Thông ở Mục 26.6. ncu nay xác nhận bằng số.

### 3.5 Đối chiếu với benchmark sạch (không profiler)

| Nguồn | 4K V2 → V3 |
|---|---|
| ncu (phiên này, chỉ kernel blur) | `1.363 → 1.383 ms` (`0.985×`) |
| Benchmark Thông, Mục 26.6, Stage 1 (gray + blur, 2 ảnh) | `synthetic` `2.523 → 2.722 ms` (`0.93×`); `site2_outdoor` `2.608 → 2.813 ms` (`0.93×`) |

Hai nguồn cùng chiều: V3 chậm hơn V2 ở 4K. Mức chênh khác nhau vì ncu khoá xung nhịp base và xoá cache, còn benchmark chạy ở xung nhịp boost. Tỷ lệ cụ thể của Final lấy từ benchmark 60 cấu hình của Tuấn, không lấy từ ncu.

---

## 4. Correctness dưới ncu **[Đo]**

| Cặp | Status / model | PNG V2 vs V3 |
|---|---|---|
| `synthetic/large` | `SUCCESS`, homography, 606/612 inliers | SHA-256 trùng (`a788cb89…`) |
| `site3_custom/large` | `LOW_CONFIDENCE`, `translation_fallback`, 8/15 inliers | SHA-256 trùng (`a575f076…`) |

Ca `site3_custom/large` trên V3 cho đúng kết quả của V0/V1/V2 (`failure_01` trong `dataset/manifest.json`).

---

## 5. Hướng cải thiện (mỗi hướng một ý tưởng, **chưa thực hiện**, thuộc phạm vi Thông)

| # | Ý tưởng | Nhắm vào | Giữ bit-exact? |
|---|---|---|---|
| S1-a | Block `32×8` (tile `36×12`): mỗi warp phủ đúng 1 hàng, hết bank conflict; nạp hàng 32 float thẳng hàng 128 B | conflict 2-way, sector/request | Có (cùng thứ tự cộng ky, kx) |
| S1-b | Giữ block `16×16`, đệm hàng tile lên stride `48` (≡ 16 mod 32) | conflict 2-way | Có. Tốn shared `20×48×4 = 3.75 KB`/block |
| S1-c | Nạp tile theo hàng (mỗi warp nạp các hàng liền nhau, bỏ `idx/20`) | coalescing, lệnh chỉ số, barrier | Có |
| S1-d | Mỗi thread tính 2–4 pixel theo chiều dọc, tái dùng giá trị trong thanh ghi | MIO throttle (giảm lệnh nạp shared) | Có nếu giữ thứ tự cộng |
| S1-e | Lọc tách được: kernel 5×5 hiện tại đúng bằng tích ngoài của `[0.06136, 0.24477, 0.38774, 0.24477, 0.06136]` (sai số `< 1e-6`) | giảm 25 → 10 phép nhân-cộng | **Không** — đổi thứ tự cộng, cần nới ngưỡng so V0 (cần nhóm duyệt) |

Ước lượng tăng tốc cục bộ của ncu: sửa shared conflict `48 %`, sửa coalescing `27 %` **[ncu, ước lượng của công cụ]**. Không cộng dồn được hai số này.

---

## 6. Giới hạn

- Chỉ đo 2 cặp 4K. Không đo 720p/1080p dưới ncu; benchmark của Thông cho thấy ở `synthetic/small` V3 nhanh hơn (`1.28×`), nên kết luận "V3 chậm hơn" chỉ đúng ở 4K và 1080p.
- ncu chỉ đo kernel blur. Kernel `kernel_rgb_to_gray` không đổi giữa V2 và V3 nên không đo.
- Phân tích bank conflict ở §3.2 suy ra từ code và khớp số đếm ncu. Chưa xem SASS từng dòng (Source view); `*.ncu-rep` có SourceCounters để xem lại.

---

## 7. Ký xác nhận

| Vai trò | Người | Kết luận | Ngày |
|---|---|---|---|
| Author V3-T2 | Nguyễn Lê Tấn Tiến (23120369) | Đã lập ghi chú (ký khi commit bằng tài khoản Git của Tiến) | 2026-12-01 |
| Reviewer | Phạm Minh Thông (23120364) | **PASS** (xác nhận phân tích `ncu` 4K: giảm 93.5% global loads nhưng 2-way bank conflict `s_tile[20][20]` + `idx/20` đẩy nghẽn sang MIO Throttle `15.87`) | 2026-12-01 |
