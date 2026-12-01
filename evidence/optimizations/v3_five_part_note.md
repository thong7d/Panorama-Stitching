<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Báo cáo 5 phần cho V3 (task V3-R3, project_plan.md Mục 9 "Five-part report template", 26.3)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392); reviewer: Thông (biên đo, công thức speedup, tính nhất quán)
External sources: project_plan.md; evidence/optimizations/v2_five_part_note.md; NVIDIA CUDA C++
  Programming Guide (shared memory, bank conflicts). Không có mã sao chép.
Sinh tự động bởi scripts/run_v3_p3.py --phase report từ evidence/; KHÔNG sửa tay số liệu —
muốn đổi số thì chạy lại phase report. Văn xuôi giải thích được viết sẵn trong script.
-->

# V3 — Gaussian 5×5 Shared-Memory Tiling (20×20 tile, Stage 1)

> **Trạng thái:** số liệu chính thức lấy từ session **`v3p3-20261201T073733Z`** (Colab Tesla T4, 580.82.07, 15360 MiB); technical_status = **PASS**. **Đã đóng Gate G3 (PASS, 2026-12-01)** tại `evidence/reviews/G3.md`.

| Mục | Giá trị |
|---|---|
| Version / parent | `V3` / `V2` (`version_manifest.json`) |
| Owner tối ưu | Phạm Minh Thông (23120364) |
| Người viết note | Đào Quốc Tuấn (23120392) |
| Session chính | `v3p3-20261201T073733Z` (+ `v3p3-20261201T073733Z-cv10`) |
| Source | `source_sha = e9cc8069cf599affbde0061b5ec033b2ce965012`, `source_tree_dirty = False`; `source_hash = a46d1115258cd8e66a8d0c361fd3725242d5c52f9de093b86fa77eaa77a5c604` |
| data_hash / config_hash | `e433fa1ffc0439477e93bae9a0c8b628e50fb75a2d89ba1e3476d4e54ccd35e8` / `2d139f6c86903245a33806f4d39707f52e9ac5b4d9c6ce86b9713942644e9587` |
| GPU / toolchain | Tesla T4, 580.82.07, 15360 MiB / Build cuda_13.0.r13.0/compiler.36424714_0, g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0, Python 3.13.16 |
| Flags | `NVCC_FLAGS = -O3 -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra,-Wno-missing-field-initializers` |
| Lệnh | `python3 scripts/run_v3_p3.py --phase all --session-id v3p3-20261201T073733Z` (bench: `benchmark_final.py --versions 0 1 2 3 --runs 5 --parent-reports`) |
| Artifact | `evidence/optimizations/v3p3-20261201T073733Z/` (summary.md, aggregate.json/.csv, raw_runs.jsonl, session.json, correctness/); `evidence/profiles/v3p3-20261201T073733Z/` (build/bench/sanitizer/nsys logs, `p3_summary.json`); PNG + log từng lệnh ở `output/final/` (không commit) |

---

## 1. Bottleneck — số liệu của version trước (V2)

Nguồn: phiên đóng Gate G2 `g2closure-20261130T163621Z` trên Tesla T4 (`evidence/optimizations/g2closure-20261130T163621Z/aggregate.json`, `evidence/profiles/g2closure-20261130T163621Z/nsys/13_nsys_v2_kern_sum.log`) và `evidence/reviews/V2_T3_stage2_memory_note.md`. Đây là **parent evidence** đã được ký ở `evidence/reviews/G2.md`.

**Tỷ trọng stage trên `kernel_total` của V2 (trung bình 5 case, CUDA events):**

| Stage | Small (720p) | Medium (1080p) | Large (4K) | Trung bình Med+Large (theo thời gian) |
|---|---:|---:|---:|---:|
| **S1 Gray + Gaussian** | 8.6% | 14.6% | 28.7% | **24.35%** |
| S2 FAST + NMS + Top-K | 12.8% | 17.2% | 27.0% | 24.01% |
| S3 ORB | 19.6% | 15.5% | 8.5% | 10.62% |
| S4 Matching | 15.6% | 15.3% | 8.2% | 10.36% |
| S5 RANSAC | 39.8% | 31.2% | 15.4% | 20.28% |
| S6 Warp + blend | 3.7% | 6.2% | 12.2% | 10.38% |

Ở 4K, V2 có S1 = 2.309 ms trên kernel_total 8.044 ms và E2E 35.917 ms; H2D + D2H = 27.642 ms (**77.0% E2E**).

**Top kernel V2 ở 4K (`nsys`, synthetic/large):**

| Kernel V2 | % GPU time | Avg/lần gọi (µs) | Ghi chú |
|---|---:|---:|---|
| `kernel_gaussian_blur` | 22.0% | 889.9 | **#1 toàn pipeline** — mục tiêu V3 |
| `kernel_fast_response` | 14.0% | 566.6 | S2, ALU-bound theo `ncu` (V2-T3) |
| `kernel_stage6_warp_blend` | 12.7% | 1031.2 |  |
| `kernel_ransac_generate_samples_v2` | 10.6% | 859.8 | S5, LCG tuần tự bit-exact seed 42 |
| `kernel_rgb_to_gray` | 8.2% | 331.7 | Stage 1, không đổi ở V3 |
| `kernel_orb_descriptors` | 8.2% | 331.7 |  |

**Vì sao là `kernel_gaussian_blur` (Mục 26.1):** `ncu` (V2-T3) cho thấy kernel bị **LSU / memory-load bound**: 49 GB/s (≈15% đỉnh DRAM của T4), `LG Throttle` 15.7 cycles/inst, 5.59 sectors/request; mỗi pixel đầu ra đọc 25 giá trị `float` từ global memory (100 B) dù 24/25 giá trị trùng với pixel lân cận. Trong khi đó S2 (`kernel_fast_response`) là ALU-bound (67.6% ALU) và phần S5 còn lại bị khóa bởi hợp đồng LCG tuần tự.

## 2. Idea — một ý tưởng tối ưu và lý do phần cứng

**Một ý tưởng duy nhất (Candidate B, Mục 9 D3):** chuyển tích chập Gaussian 5×5 từ đọc global memory lặp 25 lần/pixel
sang **shared-memory tiling**: mỗi block 16×16 nạp hợp tác một tile 20×20 `float` (tile nội tâm 16×16 + halo 2 mỗi
phía, 1.6 KB/block) vào shared memory một lần, sau đó 256 thread đọc 25 lân cận từ shared memory.

Lý do phần cứng (kỳ vọng):
- Số lần đọc global/pixel giảm từ 25 xuống 400/256 = **1.5625** (giảm ≈16×); phần đọc lặp chuyển sang shared memory có
  độ trễ thấp (~30 cycle) và băng thông cao hơn nhiều so với đường LSU → L1/TEX → L2.
- Giảm áp lực hàng đợi LSU (`LG Throttle`) là nguyên nhân stall chính mà `ncu` đã chỉ ra ở V2.
- Không đổi thuật toán: cùng hằng số `d_gauss_kernel` trong `__constant__`, cùng boundary clamp như V0, cùng thứ tự cộng
  `ky → kx` nên kết quả bit-exact với V2 (và V0 sau khi ép float).

Cố ý **không** làm trong V3 (Mục 26.2): separable 1D, fusion `rgb_to_gray + blur`, CUDA streams, pinned memory, sửa
stage khác — để speedup đo được quy về đúng một ý tưởng.

## 3. Implementation — thay đổi kernel / data movement

Code (owner Phạm Minh Thông): `src/cuda_stage1_preprocess.cu` (`kernel_gaussian_blur_v3`, `stage1_preprocess_v3_gpu`),
điều phối qua `CudaPipelineConfig.use_v3_stage1` trong `src/cuda_pipeline.cu` (`run_v3_opt2_cuda`: Stage 1 V3 + Stage 5 V2,
`parent_version = "V2"`); CLI `--version 3` trong `src/main.cu`.

| Thành phần | V2 (`kernel_gaussian_blur`) | V3 (`kernel_gaussian_blur_v3`) |
|---|---|---|
| Grid / block | `ceil(w/16) × ceil(h/16)`, 16×16 | giữ nguyên |
| Đọc global / pixel | 25 lần (clamp từng lân cận) | ≈1.5625 (nạp tile 20×20 = 400 phần tử bằng 256 thread, 2 vòng: 256 + 144) |
| Boundary clamp | `max(0, min(w-1, x+kx))` khi đọc | clamp tọa độ khi **nạp** tile — khớp 100% logic biên |
| Đồng bộ | không | đúng 1 `__syncthreads()` sau khi nạp; thread ngoài ảnh vẫn tham gia nạp rồi mới `return` |
| Shared memory | 0 | `__shared__ float s_tile[20][20]` = 1600 B/block |
| Tích chập | 25 FMA, đọc global | 25 FMA, đọc shared, cùng thứ tự `ky, kx` |

Data movement: không thêm transfer; H2D/D2H/control copy giữ nguyên V2. `kernel_rgb_to_gray` và S2–S6 dùng chung với V2.
Event CUDA của Stage 1 bao cả `rgb_to_gray` + blur ở cả V2 và V3 (cùng hàm `run_stage1_preprocess`, chỉ khác cờ
`use_v3_tiling`) nên biên đo S1 giữa hai version giống hệt nhau.

## 4. Result — correctness, Avg/Median/Min, speedup

### 4.1 Build, test và sanitizer (`evidence/profiles/v3p3-20261201T073733Z/p3_summary.json`)

| Kiểm tra | Kết quả |
|---|---|
| `make cpu` | PASS (exit 0, 0 compiler warning) |
| `make cuda` | PASS (exit 0, 0 compiler warning) |
| `make test_cuda` | PASS (exit 0, 0 compiler warning) |
| `make test` | PASS |
| `test_scripts.py` | PASS |
| `test_v2_review.py` | PASS |
| `./test_cuda` | PASS; `[SKIP]` = 0; có Test 12 = True |
| compute-sanitizer V3 | **7/7** PASS (PASS) — memcheck/racecheck/synccheck `test_cuda`, `stitch --version 3` small; memcheck `stitch --version 3` 4K |
| nsys V2/V3 medium + large | PASS |

### 4.2 Correctness (`scripts/validate_cpu_gpu.py`, chạy trước bảng speedup)

| Tiêu chí | Ngưỡng | Kết quả V3 (15 cấu hình) |
|---|---|---|
| `V3 vs V0` overall | PASS | **PASS** ({'PASS': 15, 'FAIL': 0, 'NOT_RUN': 0}) |
| `V3 vs V2` trực tiếp (SSIM/IoU/status/model) | PASS | **PASS** ({'PASS': 15, 'FAIL': 0, 'NOT_RUN': 0}) |
| status & transform_model = V0 | bằng nhau | **15/15** |
| grid RMSE vs V0 | ≤ 1.0 px | max **0.000000 px** |
| grid RMSE vs V2 (parent) | ≤ 1.0 px (kỳ vọng 0) | max **0.000000 px** |
| SSIM vs V0 trên common valid mask | ≥ 0.98 | min **0.9999592839** |
| SSIM vs V2 | ≥ 0.98 | min **1.0000000000** |
| coverage IoU | ≥ 0.99 | min **1.000000** |
| synthetic GT RMSE small/medium/large | ≤ 0.1% đường chéo (1.47 / 2.20 / 4.41 px) | **0.49578 / 0.31865 / 0.23763 px** |
| Ca LOW_CONFIDENCE | ghi rõ | `site3_custom/large` (giống hệt V0/V1/V2) |
| Repeated runs bit-exact (diagnostics) | giống nhau mọi run | True |

### 4.3 Timing (1 warm-up + 5 timed runs, không profiler)

**Bảng chính — scene `site2_outdoor` (chọn trước theo Mục 20.5):**

| Size | Version | S1 avg (ms) | Kernel avg (ms) | E2E avg / median / min (ms) | Speedup vs V0 | Speedup vs parent |
|---|---|---:|---:|---:|---:|---:|
| small | V0 | 58.940 | 372.872 | 372.885 / 374.247 / 366.494 | 1.00× | N/A |
| small | V1 | 0.349 | 5.979 | 9.435 / 9.408 / 9.352 | 39.52× | 39.52× |
| small | V2 | 0.280 | 3.502 | 6.810 / 6.779 / 6.711 | 54.76× | 1.39× |
| small | V3 | **0.298** | 3.534 | **6.894** / 6.902 / 6.783 | 54.09× | **0.99×** |
| medium | V0 | 89.360 | 372.847 | 372.859 / 370.171 / 368.569 | 1.00× | N/A |
| medium | V1 | 0.566 | 5.095 | 11.998 / 11.974 / 11.811 | 31.08× | 31.08× |
| medium | V2 | 0.543 | 3.886 | 11.307 / 11.442 / 10.667 | 32.98× | 1.06× |
| medium | V3 | **0.561** | 3.857 | **10.848** / 10.731 / 10.554 | 34.37× | **1.04×** |
| large | V0 | 418.786 | 1264.990 | 1267.427 / 1105.446 / 1092.101 | 1.00× | N/A |
| large | V1 | 2.448 | 9.115 | 36.863 / 36.644 / 36.149 | 34.38× | 34.38× |
| large | V2 | 2.130 | 7.343 | 34.896 / 34.835 / 34.762 | 36.32× | 1.06× |
| large | V3 | **2.348** | 7.800 | **34.968** / 35.149 / 34.578 | 36.25× | **1.00×** |

**Trung bình 5 case theo size (cách trình bày Mục 25.8):**

| Size | S1 V2 → V3 (ms) | Kernel V2 → V3 (ms) | H2D + D2H V3 (ms) | E2E V0 / V2 / V3 (ms) | E2E V3 vs V2 | E2E V3 vs V0 |
|---|---|---|---:|---|---:|---:|
| small | 0.277 → 0.292 (**0.95×**) | 3.210 → 3.219 (1.00×) | 3.146 | 217.415 / 6.665 / 6.587 | **1.01×** | 33.01× |
| medium | 0.526 → 0.599 (**0.88×**) | 3.623 → 4.016 (0.90×) | 6.888 | 381.025 / 11.157 / 11.120 | **1.00×** | 34.27× |
| large | 2.356 → 2.369 (**0.99×**) | 8.141 → 7.857 (1.04×) | 27.862 | 1268.295 / 36.581 / 35.973 | **1.02×** | 35.26× |

**So với V0 (CPU tuần tự), cùng trung bình 5 case:**

| Size | S1 V0 → V3 (ms) | S1 V3 vs V0 | Kernel V0 → V3 (ms) | Kernel V3 vs V0 | E2E V3 vs V0 |
|---|---|---:|---|---:|---:|
| small | 43.749 → 0.292 | 149.93× | 217.406 → 3.219 | 67.54× | 33.01× |
| medium | 96.081 → 0.599 | 160.51× | 381.012 → 4.016 | 94.87× | 34.27× |
| large | 412.561 → 2.369 | 174.12× | 1265.942 → 7.857 | 161.13× | 35.26× |

Speedup S1 và kernel_total là thước đo phụ có nhãn riêng; E2E là thước đo chính theo đề (Mục 20.5).

**Stage 1 theo từng cấu hình (V2 → V3, avg ms):**

| Case | Small | Medium | Large |
|---|---|---|---|
| `synthetic` | 0.285 → 0.291 (0.98×) | 0.459 → 0.686 (0.67×) | 2.816 → 2.166 (1.30×) |
| `site1_indoor` | 0.318 → 0.336 (0.95×) | 0.584 → 0.589 (0.99×) | 2.490 → 2.234 (1.11×) |
| `site2_outdoor` | 0.280 → 0.298 (0.94×) | 0.543 → 0.561 (0.97×) | 2.130 → 2.348 (0.91×) |
| `site3_custom` | 0.258 → 0.274 (0.94×) | 0.529 → 0.538 (0.98×) | 2.300 → 2.155 (1.07×) |
| `challenging` | 0.243 → 0.260 (0.93×) | 0.517 → 0.619 (0.84×) | 2.045 → 2.944 (0.69×) |

### 4.4 Độ ổn định (CV) và đo lại

- 45 cấu hình GPU (V1..V3): max CV kernel_sum = **8.34%**, max CV E2E = **17.75%**.
- Cấu hình GPU có CV > 10% ở ma trận chính: site1_indoor/medium/V2 → đã đo lại 10 runs cho đủ V0..V3 tại `v3p3-20261201T073733Z-cv10`; chưa giải quyết: không còn.

| Case/size | Version | E2E avg (ms) | CV kernel | CV E2E | vs V0 | vs parent |
|---|---|---:|---:|---:|---:|---:|
| site1_indoor/medium | V0 | 342.357 | 2.66% | 2.66% | 1.00× | N/A |
| site1_indoor/medium | V1 | 12.286 | 1.99% | 1.55% | 27.87× | 27.87× |
| site1_indoor/medium | V2 | 10.788 | 0.66% | 2.26% | 31.73× | 1.14× |
| site1_indoor/medium | V3 | 10.647 | 0.29% | 6.67% | 32.16× | 1.01× |
- V0 (CPU đơn luồng) có CV > 10% ở 6 cấu hình (challenging/large, site2_outdoor/large, site3_custom/large, site3_custom/medium, synthetic/large, synthetic/small): jitter lịch vCPU của VM Colab dùng chung, không phải biến động GPU (như đã ghi ở G2); Average vẫn là số chính.

### 4.5 Đối chiếu mốc chuẩn Mục 26.6 (Thông, `notebooks/v3_check.ipynb`)

| Cặp ảnh | Size | S1 V3/V2 — phiên này (26.6) | E2E V3/V2 — phiên này (26.6) | Cùng xu hướng? |
|---|---|---|---|---|
| `synthetic` | small | 0.98× (1.28×) | 1.05× (1.17×) | Không — xem mục 5 |
| `synthetic` | medium | 0.67× (0.98×) | 0.86× (1.02×) | Có |
| `synthetic` | large | 1.30× (0.93×) | 1.05× (0.98×) | Không — xem mục 5 |
| `site2_outdoor` | small | 0.94× (0.93×) | 0.99× (0.98×) | Có |
| `site2_outdoor` | medium | 0.97× (0.96×) | 1.04× (0.97×) | Có |
| `site2_outdoor` | large | 0.91× (0.93×) | 1.00× (1.00×) | Có |

## 5. Analysis — kỳ vọng so với thực tế, giải thích profiler, trade-off

Nguồn: `evidence/profiles/v3p3-20261201T073733Z/nsys/stats-*_cuda_gpu_kern_sum.csv` (synthetic, `--runs 5` ⇒ mỗi kernel 6 lần gọi gồm warm-up; số dưới đây là trung bình/lần gọi).

| Kernel Stage 1 | Size | V2 (µs/lần) | V3 (µs/lần) | V2/V3 | % GPU time V2 → V3 |
|---|---|---:|---:|---:|---|
| `kernel_gaussian_blur` → `kernel_gaussian_blur_v3` | medium | 264.2 | 314.0 | **0.84×** | 11.2% → 11.6% |
| `kernel_rgb_to_gray` → `kernel_rgb_to_gray` | medium | 82.6 | 87.4 | **0.95×** | 3.5% → 3.2% |
| `kernel_gaussian_blur` → `kernel_gaussian_blur_v3` | large | 1266.9 | 1370.5 | **0.92×** | 23.3% → 23.9% |
| `kernel_rgb_to_gray` → `kernel_rgb_to_gray` | large | 374.8 | 383.3 | **0.98×** | 6.9% → 6.7% |

1. **Kỳ vọng:** giảm số lần đọc global/pixel 16× (25 → 1.5625) phải làm `kernel_gaussian_blur` nhanh hơn rõ rệt nếu kernel V2 thật sự bị nghẽn bởi lưu lượng DRAM/L2.
2. **Thực tế (CUDA events, trung bình 5 case):** S1 V2/V3 = 0.95× (small, **chậm hơn — kết quả âm**), 0.88× (medium, **chậm hơn — kết quả âm**), 0.99× (large, trung tính (trong khoảng ±5%, ngang jitter giữa các process)). Riêng kernel blur theo `nsys`: medium 0.84×, large 0.92×. `kernel_rgb_to_gray` không đổi mã nên tỉ số của nó (medium 0.95×, large 0.98×) là thước đo nhiễu giữa hai process; sau khi chia cho nhiễu đó, blur V2/V3 còn medium 0.89×, large 0.95×.
   **Độ tin cậy của so sánh S1 theo từng process:** tỉ số S1 V2/V3 giữa 5 case dao động small 0.93×–0.98×, medium 0.67×–0.99×, large 0.69×–1.30×. Vì V2 và V3 chạy ở hai process khác nhau, xung nhịp/nhiệt GPU T4 giữa hai lần chạy làm một cấu hình đơn lẻ có thể lệch vài chục phần trăm theo cả hai chiều; kết luận chỉ dựa trên trung bình 5 case và `nsys` (cùng ảnh, nhiều lần gọi), không dựa trên một cấu hình riêng lẻ.
3. **Vì sao không đạt kỳ vọng ở ảnh lớn (giả thuyết, cần `ncu` của Tiến ở `evidence/reviews/V3_T2_stage1_ncu_note.md` để xác nhận):**
   - Ở V2, 25 lần đọc của các pixel lân cận phần lớn **trúng L1/TEX cache** (một warp 16×2 pixel dùng chung vùng 20×6 giá trị), nên lưu lượng DRAM thực tế đã gần mức 1 lần/pixel; thứ mà tiling loại bỏ là các lần đọc L1 vốn đã rẻ, không phải lưu lượng DRAM.
   - V3 thêm chi phí cố định mỗi block: 2 vòng nạp (vòng 2 chỉ 144/256 thread làm việc = 56% hiệu suất), phép chia/dư `idx / 20`, `idx % 20` cho từng phần tử, clamp tọa độ, và một `__syncthreads()` làm cả block chờ warp nạp chậm nhất (không còn chồng lấp load với tính toán giữa các warp).
   - Bank conflict: hàng tile dài 20 `float`, một warp phủ 2 hàng × 16 cột ⇒ hàng thứ hai rơi vào bank 20..31, 0..3, trùng bank 0..3 của hàng đầu ⇒ xung đột 2-way trên 4 bank ở mỗi lần đọc shared.
   - Halo 2 ⇒ mỗi block nạp 400 phần tử cho 256 đầu ra (dư 56%); với ảnh 4K có ~32 400 block nên phần dư này đáng kể trong khi V2 chỉ đọc lại qua cache.
4. **Amdahl / PCIe:** S1 chỉ chiếm small 4.2%, medium 4.7%, large 6.4% E2E của V2. Với tốc độ S1 đo được, Amdahl dự báo E2E V3/V2 = small 1.00×, medium 0.99×, large 1.00×; thực đo small 1.01×, medium 1.00×, large 1.02×. Ở 4K, H2D + D2H + control chiếm **77.7%** E2E của V3 nên dù S1 có về 0 thì E2E 4K cũng chỉ nhanh hơn tối đa 1.07×; chênh lệch E2E còn lại là jitter PCIe giữa các process (đã thấy ở V2: ~2.5 ms).
5. **Kernel_total V2/V3:** small 1.00× (Δkernel +0.009 ms = ΔS1 +0.015 ms + ΔS2..S6 -0.006 ms); medium 0.90× (Δkernel +0.393 ms = ΔS1 +0.072 ms + ΔS2..S6 +0.321 ms); large 1.04× (Δkernel -0.284 ms = ΔS1 +0.013 ms + ΔS2..S6 -0.297 ms). S2–S6 không đổi mã giữa V2 và V3, nên phần ΔS2..S6 thuần túy là dao động giữa các process (xung nhịp/nhiệt GPU); khi phần này lớn hơn ΔS1 thì tỉ số kernel_total và E2E V3/V2 không phản ánh tác động của tiling, chỉ ΔS1 và `nsys` mới phản ánh.
6. **Trade-off:** +1.6 KB shared/block (không giới hạn occupancy: T4 có 64 KB/SM, block 256 thread bị giới hạn bởi số thread/SM trước), +1 rào cản đồng bộ, mã nạp tile phức tạp hơn; đổi lại số lần đọc global giảm 16× — lợi ích chỉ thể hiện khi đường L1/TEX không đủ giữ vùng lân cận (ví dụ kernel lớn hơn 5×5 hoặc GPU L1 nhỏ).
7. **Kết luận cho Final:** giữ V3 trong bảng so sánh với số liệu trung thực, kể cả nếu kết quả âm/trung tính ở 1080p/4K (Mục 9 D1, D5: kết quả âm vẫn được báo cáo kèm phân tích). Không gộp thêm tối ưu thứ hai vào V3; các hướng tiếp theo (separable 1D, fusion gray+blur, streams/pinned memory cho PCIe) thuộc version tùy chọn.

---

### Checklist review (Gate G3, Mục 26.5 — Chặng 2A)

- [x] Ma trận sạch 60 cấu hình (V0..V3), 300 `[RAW_RUN]` đầy đủ trường.
- [x] `15/15` correctness `V1/V2/V3 vs V0` và `V3 vs V2` PASS trên PNG lossless.
- [x] 0 cấu hình GPU CV > 10% (hoặc đã đo lại 10 runs cùng nhóm V0..V3).
- [x] `7/7` compute-sanitizer V3.
- [x] `nsys` V2/V3 medium + 4K.
- [x] Repeated runs bit-exact (diagnostics giống nhau trong mọi cấu hình).
- [x] Reviewer Thông (biên đo / công thức speedup / tính nhất quán note): **PASS** (2026-12-01), đã tổng hợp chữ ký tại `evidence/reviews/G3.md`.
