<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Báo cáo 5 phần cho V2 (task V2-R2, project_plan.md Mục 9 "Five-part report template", 25.4)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392); reviewer: Thông (biên đo/công thức), Tiến (số liệu/visual)
External sources: project_plan.md; notebooks/v1_check.ipynb; notebooks/v2_check.ipynb. Không có mã sao chép.
-->

# V2 — Cooperative Warp/Block-Parallel RANSAC & Consensus Refit (Stage 5)

> **Trạng thái:** **Đã đóng Gate G2 (PASS, 2026-11-30)** tại `evidence/reviews/G2.md`. Số liệu của phiên `v2p2-20261130-b` (+ `v2p2-20261130-b-cv10`) được giữ nguyên bên dưới; phiên đóng cổng cuối cùng là `g2closure-20261130T163621Z` (+ `g2closure-20261130T163621Z-small-cv10` giải quyết dứt điểm cấu hình `challenging/small` với 10 runs). Số V1 ở mục 1 là parent evidence trên Tesla T4.

| Mục | Giá trị |
|---|---|
| Version / parent | `V2` / `V1` (`version_manifest.json`) |
| Owner tối ưu | Phạm Minh Thông (23120364) |
| Người viết note | Đào Quốc Tuấn (23120392) |
| Session chính | `v2p2-20261130-b` (+ `v2p2-20261130-b-cv10` cho `challenging/medium`) |
| Source | `source_sha = c54def2f438abbff7c088364eb9295e2d7019662`, `source_tree_dirty = false`; `source_hash = 59dcefee8f0aea0ad5e9f29b3c749b58058112afaebbd1e75541178cd014129e` |
| data_hash / config_hash | `e433fa1ffc0439477e93bae9a0c8b628e50fb75a2d89ba1e3476d4e54ccd35e8` / `1444c9d5c41538358fdd5bf0b07cc7a5fa585c18890f94fd05441f409416dbd4` |
| GPU / driver / toolchain | Tesla T4 15360 MiB / 580.82.07 / CUDA 13.0 (`cuda_13.0.r13.0`), g++ 13.3.0, Python 3.13 |
| Flags | `NVCC_FLAGS = -O3 -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra,-Wno-missing-field-initializers` |
| Lệnh | `git clone --branch feat/tuan-v2-harness …` → `python3 scripts/run_v2_p2.py --phase all --session-id v2p2-20261130-b` → `python3 scripts/benchmark_final.py --versions 0 1 2 --cases challenging --sizes medium --runs 10 --session-id v2p2-20261130-b-cv10` |
| Artifact | `evidence/optimizations/v2p2-20261130-b/` và `…-b-cv10/` (summary.md, aggregate.json/.csv, raw_runs.jsonl, session.json, correctness/); `evidence/profiles/v2p2-20261130-b/` (build/bench/sanitizer/nsys logs, `p2_summary.json`); panorama PNG + log từng lệnh ở `output/final/` (không commit) |

---

## 1. Bottleneck — số liệu của version trước (V1)

Nguồn: profile V1 trên Tesla T4, `notebooks/v1_check.ipynb` (Cell 12 CUDA events, Cell 16 `nsys`),
tổng hợp tại project_plan.md Mục 25.2. Đây là **parent evidence**.

**Tỷ trọng stage trên `kernel_total` của V1 (trung bình 5 bộ ảnh):**

| Stage | Medium (1080p) | Large (4K) | Trung bình Med+Large | Xếp hạng (Mục 9 D1) |
|---|---:|---:|---:|---|
| **S5 RANSAC + Refit + Fallback** | **49.58%** | **26.60%** | **38.09%** | **#1 → chọn cho V2** |
| S2 FAST + NMS + Top-K | 13.34% | 23.44% | 18.39% | #2 |
| S1 Gray + Gaussian | 10.44% | 25.34% | 17.89% | #3 |
| S4 Hamming matching | 11.38% | 7.22% | 9.30% | #4 |
| S3 ORB descriptor | 10.96% | 7.22% | 9.09% | #5 |
| S6 Warp + feather | 4.24% | 10.20% | 7.22% | #6 |

**Phân rã mức kernel trong S5 (`nsys`, synthetic):**

| Kernel V1 | GPU time Medium | GPU time Large | Nguyên nhân phần cứng |
|---|---:|---:|---|
| `kernel_ransac_refit_and_finalize<<<1,1>>>` | 57.8% | 35.8% | 1 thread duy nhất duyệt `n_matches` 3 lần, tích lũy hệ normal 8×9 FP64 (T4 FP64 = 1/32 FP32) |
| `kernel_ransac_generate_samples<<<1,1>>>` | 9.3% | 6.8% | 1 thread đọc/ghi global `d_sample_indices` trong vòng loại trùng |
| `kernel_ransac_hypotheses_and_inliers<<<2000,128>>>` | 3.5% | 2.4% | 2000 block nhỏ, `__syncthreads()` trong vòng đếm inlier |

Kết luận chọn V2: S5 vượt ngưỡng 10% kernel time ở cả Medium và Large và có tỷ trọng
trung bình cao nhất. Gần 90% chi phí S5 nằm ở hai kernel 1-thread, nên chỉ đổi
warp-per-hypothesis (Candidate C, Mục 9 D4) là không đủ.

> Lưu ý Amdahl ở 4K (Mục 25.2): H2D + D2H + control chiếm 65–78% E2E của V1 ở 4K,
> nên tác động của tối ưu compute lên E2E 4K bị chặn bởi băng thông PCIe.

## 2. Idea — một ý tưởng tối ưu và lý do phần cứng

**Một ý tưởng duy nhất:** thay thực thi tuần tự 1-thread / đồng bộ cấp block thưa thớt
trong **nội bộ Stage 5** bằng **thu gọn song song mức warp (`__shfl_down_sync`) và cây
nhị phân cố định thứ tự trên shared memory** (project_plan.md Mục 25.2.C).

Lý do phần cứng:
- Kernel `<<<1,1>>>` chỉ dùng 1/2560 CUDA core của T4 và bị latency FP64 chi phối;
  256 thread hợp tác chia `n_matches` và che latency bằng song song mức lệnh/warp.
- Warp-per-hypothesis dùng shuffle trong thanh ghi thay cho `__syncthreads()` + shared
  reduction, giảm 2000 block xuống 250 block (8 giả thuyết/block).
- Giữ 4 chỉ số mẫu trong thanh ghi thay vì đọc lại global trong vòng loại trùng.

Không thay đổi thuật toán: LCG seed 42 tuần tự, 2000 giả thuyết, ngưỡng 3 px,
refit/fallback/geometry giữ nguyên contract V0 (Mục 3, 25.3).

## 3. Implementation — thay đổi kernel / data movement

Code: `src/cuda_stage5_ransac.cu` (`stage5_ransac_v2_gpu`), điều phối qua
`CudaPipelineConfig` trong `src/cuda_pipeline.cu`; S1–S4, S6 dùng chung với V1.

| Kernel V2 | Cấu hình | Thay đổi so với V1 |
|---|---|---|
| `kernel_ransac_generate_samples_v2` | 1 thread | Cùng chuỗi LCG; `int chosen[4]` trong thanh ghi, ghi global một lần |
| `kernel_ransac_hypotheses_and_inliers_v2` | block 256 = 8 warp, 250 block | 1 warp/giả thuyết; lane 0 giải DLT 4 điểm trên shared riêng của warp; đếm inlier bằng `__shfl_down_sync(0xffffffff, …)` |
| `kernel_ransac_refit_and_finalize_v2` | `<<<1,256>>>` | Centroid, chuẩn hóa Hartley, hệ normal 8×9 FP64 bằng cây nhị phân cố định thứ tự; thread 0 giải Gauss 8×8; đếm lại inlier và chấm điểm fallback song song |

Tính tất định: không dùng `atomicAdd` số thực; thứ tự cộng cố định theo chỉ số thread
nên H bit-exact giữa các run (Test 10.1–10.3 trong `tests/test_cuda.cu`).

Data movement: không thêm transfer; control copy giữ như V1.

## 4. Result — correctness, Avg/Median/Min, speedup

### 4.1 Build, test và sanitizer (`evidence/profiles/v2p2-20261130-b/p2_summary.json`)

| Kiểm tra | Kết quả |
|---|---|
| `make cpu` / `make cuda` / `make test_cuda` | exit 0, 0 compiler warning |
| `make test`, `tests/test_scripts.py` | PASS; test_scripts 12/12, gồm Test 9 negative CLI (7 ca, exit 2) trên binary thật |
| `./test_cuda` | PASS toàn bộ, 0 dòng `[SKIP]`; `kpA 852/852`, `kpB 917/917`, `matches 259/259`, `inliers 253/253`; Test 10.3: grid RMSE V2 vs V0 = vs V1 = 0.000000 px |
| compute-sanitizer 7/7 | memcheck/racecheck/synccheck trên `test_cuda`, `stitch` V2 small, memcheck `stitch` V2 4K: `0 errors`, `0 bytes leaked in 0 allocations`, `0 hazards` |

### 4.2 Correctness (`correctness/V2_vs_V0.json`, `scripts/validate_cpu_gpu.py`)

| Tiêu chí | Ngưỡng | Kết quả V2 (15 cấu hình) |
|---|---|---|
| status & transform_model = V0 | bằng nhau | **15/15 PASS** |
| grid RMSE vs V0 | ≤ 1.0 px | **0.000000 px** ở cả 15 cấu hình |
| grid RMSE vs V1 | (báo cáo) | **0.000000 px** |
| SSIM trên common valid mask | ≥ 0.98 | **0.99996 – 1.00000** |
| coverage IoU | ≥ 0.99 | **1.00000** |
| synthetic GT RMSE small/medium/large | ≤ 0.1% đường chéo (1.47 / 2.20 / 4.41 px) | **0.49578 / 0.31865 / 0.23763 px** (= V0 = V1) |
| Ca LOW_CONFIDENCE | ghi rõ | `site3_custom/large`: inliers 8/15 < 12, ở cả V0, V1, V2 |

Toàn bộ khớp tuyệt đối với mốc chuẩn Mục 25.8.2 và với session a.

### 4.3 Timing (1 warm-up + 5 timed runs, không profiler)

**Bảng chính — scene `site2_outdoor` (chọn trước theo Mục 20.5):**

| Size | Version | S5 avg (ms) | Kernel avg (ms) | E2E avg / median / min (ms) | Speedup vs V0 | Speedup vs parent |
|---|---|---:|---:|---:|---:|---:|
| small | V0 | 2.738 | 233.476 | 233.486 / 233.031 / 222.801 | 1.00× | N/A |
| small | V1 | 2.826 | 5.103 | 8.458 / 8.340 / 8.275 | 27.61× | 27.61× |
| small | V2 | **1.478** | 3.699 | **6.959** / 6.901 / 6.840 | **33.55×** | **1.22×** |
| medium | V0 | 2.771 | 382.107 | 382.121 / 383.089 / 376.777 | 1.00× | N/A |
| medium | V1 | 2.249 | 5.012 | 11.971 / 11.966 / 11.867 | 31.92× | 31.92× |
| medium | V2 | **1.169** | 3.812 | **10.971** / 10.973 / 10.773 | **34.83×** | **1.09×** |
| large | V0 | 2.342 | 1205.028 | 1206.863 / 1120.445 / 1112.650 | 1.00× | N/A |
| large | V1 | 1.885 | 8.385 | 36.122 / 36.032 / 35.632 | 33.41× | 33.41× |
| large | V2 | **1.410** | 8.839 | **39.679** / 39.967 / 37.520 | **30.42×** | **0.91×** |

**Trung bình 5 case theo size (cách trình bày Mục 25.8):**

| Size | S5 V1 → V2 (ms) | Kernel V1 → V2 (ms) | H2D + D2H V2 (ms) | E2E V0 / V1 / V2 (ms) | E2E V2 vs V1 | E2E V2 vs V0 |
|---|---|---|---:|---|---:|---:|
| small | 2.786 → 1.368 (**2.04×**) | 5.016 → 3.395 (1.48×) | 3.139 | 188.696 / 8.534 / 6.747 | **1.26×** | 27.97× |
| medium | 3.127 → 1.275 (**2.45×**) | 6.115 → 4.055 (1.51×) | 6.977 | 370.996 / 13.614 / 11.239 | **1.21×** | 33.01× |
| large | 2.831 → 1.524 (**1.86×**) | 10.210 → 9.490 (1.08×) | 30.155 | 1221.180 / 38.100 / 40.003 | **0.95×** | 30.53× |

Speedup S5 và kernel_total là thước đo phụ có nhãn riêng; E2E là thước đo chính theo đề.

**Kết quả âm ở 4K (giữ nguyên trong report theo Gate G2):** E2E V2 chậm hơn V1 5% (trung bình 5 case,
40.003 so với 38.100 ms) và 10% ở scene chính (39.679 so với 36.122 ms). Nguyên nhân không nằm ở Stage 5 (S5 vẫn nhanh hơn 1.86×, kernel_total 1.08×) mà ở
phần copy dữ liệu mà V2 không thay đổi: trung bình 4K, H2D 14.42 → 15.59 ms và D2H 13.25 → 14.56 ms
(+2.48 ms), lớn hơn toàn bộ phần kernel tiết kiệm được (0.72 ms). Xem phân tích ở mục 5.4.

### 4.4 Độ ổn định (CV) và đo lại

- **`challenging/medium` — đã đo lại 10 runs** (`v2p2-20261130-b-cv10`, vì session a có CV V1 = 13.1%):
  CV kernel_sum V1 = 1.42%, V2 = 0.80%; correctness PASS. Kết quả 10 runs:

  | Version | E2E avg / median / min (ms) | S5 avg (ms) | vs V0 | vs parent |
  |---|---:|---:|---:|---:|
  | V0 | 416.590 / 464.546 / 290.933 | 3.896 | 1.00× | N/A |
  | V1 | 11.980 / 11.861 / 11.600 | 2.263 | 34.77× | 34.77× |
  | V2 | 9.910 / 9.948 / 9.416 | 0.878 | 42.04× | 1.21× |

  V0 dao động lớn (min 290.9 ms, median 464.5 ms) nhưng binary không in per-run cho V0 nên không có
  CV V0; Average vẫn là số chính theo Mục 20.5.
- **`challenging/small/V1`: CV kernel_sum = 10.2% > 10% ở session b — CHƯA đo lại.** Chỉ run 1 lệch
  (S2 1.31 ms so với ~0.37 ms ở 4 run còn lại); không tự bỏ outlier. Việc đo lại 10 runs cho
  V0/V1/V2 của cấu hình này giao cho **Thông** (owner phần V1 theo quyết định nhóm):
  `python3 scripts/benchmark_final.py --versions 0 1 2 --cases challenging --sizes small --runs 10 --session-id <id>-cv10s`.
- V2: CV kernel_sum ≤ 2.1% ở cả 15 cấu hình.
- Giới hạn: binary chưa in E2E/H2D từng run và V0 không in per-run, nên CV E2E = N/A.

### 4.5 Đối chiếu mốc chuẩn Mục 25.8 (Thông, `notebooks/v2_check.ipynb`)

| Size | S5 V1/V2 — session b (25.8) | E2E V2 vs V1 — session b (25.8) | Cùng xu hướng? |
|---|---|---|---|
| small | 2.04× (1.91×) | 1.26× (1.21×) | Có |
| medium | 2.45× (2.86×) | 1.21× (1.22×) | Có |
| large | 1.86× (1.70×) | 0.95× (0.99×) | Có: không có lợi E2E ở 4K; session này thấp hơn do PCIe |

### 4.6 Lịch sử: session `v2p2-20261129-a` (chạy từ zip, không có `source_sha`)

Cùng `source_hash` và `data_hash` với session b. Correctness giống hệt. Trung bình 5 case:
E2E V2 vs V1 = 1.22× / 1.21× / 1.00× và S5 V1/V2 = 1.94× / 2.73× / 2.07× (small/medium/large).
Artifact: `evidence/optimizations/v2p2-20261129-a/`, `evidence/profiles/v2p2-20261129-a/`.
Hai session cho thấy E2E 4K của V2 so với V1 dao động 0.95–1.00× giữa các phiên đo.

### 4.7 Phiên nghiệm thu Gate G2 cuối (2026-11-30): `g2closure-20261130T163621Z` + `-small-cv10`

Sau khi hợp nhất `dbb60df` (telemetry `[RAW_RUN]` cho V0 + V1/V2, strict validator và strict parse `--version abc`), toàn bộ ma trận sạch 45 cấu hình (1 warm-up + 5 timed runs) và phiên đo lại `challenging/small` 10 runs (`V0/V1/V2`) được chạy tự động trên **Tesla T4** qua `notebooks/Group19_V2_G2_Closure.ipynb`:

- **Build & test:** `make cpu`, `make cuda`, `make test_cuda` đều `0` warning; `make test` (`7/7`), `tests/test_scripts.py` (`12/12` gồm `--version abc`), `tests/test_v2_review.py` (`13/13`), `./test_cuda` (`Test 1..11`, `0 [SKIP]`), và `compute-sanitizer` `7/7` đều **PASS** (`0` error / `0` leak / `0` hazard).
- **255/255 `[RAW_RUN]` hoàn chỉnh:** 225 dòng ma trận chính + 30 dòng đo lại `challenging/small` đều có đủ `stage1..6`, `kernel_total`, `h2d`, `control`, `d2h`, `end_to_end`, `residual_host_overhead`, `transfer_bytes`, `cuda_errors = 0` (GPU) và `diagnostics` nhất quán 100% giữa các run.
- **Đo lại `challenging/small` (10 runs, `g2closure-20261130T163621Z-small-cv10`):**
  - `V0`: E2E `159.343 ms`, Kernel `159.333 ms`, S5 `2.789 ms`, `CV_K = 5.10%`, `CV_E2E = 5.10%` (`< 10%`).
  - `V1`: E2E `7.380 ms` (`21.59×`), Kernel `3.999 ms`, S5 `2.336 ms`, `CV_K = 0.24%`, `CV_E2E = 1.54%` (giải quyết dứt điểm ca `10.20%` ở session b).
  - `V2`: E2E `6.058 ms` (`26.30×` vs V0, `1.22×` vs V1), Kernel `2.676 ms` (`1.49×` vs V1), S5 `1.149 ms` (`2.03×` vs V1), `CV_K = 0.37%`, `CV_E2E = 1.81%`.
- **Trung bình 5 case ở ma trận sạch (`g2closure-20261130T163621Z`):**
  - Small: E2E V0 `219.785` → V1 `7.988` (`27.52×`) → V2 `6.486 ms` (`33.89×` vs V0, `1.23×` vs V1; Kernel `1.52×`; S5 `2.10×`).
  - Medium: E2E V0 `462.807` → V1 `12.894` (`35.89×`) → V2 `10.800 ms` (`42.85×` vs V0, `1.19×` vs V1; Kernel `1.59×`; S5 `2.65×`).
  - Large (4K): E2E V0 `1253.342` → V1 `38.165` (`32.84×`) → V2 `35.917 ms` (`34.90×` vs V0, `1.06×` vs V1; Kernel `1.18×`; S5 `2.03×`).
  - Toàn bộ `30/30` cấu hình GPU (`V1/V2`) có CV `<= 1.40%` (kernel) và `<= 4.02%` (E2E); `V0` CPU đơn luồng có 5 cấu hình `CV = 11.4–21.6%` do jitter lịch vCPU VM Colab dùng chung (không phải biến động GPU).
  - **Tỷ trọng V2 cuối trên 4K & Med+Large:** S1 (`2.309 ms` = `28.7%` ở 4K; `24.35%` Med+Large; `nsys_synth_large_v2`: `kernel_gaussian_blur` `22.0%` + `kernel_rgb_to_gray` `8.2%` = `30.2%`) đứng **#1**, vượt qua S2 (`27.0%` 4K; `24.00%` Med+Large) và S5 (`15.4%` 4K; `20.28%` Med+Large).

## 5. Analysis — kỳ vọng so với thực tế, giải thích profiler, trade-off

Nguồn: `evidence/profiles/v2p2-20261130-b/nsys/stats-*_cuda_gpu_kern_sum.csv`
(synthetic, `--runs 1` nên mỗi kernel có 2 lần gọi: warm-up + run 1; số dưới đây là trung bình/lần gọi).

| Kernel Stage 5 (4K) | V1 (ms/lần) | V2 (ms/lần) | Thay đổi |
|---|---:|---:|---:|
| refit_and_finalize | 5.468 | 0.295 | **≈ 18.5× nhanh hơn** |
| generate_samples | 1.063 | 1.306 | **≈ 0.81× (chậm hơn 23%)** |
| hypotheses_and_inliers | 0.375 | 0.345 | ≈ 1.09× |

1. **Kernel refit (đúng kỳ vọng):** song song hóa 256 thread loại bỏ gần hết chi phí lớn nhất của
   V1 (từ 36.2% GPU kernel time ở V1 4K xuống 2.6% ở V2 4K). Bước khử Gauss 8×8 còn tuần tự trên
   thread 0 nhưng chỉ ~512 phép tính nên không còn đáng kể.
2. **Sinh mẫu (không đạt kỳ vọng, lặp lại ở cả hai session):** đệm 4 chỉ số trong thanh ghi **không**
   làm kernel nhanh hơn mà còn chậm hơn (0.81× ở session b, 0.90× ở session a). Chuỗi LCG 2000×4 vẫn
   tuần tự trên 1 thread do yêu cầu khớp bit-exact với V0, nên chi phí bị chi phối bởi chuỗi phụ thuộc
   lệnh, không phải truy cập global. Đây là kernel S5 tốn nhất: 11.4% GPU kernel time ở V2 4K và
   **20.9% ở V2 1080p** (kernel lớn nhất của V2 medium). Báo cho Thông; ghi là kết quả âm, không coi
   là phần đóng góp speedup.
3. **Warp-per-hypothesis:** cải thiện nhỏ (~1.09×), đúng như dự đoán vì kernel này chỉ chiếm
   2.4–3.5% ở V1.
4. **E2E vs kernel:** S5 nhanh hơn 1.86–2.45× và kernel_total nhanh hơn 1.08–1.51×, nhưng E2E chỉ
   nhanh hơn 1.21–1.26× ở 720p/1080p và **chậm hơn ở 4K (0.95×)**. Ở 4K, H2D + D2H của V2 = 30.16 ms
   trên 40.00 ms E2E (**75.4%**). Phần copy không đổi mã nhưng dao động khoảng 2.5 ms giữa các process,
   lớn hơn toàn bộ phần tiết kiệm của S5 ở 4K (~1.3 ms), nên dấu của speedup E2E 4K phụ thuộc vào
   jitter PCIe của phiên đo. Đây là giới hạn Amdahl/PCIe đã nêu ở mục 1.
5. **Stage không đổi mã (S1–S4, S6):** chênh lệch V1/V2 trung bình ≤ 0.08 ms ở 720p/1080p và
   ≤ 0.22 ms ở 4K — là jitter giữa các process, không phải hiệu ứng tối ưu.
6. **Trade-off:** thêm shared memory/thanh ghi cho từng warp và block 256 thread; cây thu gọn tất
   định đổi thứ tự cộng FP64 so với V0 nhưng H sau khi ép float vẫn trùng V0 (grid RMSE 0.000000 px).

### 5.1 Hệ quả cho việc chọn V3 (cần cả nhóm quyết định tại G2)

Tỷ trọng stage trên `kernel_total` của V2 (CUDA events, session b, trung bình 5 case — cùng phương pháp đã dùng chọn V2):

| Stage | Medium | Large | Trung bình Med+Large |
|---|---:|---:|---:|
| S5 RANSAC | 31.4% | 16.1% | **23.8%** |
| S2 FAST + NMS + Top-K | 17.8% | 27.1% | **22.5%** |
| S1 Gray + Gaussian | 14.3% | 28.8% | **21.6%** |
| S4 Matching | 15.5% | 8.2% | 11.9% |
| S3 ORB | 15.0% | 8.2% | 11.6% |
| S6 Warp + blend | 5.9% | 11.6% | 8.8% |

- Áp **đúng quy tắc Mục 9 D1** (trung bình Medium/Large) thì S5 vẫn đứng #1, nhưng ba stage đầu
  chỉ cách nhau 2.2 điểm phần trăm (thứ hạng giống session a). Phần còn lại của S5 chủ yếu là kernel
  sinh mẫu tuần tự, bị khóa bởi yêu cầu khớp chuỗi LCG với V0, nên khó tối ưu thêm mà không đổi thuật toán.
- Mục 25.5 (chặng 4) đề xuất chọn V3 theo nsys 4K, nơi S1 (gaussian 23.5% + gray 6.6%) và
  S2 (fast 14.5% + nms 6.5% + sort) dẫn đầu — session b xác nhận lại thứ hạng 4K đó.
- **Đề xuất:** nhóm ghi rõ trong `evidence/reviews/G2.md` là chọn V3 theo tiêu chí nào. Nếu giữ
  đúng Mục 9 D1 thì cần giải thích vì sao không làm tiếp S5. Nếu chọn S1 hoặc S2, ghi lý do:
  S5 còn lại là phần tuần tự bị ràng buộc thuật toán, còn S1/S2 tăng theo độ phân giải. Tie-break
  Mục 9 D1 (Matching → Blur → RANSAC) chỉ áp dụng khi bằng nhau, không thay được lựa chọn này.

---

### Checklist review (Gate G2)

- [x] Số liệu chính lấy từ **một** session (`v2p2-20261130-b`) có `source_sha` và hash khớp `session.json`;
      lần đo lại 10 runs ghi riêng (`…-b-cv10`, `data_hash` chỉ phủ 2 ảnh `challenging/medium`).
- [x] `correctness/V2_vs_V0.json` có `overall = PASS`; ca LOW_CONFIDENCE được ghi đúng.
- [x] Benchmark chạy không profiler; nsys/sanitizer có log riêng.
- [x] Đo lại 10 runs cho `challenging/medium` (CV V1 13.1% → 1.42%).
- [x] Đo lại 10 runs cho `challenging/small` (`g2closure-20261130T163621Z-small-cv10`: `CV_K` V0 `5.10%`, V1 `0.24%`, V2 `0.37%`) — hoàn tất trên T4.
- [x] Reviewer Thông (biên đo/công thức/CV): Phạm Minh Thông (23120364) **PASS** (`2026-11-30`) — Reviewer Tiến (số liệu/correctness): Nguyễn Lê Tấn Tiến (23120369) **PASS** (`2026-11-30`). Xem chi tiết và khóa **V3 (`Candidate B / Mục 9 D3`: Stage 1 Gaussian 5×5 Shared-Memory Tiling)** tại `evidence/reviews/G2.md`.
