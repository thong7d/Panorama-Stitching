<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Báo cáo 5 phần cho V2 (task V2-R2, project_plan.md Mục 9 "Five-part report template", 25.4)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392); reviewer: Thông (biên đo/công thức), Tiến (số liệu/visual)
External sources: project_plan.md; notebooks/v1_check.ipynb; notebooks/v2_check.ipynb. Không có mã sao chép.
-->

# V2 — Cooperative Warp/Block-Parallel RANSAC & Consensus Refit (Stage 5)

> **Trạng thái:** đã điền số liệu thật từ session `v2p2-20261129-a` (Colab Tesla T4).
> **Chờ review G2** và chờ đo lại CV (xem 4.4). Mọi số trong mục 4–5 được trích
> từ artifact của session này; số V1 ở mục 1 là parent evidence từ `v1_check.ipynb`.

| Mục | Giá trị |
|---|---|
| Version / parent | `V2` / `V1` (`version_manifest.json`) |
| Owner tối ưu | Phạm Minh Thông (23120364) |
| Người viết note | Đào Quốc Tuấn (23120392) |
| Session benchmark | `v2p2-20261129-a` |
| Source | `source_sha = null` (chạy từ zip không có `.git`); `source_hash = 59dcefee8f0aea0ad5e9f29b3c749b58058112afaebbd1e75541178cd014129e` |
| data_hash / config_hash | `e433fa1ffc0439477e93bae9a0c8b628e50fb75a2d89ba1e3476d4e54ccd35e8` / `22aeaf277e882bac2925a803c7ffce4d9e8f17ec095523603809706de2c98dc0` |
| GPU / driver / toolchain | Tesla T4 15360 MiB / 580.82.07 / CUDA 13.0 (`cuda_13.0.r13.0`), g++ 13.3.0, Python 3.13 |
| Flags | `NVCC_FLAGS = -O3 -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra,-Wno-missing-field-initializers` |
| Lệnh | `python3 scripts/run_v2_p2.py --phase all --session-id v2p2-20261129-a` |
| Artifact | `evidence/optimizations/v2p2-20261129-a/` (summary.md, aggregate.json/.csv, raw_runs.jsonl, session.json, correctness/); `evidence/profiles/v2p2-20261129-a/` (build/bench/sanitizer/nsys logs, `p2_summary.json`); panorama PNG + log từng lệnh ở `output/final/v2p2-20261129-a/` (không commit) |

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

### 4.1 Build, test và sanitizer (`evidence/profiles/v2p2-20261129-a/p2_summary.json`)

| Kiểm tra | Kết quả |
|---|---|
| `make cpu` / `make cuda` / `make test_cuda` | exit 0, 0 compiler warning |
| `make test`, `tests/test_scripts.py` | PASS; test_scripts 11/11, gồm Test 9 negative CLI (7 ca, exit 2) chạy trên binary thật |
| `./test_cuda` | PASS toàn bộ, gồm V1 E2E và V2 Stage 5 (Test 10); 0 dòng `[SKIP]` |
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

Toàn bộ khớp tuyệt đối với mốc chuẩn Mục 25.8.2.

### 4.3 Timing (1 warm-up + 5 timed runs, không profiler)

**Bảng chính — scene `site2_outdoor` (chọn trước theo Mục 20.5):**

| Size | Version | S5 avg (ms) | Kernel avg (ms) | E2E avg / median / min (ms) | Speedup vs V0 | Speedup vs parent |
|---|---|---:|---:|---:|---:|---:|
| small | V0 | 2.665 | 225.269 | 225.277 / 220.510 / 218.632 | 1.00× | N/A |
| small | V1 | 3.034 | 5.453 | 9.041 / 9.090 / 8.660 | 24.92× | 24.92× |
| small | V2 | **1.637** | 4.036 | **7.391** / 7.414 / 7.277 | **30.48×** | **1.22×** |
| medium | V0 | 2.748 | 397.842 | 397.855 / 399.113 / 381.999 | 1.00× | N/A |
| medium | V1 | 2.228 | 4.963 | 11.854 / 11.768 / 11.658 | 33.56× | 33.56× |
| medium | V2 | **1.098** | 3.594 | **10.711** / 10.735 / 10.514 | **37.14×** | **1.11×** |
| large | V0 | 2.332 | 1178.616 | 1180.644 / 1114.977 / 1098.735 | 1.00× | N/A |
| large | V1 | 2.441 | 10.412 | 37.969 / 37.887 / 37.840 | 31.09× | 31.09× |
| large | V2 | **1.278** | 8.107 | **37.094** / 36.587 / 36.278 | **31.83×** | **1.02×** |

**Trung bình 5 case theo size (cách trình bày Mục 25.8):**

| Size | S5 V1 → V2 (ms) | Kernel V1 → V2 (ms) | H2D + D2H V2 (ms) | E2E V0 / V1 / V2 (ms) | E2E V2 vs V1 | E2E V2 vs V0 |
|---|---|---|---:|---|---:|---:|
| small | 2.628 → 1.351 (**1.94×**) | 4.784 → 3.348 (1.43×) | 3.142 | 185.750 / 8.208 / 6.701 | **1.22×** | 27.72× |
| medium | 3.013 → 1.104 (**2.73×**) | 5.751 → 3.560 (1.62×) | 6.946 | 379.198 / 12.979 / 10.713 | **1.21×** | 35.40× |
| large | 2.910 → 1.406 (**2.07×**) | 10.278 → 8.887 (1.16×) | 29.237 | 1202.545 / 38.465 / 38.384 | **1.00×** | 31.33× |

Speedup S5 và kernel_total là thước đo phụ có nhãn riêng; E2E là thước đo chính theo đề.

### 4.4 Độ ổn định (CV)

- V2: CV kernel_sum (S1..S6 từng run) ≤ 3.0% ở cả 15 cấu hình (lớn nhất 3.0% ở `site2_outdoor/large`).
- **`challenging/medium/V1`: CV kernel_sum = 13.1% > 10%.** Theo Mục 20.5 phải giữ log 5 runs gốc,
  kiểm tải nền/nhiệt và **đo lại 10 runs cho V0/V1/V2 của cấu hình đó** trong cùng chính sách
  (`--cases challenging --sizes medium --runs 10`). Trạng thái: **chưa đo lại**.
- Giới hạn: binary chưa in E2E/H2D từng run và V0 không in per-run, nên CV E2E = N/A
  (`raw_runs.jsonl` ghi `per_run_available: false` cho V0).

### 4.5 Đối chiếu mốc chuẩn Mục 25.8 (Thông, `notebooks/v2_check.ipynb`)

| Size | S5 V1/V2 — session này (25.8) | E2E V2 vs V1 — session này (25.8) | Cùng xu hướng? |
|---|---|---|---|
| small | 1.94× (1.91×) | 1.22× (1.21×) | Có |
| medium | 2.73× (2.86×) | 1.21× (1.22×) | Có |
| large | 2.07× (1.70×) | 1.00× (0.99×) | Có; E2E 4K vẫn ~1× do PCIe |

## 5. Analysis — kỳ vọng so với thực tế, giải thích profiler, trade-off

Nguồn: `evidence/profiles/v2p2-20261129-a/nsys/stats-*_cuda_gpu_kern_sum.csv`
(synthetic, `--runs 1` nên mỗi kernel có 2 lần gọi: warm-up + run 1; số dưới đây là trung bình/lần gọi).

| Kernel Stage 5 (4K) | V1 (ms/lần) | V2 (ms/lần) | Thay đổi |
|---|---:|---:|---:|
| refit_and_finalize | 6.027 | 0.298 | **≈ 20.3× nhanh hơn** |
| generate_samples | 1.185 | 1.323 | **≈ 0.90× (chậm hơn 12%)** |
| hypotheses_and_inliers | 0.418 | 0.351 | ≈ 1.19× |

1. **Kernel refit (đúng kỳ vọng):** song song hóa 256 thread loại bỏ gần hết chi phí lớn nhất của
   V1 (từ 36.4% GPU kernel time ở V1 4K xuống 2.6% ở V2 4K). Bước khử Gauss 8×8 còn tuần tự trên
   thread 0 nhưng chỉ ~512 phép tính nên không còn đáng kể.
2. **Sinh mẫu (không đạt kỳ vọng):** đệm 4 chỉ số trong thanh ghi **không** làm kernel nhanh hơn.
   Chuỗi LCG 2000×4 vẫn tuần tự trên 1 thread do yêu cầu khớp bit-exact với V0, nên chi phí bị
   chi phối bởi chuỗi phụ thuộc lệnh, không phải truy cập global. Đây hiện là kernel S5 tốn nhất:
   11.4% GPU kernel time ở V2 4K và **20.8% ở V2 1080p** (kernel lớn nhất của V2 medium).
   Đề xuất cho Thông: ghi nhận kết quả âm này trong report, không coi là phần đóng góp speedup.
3. **Warp-per-hypothesis:** cải thiện nhỏ (~1.19×), đúng như dự đoán vì kernel này chỉ chiếm
   2.4–3.5% ở V1.
4. **E2E vs kernel:** S5 nhanh hơn 1.94–2.73× và kernel_total nhanh hơn 1.16–1.62×, nhưng E2E chỉ
   nhanh hơn 1.21–1.22× ở 720p/1080p và **1.00× ở 4K**. Ở 4K, H2D + D2H của V2 = 29.24 ms trên
   38.38 ms E2E (**76.2%**, chủ yếu do D2H panorama), đúng giới hạn Amdahl/PCIe đã nêu ở mục 1.
   Kết quả 4K không có cải thiện E2E được giữ nguyên trong report (yêu cầu G2).
5. **Stage không đổi mã (S1–S4, S6):** chênh lệch V1/V2 trung bình ≤ 0.08 ms ở mọi size (ví dụ 4K:
   S1 2.560 vs 2.569 ms) — là jitter giữa các process, không phải hiệu ứng tối ưu.
6. **Trade-off:** thêm shared memory/thanh ghi cho từng warp và block 256 thread; cây thu gọn tất
   định đổi thứ tự cộng FP64 so với V0 nhưng H sau khi ép float vẫn trùng V0 (grid RMSE 0.000000 px).

### 5.1 Hệ quả cho việc chọn V3 (cần cả nhóm quyết định tại G2)

Tỷ trọng stage trên `kernel_total` của V2 (CUDA events, trung bình 5 case — cùng phương pháp đã dùng chọn V2):

| Stage | Medium | Large | Trung bình Med+Large |
|---|---:|---:|---:|
| S5 RANSAC | 31.0% | 15.8% | **23.4%** |
| S2 FAST + NMS + Top-K | 17.6% | 26.8% | **22.2%** |
| S1 Gray + Gaussian | 14.5% | 28.9% | **21.7%** |
| S3 ORB | 15.5% | 8.4% | 12.0% |
| S4 Matching | 15.3% | 8.3% | 11.8% |
| S6 Warp + blend | 6.2% | 11.8% | 9.0% |

- Áp **đúng quy tắc Mục 9 D1** (trung bình Medium/Large) thì S5 vẫn đứng #1, nhưng ba stage đầu
  chỉ cách nhau 1.7 điểm phần trăm. Phần còn lại của S5 chủ yếu là kernel sinh mẫu tuần tự,
  bị khóa bởi yêu cầu khớp chuỗi LCG với V0, nên khó tối ưu thêm mà không đổi thuật toán.
- Mục 25.5 (chặng 4) đề xuất chọn V3 theo nsys 4K, nơi S1 (gaussian 23.5% + gray 6.6%) và
  S2 (fast 14.5% + nms 6.5% + sort) dẫn đầu — kết quả session này xác nhận lại thứ hạng 4K đó.
- **Đề xuất:** nhóm ghi rõ trong `evidence/reviews/G2.md` là chọn V3 theo tiêu chí nào. Nếu giữ
  đúng Mục 9 D1 thì cần giải thích vì sao không làm tiếp S5. Nếu chọn S1 hoặc S2, ghi lý do:
  S5 còn lại là phần tuần tự bị ràng buộc thuật toán, còn S1/S2 tăng theo độ phân giải. Tie-break
  Mục 9 D1 (Matching → Blur → RANSAC) chỉ áp dụng khi bằng nhau, không thay được lựa chọn này.

---

### Checklist review (Gate G2)

- [x] Mọi số liệu lấy từ **một** session (`v2p2-20261129-a`); hash khớp `session.json`.
- [x] `correctness/V2_vs_V0.json` có `overall = PASS`; ca LOW_CONFIDENCE được ghi đúng.
- [x] Benchmark chạy không profiler; nsys/sanitizer có log riêng.
- [ ] Đo lại 10 runs cho `challenging/medium` (CV V1 13.1%).
- [ ] Có `source_sha` cho bản source đã đo (chạy lại từ git clone hoặc ghi SHA commit tương ứng `source_hash`).
- [ ] Reviewer Thông (biên đo/công thức): ⟨chữ ký/ngày⟩ — Reviewer Tiến (số liệu): ⟨chữ ký/ngày⟩.
