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

> **Trạng thái: CHỜ SỐ LIỆU T4.** Mục 1–3 đã hoàn chỉnh; mục 4–5 sẽ được sinh tự động khi chạy
> `python3 scripts/run_v3_p3.py --phase all --session-id <id>` trên Colab Tesla T4
> (notebook `notebooks/Group19_V3_P3_Tuan.ipynb`). Không điền số tay.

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

CHỜ SỐ LIỆU T4.

## 5. Analysis — kỳ vọng so với thực tế, giải thích profiler, trade-off

CHỜ SỐ LIỆU T4.

---

### Checklist review (Gate G3, Mục 26.5 — Chặng 2A)

- [ ] Ma trận sạch 60 cấu hình (V0..V3), 300 `[RAW_RUN]` đầy đủ trường.
- [ ] `15/15` correctness `V1/V2/V3 vs V0` và `V3 vs V2` PASS trên PNG lossless.
- [ ] 0 cấu hình GPU CV > 10% (hoặc đã đo lại 10 runs cùng nhóm V0..V3).
- [ ] `7/7` compute-sanitizer V3.
- [ ] `nsys` V2/V3 medium + 4K.
- [ ] Repeated runs bit-exact (diagnostics giống nhau trong mọi cấu hình).
- [ ] Reviewer Thông (biên đo / công thức speedup / tính nhất quán note): chờ ký tại `evidence/reviews/G3.md`.
