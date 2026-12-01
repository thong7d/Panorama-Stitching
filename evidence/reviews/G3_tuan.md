<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Review của Đào Quốc Tuấn cho Gate G3 — V3 (project_plan.md Mục 26.3, 26.4, 26.5)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
Quy tắc: chỉ Tuấn ghi file này; Thông hợp nhất vào evidence/reviews/G3.md ở Chặng 3.
Bảng số liệu sinh bởi scripts/run_v3_p3.py --phase report; dòng ký do Tuấn tự đánh dấu.
-->

# Gate G3 — Review của Đào Quốc Tuấn (23120392)

## 1. Đầu vào

| Mục | Giá trị |
|---|---|
| Đối tượng | `V3-K1` của Thông trên `main` @ `b03c7eb` (`src/cuda_stage1_preprocess.cu`, `src/cuda_pipeline.cu`, `src/cuda_pipeline.cuh`, `src/main.cu`, `src/versions.h`, `tests/test_cuda.cu` Suite 12, `version_manifest.json`) |
| Nhánh của Tuấn | `feat/tuan-v3-bench` (V3-P3, V3-R3) |
| Session T4 | `v3p3-20261201T073733Z`, `source_sha = e9cc8069cf599affbde0061b5ec033b2ce965012`, `source_hash = a46d1115258cd8e6…` |
| Lệnh | `python3 scripts/run_v3_p3.py --phase all --session-id v3p3-20261201T073733Z` (notebook `notebooks/Group19_V3_P3_Tuan.ipynb`) |
| Phạm vi review | timing / sanitizer / schema / speedup |

## 2. Review V3-K1 (Thông) — phạm vi: timing / sanitizer / schema / speedup

| Hạng mục | Kỳ vọng | Thực tế | Bằng chứng | Kết luận |
|---|---|---|---|---|
| Biên đo S1 V2 vs V3 (đọc mã) | Cùng event bao `rgb_to_gray` + blur, không đổi biên E2E | `run_stage1_preprocess(..., use_v3_tiling)` dùng chung cho V2/V3, chỉ đổi kernel blur; E2E/H2D/D2H/control dùng chung `run_cuda_pipeline_with_config` | `src/cuda_stage1_preprocess.cu` dòng 118–178; `src/cuda_pipeline.cu` `run_v3_opt2_cuda` | PASS |
| Bảo toàn V0/V1/V2 (đọc mã) | Không sửa `kernel_gaussian_blur`; `--version 0/1/2` không đổi | `kernel_gaussian_blur` giữ nguyên; V1/V2 gọi `use_v3_stage1 = false` | như trên | PASS |
| Build | 0 compiler warning (`make cpu/cuda/test_cuda`) | 0 warning | `evidence/profiles/v3p3-20261201T073733Z/build/` | PASS |
| `./test_cuda` | Test 1..12 PASS, 0 `[SKIP]` | exit 0, `[SKIP]` = 0, Test 12 = True | `build/*_test_cuda.log` | PASS |
| compute-sanitizer 7/7 (V3) | 0 errors / 0 leaks / 0 hazards | 7/7 PASS | `evidence/profiles/v3p3-20261201T073733Z/sanitizer/` | PASS |
| Schema JSON V3 | `version = V3`, `parent_version = V2`, `optimization` = manifest | 15 JSON V3 kiểm; 15/15 qua `validate_metrics` trong harness | `aggregate.json` (`runs[].schema_log`) | PASS |
| Telemetry | 300 `[RAW_RUN]` đủ trường, `cuda_errors = 0` | 300/300 dòng, đủ trường, `cuda_errors = 0` ở mọi run GPU | `raw_runs.jsonl` | PASS |
| Correctness | `V3 vs V0` & `V3 vs V2` 15/15 PASS | {"V1_vs_V0": "PASS", "V2_vs_V0": "PASS", "V3_vs_V0": "PASS", "V3_vs_V2": "PASS"} | `correctness/*.json` | PASS |
| Tính tất định | diagnostics giống nhau mọi run | 60/60 cấu hình có keypoints/matches/inliers/H giống nhau qua 5 run; `V3 vs V2` SSIM = 1.0, grid RMSE = 0 px | `raw_runs.jsonl` | PASS |
| CV | GPU CV ≤ 10% hoặc đã đo lại 10 runs | flagged [['site1_indoor', 'medium', 'V2']], chưa giải quyết [] | `aggregate.json`, `-cv10/` | PASS |
| Công thức speedup | `E2E(V0)/E2E(V3)`, `E2E(V2)/E2E(V3)` từ Average; kernel/S1 nhãn riêng | Đúng `speedup_formula` trong `aggregate.json`; bảng trung bình case tính speedup từ trung bình | `scripts/benchmark_final.py` | PASS |

**Ghi chú gửi owner (không chặn G3, từ đọc mã + số liệu):**
1. Tile `s_tile[20][20]`: một warp đọc 2 hàng × 16 cột ⇒ hàng thứ hai dùng bank 20..31, 0..3, trùng bank 0..3 của hàng đầu (xung đột 2-way trên 4 bank). Padding hàng (ví dụ `[20][21]`) không gỡ được vì offset 21 vẫn trùng; chỉ ghi nhận để phân tích, không đổi V3 (Mục 26.2 cấm gộp tối ưu thứ hai).
2. Vòng nạp thứ hai chỉ 144/256 thread làm việc và mỗi phần tử tốn một phép chia/dư cho 20 — chi phí cố định mỗi block, giải thích một phần vì sao V3 không nhanh hơn V2 ở 1080p/4K nếu số liệu cho thấy vậy (note mục 5).
3. `cudaEventCreate/Destroy` trong mỗi lần gọi Stage 1 giống V1/V2 nên không làm lệch so sánh V2/V3.

**Đề xuất từ số liệu (tự động):** technical_status = **PASS**.

**Ký (Tuấn tự đánh dấu sau khi đọc evidence, không để script ký thay):**

- [x] Đào Quốc Tuấn (23120392) — ngày: 2026-12-01 — **DUYỆT** phạm vi timing / sanitizer / schema / speedup của V3-K1.
- [ ] ~~Đào Quốc Tuấn (23120392) — **KHÔNG DUYỆT**~~ (không áp dụng)

## 3. Bàn giao của Tuấn cho Chặng 3 (Thông)

- `evidence/optimizations/v3p3-20261201T073733Z/` (+ `-cv10/` nếu có), `evidence/profiles/v3p3-20261201T073733Z/`.
- `evidence/optimizations/v3_five_part_note.md` (5 phần, sinh từ evidence).
- `notebooks/Group19_Final.ipynb` tái sinh cho `V0..V3` bằng `scripts/build_final_notebook.py`.
- Lỗi `src/` (nếu phát hiện) chỉ ghi ở đây để Thông sửa tập trung (Mục 26.4) — hiện: không có lỗi chặn.

_Sinh lúc 2026-12-01 bởi `scripts/run_v3_p3.py --phase report`._
