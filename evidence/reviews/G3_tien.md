<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Phần review và chữ ký của Tiến cho Gate G3 — V3 (project_plan.md Mục 26.3, 26.4, 26.5 Chặng 2B)
Author: Nguyen Le Tan Tien (23120369)
Quy tắc (theo G2.md): mỗi reviewer tự viết và tự commit mục ký của mình bằng tài khoản Git của chính mình.
Thông hợp nhất file này vào evidence/reviews/G3.md ở Chặng 3. Mục trống = chưa kiểm, không mặc định PASS.
External sources: không.
-->

# Gate G3 — Review của Nguyễn Lê Tấn Tiến (23120369)

## 0. Đầu vào

| Mục | Giá trị |
|---|---|
| Source V3 (Thông, `V3-K1`) | `main` @ `b03c7eb` (`feat: complete V3-K1`) |
| Nhánh của Tiến | `feat/tien-v3-verify`, tách từ `b03c7eb`; không sửa `src/`, `scripts/`, `version_manifest.json`, `evidence/optimizations/*` |
| Commit kiểm trên T4 | `89fdc316` (`src/` giống `b03c7eb`) |
| Phiên T4 (Colab Tesla T4, driver `580.82.07`, CUDA `13.0`) | `v3t1-20261201T070053Z` (test + sanitizer), `v3t2-20261201T070719Z` (ncu), `v3t3-20261201T071016Z` (V0/V2/V3 × 15 cấu hình) |
| Evidence | `evidence/reviews/v3_stage1_audit/{t1,ncu,visual}/`, `evidence/reviews/V3_T2_stage1_ncu_note.md`, `evidence/reviews/G3_visual_audit.md` |

## 1. Sản phẩm của Tiến trong Chặng 2B

| Task | Sản phẩm | Kết quả |
|---|---|---|
| V3-T1 | `tests/test_stage1_cuda.cuh` (Test 13, gọi từ `tests/test_cuda.cu`), `notebooks/v3_t1_stage1_check.ipynb` | Test 13.1–13.5 PASS; `./test_cuda` Test 1..13 PASS, 0 `[SKIP]`; 3/3 sanitizer sạch |
| V3-T2 | `evidence/reviews/V3_T2_stage1_ncu_note.md`, `evidence/reviews/v3_stage1_audit/v3_t2_ncu_check.ipynb`, log `ncu/` | V3 không nhanh hơn V2 ở 4K; nguyên nhân đã định lượng (§3) |
| V3-T3 | `evidence/reviews/G3_visual_audit.md`, log `visual/` | PASS 15/15, PNG V3 = V2 từng byte |
| V3-T3 | `dataset/manifest.json`: mục `failure_cases` với `failure_01 = site3_custom/large` | Đã đăng ký kèm bằng chứng; tái lập trên V3 |
| V3-T3 | Kiểm tra LMS cho `dataset/provided/` | **Không thực hiện** — nhóm quyết định bỏ qua `provided` (2026-12-01); giữ `external_blocker` |

## 2. Review `V3-K1` của Thông

Phạm vi theo Mục 26.3: correctness, biên halo/clamp, `ncu` Stage 1.

| Hạng mục | Kỳ vọng (Mục 26.2) | Thực tế trên T4 (`2026-12-01`) | Bằng chứng | Kết luận |
|---|---|---|---|---|
| Build | `0` warning ở `make cpu`, `make cuda`, `make test_cuda` | `0 / 0 / 0` | `t1/v3t1-20261201T070053Z/0{2,4,5}_*.log` | PASS |
| Test suite | `make test`, `test_scripts.py`, `test_v2_review.py` PASS; `./test_cuda` 0 `[SKIP]` | `7/7`, `12/12`, `13/13`; `./test_cuda` Test 1..13 PASS, 0 `[SKIP]` | `t1/.../03,06,07,08_*.log` | PASS |
| Stage 1 V3 cô lập: ảnh phẳng | Blur = tổng tích chập giải tích; V3 = V1 | `0 / 128 / 255` đúng trong `1e-3`; V3 = V1 trong `1e-5` | Test 13.1 | PASS |
| Halo 2 + boundary clamp | Xung đơn ở tâm/góc/cạnh/trong halo cho V3 = V1 và ≈ V0 | 11 vị trí, V3 = V1 (`≤ 1e-5`), V3 ≈ V0 (`≤ 1e-3`) | Test 13.2 | PASS |
| Kích thước không chia hết 16 | `15×15`, `17×17`, `333×217` khớp V1/V0, lặp lại bit-exact | Khớp; lặp lại bit-exact | Test 13.3 | PASS |
| Ảnh thật 720p / 4K | V3 khớp V1 và V0 CPU | `site2_outdoor` 1280×720 và 3840×2160: max diff V3–V1 `0.000`, V3–V0 `0.000` (in 3 chữ số) | Test 13.4 | PASS |
| Guard tham số | null, `w/h ≤ 0`, vượt MAX trả `< 0` | Đúng | Test 13.5 | PASS |
| Sanitizer | memcheck / racecheck / synccheck: 0 errors, 0 hazards, 0 leaks | `0 errors, 0 bytes leaked` / `0 hazards (0 errors, 0 warnings)` / `0 errors`; Test 13 PASS dưới cả 3 tool | `t1/.../09–11_san_*.log`, `summary.json` | PASS |
| Correctness E2E | `V3 vs V0` & `V3 vs V2`: cùng status/model, grid RMSE `≤ 1.0 px`, SSIM `≥ 0.98`, IoU `≥ 0.99`, GT synthetic đạt | 15/15 PASS cả hai; grid RMSE `0.000000 px`; SSIM min `0.99996`; IoU `1.0`; GT `0.49578 / 0.31865 / 0.23763 px` | `visual/v3t3-.../02,03_validate_*.json` | PASS |
| Không có lỗi viền halo / seam mới | V3 không tạo artifact mới | PNG V3 = V2 (SHA-256) 15/15; biên tile `0 LSB` | `visual/v3t3-.../pixel_audit.json`, `G3_visual_audit.md` | PASS |
| `ncu` Stage 1 | Định lượng DRAM, sector/request, bank conflict, LG throttle, occupancy, thời gian | Đủ cả 6 metric, 2 cặp 4K | `V3_T2_stage1_ncu_note.md`, `ncu/v3t2-...` | PASS (đo đủ) |

## 3. Phát hiện cần Thông xử lý (không phải lỗi correctness)

Theo Mục 26.4, Tiến không sửa `src/`. Ghi lại để Thông quyết định ở Chặng 3:

1. **V3 không nhanh hơn V2 ở 4K.** ncu: blur `1.363 → 1.383 ms`/ảnh. Benchmark của Thông (Mục 26.6): Stage 1 4K `0.93×`. Phiên T3 (1 run, chỉ tham khảo): E2E trung bình 5 case `1.06× / 0.97× / 1.01×` (small / medium / large).
2. **Bank conflict 2-way trên mọi lệnh nạp shared** trong `kernel_gaussian_blur_v3` (`src/cuda_stage1_preprocess.cu`). Nguyên nhân: block 16 cột nên một warp phủ 2 hàng tile, stride hàng 20 làm 4 lane đụng bank. `12.96 M` wavefront / `6.48 M` request. ncu ước lượng sửa được `48 %` cục bộ.
3. **Nạp tile kém coalesced** (`idx / 20`, `idx % 20`): sector/request `6.62` (V2 `5.59`); vòng nạp thứ 2 chỉ 144/256 thread làm việc, gây stall barrier `3.73` chu kỳ/lệnh.
4. Hướng sửa đề xuất (giữ bit-exact): block `32×8`, hoặc đệm stride hàng lên `48`, hoặc nạp tile theo hàng. Chi tiết và giới hạn: `V3_T2_stage1_ncu_note.md` §5.

Đây là kết quả âm/trung tính cần báo cáo trung thực trong Final, không chặn Gate G3 về correctness. Có tối ưu lại V3 hay không là quyết định của nhóm.

## 4. Chưa làm / ngoài phạm vi

- `dataset/provided/`: không kiểm tra LMS, giữ `external_blocker` (quyết định nhóm 2026-12-01). Mục này trong checklist Chặng 2B (Mục 26.5) vì vậy **chưa đạt đủ**; Thông cần ghi nhận khi đóng G3.
- Không chạy lại `audit_seams.py` cho V3 vì PNG V3 trùng byte với V2.

## 5. Chữ ký

**Ký:** Nguyễn Lê Tấn Tiến (23120369) — 2026-12-01 — **DUYỆT** correctness / halo-clamp / determinism của `V3-K1`; đã đo và báo cáo `ncu` Stage 1. Kèm phát hiện hiệu năng ở §3 cho Thông.
