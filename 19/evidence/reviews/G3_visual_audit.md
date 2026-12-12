<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Kiểm định trực quan và correctness V3 (Stage 1 Gaussian shared-memory tiling) — task V3-T3
      (project_plan.md Mục 26.2, 26.3, 26.5 Chặng 2B; tiếp nối G1_G2_visual_audit.md)
Author: Nguyen Le Tan Tien (23120369)
Reviewer (chưa ký): Pham Minh Thong (23120364)
External sources: không. Dùng scripts/benchmark_final.py và scripts/validate_cpu_gpu.py có sẵn
  trong repo (không sửa); so pixel bằng NumPy/Pillow trong notebook Colab.
Phạm vi: chỉ chạy và kiểm tra, không sửa src/ hay scripts/.
-->

# V3-T3 — Kiểm định trực quan V3 so với V0 và V2

## 0. Tóm tắt

| Câu hỏi | Trả lời |
|---|---|
| V3 có cho cùng kết quả với V2 không? | **Có, giống hệt từng byte.** PNG V3 trùng SHA-256 với PNG V2 ở **15/15** cấu hình. |
| Có lỗi viền halo 2 (biên tile 16 px) không? | **Không.** Chênh lệch V3 với V2 trên mọi cột/hàng biên tile (`x, y ≡ 15, 16 mod 16`) là `0 LSB`; toàn ảnh cũng `0 LSB`. |
| Có seam artifact mới không? | **Không.** Ảnh V3 trùng byte với V2, nên vùng nối giống hệt V2. Lỗi nhân đôi ở vùng nối của ảnh thật là giới hạn đã ghi nhận từ V0 (`G1_G2_visual_audit.md`), không do V3. |
| `validate_cpu_gpu.py` độc lập | `V3 vs V0` (tham chiếu V2): **PASS 15/15**. `V3 vs V2`: **PASS 15/15**. Grid RMSE `0.000000 px` mọi cấu hình. |
| So với V0 | Chênh tối đa **1 LSB** ở mọi cấu hình. Mức này có từ V1/V2 (khác biệt làm tròn GPU/CPU), không phát sinh ở V3. |
| `failure_01` (`site3_custom/large`) | Tái lập được trên V3: `LOW_CONFIDENCE`, `translation_fallback`, `8/15` inliers, PNG trùng byte V2. |
| Kết luận | **PASS.** |

---

## 1. Đầu vào và cách chạy

| Mục | Giá trị |
|---|---|
| Phiên | `v3t3-20261201T071016Z`, Colab Tesla T4, driver `580.82.07`, CUDA `13.0` |
| Source | `89fdc316` (nhánh `feat/tien-v3-verify`; `src/` giống `main` `b03c7eb`), `dirty=False`, `source_hash a46d1115…`, `data_hash e433fa1f…` |
| Ma trận | `V0, V2, V3` × 5 case (`synthetic`, `site1_indoor`, `site2_outdoor`, `site3_custom`, `challenging`) × 3 size = 45 lần chạy, 1 warm-up + 1 timed |
| Bước 1 | `python3 scripts/benchmark_final.py --versions 0 2 3 --runs 1 --session-id v3t3-20261201T071016Z --output-root /content/v3t3` |
| Bước 2 (độc lập với harness) | `validate_cpu_gpu.py --baseline V0 --candidate V3 --reference V2` và `--baseline V2 --candidate V3` |
| Bước 3 | So từng pixel PNG (RGBA) V3 với V2 và V0; tách riêng các cột/hàng biên tile 16 px |
| Evidence | `evidence/reviews/v3_stage1_audit/visual/v3t3-20261201T071016Z/`: `pixel_audit.json`, `02_validate_V3_vs_V0_ref_V2.{json,log}`, `03_validate_V3_vs_V2.{json,log}`, `summary.md`, `aggregate.{json,csv}`, `raw_runs.jsonl`, `session.json`, `correctness/` |

PNG panorama không được commit (lớn, tái sinh được bằng lệnh bước 1).

Số timing của phiên này chỉ có 1 timed run và **không dùng làm số liệu chính thức**. Benchmark V3 chính thức (60 cấu hình, 5 runs) là việc của Tuấn (`V3-P3`).

---

## 2. Kết quả từng cấu hình

| Cấu hình | Status V0 / V2 / V3 | PNG V3 = V2 | Max LSB V3–V2 | Biên tile V3–V2 | Max LSB V3–V0 | Pixel khác V0 |
|---|---|---|---:|---:|---:|---:|
| `challenging/small` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 535 |
| `challenging/medium` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 1 115 |
| `challenging/large` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 2 222 |
| `site1_indoor/small` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 1 274 |
| `site1_indoor/medium` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 2 290 |
| `site1_indoor/large` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 7 955 |
| `site2_outdoor/small` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 645 |
| `site2_outdoor/medium` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 1 327 |
| `site2_outdoor/large` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 4 372 |
| `site3_custom/small` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 253 |
| `site3_custom/medium` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 408 |
| `site3_custom/large` | **LOW_CONFIDENCE ×3** | ✓ | 0 | 0 | 1 | 888 |
| `synthetic/small` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 8 009 |
| `synthetic/medium` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 20 046 |
| `synthetic/large` | SUCCESS ×3 | ✓ | 0 | 0 | 1 | 100 889 |

### 2.1 `validate_cpu_gpu.py` (strict, PNG lossless)

| So sánh | Kết luận | Grid RMSE | SSIM min | IoU min | GT synthetic (small / medium / large) |
|---|---|---|---|---|---|
| V3 vs V0 (ref V2) | **PASS 15/15** | `0.000000 px` (cả vs V0 và vs V2) | `0.99996` (synthetic/large) | `1.00000` | `0.49578 / 0.31865 / 0.23763 px` |
| V3 vs V2 | **PASS 15/15** | `0.000000 px` | `1.00000` | `1.00000` | như trên |

Harness cũng tự chạy correctness trước bảng speedup: `V2 vs V0` PASS 15/15, `V3 vs V0` PASS 15/15. Không cấu hình nào có CV đo được vượt 10 %.

### 2.2 Vì sao chênh V0 tối đa 1 LSB

Số pixel khác V0 trùng nhau giữa V2 và V3 (vì PNG V2 = V3). Chênh 1 LSB đến từ làm tròn float khi blend/ghi ảnh trên GPU so với CPU. Mức này đã có từ V1/V2 (G2: "pixels ≤ 1 LSB") và nằm trong ngưỡng Mục 26.2. Synthetic có nhiều pixel khác nhất vì toàn ảnh có texture mịn và vùng chồng lớn.

---

## 3. Kiểm tra viền halo (biên tile 16 px)

Kernel V3 chia ảnh thành tile `16×16`, nạp thêm halo 2 pixel có clamp ở mép ảnh. Nếu nạp halo sai, lỗi sẽ hiện ở các cột/hàng `x ≡ 15, 16 (mod 16)` hoặc ở mép ảnh. Kiểm tra theo 3 tầng:

1. **Stage 1 cô lập (V3-T1, Test 13):** xung đơn ở tâm, 4 góc, 4 cạnh và trong vùng halo của góc; kích thước lẻ `15×15`, `17×17`, `333×217`; ảnh thật 720p/4K. Blur V3 = V1 (`max_diff = 0`), lặp lại bit-exact. Xem `evidence/reviews/v3_stage1_audit/t1/v3t1-20261201T070053Z/08_test_cuda.log`.
2. **Pipeline đầy đủ (bảng §2):** chênh V3–V2 trên các cột/hàng biên tile của panorama = `0 LSB` ở 15/15 cấu hình.
3. **Toàn ảnh:** PNG trùng byte nên không có pixel nào khác V2, kể cả ở mép canvas.

Lưu ý: tile của Stage 1 nằm trên ảnh đầu vào, còn panorama đã qua warp. Vì vậy kiểm tra tầng 2 chỉ có ý nghĩa bổ sung. Bằng chứng chính là tầng 1 và tầng 3.

---

## 4. Seam artifact

Ảnh V3 trùng byte với V2, nên không thể có seam artifact mới. Tình trạng vùng nối của V3 giống hệt V0/V1/V2 như đã đo trong `G1_G2_visual_audit.md`:

- 11/12 cấu hình ảnh thật dùng `translation_fallback` và có nhân đôi ở vùng nối. Đây là giới hạn baseline do `homography_geometry_plausible` của V0, Final phải nêu rõ.
- `site3_custom/large` là failure case thật (`failure_01`, đã đăng ký trong `dataset/manifest.json` mục `failure_cases`).

Không chạy lại `audit_seams.py` cho V3 vì đầu vào của nó (PNG) giống hệt V2.

---

## 5. `failure_01` trên V3

| Mục | V0 | V2 | V3 |
|---|---|---|---|
| Status | `LOW_CONFIDENCE` | `LOW_CONFIDENCE` | `LOW_CONFIDENCE` |
| Model | `translation_fallback` | `translation_fallback` | `translation_fallback` |
| Matches / inliers | 15 / 8 | 15 / 8 | 15 / 8 |
| H | `tx = −2820, ty = −198` | như V0 | như V0 |
| PNG | — | `a575f076…` | trùng V2 |

Nguồn: `summary.md` phiên này (mục "Cấu hình lỗi / low-confidence") và `V3_T2_stage1_ncu_note.md` §4.

---

## 6. Giới hạn

- Chỉ 1 timed run mỗi cấu hình. Tính tất định qua nhiều run đã được kiểm ở Test 12.1 và 13.3 (blur V3 lặp lại bit-exact). Benchmark nhiều run thuộc V3-P3 của Tuấn.
- Không kiểm `dataset/provided/` (giữ `external_blocker`, ngoài phạm vi theo quyết định của nhóm ngày 2026-12-01).

---

## 7. Ký xác nhận

| Vai trò | Người | Kết luận | Ngày |
|---|---|---|---|
| Author V3-T3 | Nguyễn Lê Tấn Tiến (23120369) | **PASS** (ký khi commit bằng tài khoản Git của Tiến) | 2026-12-01 |
| Reviewer | Phạm Minh Thông (23120364) | **PASS** (đối chiếu `15/15` PNG V3 = V2 SHA-256, `0 LSB` tile border, `failure_01` khớp `dataset/manifest.json`) | 2026-12-01 |
