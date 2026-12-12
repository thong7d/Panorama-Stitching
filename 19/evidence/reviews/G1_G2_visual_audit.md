<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Biên bản kiểm định chất lượng hình ảnh & mô hình V1/V2 — task V2-T2
      (project_plan.md Mục 18.3, 25.4, 25.6.2, 25.8)
Author: Nguyen Le Tan Tien (23120369)
Reviewer (chưa ký): Pham Minh Thong (23120364) — phạm vi memory / biên test S2
External sources: OpenCV 4.11 / NumPy 2.3 chỉ dùng làm công cụ đo độc lập trong
  evidence/reviews/g1_g2_visual_audit/tools/audit_seams.py; không thay pipeline.
-->

# V2-T2 — Biên bản kiểm định ảnh và mô hình V1/V2 (Gate G1 → G2)

> **TRẠNG THÁI: HOÀN THÀNH — KẾT LUẬN PASS (chờ ký khi hoàn thành project).** Phép đo vùng nối ban đầu chạy trên ảnh **V0** build `g++` ở máy cục bộ. Ngày 30/11/2026, Tiến đã chạy lại toàn bộ §9 bước 1–4 trên Colab Tesla T4 (commit `89a4c62`) cho V0, V1, V2. Log và số liệu lưu tại `evidence/reviews/g1_g2_visual_audit/t4_20261130/`. Ký xác nhận (§8) để tới khi hoàn thành project. Còn mở, không chặn V2-T2: nguồn dataset `provided` (§5), các quyết định nhóm (§6).

## 0. Tóm tắt kết luận

| Hạng mục | Kết luận | Căn cứ |
|---|---|---|
| V1 và V2 tái tạo đúng V0 (15/15 cấu hình) | **PASS** (Tiến tự chạy độc lập trên T4) | `validate_cpu_gpu.py`: V1 vs V0 và V2 vs V0 đạt 15/15 — grid RMSE `0.000000 px`, IoU `1.00000`, SSIM `≥ 0.99996`; cùng status/`transform_model`/matches/inliers. Pixel lệch tối đa `1 LSB` (làm tròn bilinear GPU); PNG V2 trùng bit với V1. Xem `t4_20261130/v{1,2}_vs_v0.{json,log}`. |
| Vùng nối `synthetic` (3 size, `homography`) — V0/V1/V2 | Không thấy lệch; **GT PASS** | lệch dư trung vị `0.17–0.43 px`, max `≤ 1.11 px`, giống nhau ở cả 3 version. GT RMSE `0.49578 / 0.31865 / 0.23763 px` (small/medium/large), đúng số Mục 25.8.2. |
| Vùng nối 12 cấu hình ảnh thật — V0/V1/V2 | **PASS** theo tiêu chí plan (V1/V2 ≡ V0; plan không có ngưỡng chính thức cho vùng nối). **Giới hạn đã biết của baseline V0:** vùng nối lệch dù status = `SUCCESS` (11/12) | cả 12 dùng `translation_fallback` ở cả 3 version; độ lệch dư trung vị `11.42–52.60 px` (synthetic: `≤ 1.11 px`); bản đồ \|A−B\| và crop 1:1 cho thấy bóng đôi (rõ nhất ở `site3_custom/large`). `audit_metrics.json` của V1/V2 trùng hoàn toàn với V0. Giới hạn này phải ghi trong báo cáo Final (§6 mục 2). |
| Nguyên nhân gốc | **Bộ lọc `homography_geometry_plausible` của V0 loại các homography đúng** | homography OpenCV ước lượng lại trên đúng tập match của V0 cho lệch dư `0.15–2.0 px` ở 10/12 cấu hình nhưng có `area_scale = 5.4–8.5 > 3.0` |
| Ca `site3_custom/large` `LOW_CONFIDENCE` | **Failure case thật, tái lập được** | `matches = 15`, `inliers = 8 < 12`; crop 1:1 thấy cục nóng điều hoà và ống dẫn bị nhân đôi; lệch dư trung vị `48.5 px` |
| `dataset/provided/` | **Vẫn là `external_blocker`** | thư mục không tồn tại trong repo; `dataset/manifest.json` giữ `status = external_blocker` |

> **Lưu ý cho Gate G2:** lỗi vùng nối quan sát được nằm ở **baseline V0** (quy tắc chọn mô hình Stage 5). Lần chạy T4 ở §9 **đã xác nhận** V1/V2 tái tạo V0 chính xác, nên V1/V2 mang cùng lỗi vùng nối; đây không phải lỗi của phần GPU. Kết luận V2-T2: **PASS cho Gate G2**; lỗi vùng nối được ghi là giới hạn baseline, xử lý hay không do nhóm quyết định (§6). Ngoài ra, câu "14 cấu hình `SUCCESS` (`homography`)" ở `project_plan.md` Mục 25.8.2 **không đúng thực tế**: chỉ 3 cấu hình `synthetic` dùng `homography`, 12 cấu hình ảnh thật dùng `translation_fallback`. Đề nghị Thông sửa câu này trong plan; Tiến không tự sửa vì `project_plan.md` nằm ngoài phạm vi file của Tiến.

---

## 1. Phạm vi, đầu vào và cách tái lập

- **Source:** `feat/tien-v2-verify` @ `390b881`. Phần `src/` trùng `main` @ `94780a9` (V2 của Thông); V2-T2 **không sửa** `src/`.
- **Dataset:** 5 case × 3 size (`small 1280×720`, `medium 1920×1080`, `large 3840×2160`) theo `dataset/manifest.json`.
- **Ảnh panorama dùng để soi:** tạo bằng `./stitch --version 0` build `g++` (MSYS2 UCRT64, `-O3 -std=c++17`, 0 warning) trên máy Windows của Tiến, vì máy không có CUDA toolkit.
  - Ảnh V0 cục bộ **trùng 15/15** với V0 **và** V2 chạy trên Tesla T4 (session `v2p2-20261130-b`) về `keypoints_a/b`, `matches`, `inliers`, `status`, `transform_model` và kích thước canvas.
  - Theo số liệu V2-P2 của Tuấn, V2 vs V0 trên T4 có SSIM `≥ 0.99996`, grid RMSE `0.000 px`, IoU `1.00000`. Đây là **giả thuyết làm việc** để dùng ảnh V0 trong bản nháp, **chưa phải** kết luận của Tiến.
- **Công cụ (commit cùng biên bản):**
  - `evidence/reviews/g1_g2_visual_audit/tools/dump_v0_features.cpp` — chỉ gọi API công khai `src/v0_sequential.h`, xuất keypoints/matches/H của V0.
  - `evidence/reviews/g1_g2_visual_audit/tools/audit_seams.py` — đo lệch dư vùng nối, thử lại homography bằng OpenCV, xuất crop và contact sheet.
- **Kết quả máy đọc được:** `evidence/reviews/g1_g2_visual_audit/audit_metrics.json`.

Lệnh tái lập (từ gốc repo, Linux/Colab hoặc MSYS2):

```bash
W=output/audit_v2t2; mkdir -p $W
g++ -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -x c++ src/main.cu src/stb_impl.cpp src/v0_sequential.cpp -o $W/stitch_cpu
g++ -O3 -std=c++17 -Isrc -x c++ evidence/reviews/g1_g2_visual_audit/tools/dump_v0_features.cpp src/stb_impl.cpp src/v0_sequential.cpp -o $W/dump
for c in synthetic site1_indoor site2_outdoor site3_custom challenging; do for z in small medium large; do
  $W/stitch_cpu dataset/$c/left_$z.jpg dataset/$c/right_$z.jpg $W/$c-$z.png --version 0 --runs 1 --metrics-json $W/$c-$z.json
  $W/dump dataset/$c/left_$z.jpg dataset/$c/right_$z.jpg $W/$c-$z.feat.txt
done; done
python3 evidence/reviews/g1_g2_visual_audit/tools/audit_seams.py --repo . --work $W --out evidence/reviews/g1_g2_visual_audit
```

### 1.0 Lần chạy T4 (30/11/2026)

- **Môi trường:** Colab Tesla T4 15360 MiB, driver `580.82.07`, CUDA `13.0` (V13.0.88), compute-sanitizer `2025.3.1.0`, OpenCV `4.14.0`, NumPy `2.4.6`. Clone `feat/tien-v2-verify` @ `89a4c62`.
- **Validator:** `scripts/validate_cpu_gpu.py` lấy từ `origin/feat/tuan-v2-harness` (chưa merge vào `main`), chỉ đặt vào runtime Colab, không commit vào nhánh này. md5 ghi ở `t4_20261130/validator_source.txt`.
- **Không có `session.json`:** vòng lặp `./stitch` không sinh file này nên validator cảnh báo không xác minh được cùng session. Thực tế 45 lần chạy cùng một phiên Colab.
- **Tái lập trên T4:** ảnh crop V0 trùng byte với bản commit cục bộ; mọi số đo vùng nối/pipeline trùng khớp. Chỉ cột **probe OpenCV** (`inliers`, `H`) khác vì OpenCV `4.14` cho RANSAC khác `4.11` (ví dụ `synthetic/large` `513 → 606` inlier). Câu "tái lập byte-identical" chỉ đúng với OpenCV `4.11.0`; kết luận §3 không đổi.
- **Không lưu PNG/crop của V1/V2** (dung lượng lớn): chỉ lưu md5 (`panorama_png_md5.txt`, `audit_crops_md5.txt`) và `audit_metrics` của cả 3 version.

### 1.1 Cách đo lệch vùng nối

1. Đặt A và B (chiếu bằng đúng `homography_a_to_b`/`canvas_origin` trong JSON của `./stitch`) lên cùng lưới canvas, lấy vùng chồng lấn hợp lệ của cả hai.
2. Chia vùng chồng lấn thành ô `128 px` ở 720p (tỉ lệ theo độ phân giải: `192 px` ở 1080p, `384 px` ở 4K). Bỏ các ô phẳng (độ lệch chuẩn xám `< 8`).
3. Mỗi ô: `cv2.phaseCorrelate` (cửa sổ Hanning) giữa lớp A và lớp B → vector lệch dư `(sx, sy)`. Chỉ giữ ô có độ tin cậy `≥ 0.08`. Đây là độ lệch còn lại **sau khi** đã ghép: `0 px` là khớp hoàn hảo, còn `N px` nghĩa là bóng đôi rộng khoảng `N px`.
4. Bổ sung: hệ số tương quan (ZNCC) của độ lớn gradient giữa hai lớp trên vùng chồng lấn. Ghép khớp thì ZNCC cao (`≈ 0.9`), lệch thì thấp.
5. Crop: `crops/<case>-<size>_overlap.jpg` gồm 2 nửa. Nửa trái là panorama vùng chồng lấn, viền ô xanh lá nếu lệch `< 1.5 px`, cam nếu `1.5–4 px`, đỏ nếu `> 4 px`. Nửa phải là bản đồ `|A − B|` (sáng = lệch).
   - `crops/<case>-<size>_worst_tile_1to1.jpg` là crop **1:1 độ phân giải gốc** tại ô lệch nhất, xếp `[lớp A | lớp B | panorama]`.

---

## 2. Bảng kiểm định 15 cấu hình

Lệch dư là `trung vị / p90 / max` (px, ở độ phân giải gốc). Cột "Probe OpenCV" là homography ước lượng lại trên **đúng tập match của V0**: RANSAC 3 px, 2000 vòng, lấy tốt nhất trong 5 seed.

| Case | Size | Status | Mô hình | Matches / inliers | Lệch dư pipeline (px) | Số ô | ZNCC pipeline | Probe: inliers | Probe: lý do V0 loại | Lệch dư nếu dùng H probe (px) | ZNCC H probe |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| synthetic | small | SUCCESS | homography | 259 / 253 | 0.43 / 0.90 / 1.11 | 9 | 0.88 | 238 / 259 | chấp nhận (`area_scale=0.995`) | 0.38 | 0.89 |
| synthetic | medium | SUCCESS | homography | 744 / 740 | 0.43 / 0.60 / 0.74 | 9 | 0.91 | 740 / 744 | chấp nhận (`0.998`) | 0.32 | 0.91 |
| synthetic | large | SUCCESS | homography | 612 / 606 | 0.17 / 0.43 / 0.51 | 9 | 0.90 | 513 / 612 | chấp nhận (`0.997`) | 0.46 | 0.87 |
| site1_indoor | small | SUCCESS | translation_fallback | 160 / 131 | **14.3** / 27.6 / 42.4 | 11 | 0.26 | 128 / 160 | `area_scale=6.94`, span_x, span_y | **0.15** | 0.96 |
| site1_indoor | medium | SUCCESS | translation_fallback | 189 / 141 | **13.1** / 38.0 / 39.9 | 7 | 0.20 | 139 / 189 | `7.09`, span_x, span_y | **0.22** | 0.92 |
| site1_indoor | large | SUCCESS | translation_fallback | 154 / 96 | **33.7** / 115.4 / 197.6 | 8 | 0.16 | 89 / 154 | `6.96`, span_x, span_y | **0.51** | 0.82 |
| site2_outdoor | small | SUCCESS | translation_fallback | 138 / 117 | **24.1** / 42.6 / 57.8 | 8 | 0.36 | 93 / 138 | `5.45`, span_x | **1.26** | 0.70 |
| site2_outdoor | medium | SUCCESS | translation_fallback | 139 / 109 | **26.9** / 84.6 / 84.7 | 6 | 0.34 | 89 / 139 | `7.70`, span_x, span_y | **0.97** | 0.72 |
| site2_outdoor | large | SUCCESS | translation_fallback | 114 / 84 | **52.6** / 74.3 / 79.7 | 3 | 0.31 | 53 / 114 | `7.60`, span_x, span_y | **2.00** | 0.67 |
| site3_custom | small | SUCCESS | translation_fallback | 30 / 19 | **21.9** / 37.2 / 48.9 | 7 | 0.29 | 15 / 30 | `6.40`, span_x, span_y | 1.81 | 0.53 |
| site3_custom | medium | SUCCESS | translation_fallback | 37 / 26 | **35.1** / 41.0 / 44.4 | 5 | 0.31 | 20 / 37 | `8.40`, span_x, span_y | 5.31 | 0.45 |
| site3_custom | large | **LOW_CONFIDENCE** | translation_fallback | 15 / 8 | **48.5** / 64.1 / 68.0 | 2 | 0.31 | 6 / 15 | inliers `6 < 12` **và** `14.03`, `den_ratio=10.44` | (1.09, chỉ 2 ô — không tin cậy) | 0.39 |
| challenging | small | SUCCESS | translation_fallback | 140 / 120 | **11.4** / 28.4 / 33.7 | 12 | 0.23 | 105 / 140 | `7.35`, span_x, span_y | **0.28** | 0.70 |
| challenging | medium | SUCCESS | translation_fallback | 144 / 116 | **16.5** / 40.0 / 54.6 | 12 | 0.20 | 89 / 144 | `6.89`, span_x, span_y | **0.79** | 0.61 |
| challenging | large | SUCCESS | translation_fallback | 74 / 59 | **27.9** / 90.4 / 117.5 | 9 | 0.15 | 42 / 74 | `8.51`, span_x, span_y | 3.46 | 0.42 |

Ghi chú về bảng:

- Cột "ZNCC pipeline" và "ZNCC H probe" đều đo trong khung ảnh A (`residual_frame_a_*` trong `audit_metrics.json`) để so sánh công bằng. Trường `gradient_zncc_overlap` đo trên lưới canvas, lệch rất nhỏ so với số này.
- Probe OpenCV **không** phải pipeline của nhóm: bộ sinh mẫu khác LCG `seed=42`. Probe chỉ dùng để trả lời câu hỏi "trên cùng tập match, có tồn tại homography ghép khớp không, và nếu có thì vì sao V0 loại nó".
- Ở mọi cấu hình, các inlier của phép tịnh tiến có `dy` trải rộng `34–168 px` ở 4K (`inlier_dy_range_px` trong JSON). Một phép tịnh tiến duy nhất không thể khớp đồng thời các điểm đó. Đây là dấu hiệu chuyển động thực là xoay camera/phối cảnh, không phải tịnh tiến.

### 2.1 Soi vùng nối Small/Medium (toàn bộ vùng chồng lấn)

| Case | Quan sát trên `crops/<case>-{small,medium}_overlap.jpg` |
|---|---|
| synthetic | Vùng nối liền mạch; bản đồ `|A−B|` gần đen ở toàn vùng; mọi ô xanh lá. |
| site1_indoor | Bóng đôi ở dải gạch hoa văn, mép tủ, ấm siêu tốc và nồi cơm (small: 10/11 ô đỏ). Dải gạch ngang bị lệch dọc rõ. |
| site2_outdoor | Toà nhà cao tầng (biển "Greenfield") và khối nhà trắng xuất hiện hai lần; mái chùa phía dưới lệch nhẹ hơn; vùng trời phẳng che bớt lỗi. Lệch dư trung vị `24–27 px`. |
| site3_custom | Lưới chắn xanh, xà mái và các thùng xốp trắng phía dưới bị chồng lệch; lệch dư trung vị `22–35 px`; mọi ô đo được đều đỏ. |
| challenging | Tủ lạnh, khăn, dải gạch hoa văn và các nồi trên bàn bị bóng đôi (parallax gần + sai mô hình); 11/12 ô đỏ ở small. |

### 2.2 Crop vùng nối 4K (1:1)

`crops/<case>-large_worst_tile_1to1.jpg` (ô `384 px` + lề, độ phân giải gốc):

- `synthetic-large`: không thấy lệch; lệch dư max `0.51 px`.
- `site1_indoor-large`: ổ điện trên tường, khung cửa và thùng carton phía trên bị nhân đôi; lệch dư trung vị `33.7 px`, max `197.6 px`.
- `site2_outdoor-large`: chỉ 3 ô đủ texture; tường nhà trắng, bồn nước và hoa văn rồng trên mái chùa bị nhân đôi; lệch dư trung vị `52.6 px`.
- `site3_custom-large`: cục nóng điều hoà, ống dẫn và chân cột bị **nhân đôi rõ** (xem §4).
- `challenging-large`: khăn trên tủ lạnh, kéo và chai lọ trên nóc tủ bị nhân đôi; lệch max `117.5 px`.

Tổng quan cả 15 cấu hình: `evidence/reviews/g1_g2_visual_audit/contact_sheet.jpg`.

---

## 3. Nguyên nhân gốc: V0 loại nhầm homography đúng

Trích từ `src/v0_sequential.cpp` (Stage 5):

1. Sau RANSAC + refit, V0 chỉ giữ homography nếu `inliers ≥ max(12, 0.15·matches)` **và** `homography_geometry_plausible(H)`. Hàm này yêu cầu `0.35 ≤ area_scale ≤ 3.0`, `span_x ≤ 3w`, `span_y ≤ 3h` và `den_ratio ≤ 6` (dòng 762–765).
2. Nếu không đạt, V0 dùng `estimate_translation_fallback` (dòng 768–870): chỉ ước lượng `(dx, dy)` bằng trung vị. Status vẫn là `SUCCESS` nếu số inlier tịnh tiến `≥ 12` (dòng 1394–1397).

Bằng chứng bộ lọc loại nhầm:

- Ở 12/12 cấu hình ảnh thật, probe tìm được homography với **nhiều inlier** (ví dụ `128/160`, `139/189`, `105/140`). Inlier vượt ngưỡng tin cậy ở 11/12 cấu hình; ngoại lệ là `site3_custom/large`.
- Nhưng `area_scale = 5.4–8.5` (> `3.0`) và `span_x > 3w`, nên bị coi là "suy biến".
- Khi áp chính homography bị loại đó, lệch dư vùng nối giảm từ `11–53 px` xuống `0.15–2.0 px` ở 9/11 cấu hình đo tin cậy (không tính `site3_custom/large`, chỉ có 2 ô). ZNCC gradient tăng từ `0.15–0.36` lên `0.53–0.96`.
  - Hai ngoại lệ là `site3_custom/medium` (`5.31 px`) và `challenging/large` (`3.46 px`). Lệch còn lớn ở hai ca này do parallax gần và lưới lặp, nhưng vẫn tốt hơn phép tịnh tiến 6–8 lần.
- Giải thích hình học: dataset chụp bằng **xoay** điện thoại với overlap `33–49 %` (góc xoay ~`0.5–0.65` FOV). Homography xoay thuần chiếu 4 góc xa của ảnh A sang khung B ở vị trí rất xa tâm, nên diện tích tứ giác chiếu lớn gấp `5–8` lần. Đây là tính chất **đúng** của homography xoay góc rộng, không phải suy biến. Ngưỡng `area_scale ≤ 3` và `span ≤ 3w` hợp với overlap lớn (`synthetic`: `area_scale ≈ 1.0`) nhưng quá chặt với dữ liệu thật của nhóm.
- Thêm một dấu hiệu bất ổn: ở `site3_custom`, phép tịnh tiến chuẩn hoá theo kích thước ảnh **không ổn định theo độ phân giải**. `dy/h` là `−0.069` ở small, `−0.088` ở medium, `−0.092` ở large, tương đương lệch `~48 px` khi quy về 4K giữa small và large. Các case khác ổn định hơn (`dy/h` chênh `≤ 0.005` giữa các size).

**Không tự sửa:** đổi ngưỡng trong `homography_geometry_plausible` là đổi **baseline V0**. Thay đổi này kéo theo V1/V2 (Stage 5 GPU phải giữ cùng quy tắc với V0 theo hợp đồng baseline), toàn bộ ma trận 45 cấu hình và GT `synthetic`, và nằm ngoài phạm vi file của Tiến (Mục 25.4). Đề xuất ở §6.

---

## 4. Failure case thật — `site3_custom/large` (`LOW_CONFIDENCE`)

Theo Mục 18.3 mục 3: `LOW_CONFIDENCE` tự nó không chứng minh lỗi thị giác. Biên bản này chỉ ra lỗi vùng nối **và** lỗi matching cụ thể:

| Bằng chứng | Giá trị |
|---|---|
| Lệnh tái lập | `./stitch dataset/site3_custom/left_large.jpg dataset/site3_custom/right_large.jpg out.png --version 0 --runs 1 --metrics-json out.json` (đã chạy V0 cục bộ và V0/V1/V2 trên T4 ngày 30/11/2026: cả 3 version đều `LOW_CONFIDENCE`, cùng `15 / 8`) |
| Status / cảnh báo | `LOW_CONFIDENCE` — "Unstable homography rejected; translation fallback has low consensus" |
| Keypoints / matches / inliers | `2000 / 2000 / 15 / 8` (ngưỡng tin cậy `max(12, 0.15·15) = 12`) |
| Mô hình | `translation_fallback`, `H = [1 0 −2820; 0 1 −198; 0 0 1]` |
| Lệch dư vùng nối | trung vị `48.5 px`, max `68.0 px` (chỉ 2 ô đủ texture không lặp) |
| Lỗi thị giác | `crops/site3_custom-large_worst_tile_1to1.jpg`: cục nóng điều hoà, ống dẫn uốn cong và cột thép xuất hiện **hai lần**, lệch ngang/dọc vài chục pixel; lưới xanh bị chồng lệch |
| Lỗi matching | match giảm theo độ phân giải: `30 → 37 → 15` (small → medium → large) dù cả ba đều đủ 2000 keypoints mỗi ảnh |

Phân tích nguyên nhân (chỉ phân tích, không sửa thuật toán):

1. **Lưới chắn lặp lại:** lưới xanh tạo rất nhiều góc FAST có response cao và mô tả ORB gần giống nhau. Lowe ratio `0.75` (Stage 4) loại phần lớn match mơ hồ, nên ngay ở small cũng chỉ còn 30 match / 2000 keypoints ảnh A (`1.5 %`). Ở cùng size small, các case khác đạt `7.8–30 %` (ví dụ `site1/small` `160/1092`, `site2/small` `138/1775`).
2. **Top-K cố định `K = 2000` ở 4K:** ảnh 4K có số pixel gấp 9 lần small, nhưng vẫn chỉ giữ 2000 điểm response cao nhất (ngưỡng response tối thiểu lên `503`, so với `148` ở small). Keypoint dồn vào vùng tương phản mạnh nhất: 10 % ô lưới `16×9` dày nhất chứa `55 %` keypoint ảnh A ở large, so với `40 %` ở small. Vùng tương phản mạnh nhất lại chính là lưới lặp, nên số match phân biệt được còn ít hơn.
3. **Phối cảnh mạnh + overlap hẹp:** vùng chồng lấn thực chỉ chiếm `26.5 %` chiều rộng ảnh A (thấp nhất trong dataset). Sau khi crop Site 3 (`overlap_crop_fraction = 0.02` trong manifest), vùng chung càng ít điểm khớp.
4. Probe OpenCV trên 15 match này chỉ tìm được 6 inlier, với `area_scale = 14.0` và `den_ratio = 10.4`. Vì vậy ở 4K **không còn** đủ thông tin để ước lượng homography đáng tin. Đây là failure thật của tầng matching, không chỉ do bộ lọc hình học như 11 cấu hình còn lại.

Đề xuất đăng ký failure case này cho gallery là `failure_01 = site3_custom/large` (dùng lại cặp hiện có, không ghi đè ba standard pairs). Việc cập nhật `dataset/manifest.json` chờ nhóm thống nhất tên/định dạng mục `failure` (§6.3).

---

## 5. Trạng thái `dataset/provided/`

- `dataset/provided/` **không tồn tại** trong repo; `dataset/manifest.json` ghi `status: "external_blocker"` ("Instructor-provided benchmark dataset from course LMS").
- **Chưa kiểm tra LMS** trong lần rà soát này; chỉ xác nhận được là repo không có dữ liệu provided. Trạng thái giữ nguyên `external_blocker`, owner theo dõi: Tiến (cần vào LMS xác nhận và ghi ngày kiểm).
- Giới hạn đã biết khi provided về: `estimate_translation_fallback` chỉ chấp nhận `dx ∈ [−0.85w, −0.20w]` (mở rộng `[−0.95w, −0.05w]`), tức là **A phải là ảnh trái**. Nếu cặp provided theo thứ tự phải → trái hoặc lệch dọc lớn, fallback sẽ thất bại (`FAILURE`). Cần chuẩn hoá thứ tự A/B trong manifest (Mục 18.3 Dataset/gallery mục 2) trước khi chạy, và ghi rõ trong gallery.

---

## 6. Đề xuất (chưa thực hiện — cần quyết định nhóm)

1. **Đã kiểm chứng trong `project_plan.md` Mục 25.8.2 (sau merge `dbb60df`):** dòng tương ứng đã sửa đúng thành *"14 cấu hình `SUCCESS`: 3 synthetic dùng homography, 11 ảnh thật dùng `translation_fallback`; riêng `site3_custom/large` là `LOW_CONFIDENCE` + `translation_fallback` với `inliers = 8/15`"*. Không cần sửa thêm vào code/kernel; ghi nhận trong §8 bên dưới.
2. **Baseline Stage 5 (V0 + mọi version, theo quy tắc thay baseline):** cân nhắc nới bộ lọc hình học. Ví dụ đo `area_scale` trên vùng chồng lấn thay vì 4 góc ảnh, hoặc nới `area_scale`/`span` cho homography có inlier cao. Phải chạy lại toàn bộ ma trận và cập nhật GT. Nếu nhóm không đổi baseline (khuyến nghị nếu sát hạn), báo cáo Final **phải** ghi rõ "11/12 ảnh thật dùng fallback tịnh tiến, vùng nối lệch 11–53 px" trong phần giới hạn và gallery. Không được trình bày các panorama này như ghép hoàn hảo.
3. **Ngữ nghĩa status:** `SUCCESS` + `translation_fallback` đang che lỗi thị giác. Đề nghị báo cáo luôn kèm `transform_model` cạnh `status` (đã có trong JSON và `aggregate.csv`).
4. **Manifest:** khi nhóm chốt, thêm mục `failure_01` trỏ tới `site3_custom/large` với lý do ở §4 (Tiến cập nhật, trong phạm vi file của Tiến).

---

## 7. Giới hạn của biên bản

- Tương đương V0 ≡ V1 ≡ V2 đã được Tiến kiểm chứng độc lập trên T4 (§9). Validator dùng bản trên nhánh chưa merge của Tuấn; nếu bản merge vào `main` thay đổi tiêu chí thì cần chạy lại bước 3.
- Công cụ đo vùng nối (`audit_seams.py`) do Tiến viết, chưa có người khác review.
- Phase correlation theo ô chỉ đo được ô có texture. Vùng trời/tường phẳng bị bỏ qua, nên số ô ở `site2/large` (3) và `site3/large` (2) thấp. Kết luận ở các ca này dựa thêm vào crop 1:1 và ZNCC.
- Probe OpenCV là tham chiếu độc lập (RNG khác LCG `seed=42`); con số inlier của probe không thay thế số của pipeline.

---

## 8. Ký xác nhận

| Vai trò | Người | Kết luận | Ngày |
|---|---|---|---|
| Author V2-T2 | Nguyễn Lê Tấn Tiến (23120369) | **PASS** (§0 & tái kiểm trên PNG lossless `g2closure-20261130T163621Z`: `15/15` `V1/V2 vs V0`, grid RMSE `0.000000 px`, `SSIM >= 0.999959`, `IoU = 1.0`) | 2026-11-30 |
| Reviewer | Phạm Minh Thông (23120364) | **PASS** — Xác nhận nội dung visual audit & `translation_fallback` trong `project_plan.md` Mục `25.8.2` (xem `evidence/reviews/G2.md` §3) | 2026-11-30 |

---

## 9. Việc bắt buộc trên Colab Tesla T4 — đã chạy 30/11/2026

Theo `project_plan.md` Mục 25.5 chặng 3, 25.8.2 và 25.8.3 Bước 2. Log nằm trong `evidence/reviews/g1_g2_visual_audit/t4_20261130/`.

| Bước | Yêu cầu | Kết quả | Log |
|---|---|---|---|
| 1 | `make clean && make cpu && make test && make cuda && make test_cuda && python3 tests/test_scripts.py && ./test_cuda` → 0 warning, Test 1..11 PASS, 0 `[SKIP]` | **PASS** — `EXIT=0`, 0 warning, 0 `[SKIP]`, 0 FAIL; Test 1–11 PASS | `step1.log` |
| 2 | `compute-sanitizer` memcheck (`--leak-check full`), racecheck, synccheck trên `./test_cuda` | **PASS** — `0 errors`, `0 bytes leaked`, `0 hazards` | `san_*.log` |
| 3 | 15 cấu hình × V0/V1/V2; `validate_metrics.py`; `validate_cpu_gpu.py` | **PASS** — 45/45 exit 0; schema 0 lỗi (bản trên nhánh này và bản của Tuấn); V1/V2 vs V0 15/15 PASS; GT `0.49578 / 0.31865 / 0.23763 px` | `step3_run.log`, `v{1,2}_vs_v0.*`, `metrics/` |
| 4 | `dump_v0_features` + `audit_seams.py` trên output V1, V2 | **PASS** — `audit_metrics` V1 = V2 = V0 | `audit_V*.log`, `audit/` |
| 5 | Điền kết luận §0, chuyển khỏi trạng thái nháp | **Đã làm** (30/11/2026) | — |
