# Tóm tắt benchmark — session `v3p3-20261201T073733Z`

> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.

- GPU: `Tesla T4, 580.82.07, 15360 MiB` | nvcc: `Build cuda_13.0.r13.0/compiler.36424714_0`
- Source SHA: `e9cc8069cf599affbde0061b5ec033b2ce965012` (dirty=False) | source_hash `a46d1115258cd8e6…` | data_hash `e433fa1ffc043947…`
- Runs: 1 warm-up + 5 timed | timing_policy: binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); V0 còn cấp phát trong vòng đo (Mục 4.4)

## Correctness (chạy trước bảng speedup)

| Candidate | Kết luận | PASS | FAIL | NOT_RUN |
|---|---|---:|---:|---:|
| V1 vs V0 | **PASS** | 15 | 0 | 0 |
| V2 vs V0 | **PASS** | 15 | 0 | 0 |
| V3 vs V0 | **PASS** | 15 | 0 | 0 |
| V2 vs V1 (trực tiếp parent) | **PASS** | 15 | 0 | 0 |
| V3 vs V2 (trực tiếp parent) | **PASS** | 15 | 0 | 0 |

## Bảng speedup chính — scene `site2_outdoor` (chọn trước theo Mục 20.5)

| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S1 avg | S5 avg | vs V0 | vs parent | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| small | V0 | 372.885 | 366.494 | 372.872 | 58.940 | 4.320 | 1.00× | N/A | SUCCESS |
| small | V1 | 9.435 | 9.352 | 5.979 | 0.349 | 3.357 | 39.52× | 39.52× | SUCCESS |
| small | V2 | 6.810 | 6.711 | 3.502 | 0.280 | 1.393 | 54.76× | 1.39× | SUCCESS |
| small | V3 | 6.894 | 6.783 | 3.534 | 0.298 | 1.404 | 54.09× | 0.99× | SUCCESS |
| medium | V0 | 372.859 | 368.569 | 372.847 | 89.360 | 2.700 | 1.00× | N/A | SUCCESS |
| medium | V1 | 11.998 | 11.811 | 5.095 | 0.566 | 2.273 | 31.08× | 31.08× | SUCCESS |
| medium | V2 | 11.307 | 10.667 | 3.886 | 0.543 | 1.178 | 32.98× | 1.06× | SUCCESS |
| medium | V3 | 10.848 | 10.554 | 3.857 | 0.561 | 1.170 | 34.37× | 1.04× | SUCCESS |
| large | V0 | 1267.427 | 1092.101 | 1264.990 | 418.786 | 2.621 | 1.00× | N/A | SUCCESS |
| large | V1 | 36.863 | 36.149 | 9.115 | 2.448 | 2.049 | 34.38× | 34.38× | SUCCESS |
| large | V2 | 34.896 | 34.762 | 7.343 | 2.130 | 1.132 | 36.32× | 1.06× | SUCCESS |
| large | V3 | 34.968 | 34.578 | 7.800 | 2.348 | 1.187 | 36.25× | 1.00× | SUCCESS |

## Trung bình trên các case theo size (cách trình bày Mục 25.8)

| Size | Version | Số case | S1 (ms) | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S1 vs parent | S5 vs parent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | V0 | 5 | 43.749 | 3.361 | 217.406 | 0.000 | 0.000 | 217.415 | 1.00× | N/A | N/A | N/A | N/A |
| small | V1 | 5 | 0.295 | 2.622 | 4.692 | 1.592 | 1.550 | 8.062 | 26.97× | 26.97× | 46.34× | 148.20× | 1.28× |
| small | V2 | 5 | 0.277 | 1.288 | 3.210 | 1.635 | 1.587 | 6.665 | 32.62× | 1.21× | 1.46× | 1.07× | 2.04× |
| small | V3 | 5 | 0.292 | 1.289 | 3.219 | 1.605 | 1.540 | 6.587 | 33.01× | 1.01× | 1.00× | 0.95× | 1.00× |
| medium | V0 | 5 | 96.081 | 4.241 | 381.012 | 0.000 | 0.000 | 381.025 | 1.00× | N/A | N/A | N/A | N/A |
| medium | V1 | 5 | 0.598 | 3.090 | 5.929 | 3.751 | 3.704 | 13.696 | 27.82× | 27.82× | 64.27× | 160.56× | 1.37× |
| medium | V2 | 5 | 0.526 | 1.118 | 3.623 | 3.756 | 3.517 | 11.157 | 34.15× | 1.23× | 1.64× | 1.14× | 2.76× |
| medium | V3 | 5 | 0.599 | 1.260 | 4.016 | 3.548 | 3.340 | 11.120 | 34.27× | 1.00× | 0.90× | 0.88× | 0.89× |
| large | V0 | 5 | 412.561 | 3.860 | 1265.942 | 0.000 | 0.000 | 1268.295 | 1.00× | N/A | N/A | N/A | N/A |
| large | V1 | 5 | 2.371 | 2.504 | 9.400 | 14.509 | 13.325 | 37.489 | 33.83× | 33.83× | 134.67× | 174.02× | 1.54× |
| large | V2 | 5 | 2.356 | 1.269 | 8.141 | 14.564 | 13.540 | 36.581 | 34.67× | 1.02× | 1.15× | 1.01× | 1.97× |
| large | V3 | 5 | 2.369 | 1.200 | 7.857 | 14.395 | 13.468 | 35.973 | 35.26× | 1.02× | 1.04× | 0.99× | 1.06× |

## Độ ổn định (CV)

CV vượt 10% ở 7 cấu hình — theo Mục 20.5 phải kiểm tải nền/nhiệt và đo lại 10 runs cho toàn nhóm so sánh liên quan:

- challenging/large/V0: CV kernel_sum=0.212, CV E2E=0.212
- site1_indoor/medium/V2: CV kernel_sum=0.017, CV E2E=0.178
- site2_outdoor/large/V0: CV kernel_sum=0.239, CV E2E=0.239
- site3_custom/large/V0: CV kernel_sum=0.183, CV E2E=0.183
- site3_custom/medium/V0: CV kernel_sum=0.236, CV E2E=0.236
- synthetic/large/V0: CV kernel_sum=0.219, CV E2E=0.220
- synthetic/small/V0: CV kernel_sum=0.230, CV E2E=0.230

Ghi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run (độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.

## Cấu hình lỗi / low-confidence

- site3_custom/large/V0: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V1: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V2: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V3: exec=PASS, exit=0, status=LOW_CONFIDENCE
