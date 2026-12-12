# Tóm tắt benchmark — session `g2closure-20261130T163621Z`

> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.

- GPU: `Tesla T4, 580.82.07, 15360 MiB` | nvcc: `Build cuda_13.0.r13.0/compiler.36424714_0`
- Source SHA: `51e3625c6e33ba60b6515c28255b91ba181cec7c` (dirty=True) | source_hash `24ec951ac349217f…` | data_hash `e433fa1ffc043947…`
- Runs: 1 warm-up + 5 timed | timing_policy: binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); V0 còn cấp phát trong vòng đo (Mục 4.4)

## Correctness (chạy trước bảng speedup)

| Candidate | Kết luận | PASS | FAIL | NOT_RUN |
|---|---|---:|---:|---:|
| V1 vs V0 | **PASS** | 15 | 0 | 0 |
| V2 vs V0 | **PASS** | 15 | 0 | 0 |

## Bảng speedup chính — scene `site2_outdoor` (chọn trước theo Mục 20.5)

| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S5 avg | vs V0 | vs parent | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| small | V0 | 228.839 | 221.950 | 228.830 | 2.661 | 1.00× | N/A | SUCCESS |
| small | V1 | 7.597 | 7.487 | 4.289 | 2.360 | 30.12× | 30.12× | SUCCESS |
| small | V2 | 6.706 | 6.563 | 3.218 | 1.269 | 34.12× | 1.13× | SUCCESS |
| medium | V0 | 454.058 | 379.649 | 454.047 | 3.048 | 1.00× | N/A | SUCCESS |
| medium | V1 | 12.211 | 12.067 | 5.166 | 2.327 | 37.18× | 37.18× | SUCCESS |
| medium | V2 | 10.780 | 10.637 | 3.748 | 1.158 | 42.12× | 1.13× | SUCCESS |
| large | V0 | 1398.885 | 1149.074 | 1395.548 | 2.870 | 1.00× | N/A | SUCCESS |
| large | V1 | 36.309 | 35.566 | 7.871 | 1.746 | 38.53× | 38.53× | SUCCESS |
| large | V2 | 35.012 | 34.418 | 7.251 | 1.126 | 39.95× | 1.04× | SUCCESS |

## Trung bình trên các case theo size (cách trình bày Mục 25.8)

| Size | Version | Số case | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S5 vs parent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | V0 | 5 | 2.918 | 219.776 | 0.000 | 0.000 | 219.785 | 1.00× | N/A | N/A | N/A |
| small | V1 | 5 | 2.517 | 4.581 | 1.609 | 1.569 | 7.988 | 27.52× | 27.52× | 47.97× | 1.16× |
| small | V2 | 5 | 1.198 | 3.014 | 1.633 | 1.606 | 6.486 | 33.89× | 1.23× | 1.52× | 2.10× |
| medium | V0 | 5 | 5.680 | 462.795 | 0.000 | 0.000 | 462.807 | 1.00× | N/A | N/A | N/A |
| medium | V1 | 5 | 2.958 | 5.675 | 3.569 | 3.422 | 12.894 | 35.89× | 35.89× | 81.56× | 1.92× |
| medium | V2 | 5 | 1.116 | 3.577 | 3.591 | 3.419 | 10.800 | 42.85× | 1.19× | 1.59× | 2.65× |
| large | V0 | 5 | 3.703 | 1251.120 | 0.000 | 0.000 | 1253.342 | 1.00× | N/A | N/A | N/A |
| large | V1 | 5 | 2.515 | 9.528 | 14.823 | 13.556 | 38.165 | 32.84× | 32.84× | 131.31× | 1.47× |
| large | V2 | 5 | 1.240 | 8.044 | 14.330 | 13.312 | 35.917 | 34.90× | 1.06× | 1.18× | 2.03× |

## Độ ổn định (CV)

CV vượt 10% ở 5 cấu hình — theo Mục 20.5 phải kiểm tải nền/nhiệt và đo lại 10 runs cho toàn nhóm so sánh liên quan:

- site1_indoor/medium/V0: CV kernel_sum=0.179, CV E2E=0.179
- site2_outdoor/large/V0: CV kernel_sum=0.195, CV E2E=0.194
- site2_outdoor/medium/V0: CV kernel_sum=0.216, CV E2E=0.216
- site3_custom/large/V0: CV kernel_sum=0.173, CV E2E=0.174
- synthetic/medium/V0: CV kernel_sum=0.114, CV E2E=0.114

Ghi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run (độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.

## Cấu hình lỗi / low-confidence

- site3_custom/large/V0: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V1: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V2: exec=PASS, exit=0, status=LOW_CONFIDENCE
