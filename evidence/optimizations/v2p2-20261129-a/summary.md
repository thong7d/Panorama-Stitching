# Tóm tắt benchmark — session `v2p2-20261129-a`

> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.

- GPU: `Tesla T4, 580.82.07, 15360 MiB` | nvcc: `Build cuda_13.0.r13.0/compiler.36424714_0`
- Source SHA: `None` (dirty=None) | source_hash `59dcefee8f0aea0a…` | data_hash `e433fa1ffc043947…`
- Runs: 1 warm-up + 5 timed | timing_policy: binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); V0 còn cấp phát trong vòng đo (Mục 4.4)

## Correctness (chạy trước bảng speedup)

| Candidate | Kết luận | PASS | FAIL | NOT_RUN |
|---|---|---:|---:|---:|
| V1 vs V0 | **PASS** | 15 | 0 | 0 |
| V2 vs V0 | **PASS** | 15 | 0 | 0 |

## Bảng speedup chính — scene `site2_outdoor` (chọn trước theo Mục 20.5)

| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S5 avg | vs V0 | vs parent | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| small | V0 | 225.277 | 218.632 | 225.269 | 2.665 | 1.00× | N/A | SUCCESS |
| small | V1 | 9.041 | 8.660 | 5.453 | 3.034 | 24.92× | 24.92× | SUCCESS |
| small | V2 | 7.391 | 7.277 | 4.036 | 1.637 | 30.48× | 1.22× | SUCCESS |
| medium | V0 | 397.855 | 381.999 | 397.842 | 2.748 | 1.00× | N/A | SUCCESS |
| medium | V1 | 11.854 | 11.658 | 4.963 | 2.228 | 33.56× | 33.56× | SUCCESS |
| medium | V2 | 10.711 | 10.514 | 3.594 | 1.098 | 37.14× | 1.11× | SUCCESS |
| large | V0 | 1180.644 | 1098.735 | 1178.616 | 2.332 | 1.00× | N/A | SUCCESS |
| large | V1 | 37.969 | 37.840 | 10.412 | 2.441 | 31.09× | 31.09× | SUCCESS |
| large | V2 | 37.094 | 36.278 | 8.107 | 1.278 | 31.83× | 1.02× | SUCCESS |

## Trung bình trên các case theo size (cách trình bày Mục 25.8)

| Size | Version | Số case | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S5 vs parent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | V0 | 5 | 2.913 | 185.742 | 0.000 | 0.000 | 185.750 | 1.00× | N/A | N/A | N/A |
| small | V1 | 5 | 2.628 | 4.784 | 1.621 | 1.582 | 8.208 | 22.63× | 22.63× | 38.83× | 1.11× |
| small | V2 | 5 | 1.351 | 3.348 | 1.587 | 1.555 | 6.701 | 27.72× | 1.22× | 1.43× | 1.94× |
| medium | V0 | 5 | 4.271 | 379.187 | 0.000 | 0.000 | 379.198 | 1.00× | N/A | N/A | N/A |
| medium | V1 | 5 | 3.013 | 5.751 | 3.619 | 3.404 | 12.979 | 29.22× | 29.22× | 65.93× | 1.42× |
| medium | V2 | 5 | 1.104 | 3.560 | 3.553 | 3.393 | 10.713 | 35.40× | 1.21× | 1.62× | 2.73× |
| large | V0 | 5 | 3.985 | 1200.518 | 0.000 | 0.000 | 1202.545 | 1.00× | N/A | N/A | N/A |
| large | V1 | 5 | 2.910 | 10.278 | 14.466 | 13.499 | 38.465 | 31.26× | 31.26× | 116.80× | 1.37× |
| large | V2 | 5 | 1.406 | 8.887 | 14.964 | 14.273 | 38.384 | 31.33× | 1.00× | 1.16× | 2.07× |

## Độ ổn định (CV)

CV vượt 10% ở 1 cấu hình — theo Mục 20.5 phải kiểm tải nền/nhiệt và đo lại 10 runs cho toàn nhóm so sánh liên quan:

- challenging/medium/V1: CV kernel_sum=0.131, CV E2E=N/A

Ghi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run (độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.

## Cấu hình lỗi / low-confidence

- site3_custom/large/V0: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V1: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V2: exec=PASS, exit=0, status=LOW_CONFIDENCE
