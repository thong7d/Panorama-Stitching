# Tóm tắt benchmark — session `v2p2-20261130-b`

> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.

- GPU: `Tesla T4, 580.82.07, 15360 MiB` | nvcc: `Build cuda_13.0.r13.0/compiler.36424714_0`
- Source SHA: `c54def2f438abbff7c088364eb9295e2d7019662` (dirty=False) | source_hash `59dcefee8f0aea0a…` | data_hash `e433fa1ffc043947…`
- Runs: 1 warm-up + 5 timed | timing_policy: binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); V0 còn cấp phát trong vòng đo (Mục 4.4)

## Correctness (chạy trước bảng speedup)

| Candidate | Kết luận | PASS | FAIL | NOT_RUN |
|---|---|---:|---:|---:|
| V1 vs V0 | **PASS** | 15 | 0 | 0 |
| V2 vs V0 | **PASS** | 15 | 0 | 0 |

## Bảng speedup chính — scene `site2_outdoor` (chọn trước theo Mục 20.5)

| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S5 avg | vs V0 | vs parent | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| small | V0 | 233.486 | 222.801 | 233.476 | 2.738 | 1.00× | N/A | SUCCESS |
| small | V1 | 8.458 | 8.275 | 5.103 | 2.826 | 27.61× | 27.61× | SUCCESS |
| small | V2 | 6.959 | 6.840 | 3.699 | 1.478 | 33.55× | 1.22× | SUCCESS |
| medium | V0 | 382.121 | 376.777 | 382.107 | 2.771 | 1.00× | N/A | SUCCESS |
| medium | V1 | 11.971 | 11.867 | 5.012 | 2.249 | 31.92× | 31.92× | SUCCESS |
| medium | V2 | 10.971 | 10.773 | 3.812 | 1.169 | 34.83× | 1.09× | SUCCESS |
| large | V0 | 1206.863 | 1112.650 | 1205.028 | 2.342 | 1.00× | N/A | SUCCESS |
| large | V1 | 36.122 | 35.632 | 8.385 | 1.885 | 33.41× | 33.41× | SUCCESS |
| large | V2 | 39.679 | 37.520 | 8.839 | 1.410 | 30.42× | 0.91× | SUCCESS |

## Trung bình trên các case theo size (cách trình bày Mục 25.8)

| Size | Version | Số case | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S5 vs parent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | V0 | 5 | 2.892 | 188.686 | 0.000 | 0.000 | 188.696 | 1.00× | N/A | N/A | N/A |
| small | V1 | 5 | 2.786 | 5.016 | 1.672 | 1.615 | 8.534 | 22.11× | 22.11× | 37.62× | 1.04× |
| small | V2 | 5 | 1.368 | 3.395 | 1.596 | 1.543 | 6.747 | 27.97× | 1.26× | 1.48× | 2.04× |
| medium | V0 | 5 | 4.370 | 370.984 | 0.000 | 0.000 | 370.996 | 1.00× | N/A | N/A | N/A |
| medium | V1 | 5 | 3.127 | 6.115 | 3.728 | 3.513 | 13.614 | 27.25× | 27.25× | 60.67× | 1.40× |
| medium | V2 | 5 | 1.275 | 4.055 | 3.597 | 3.381 | 11.239 | 33.01× | 1.21× | 1.51× | 2.45× |
| large | V0 | 5 | 3.905 | 1219.188 | 0.000 | 0.000 | 1221.180 | 1.00× | N/A | N/A | N/A |
| large | V1 | 5 | 2.831 | 10.210 | 14.423 | 13.245 | 38.100 | 32.05× | 32.05× | 119.42× | 1.38× |
| large | V2 | 5 | 1.524 | 9.490 | 15.591 | 14.564 | 40.003 | 30.53× | 0.95× | 1.08× | 1.86× |

## Độ ổn định (CV)

CV vượt 10% ở 1 cấu hình — theo Mục 20.5 phải kiểm tải nền/nhiệt và đo lại 10 runs cho toàn nhóm so sánh liên quan:

- challenging/small/V1: CV kernel_sum=0.102, CV E2E=N/A

Ghi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run (độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.

## Cấu hình lỗi / low-confidence

- site3_custom/large/V0: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V1: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V2: exec=PASS, exit=0, status=LOW_CONFIDENCE
