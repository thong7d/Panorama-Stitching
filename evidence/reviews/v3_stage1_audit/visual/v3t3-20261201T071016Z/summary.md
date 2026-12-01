# Tóm tắt benchmark — session `v3t3-20261201T071016Z`

> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.

- GPU: `Tesla T4, 580.82.07, 15360 MiB` | nvcc: `Build cuda_13.0.r13.0/compiler.36424714_0`
- Source SHA: `89fdc316d07fee8a49d43165887b2c74c201ae39` (dirty=False) | source_hash `a46d1115258cd8e6…` | data_hash `e433fa1ffc043947…`
- Runs: 1 warm-up + 1 timed | timing_policy: binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); V0 còn cấp phát trong vòng đo (Mục 4.4)

## Correctness (chạy trước bảng speedup)

| Candidate | Kết luận | PASS | FAIL | NOT_RUN |
|---|---|---:|---:|---:|
| V2 vs V0 | **PASS** | 15 | 0 | 0 |
| V3 vs V0 | **PASS** | 15 | 0 | 0 |

## Bảng speedup chính — scene `site2_outdoor` (chọn trước theo Mục 20.5)

| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S5 avg | vs V0 | vs parent | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| small | V0 | 225.544 | 225.544 | 225.534 | 2.617 | 1.00× | N/A | SUCCESS |
| small | V2 | 6.634 | 6.634 | 3.300 | 1.309 | 34.00× | N/A | SUCCESS |
| small | V3 | 6.344 | 6.344 | 2.946 | 1.147 | 35.55× | 1.05× | SUCCESS |
| medium | V0 | 366.601 | 366.601 | 366.582 | 2.715 | 1.00× | N/A | SUCCESS |
| medium | V2 | 13.996 | 13.996 | 6.107 | 2.009 | 26.19× | N/A | SUCCESS |
| medium | V3 | 16.002 | 16.002 | 6.135 | 2.029 | 22.91× | 0.87× | SUCCESS |
| large | V0 | 1146.155 | 1146.155 | 1146.139 | 2.293 | 1.00× | N/A | SUCCESS |
| large | V2 | 35.534 | 35.534 | 9.392 | 1.544 | 32.26× | N/A | SUCCESS |
| large | V3 | 34.785 | 34.785 | 7.700 | 1.182 | 32.95× | 1.02× | SUCCESS |

## Trung bình trên các case theo size (cách trình bày Mục 25.8)

| Size | Version | Số case | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S5 vs parent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | V0 | 5 | 3.455 | 249.169 | 0.000 | 0.000 | 249.180 | 1.00× | N/A | N/A | N/A |
| small | V2 | 5 | 1.446 | 3.566 | 1.776 | 1.625 | 7.242 | 34.41× | N/A | N/A | N/A |
| small | V3 | 5 | 1.276 | 3.173 | 1.823 | 1.586 | 6.819 | 36.54× | 1.06× | 1.12× | 1.13× |
| medium | V0 | 5 | 4.218 | 361.810 | 0.000 | 0.000 | 361.825 | 1.00× | N/A | N/A | N/A |
| medium | V2 | 5 | 1.469 | 4.546 | 3.826 | 3.218 | 11.821 | 30.61× | N/A | N/A | N/A |
| medium | V3 | 5 | 1.332 | 4.211 | 4.079 | 3.298 | 12.172 | 29.73× | 0.97× | 1.08× | 1.10× |
| large | V0 | 5 | 3.803 | 1168.974 | 0.000 | 0.000 | 1168.993 | 1.00× | N/A | N/A | N/A |
| large | V2 | 5 | 1.281 | 8.196 | 14.896 | 12.769 | 36.212 | 32.28× | N/A | N/A | N/A |
| large | V3 | 5 | 1.353 | 8.651 | 14.509 | 12.465 | 35.840 | 32.62× | 1.01× | 0.95× | 0.95× |

## Độ ổn định (CV)

Không cấu hình nào có CV đo được vượt 10%.

Ghi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run (độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.

## Cấu hình lỗi / low-confidence

- site3_custom/large/V0: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V2: exec=PASS, exit=0, status=LOW_CONFIDENCE
- site3_custom/large/V3: exec=PASS, exit=0, status=LOW_CONFIDENCE
