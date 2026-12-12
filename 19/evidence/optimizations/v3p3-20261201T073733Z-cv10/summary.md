# Tóm tắt benchmark — session `v3p3-20261201T073733Z-cv10`

> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.

- GPU: `Tesla T4, 580.82.07, 15360 MiB` | nvcc: `Build cuda_13.0.r13.0/compiler.36424714_0`
- Source SHA: `e9cc8069cf599affbde0061b5ec033b2ce965012` (dirty=False) | source_hash `a46d1115258cd8e6…` | data_hash `746ac7697cd8f903…`
- Runs: 1 warm-up + 10 timed | timing_policy: binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); V0 còn cấp phát trong vòng đo (Mục 4.4)

## Correctness (chạy trước bảng speedup)

| Candidate | Kết luận | PASS | FAIL | NOT_RUN |
|---|---|---:|---:|---:|
| V1 vs V0 | **PASS** | 1 | 0 | 0 |
| V2 vs V0 | **PASS** | 1 | 0 | 0 |
| V3 vs V0 | **PASS** | 1 | 0 | 0 |
| V2 vs V1 (trực tiếp parent) | **PASS** | 1 | 0 | 0 |
| V3 vs V2 (trực tiếp parent) | **PASS** | 1 | 0 | 0 |

## Bảng speedup chính — scene `site2_outdoor` (chọn trước theo Mục 20.5)

| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S1 avg | S5 avg | vs V0 | vs parent | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| medium | V0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |
| medium | V1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |
| medium | V2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |
| medium | V3 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |

## Trung bình trên các case theo size (cách trình bày Mục 25.8)

| Size | Version | Số case | S1 (ms) | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S1 vs parent | S5 vs parent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium | V0 | 1 | 87.842 | 3.362 | 342.346 | 0.000 | 0.000 | 342.357 | 1.00× | N/A | N/A | N/A | N/A |
| medium | V1 | 1 | 0.560 | 2.880 | 5.463 | 3.409 | 3.209 | 12.286 | 27.87× | 27.87× | 62.67× | 156.86× | 1.17× |
| medium | V2 | 1 | 0.531 | 1.252 | 3.692 | 3.512 | 3.340 | 10.788 | 31.73× | 1.14× | 1.48× | 1.05× | 2.30× |
| medium | V3 | 1 | 0.505 | 1.076 | 3.244 | 3.568 | 3.463 | 10.647 | 32.16× | 1.01× | 1.14× | 1.05× | 1.16× |

## Độ ổn định (CV)

Không cấu hình nào có CV đo được vượt 10%.

Ghi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run (độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.

## Cấu hình lỗi / low-confidence

Không có.
