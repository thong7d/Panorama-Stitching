# Tóm tắt benchmark — session `v2p2-20261130-b-cv10`

> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.

- GPU: `Tesla T4, 580.82.07, 15360 MiB` | nvcc: `Build cuda_13.0.r13.0/compiler.36424714_0`
- Source SHA: `c54def2f438abbff7c088364eb9295e2d7019662` (dirty=False) | source_hash `59dcefee8f0aea0a…` | data_hash `2f4859787b3e4440…`
- Runs: 1 warm-up + 10 timed | timing_policy: binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); V0 còn cấp phát trong vòng đo (Mục 4.4)

## Correctness (chạy trước bảng speedup)

| Candidate | Kết luận | PASS | FAIL | NOT_RUN |
|---|---|---:|---:|---:|
| V1 vs V0 | **PASS** | 1 | 0 | 0 |
| V2 vs V0 | **PASS** | 1 | 0 | 0 |

## Bảng speedup chính — scene `site2_outdoor` (chọn trước theo Mục 20.5)

| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S5 avg | vs V0 | vs parent | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| medium | V0 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |
| medium | V1 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |
| medium | V2 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |

## Trung bình trên các case theo size (cách trình bày Mục 25.8)

| Size | Version | Số case | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S5 vs parent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium | V0 | 1 | 3.896 | 416.579 | 0.000 | 0.000 | 416.590 | 1.00× | N/A | N/A | N/A |
| medium | V1 | 1 | 2.263 | 4.697 | 3.717 | 3.343 | 11.980 | 34.77× | 34.77× | 88.69× | 1.72× |
| medium | V2 | 1 | 0.878 | 2.740 | 3.571 | 3.384 | 9.910 | 42.04× | 1.21× | 1.71× | 2.58× |

## Độ ổn định (CV)

Không cấu hình nào có CV đo được vượt 10%.

Ghi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run (độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.

## Cấu hình lỗi / low-confidence

Không có.
