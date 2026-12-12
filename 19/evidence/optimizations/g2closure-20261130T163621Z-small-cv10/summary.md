# Tóm tắt benchmark — session `g2closure-20261130T163621Z-small-cv10`

> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.

- GPU: `Tesla T4, 580.82.07, 15360 MiB` | nvcc: `Build cuda_13.0.r13.0/compiler.36424714_0`
- Source SHA: `51e3625c6e33ba60b6515c28255b91ba181cec7c` (dirty=True) | source_hash `24ec951ac349217f…` | data_hash `0783e7486ab9b8fd…`
- Runs: 1 warm-up + 10 timed | timing_policy: binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); V0 còn cấp phát trong vòng đo (Mục 4.4)

## Correctness (chạy trước bảng speedup)

| Candidate | Kết luận | PASS | FAIL | NOT_RUN |
|---|---|---:|---:|---:|
| V1 vs V0 | **PASS** | 1 | 0 | 0 |
| V2 vs V0 | **PASS** | 1 | 0 | 0 |

## Bảng speedup chính — scene `site2_outdoor` (chọn trước theo Mục 20.5)

| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S5 avg | vs V0 | vs parent | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| small | V0 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |
| small | V1 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |
| small | V2 | N/A | N/A | N/A | N/A | N/A | N/A | NOT_RUN |

## Trung bình trên các case theo size (cách trình bày Mục 25.8)

| Size | Version | Số case | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S5 vs parent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | V0 | 1 | 2.789 | 159.333 | 0.000 | 0.000 | 159.343 | 1.00× | N/A | N/A | N/A |
| small | V1 | 1 | 2.336 | 3.999 | 1.621 | 1.537 | 7.380 | 21.59× | 21.59× | 39.84× | 1.19× |
| small | V2 | 1 | 1.149 | 2.676 | 1.607 | 1.553 | 6.058 | 26.30× | 1.22× | 1.49× | 2.03× |

## Độ ổn định (CV)

Không cấu hình nào có CV đo được vượt 10%.

Ghi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run (độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.

## Cấu hình lỗi / low-confidence

Không có.
