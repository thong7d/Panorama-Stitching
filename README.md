# CSC14120 — Panorama Image Stitching on CPU and CUDA

**Course:** Parallel Programming (`CSC14120`, VNU-HCM University of Science)  
**Group 19:**
- Pham Minh Thong — `23120364` (Stage 1, Stage 5, `CudaWorkspace`, V2 & V3 optimizations, system integration)
- Nguyen Le Tan Tien — `23120369` (Stage 2, Stage 3, dataset preprocessing, CUDA unit tests, Nsight Compute & visual audits)
- Dao Quoc Tuan — `23120392` (Stage 4, Stage 6, benchmark & correctness verification tools, Compute Sanitizer / Nsight Systems profiling, report)

---

## 1. Overview

This project implements an end-to-end **Panorama Image Stitching** pipeline in C++17 and CUDA that takes two overlapping RGB images (`Image A` on the left as the reference frame and `Image B` on the right) and produces one aligned, blended panorama image.

To ensure fair accuracy and speedup comparisons, a single executable (`./stitch`) runs all four pipeline versions (`V0`, `V1`, `V2`, `V3`) on identical inputs using identical algorithmic stages and parameters:

| Version | CLI Flag | Parent | Description |
|---|:---:|:---:|---|
| **V0** | `--version 0` | `None` | Single-thread C++17 sequential baseline (`std::chrono::high_resolution_clock`), reference for correctness and speedup |
| **V1** | `--version 1` | `V0` | Basic CUDA implementation: all 6 stages run on GPU with a preallocated RAII `CudaWorkspace` |
| **V2** | `--version 2` | `V1` | **Optimization 1 (Stage 5):** Cooperative warp-per-hypothesis RANSAC (per-lane inlier counting + `__shfl_down_sync` warp reduction) and 256-thread block consensus refit |
| **V3** | `--version 3` | `V2` | **Optimization 2 (Stage 1):** `5x5` Gaussian blur with `20x20` shared-memory tiling (`16x16` block + `2`-pixel clamped halo), keeping `V2`'s Stage 5 optimization |

---

## 2. Six-stage pipeline and locked parameters

1. **Stage 1 — Preprocessing:** Luminance grayscale conversion (`Y = 0.299R + 0.587G + 0.114B`) followed by `5x5` Gaussian smoothing (`sigma = 1.0`, clamped borders).
2. **Stage 2 — Keypoint Detection:** FAST-9 corner detection (`FAST_THRESH = 20.0`, `BORDER_MARGIN = 20` px), strict `3x3` Non-Maximum Suppression (NMS), and deterministic Top-`K` selection (`DEFAULT_TOP_K = 2000`) sorted by `(response DESC, linear_index ASC)` via `cub::DeviceRadixSort` on GPU.
3. **Stage 3 — Feature Description:** 256-bit Oriented BRIEF / ORB descriptor (`8 x uint32_t` words) using intensity centroid orientation on a radius-15 circular patch and the 256-pair OpenCV `bit_pattern_31_` table in `__constant__` memory. Explicit IEEE-754 rounding (`__fmul_rn`, `__fadd_rn`) guarantees deterministic parity with CPU `V0`.
4. **Stage 4 — Feature Matching:** Brute-force 256-bit Hamming distance (`XOR` + hardware `__popc`) with strict Lowe's ratio test (`RATIO_THRESH = 0.75`) and order-preserving compaction.
5. **Stage 5 — Homography Estimation:** Deterministic RANSAC (`RANSAC_ITERS = 2000`, LCG `seed = 42`, `RANSAC_THRESH = 3.0` px) with Hartley-normalized 4-point `8x8` DLT, least-squares refit over the full consensus set, geometric plausibility validation (`<= 4x` dimension and `<= 16x` area of Image A, pole-free corners), and robust 2D median-translation fallback when projective consensus is insufficient.
6. **Stage 6 — Warping and Blending:** Inverse perspective mapping in Frame A coordinates (`p_B = H_A_to_B * p_A`), bilinear interpolation, and symmetric distance-to-border feathering blend.

---

## 3. Dataset

All image pairs are cropped to a **16:9** aspect ratio and exported at three standard resolutions:
- **Small:** `1280 x 720` (`0.92 MP`) — fast functional verification and unit testing.
- **Medium:** `1920 x 1080` (`2.07 MP`) — primary benchmark resolution.
- **Large:** `3840 x 2160` (`8.29 MP`, 4K UHD) — GPU scaling and memory-transfer evaluation.

Included benchmark scenes (`dataset/manifest.json`):
- `site1_indoor`: Indoor kitchen/utility room (`~38%` overlap).
- `site2_outdoor`: Urban rooftop terrace (`~33%` overlap, primary benchmark scene).
- `site3_custom`: Rooftop corridor with repetitive green safety mesh (`~49%` overlap; reproduces the `LOW_CONFIDENCE` / `translation_fallback` failure case at `large` 4K resolution).
- `challenging`: Close-range indoor scene with depth parallax and partial occlusion (`~39%` overlap).
- `synthetic`: Planar pair with exact analytical ground-truth homography (`dataset/synthetic/ground_truth.json`).
- **Google Drive Dataset Archive (Raw + Preprocessed Images):** https://drive.google.com/drive/folders/1vnD51fqHjY-HGqp365dTa1SX_0femIwG?usp=drive_link
- **Instructor-provided pair:** requirement waived, confirmed by the team representative on 2026-12-06. No provided result is counted as tested.
- **Site registration:** on 2026-12-06 the team representative confirmed the three standard sites are distinct and registered without overlap with other teams. This is an attributed confirmation, not an independent LMS audit.
- **Submission download folder (not the dataset):** https://drive.google.com/drive/folders/14DlB_Sv3S642Lmz9PDbKOQ54Ytft5J2B?usp=sharing — this is the link recorded in `19.txt` because the complete package is large. Its role was confirmed by the team representative on 2026-12-06.

---

## 4. Hardware and software requirements

### Hardware requirements
- **Recommended GPU (benchmark standard):** NVIDIA Tesla T4 (`16 GB` GDDR6 VRAM, Turing architecture `sm_75`, Google Colab GPU runtime) or any CUDA-capable NVIDIA GPU with Compute Capability `>= 7.5` and at least `4 GB` free VRAM (for 4K preallocated workspace).
- **CPU-only mode (`V0`):** Any modern x86-64 or ARM64 host with `>= 4 GB` RAM.

### Software dependencies
- **CUDA Toolkit:** `>= 12.0` (`nvcc`, `cudart`, `cub`, plus optional `compute-sanitizer`, `nsys`, `ncu`; verified on Colab CUDA `12.x / 13.0`, driver `580.82.07`).
- **C++ Compiler:** `g++` or `clang++` with **C++17** support (`GCC >= 11` recommended).
- **Image I/O Libraries:** Vendored single-header `src/stb_image.h` and `src/stb_image_write.h` (no external C++ libraries required).
- **Python (`>= 3.10`):** Used for dataset preprocessing, correctness validation, benchmark orchestration, and the Colab report notebook (`requirements.txt`: `numpy`, `pillow`, `pillow-heif`, `opencv-python-headless`, `matplotlib`, `nbformat`).

---

## 5. Setup and compilation instructions

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Build targets (`Makefile`)
```bash
# Build full CPU + CUDA binary (./stitch) for NVIDIA Tesla T4 (sm_75)
make cuda

# Build CUDA unit and stage verification suite (./test_cuda)
make test_cuda

# Build CPU-only binary (./stitch supporting --version 0) when NVCC is unavailable
make cpu

# Build and run CPU unit tests (./test_cpu)
make test

# Remove compiled binaries and object files
make clean
```
*Note: To compile for a different GPU architecture, override `NVCC_FLAGS`, e.g. `make cuda NVCC_FLAGS="-O3 -arch=sm_86 -std=c++17"`.*

---

## 6. Execution instructions and example commands

### Command-line interface
```bash
./stitch <left_image> <right_image> <output_image> --version <0|1|2|3> [--runs N] [--metrics-json <path>]
```
- `<left_image>`, `<right_image>`: Input RGB JPEG/PNG images (`Image B` is warped into `Image A`'s frame).
- `<output_image>`: Output panorama path (`.png` for lossless RGBA with validity mask, or `.jpg`).
- `--version <0|1|2|3>`: Selects `V0` (sequential CPU), `V1` (basic CUDA), `V2` (Stage 5 warp/block optimization), or `V3` (Stage 1 shared-memory tiling + Stage 5 optimization).
- `--runs N`: Number of timed runs after `1` untimed warm-up run (default: `5`). Disk load/save is excluded from timing.
- `--metrics-json <path>`: Optional path to export structured JSON timing and diagnostic metrics.

### Example single-pair runs
```bash
# V0 Sequential C++ baseline (1 warm-up + 5 timed runs)
./stitch dataset/site2_outdoor/left_medium.jpg \
         dataset/site2_outdoor/right_medium.jpg \
         output/site2_v0.png --version 0 --runs 5 --metrics-json output/site2_v0.json

# V1 Basic CUDA
./stitch dataset/site2_outdoor/left_medium.jpg \
         dataset/site2_outdoor/right_medium.jpg \
         output/site2_v1.png --version 1 --runs 5 --metrics-json output/site2_v1.json

# V2 Optimized Stage 5 (Warp/Block-Parallel RANSAC & Refit)
./stitch dataset/site2_outdoor/left_large.jpg \
         dataset/site2_outdoor/right_large.jpg \
         output/site2_v2_4k.png --version 2 --runs 5 --metrics-json output/site2_v2_4k.json

# V3 Optimized Stage 1 (20x20 Shared-Memory Gaussian Blur) + V2 Stage 5
./stitch dataset/site2_outdoor/left_large.jpg \
         dataset/site2_outdoor/right_large.jpg \
         output/site2_v3_4k.png --version 3 --runs 5 --metrics-json output/site2_v3_4k.json
```

### Automated verification and full single-session benchmark
```bash
# Run C++, Python, and CUDA test suites
make test
python3 tests/test_scripts.py
python3 tests/test_v2_review.py
./test_cuda

# Run clean 60-configuration benchmark (V0..V3 x 5 scenes x 3 sizes x 5 timed runs) + correctness checks
python3 scripts/benchmark_final.py --versions 0 1 2 3 --runs 5 \
        --session-id final-bench --parent-reports
```

### Running the report notebook on Google Colab
1. Open `notebooks/Group19_Final.ipynb` in Google Colab.
2. Select `Runtime -> Change runtime type -> T4 GPU`.
3. Click `Runtime -> Run all`. The default `REPORT_ONLY = True` restores the SHA-256-checked report bundle embedded in the notebook, reads genuine saved T4 measurements, and renders tables, charts, gallery previews and the final preflight. It does **not** compile, run tests, or benchmark again. The source download is pinned to a commit; it does not silently fetch the latest code.
4. Saved report measurements are from **`colab-final-session` (2026-12-02)**, not the current viewer's runtime. JPEG previews are for display only; correctness reports were originally computed from lossless PNGs.
5. For a deliberate new measurement only: set `REPORT_ONLY = False`, choose a **new, unused `SESSION_ID`**, and use a CUDA-enabled `stitch` binary built from the submitted source (`make cuda`). This optional workflow is separate from report Run All; test suites remain explicit commands above.

#### Fresh-Colab verification — PASS (2026-12-09)

The deferred check is now complete: the whole notebook file (including its metadata bundle) was uploaded and all **12 report code cells** executed without errors on a fresh **Tesla T4** Colab runtime. The pre-run probe confirmed no existing project folder or `ROOT` variable; source downloaded automatically from the pinned commit, the embedded bundle hash matched, all charts/gallery rendered, and final preflight passed. No tests, compilation or new benchmark ran. Evidence: `evidence/reviews/final_colab_20261209.json`. Saved timings remain measurements from 2026-12-02, not new timings from the replay environment. The following checklist is retained for future reproduction.

1. Upload the **whole `Group19_Final.ipynb` file**, not copied code cells: the measured report bundle is in notebook metadata.
2. Use a new Colab GPU runtime with no project folder from a previous run. Do not reset a runtime belonging to another task. Keep `REPORT_ONLY = True` and `SESSION_ID = "colab-final-session"`.
3. Choose **Runtime → Run all**. If the automatic pinned-source download is unavailable, note the failure: the specification only permits manual dataset upload, so manual source upload is a recovery path, not a successful clean-environment check.
4. Expect saved tables for 60 configurations, 4 charts, 5 gallery pairs, the failure-case image and `PREFLIGHT STATUS: PASS`, with no error outputs. The log must state that tests, compilation and fresh benchmarks are skipped.
5. Confirm the notebook restores its embedded bundle without pre-existing `output/final/` files. Record the date, GPU, source/data hashes and any dependency/download messages.
6. Download the executed notebook, replace the repository copy, regenerate the archival PDF and rebuild the submission package. Never claim a new GPU measurement: this is a **report replay**.

The presentation video link is included below and in the notebook (team information and Section 10.4). The local recording is 28 min 53 s; see `evidence/reviews/final_submission_20261215.json` for the remaining submission review findings. Confirm YouTube **Unlisted** visibility before submission.

#### Rebuilding archival artifacts and the package

After any report change, export saved outputs without executing cells:

```bash
uv run --python 3.13 --with nbconvert --with nbformat python scripts/export_submission_pdf.py
python scripts/package_submission.py
```

The PDF exporter needs Chrome/Chromium (`--chrome <executable>` or `CHROME_BIN` on non-Windows systems). The packager rebuilds `19/` and `19.zip`, verifies member hashes/ZIP integrity, excludes Python caches, and preserves the previous package under `output/submission_review/backup-*/`. It does not upload to Drive. Upload the new ZIP to the submission folder manually; `19.txt` is its Moodle/download pointer, not the dataset link.

Bulk photos are intentionally not duplicated in the source ZIP. Download raw/preprocessed images from the **dataset** Drive folder above and extract them under `dataset/<scene>/left_<size>.jpg` and `right_<size>.jpg`. The package includes the dataset manifest and synthetic ground-truth JSON; code requiring photos must not be run against an empty dataset folder.

---

## 7. Expected outputs and reference performance

### Expected CLI output
Each invocation prints:
1. Active device name (e.g. `Tesla T4` or `Host CPU`), selected version, image dimensions, and output paths.
2. Per-run `[RAW_RUN]` JSON telemetry lines.
3. Summary timing table (`Avg`, `Median`, `Min` in milliseconds after `1` warm-up run) covering **Stage 1..6**, **Total stage/kernel time**, **Host-to-Device (`H2D`)**, **Internal control**, **Device-to-Host (`D2H`)**, and **End-to-End time**.
4. Alignment diagnostics (`Keypoints A/B`, `Matches`, `Inliers`, `Status` in `{SUCCESS, LOW_CONFIDENCE, FAILURE}`, and normalized `3x3` `H_A_to_B`).
5. Saved stitched panorama image (`.png` / `.jpg`) and optional `--metrics-json` file.

**Process exit codes:** `0` = success (`SUCCESS` or `LOW_CONFIDENCE`), `2` = invalid CLI argument / input path, `3` = pipeline alignment failure (`inliers < 4` or invalid canvas), `4` = output write error, `5` = CUDA runtime error.

### Historical reference performance (Tesla T4, mean over 5 scenes)
Source: **`evidence/optimizations/v3p3-20261201T073733Z` (2026-12-01)**. This is one historical session; the notebook's saved tables use **`colab-final-session` (2026-12-02)**. Do not mix timings from these two sessions in one speedup calculation. Differences between their measured timings are retained rather than edited to agree.
Measured in a single continuous GPU session (`1` warm-up + `5` timed runs per configuration; across all `15` image-pair test cases, `V1`, `V2`, and `V3` reproduce the `V0` CPU alignment and pixel output within tolerance: `grid_rmse = 0.000000 px`, `SSIM >= 0.999959`, `coverage IoU = 1.000000`):

| Resolution | Version | Stage 1 (ms) | Stage 5 (ms) | Kernel Total (ms) | H2D + D2H (ms) | End-to-End Avg (ms) | E2E Speedup vs V0 | E2E Speedup vs Prev |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Small (`1280x720`)** | V0 | 43.749 | 3.361 | 217.406 | 0.000 | 217.415 | 1.00x | N/A |
|  | V1 | 0.295 | 2.622 | 4.692 | 3.141 | 8.062 | 26.97x | 26.97x |
|  | V2 | 0.277 | 1.288 | 3.210 | 3.222 | 6.665 | 32.62x | 1.21x |
|  | V3 | 0.292 | 1.289 | 3.219 | 3.146 | 6.587 | 33.01x | 1.01x |
| **Medium (`1920x1080`)** | V0 | 96.081 | 4.241 | 381.012 | 0.000 | 381.025 | 1.00x | N/A |
|  | V1 | 0.598 | 3.090 | 5.929 | 7.455 | 13.696 | 27.82x | 27.82x |
|  | V2 | 0.526 | 1.118 | 3.623 | 7.273 | 11.157 | 34.15x | 1.23x |
|  | V3 | 0.599 | 1.260 | 4.016 | 6.888 | 11.120 | 34.27x | 1.00x |
| **Large (`3840x2160`)** | V0 | 412.561 | 3.860 | 1265.942 | 0.000 | 1268.295 | 1.00x | N/A |
|  | V1 | 2.371 | 2.504 | 9.400 | 27.834 | 37.489 | 33.83x | 33.83x |
|  | V2 | 2.356 | 1.269 | 8.141 | 28.105 | 36.581 | 34.67x | 1.02x |
|  | V3 | 2.369 | 1.200 | 7.857 | 27.862 | 35.973 | 35.26x | 1.02x |

*Key Takeaways:* `V2` speeds up Stage 5 by `2.04x / 2.76x / 1.97x` at Small / Medium / Large in the cited historical session; at 4K, `H2D + D2H` PCIe transfers represent `~77%` of E2E latency. In `V3`, `20x20` shared-memory tiling cuts global memory load requests by `93.5%` (`ncu`), but Stage 1 runtime remains neutral/slightly slower (`~0.88x–0.99x`) because `V2` already achieves a `90.3%` L1/TEX hit rate on Turing T4 while `s_tile[20][20]` introduces 2-way shared bank conflicts (`MIO Throttle`). Full hardware counter analysis is presented in `notebooks/Group19_Final.ipynb` and `evidence/optimizations/v3_five_part_note.md`.

---

## 8. Repository structure

```text
.
├── src/
│   ├── common.h                     # RAII Image/GrayImage, Keypoint, Descriptor, Match, Homography, telemetry
│   ├── cuda_utils.cuh               # CHECK_CUDA macro, cudaEvent GpuTimer, high_resolution_clock CpuTimer
│   ├── versions.h                   # Version dispatcher declarations (V0..V3)
│   ├── stb_image.h / stb_image_write.h / stb_impl.*  # Image decoding and encoding (outside timed scope)
│   ├── v0_sequential.h / .cpp       # V0 single-thread C++17 reference pipeline
│   ├── cuda_pipeline.cuh / .cu      # Preallocated CudaWorkspace RAII & V1/V2/V3 GPU orchestrator
│   ├── cuda_stage1_preprocess.cu    # Stage 1 GPU: RGB-to-Gray + Gaussian 5x5 (V1/V2 global, V3 shared 20x20)
│   ├── cuda_stage2_fast_nms_topk.cu # Stage 2 GPU: FAST-9 + 3x3 NMS + CUB radix-sorted deterministic Top-K
│   ├── cuda_stage3_orb.cu           # Stage 3 GPU: Orientation centroid + 256-bit ORB descriptor
│   ├── cuda_stage4_matching.cu      # Stage 4 GPU: 256-bit __popc Hamming matching + Lowe's ratio test
│   ├── cuda_stage5_ransac.cu        # Stage 5 GPU: V1 basic & V2 warp/block-parallel RANSAC + consensus refit
│   ├── cuda_stage6_warp.cu          # Stage 6 GPU: Inverse perspective bilinear warp + feathering blend
│   └── main.cu                      # CLI entrypoint, timing summary printer, JSON metrics exporter
├── scripts/
│   ├── preprocess_dataset.py        # Raw photo EXIF handling, 16:9 crop, and Small/Medium/Large export
│   ├── generate_synthetic_test.py   # Synthetic benchmark pair & exact ground-truth homography generator
│   ├── orb_pattern_data.py          # OpenCV bit_pattern_31_ coordinate pairs for Python verification
│   ├── validate_metrics.py          # JSON schema, canvas bounds, and parent_version chain validator
│   ├── validate_homography.py       # Cross-resolution and OpenCV homography geometry validator
│   ├── validate_cpu_gpu.py          # Lossless CPU vs GPU validator (GT RMSE, grid RMSE, SSIM, IoU)
│   ├── benchmark_final.py           # Single-session clean benchmark harness (V0..V3 x scenes x sizes)
│   └── run_v3_p3.py                 # Automated Colab T4 build, benchmark, Compute Sanitizer & nsys runner
├── tests/
│   ├── test_cpu.cpp                 # C++ unit tests (ORB pattern, RAII, Hamming popcount, DLT, fallback)
│   ├── test_cuda.cu                 # End-to-end CUDA test suites (Test 1..13 across V1, V2, V3)
│   ├── test_stage1_cuda.cuh         # Isolated Stage 1 V3 boundary/odd-size/determinism CUDA tests
│   ├── test_stage2_cuda.cuh         # Isolated Stage 2 FAST/NMS/Top-K CUDA tests
│   ├── test_scripts.py              # Python integration tests (dataset, schema, negative CLI, harness, notebook)
│   └── test_v2_review.py            # Fail-closed validator and telemetry regression tests
├── dataset/                         # 16:9 multi-resolution image pairs, manifest.json, synthetic ground truth
├── notebooks/
│   └── Group19_Final.ipynb          # Colab-executable final report notebook covering V0, V1, V2, and V3
├── presentation/                    # 25-minute and 10-minute PowerPoint slide decks, diagrams, and speaker scripts
├── evidence/                        # Recorded Tesla T4 benchmark logs, nsys/ncu profiles, optimization analyses, and visual audits
├── Makefile                         # Build rules for CUDA (sm_75) and CPU host targets
├── requirements.txt                 # Python dependencies
├── version_manifest.json            # Official locked version lineage (V0 -> V1 -> V2 -> V3)
└── THIRD_PARTY_NOTICES.md           # Third-party code licenses and academic references
```

---

## 9. Presentation video and academic integrity

- **Presentation video (YouTube; required visibility: Unlisted):** [Group 19 — Panorama Image Stitching](https://youtu.be/yTiO0v1ty0U). The local `demo.mp4` recording is 28 min 53 s. Submit the link, not the MP4, to Moodle; the owner must confirm Unlisted visibility.
- **Third-party code & citations:** Documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (`OpenCV bit_pattern_31_` under BSD-3-Clause and `stb_image` / `stb_image_write` under Public Domain / MIT).
- **AI tool usage declaration:** Documented in `notebooks/Group19_Final.ipynb` (Section 10.3). All submitted source code, CUDA kernels, and measured results originate from this repository and are verified by all team members.
