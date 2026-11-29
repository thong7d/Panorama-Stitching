# CSC14120 — CUDA-Accelerated Panorama Image Stitching
## Course Project: Parallel Programming

**Group 19:** Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
Dao Quoc Tuan (23120392).

The Midterm milestone is complete. For the Final work, use the single
[execution guide in project_plan.md](project_plan.md#v2-execution-plan)
(including the V1 T4 audit, V2 optimization plan, named 3-member assignments,
stage input/output contracts and acceptance checklists). Both team members and
AI agents follow that single guide.

This repository implements and parallelizes an end-to-end **Panorama Image Stitching** pipeline using CUDA and modern C++17, comprising:
1. **Stage 1 (Preprocessing):** Luminance grayscale conversion ($Y = 0.299R + 0.587G + 0.114B$) and 5×5 Gaussian convolution ($\sigma = 1.0$).
2. **Stage 2 (Detection):** FAST-9 Corner Detector ($T=20$), 3×3 Non-Maximum Suppression (NMS), and deterministic Top-$K$ selection ($K=2000$) ordered by `(response DESC, linear_index ASC)`.
3. **Stage 3 (Description):** Oriented BRIEF / ORB 256-bit descriptor (8 words $\times$ 32-bit `uint32_t`), 256 OpenCV `bit_pattern_31_` test pairs, orientation angle via Intensity Centroid ($31\times 31$ patch), and border margin filtering ($R < 20$ px).
4. **Stage 4 (Matching):** Brute-force Hamming distance matching (hardware popcount) combined with Lowe's Ratio Test ($\text{dist}_1 < 0.75 \times \text{dist}_2$).
5. **Stage 5 (Transform Estimation):** RANSAC homography (2000 hypotheses), normalized DLT and deterministic refit, followed by geometric plausibility checks. Degenerate projective models fall back to a robust median translation estimated from displacement consensus; metrics record the selected model.
6. **Stage 6 (Warping & Blending):** Inverse perspective warping in Frame A coordinates, bilinear interpolation sampling, and symmetric distance-to-border feathering blending.

---

## 📁 Repository Directory Structure (Conforming to Project Plan v4)

```text
Prj/
├── src/
│   ├── common.h               # RAII move-only data structures (Image, GrayImage, Keypoint, Match, H, Diagnostics, Metrics)
│   ├── cuda_utils.cuh         # CHECK_CUDA macro (exit code 5) and GPU/CPU timer wrappers
│   ├── versions.h             # Pipeline dispatcher interface (V0 to V5)
│   ├── stb_image.h            # Header-only image loading library (stb)
│   ├── stb_image_write.h      # Header-only image writing library (stb)
│   ├── stb_impl.h / .cpp      # Image I/O helper implementations
│   ├── v0_sequential.h / .cpp # 6-stage single-thread C++ pipeline (Golden Reference Baseline)
│   └── main.cu                # CLI entrypoint, telemetry metrics exporter, Amdahl speedup analysis
├── scripts/
│   ├── preprocess_dataset.py  # Loader, EXIF orientation, configurable 16:9/overlap crop, multi-resolution export
│   ├── generate_synthetic_test.py # Synthetic scene generator with exact projective homography and grid points
│   ├── validate_metrics.py    # JSON metrics schema validator (Plan v4 Section 4.3)
│   ├── validate_homography.py # OpenCV reference + cross-resolution H checks
│   ├── build_midterm_notebook.py # Automated notebook generator using nbformat
│   ├── execute_notebook.py    # Pure-Python Run-All/output persistence fallback
│   └── package_midterm.py     # Midterm zip packaging script (Plan v4 Section B3)
├── tests/
│   ├── test_cpu.cpp           # C++ unit tests: ORB pattern, RAII contracts, Hamming popcount, Homography
│   └── test_scripts.py        # Python integration tests: manifest, synthetic ground truth, preprocessor
├── dataset/
│   ├── manifest.json          # Dataset manifest catalog (indoor, outdoor, custom, challenging, provided)
│   ├── synthetic/             # Synthetic images with ground_truth.json across 3 resolutions
│   ├── site1_indoor/          # Indoor kitchen/utility-room scene
│   ├── site2_outdoor/         # Urban rooftop/temple-roof scene
│   ├── site3_custom/          # Rooftop service corridor with repetitive mesh
│   ├── challenging/           # Close-range indoor kitchen/work-area scene
│   └── provided/              # Slot for instructor-provided dataset (external blocker)
├── notebooks/
│   └── Group19_Midterm.ipynb  # Executed Midterm notebook with saved outputs
├── output/                    # Destination directory for stitched panoramas and telemetry JSON files
├── Makefile                   # Automated build system: make cuda, make cpu, make test, make clean
├── requirements.txt           # Python dependency specifications
├── THIRD_PARTY_NOTICES.md     # Code/data attribution and algorithm references
└── project_plan.md            # Single authoritative project execution plan
```

---

## ⚙️ Compilation & Execution Guide

### 1. On Google Colab (NVIDIA Tesla T4 GPU — Recommended Standard)
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build CUDA binary with NVCC (sm_75 architecture for Turing T4)
make cuda

# 3. Execute test suites to verify V0 correctness
make test
python tests/test_scripts.py

# 4. Run V0 sequential baseline (1 warm-up + 5 timed runs) and export JSON metrics
./stitch dataset/synthetic/left_small.jpg \
         dataset/synthetic/right_small.jpg \
         output/synthetic_pano_small.jpg \
         --version 0 --runs 5 --metrics-json output/synthetic_metrics_small.json
```

### 2. On Local Machine (Host-only CPU — Linux / macOS / WSL)
```bash
make cpu
./stitch <left.jpg> <right.jpg> <output.jpg> --version 0 --runs 5
```

---

## 📐 Aspect Ratio Standardization (16:9) & Resolutions

1. **Small (720p):** $1280 \times 720$ (0.92 MP) — Rapid correctness verification and pipeline regression testing.
2. **Medium (1080p):** $1920 \times 1080$ (2.07 MP) — Standard resolution for primary benchmarks and speedup evaluation.
3. **Large (4K UHD):** $3840 \times 2160$ ($8,294,400\text{ pixels}$) — Stress testing compute throughput, memory scaling, and sorting capacity.

---

## 🌐 Dataset & Google Drive Storage

The complete raw image dataset (including raw camera JPEG files and high-resolution preprocessed images) is hosted on Google Drive:
- **Google Drive Dataset Folder:** [CSC14120 Panorama Dataset](https://drive.google.com/drive/folders/1vnD51fqHjY-HGqp365dTa1SX_0femIwG?usp=drive_link)
- **Included Content:** Raw captures for `site1_indoor`, `site2_outdoor`, `site3_custom`, `challenging`, and `synthetic` ground truth.

---

## 🐙 GitHub Repository Setup

To clone this repository and run locally:
```bash
git clone https://github.com/thong7d/Panorama-Stitching.git
cd Panorama-Stitching
pip install -r requirements.txt
make test
```

To push local code to a newly created GitHub remote:
```bash
git remote add origin https://github.com/thong7d/Panorama-Stitching.git
git branch -M main
git push -u origin main
```

---

## 📦 Midterm Submission Guide (Phase B Quality Gate)

- **Submission Timing:** Completed following **Phase B** (Stage B4: Midterm Submission Preparation).
- **Archive Format (`Group19_Midterm.zip`):**
  1. `Group19_Midterm.ipynb`: notebook with saved outputs from every code
     cell, per-stage Avg/Median/Min at all resolutions, finite Amdahl analysis,
     OpenCV homography cross-checks, and panorama gallery.
  2. `src/`: Clean C++/CUDA source files (`common.h`, `cuda_utils.cuh`, `versions.h`, `main.cu`, `stb_impl.*`, `v0_sequential.*`).
  3. `Makefile` and `README.md`.
  4. Google Drive link containing original raw images and preprocessed 16:9 images (placed in the first cell of the notebook).

To generate the submission archive automatically:
```bash
python scripts/package_midterm.py --group Group19
```

The notebook uses the exact `src/` tree from the submitted archive and never
updates source from a remote repository during execution. See
`THIRD_PARTY_NOTICES.md` for OpenCV/stb attribution and paper references.
