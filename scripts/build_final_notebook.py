#!/usr/bin/env python3
"""
============================================================================
CSC14120 - Parallel Programming
Project: Panorama Image Stitching
Script: Sinh khung notebook Final (task V2-R2/F0, project_plan.md Mục 10 E1–E2,
        20.5, 23.1, 25.4)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
         Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392); reviewer: Thông (integration), Tiến (fresh-run)
Cập nhật V3-R3 (Mục 26.3): bảng thành viên V0..V3, build qua scripts/run_v3_p3.py
  (thêm tests/test_v2_review.py + kiểm 0 [SKIP]), benchmark có --parent-reports
  (correctness/V<n>_vs_<parent>.json), in speedup stage mục tiêu của từng version.
External sources: nbformat và matplotlib documentation; bảng màu categorical
  lấy từ bộ palette mặc định đã kiểm định CVD/độ tương phản (ghi chú trong cell
  biểu đồ). Không sao chép mã nguồn bên ngoài.

Mô tả:
  - Sinh notebooks/Group19_Final.ipynb bằng nbformat (KHÔNG ghi đè Midterm).
  - Thứ tự cell theo Mục 23.1: team → setup source bất biến (verify SHA-256)
    → dataset → environment/timing policy → build/test → benchmark → correctness
    → V0/V1 → mỗi optimized version đủ 5 phần → so sánh/biểu đồ → gallery →
    kết luận/references/AI usage → preflight.
  - Mọi bảng/biểu đồ/số liệu được tính trong cell từ artifact của
    scripts/benchmark_final.py; markdown không chứa số đo điền tay.
  - Danh sách version lấy từ version_manifest.json: V3 tự xuất hiện khi
    manifest khóa optimization cho V3.
  - Đây là KHUNG: các ô văn xuôi đánh dấu "TODO(F0)" phải được nhóm viết
    trước G5; preflight cell sẽ FAIL nếu còn TODO hoặc thiếu artifact.

Ví dụ:
  python scripts/build_final_notebook.py --session-id final-20261205-a \
      --source-url https://github.com/<org>/<repo>/archive/<sha>.zip \
      --source-sha256 <sha256 của file zip>
============================================================================
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import nbformat as nbf

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

DEFAULT_OUTPUT = WORKSPACE_ROOT / "notebooks" / "Group19_Final.ipynb"
PROTECTED_NAMES = {"Group19_Midterm.ipynb"}
TODO_MARK = "TODO(F0)"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(text.strip("\n"))


def locked_versions(manifest_path: Path):
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [v for v in data["versions"] if v.get("optimization")]


# ---------------------------------------------------------------------------
# Nội dung cell
# ---------------------------------------------------------------------------
TEAM_MD = r"""
# CSC14120 — LẬP TRÌNH SONG SONG: BÁO CÁO CUỐI KỲ (FINAL REPORT)
## Đồ án: Ghép ảnh Panorama tăng tốc bằng CUDA — Nhóm 19

> Mọi số liệu trong notebook được sinh bởi các cell code bên dưới trong **một** phiên Colab Tesla T4
> (`scripts/benchmark_final.py`). Markdown không chứa số đo điền tay (project_plan.md Mục 1.2.6).

### 1. Thành viên và đóng góp theo stage/version

| Thành viên | MSSV | Stage (V0/V1) | Version tối ưu | Harness / báo cáo |
|---|:---:|---|---|---|
| Phạm Minh Thông (nhóm trưởng) | 23120364 | S1, S5, workspace/dispatcher | V2 (Stage 5), V3 (Stage 1) | Tích hợp, release |
| Nguyễn Lê Tấn Tiến | 23120369 | S2, S3, dataset | Verification V2 (S2 suite), V3 (S1 suite, `ncu`) | Verification, gallery |
| Đào Quốc Tuấn | 23120392 | S4, S6 | Benchmark/profiling V2, V3 | Benchmark/validator, notebook, package |

### Pipeline sáu stage

TODO(F0): sơ đồ data-flow sáu stage (Host RGB → H2D → S1 gray/blur → S2 FAST/NMS/Top-K → S3 ORB →
S4 Hamming matching → S5 RANSAC H_A_to_B → control copy → S6 warp/feather → D2H) và mô tả bằng lời của nhóm.
"""

CONFIG_TEMPLATE = r"""
# 0. Cấu hình bất biến của notebook (sinh bởi scripts/build_final_notebook.py — không sửa tay)
SESSION_ID = {session_id!r}
SOURCE_ARCHIVE_URL = {source_url!r}          # snapshot repo theo commit (Mục 23.1), None = dùng source đi kèm/upload
SOURCE_ARCHIVE_SHA256 = {source_sha256!r}    # SHA-256 của file zip snapshot
EXPECTED_SOURCE_HASH = {source_hash!r}       # sha256_tree(src/ + Makefile) lúc build notebook
VERSIONS = {versions!r}                      # từ version_manifest.json (chỉ version đã khóa optimization)
CASES = {cases!r}
SIZES = {sizes!r}
RUNS = {runs!r}
PRIMARY_SCENE = {primary!r}                  # scene bảng speedup chính, chọn trước theo Mục 20.5
"""

SETUP_SOURCE = r"""
# 2.1 Lấy mã nguồn bất biến: (1) source đi kèm notebook → (2) tải snapshot theo commit + verify SHA-256
#     → (3) upload zip thủ công. Không lấy nhánh main mới nhất (Mục 23.1).
import hashlib, io, os, sys, urllib.request, zipfile
from pathlib import Path

def _has_source(root: Path) -> bool:
    return (root / "src").is_dir() and (root / "scripts" / "benchmark_final.py").is_file() and (root / "Makefile").is_file()

def _safe_extract(archive: zipfile.ZipFile, dest: Path) -> None:
    dest = dest.resolve()
    for member in archive.namelist():
        target = (dest / member).resolve()
        if dest not in target.parents and target != dest:
            raise RuntimeError(f"Đường dẫn nguy hiểm trong zip (path traversal): {member}")
    archive.extractall(dest)

def _find_root(base: Path):
    for cand in [base, *sorted(p for p in base.rglob("*") if p.is_dir())]:
        if _has_source(cand):
            return cand
    return None

_here = Path.cwd()
ROOT = next((c for c in [_here, _here.parent, *sorted(d for d in _here.iterdir() if d.is_dir())] if _has_source(c)), None)
if ROOT is None and SOURCE_ARCHIVE_URL:
    print(f"[NGUỒN] Tải snapshot: {SOURCE_ARCHIVE_URL}")
    blob = urllib.request.urlopen(SOURCE_ARCHIVE_URL, timeout=120).read()
    digest = hashlib.sha256(blob).hexdigest()
    assert SOURCE_ARCHIVE_SHA256 is None or digest == SOURCE_ARCHIVE_SHA256, \
        f"SHA-256 snapshot không khớp: {digest} != {SOURCE_ARCHIVE_SHA256}"
    dest = Path("/content/group19_final_src")
    dest.mkdir(parents=True, exist_ok=True)
    _safe_extract(zipfile.ZipFile(io.BytesIO(blob)), dest)
    ROOT = _find_root(dest)
if ROOT is None:
    from google.colab import files  # chỉ chạy trên Colab khi không có source đi kèm
    print("[NGUỒN] Chưa có source: hãy tải lên file zip mã nguồn của nhóm.")
    uploaded = files.upload()
    zips = [n for n in uploaded if n.lower().endswith(".zip")]
    assert zips, "Không có file .zip nào được tải lên"
    dest = Path("/content/group19_final_src")
    dest.mkdir(parents=True, exist_ok=True)
    _safe_extract(zipfile.ZipFile(zips[0]), dest)
    ROOT = _find_root(dest)
assert ROOT is not None, "Không tìm thấy cây mã nguồn (src/, scripts/, Makefile)"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from scripts.benchmark_final import sha256_tree, source_files
SOURCE_HASH = sha256_tree(source_files())
print(f"[NGUỒN] Thư mục làm việc: {ROOT}")
print(f"[NGUỒN] source_hash = {SOURCE_HASH}")
if EXPECTED_SOURCE_HASH:
    assert SOURCE_HASH == EXPECTED_SOURCE_HASH, "source_hash khác bản đã dùng khi build notebook"
    print("[NGUỒN] Khớp source_hash đã khóa khi build notebook.")
"""

SETUP_DATASET = r"""
# 3.1 Dataset: kiểm manifest + đủ ảnh cho mọi case/size; thiếu thì cho phép upload zip dataset (không bắt mount Drive)
import json, zipfile
from pathlib import Path
from scripts.benchmark_final import sha256_tree

def _missing_inputs():
    return [p for c in CASES for s in SIZES for p in (Path("dataset") / c / f"left_{s}.jpg", Path("dataset") / c / f"right_{s}.jpg")
            if not p.is_file()]

manifest = json.loads(Path("dataset/manifest.json").read_text(encoding="utf-8"))
print("Drive dataset:", manifest.get("drive_url"))
if _missing_inputs():
    from google.colab import files
    print(f"[DATASET] Thiếu {len(_missing_inputs())} ảnh; hãy tải lên zip chứa thư mục dataset/.")
    for name in files.upload():
        if name.lower().endswith(".zip"):
            _safe_extract(zipfile.ZipFile(name), Path("."))
missing = _missing_inputs()
assert not missing, f"Vẫn thiếu ảnh: {missing[:5]}"
assert Path("dataset/synthetic/ground_truth.json").is_file(), "Thiếu synthetic ground truth"
inputs = [Path("dataset") / c / f"{side}_{s}.jpg" for c in CASES for s in SIZES for side in ("left", "right")]
DATA_HASH = sha256_tree([p.resolve() for p in inputs])
print(f"[DATASET] {len(inputs)} ảnh đủ cho {len(CASES)} case × {len(SIZES)} size | data_hash = {DATA_HASH}")
for pair in manifest["pairs"]:
    print(f"  - {pair['id']:14s} {pair.get('kind', ''):12s} {pair.get('status', 'ready')}")
"""

ENV_CELL = r"""
# 4.1 Môi trường thực thi và chính sách đo (in thật từ runtime)
import subprocess
from scripts.benchmark_final import TIMING_POLICY, gpu_info, makefile_flags
env = gpu_info()
for k, v in env.items():
    print(f"{k:14s}: {v}")
for k, v in makefile_flags().items():
    print(f"{k:14s}: {v}")
print("timing_policy :", TIMING_POLICY)
print("Versions      :", ", ".join(f"{v['id']} (parent {v['parent']}): {v['optimization']}" for v in VERSION_ENTRIES))
assert env["nvidia_smi"], "Không thấy GPU: chọn Runtime → Change runtime type → T4 GPU"
"""

BUILD_CELL = r"""
# 5.1 Build + test từ cùng src/ (0 compiler warning; test_cuda không [SKIP]); log ở evidence/profiles/<SESSION_ID>/build/
import json, subprocess, sys
r = subprocess.run([sys.executable, "scripts/run_v3_p3.py", "--phase", "build", "--session-id", SESSION_ID],
                   capture_output=True, text=True)
print(r.stdout[-6000:])
summary = json.loads(Path(f"evidence/profiles/{SESSION_ID}/p3_summary.json").read_text(encoding="utf-8"))
build = summary["phases"]["build"]
for step in build["steps"]:
    print(f"  {step['label']:18s} {step['verdict']}")
assert build["status"] == "PASS", "Build/test chưa PASS — dừng trước benchmark"
"""

BENCH_CELL = r"""
# 5.2 Benchmark sạch V0..Vn × cases × sizes trong cùng phiên (không profiler). Chạy lại cell sẽ dùng lại kết quả đã có.
import subprocess, sys
SESSION_DIR = Path("output/final") / SESSION_ID
if (SESSION_DIR / "aggregate.json").is_file():
    print(f"[BENCH] Dùng lại kết quả đã có của session {SESSION_ID}")
else:
    cmd = [sys.executable, "scripts/benchmark_final.py", "--versions", *map(str, VERSIONS), "--cases", *CASES,
           "--sizes", *SIZES, "--runs", str(RUNS), "--session-id", SESSION_ID, "--parent-reports"]
    print("$", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="")
    assert proc.wait() == 0, "benchmark_final.py báo FAIL (xem summary.md / correctness/)"
AGG = json.loads((SESSION_DIR / "aggregate.json").read_text(encoding="utf-8"))
SESSION = json.loads((SESSION_DIR / "session.json").read_text(encoding="utf-8"))
ROWS = AGG["rows"]
assert SESSION["source_hash"] == SOURCE_HASH and SESSION["data_hash"] == DATA_HASH, \
    "Kết quả benchmark không thuộc source/dataset hiện tại"
print(f"[BENCH] overall={AGG['overall']} | GPU {SESSION['environment']['nvidia_smi']} | {len(ROWS)} cấu hình")
"""

HELPERS_CELL = r"""
# 5.3 Hàm tiện ích đọc kết quả (dùng chung cho các bảng/biểu đồ bên dưới)
STAGES = [("stage1_preprocess", "S1 Gray+Blur"), ("stage2_fast_nms_topk", "S2 FAST+NMS+TopK"),
          ("stage3_orb_descriptor", "S3 ORB"), ("stage4_matching", "S4 Matching"),
          ("stage5_ransac", "S5 RANSAC"), ("stage6_warping_blending", "S6 Warp+Blend")]
MEANS = AGG["by_size_mean_over_cases"]

def row(case, size, version):
    return next((r for r in ROWS if r["case"] == case and r["size"] == size and r["version"] == version), None)

def fmt(x, spec=".3f"):
    return "N/A" if x is None else format(x, spec)

def fx(x):
    return "N/A" if x is None else f"{x:.2f}×"

def print_table(header, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)]
    line = " | ".join(str(h).ljust(w) for h, w in zip(header, widths))
    print(line); print("-" * len(line))
    for r in rows:
        print(" | ".join(str(c).ljust(w) for c, w in zip(r, widths)))

def stage_shares(version, size):
    e = MEANS[size][version]
    total = e.get("kernel_total_avg_mean")
    return {k: (e[f"{k}_avg_mean"] / total if total else None) for k, _ in STAGES}
"""

CORRECTNESS_CELL = r"""
# 6.1 Correctness: synthetic GT + CPU/GPU (grid RMSE, SSIM trên common valid mask, IoU, status/model) — in từ correctness/*.json
for v in [x for x in VERSIONS if x != 0]:
    rep = json.loads((SESSION_DIR / "correctness" / f"V{v}_vs_V0.json").read_text(encoding="utf-8"))
    print(f"\n=== V{v} vs V0: {rep['overall']} {rep.get('summary')} | ngưỡng {rep['tolerances']}")
    print_table(["case", "size", "verdict", "status", "model", "rmse_v0 (px)", "SSIM", "IoU", "GT rmse (px)"],
                [[r["case"], r["size"], r["verdict"], r["status"]["candidate"], r["transform_model"]["candidate"],
                  fmt(r.get("grid_rmse_vs_v0"), ".6f"), fmt(r.get("ssim"), ".5f"), fmt(r.get("coverage_iou"), ".5f"),
                  fmt(r.get("gt_rmse_candidate"), ".5f")] for r in rep["rows"]])
    assert rep["overall"] == "PASS", f"Correctness V{v} chưa PASS"
for p in sorted((SESSION_DIR / "correctness").glob("V*_vs_V[1-9]*.json")):
    rep = json.loads(p.read_text(encoding="utf-8"))
    print(f"\n=== {p.stem.replace('_vs_', ' vs ')} (so trực tiếp parent): {rep['overall']} {rep.get('summary')}")
    assert rep["overall"] == "PASS", f"{p.stem} chưa PASS"
low = [f"{r['case']}/{r['size']}/{r['version']}" for r in ROWS if r["low_confidence"]]
print("\nLOW_CONFIDENCE (ghi rõ trong report):", low or "không có")
"""

V0V1_MD = r"""
---
## 7. V0 Sequential và V1 Basic CUDA

TODO(F0): thiết kế V0 (interface, đo bằng `std::chrono`), Amdahl; V1 mapping từng stage (bảng Mục 8 C2),
data flow H2D → S1..S6 → D2H, control copy. Số liệu lấy từ cell dưới.
"""

V0V1_CELL = r"""
# 7.1 Timing V0/V1 theo stage (Average; trung bình các case) và tỷ trọng stage của V1 — bằng chứng chọn V2
for size in SIZES:
    print(f"\n--- {size} ---")
    print_table(["Stage", *[f"V{v} avg (ms)" for v in (0, 1)], "Tỷ trọng V1"],
                [[label, *[fmt(MEANS[size][f"V{v}"].get(f"{k}_avg_mean")) for v in (0, 1)],
                  fmt(100 * stage_shares("V1", size)[k], ".1f") + "%"] for k, label in STAGES]
                + [["kernel_total", *[fmt(MEANS[size][f"V{v}"].get("kernel_total_avg_mean")) for v in (0, 1)], ""],
                   ["H2D + D2H", "0", fmt(MEANS[size]["V1"]["h2d_avg_mean"] + MEANS[size]["V1"]["d2h_avg_mean"]), ""],
                   ["End-to-end", *[fmt(MEANS[size][f"V{v}"].get("end_to_end_avg_mean")) for v in (0, 1)], ""]])
"""

OPT_MD_TEMPLATE = r"""
---
## 8.{idx} {vid} — {optimization} (parent {parent})

Báo cáo theo mẫu 5 phần (project_plan.md Mục 9). Bản nháp có số liệu của session nghiệm thu nằm tại
`{note}`; số liệu chính thức là output của cell bên dưới.

1. **Bottleneck:** TODO(F0) — tóm tắt profile của {parent} (tỷ trọng stage từ cell dưới + nsys parent).
2. **Idea:** TODO(F0) — một ý tưởng tối ưu và lý do phần cứng.
3. **Implementation:** TODO(F0) — kernel/data movement thay đổi (target stage: `{target}`).
4. **Result:** cell bên dưới (correctness, Avg/Median/Min, speedup vs V0 và vs parent).
5. **Analysis:** TODO(F0) — kỳ vọng so với thực tế, giải thích profiler, trade-off, kết quả âm nếu có.
"""

OPT_CELL_TEMPLATE = r"""
# 8.{idx} Kết quả {vid} so với parent {parent} (Average; trung bình case + scene chính)
VID, PID, TARGET = {vid!r}, {parent!r}, {target!r}
for size in SIZES:
    e, p = MEANS[size][VID], MEANS[size][PID]
    print(f"\n--- {{size}} | trung bình {{e['n_cases']}} case ---")
    print_table(["Chỉ số", f"{{PID}} (ms)", f"{{VID}} (ms)", f"{{PID}}/{{VID}}"],
                [[label, fmt(p.get(f"{{k}}_avg_mean")), fmt(e.get(f"{{k}}_avg_mean")),
                  fx(p[f"{{k}}_avg_mean"] / e[f"{{k}}_avg_mean"]) if e.get(f"{{k}}_avg_mean") else "N/A"]
                 for k, label in STAGES + [("kernel_total", "kernel_total"), ("h2d", "H2D"), ("d2h", "D2H"),
                                           ("end_to_end", "End-to-end")]])
    print(f"Speedup E2E vs V0 = {{fx(e['speedup_vs_v0_from_means'])}} | vs parent = {{fx(e['speedup_vs_parent_from_means'])}}")
    if TARGET and e.get(f"{{TARGET}}_avg_mean"):
        print(f"Stage mục tiêu {{TARGET}}: {{PID}}/{{VID}} = {{fx(p[f'{{TARGET}}_avg_mean'] / e[f'{{TARGET}}_avg_mean'])}} "
              f"| tỷ trọng trong E2E của {{PID}} = {{fmt(100 * p[f'{{TARGET}}_avg_mean'] / p['end_to_end_avg_mean'], '.1f')}}%")
    print("Tỷ trọng stage của", VID, ":", {{label: fmt(100 * s, ".1f") + "%" for (k, label), s in
                                          zip(STAGES, stage_shares(VID, size).values())}})
print(f"\nScene chính {{PRIMARY_SCENE}}:")
print_table(["size", "E2E avg", "median", "min", "vs V0", "vs parent", "status"],
            [[s, fmt(r["timing_ms"]["end_to_end"]["avg"]), fmt(r["timing_ms"]["end_to_end"]["median"]),
              fmt(r["timing_ms"]["end_to_end"]["min"]), fx(r["speedup_vs_v0"]), fx(r["speedup_vs_parent"]), r["status"]]
             for s in SIZES for r in [row(PRIMARY_SCENE, s, VID)] if r])
"""

COMPARE_MD = r"""
---
## 9. So sánh cuối cùng, speedup và phân rã stage/transfer

Các bảng in trước mỗi biểu đồ là nguồn số liệu chính (biểu đồ chỉ minh họa). Màu categorical theo thứ tự cố định
(đã kiểm định CVD; một số màu có độ tương phản < 3:1 trên nền trắng nên luôn đi kèm nhãn/bảng).
"""

COMPARE_CELL = r"""
# 9.1 Bảng chính: Average/Median/Min, speedup vs V0 và vs parent cho mọi case × size × version
print_table(["case", "size", "ver", "E2E avg", "median", "min", "kernel avg", "vs V0", "vs parent", "CV kernel", "status", "correct."],
            [[r["case"], r["size"], r["version"], fmt(r["timing_ms"]["end_to_end"]["avg"]),
              fmt(r["timing_ms"]["end_to_end"]["median"]), fmt(r["timing_ms"]["end_to_end"]["min"]),
              fmt(r["timing_ms"]["kernel_total"]["avg"]), fx(r["speedup_vs_v0"]), fx(r["speedup_vs_parent"]),
              fmt(r["cv_kernel_sum"], ".3f"), r["status"], r.get("correctness") or "-"]
             for r in ROWS if r["timing_ms"]])
flagged = [f"{r['case']}/{r['size']}/{r['version']}" for r in ROWS if r["cv_over_threshold"]]
print("\nCV > 10% (phải đo lại 10 runs theo Mục 20.5):", flagged or "không có")
"""

CHARTS_CELL = r"""
# 9.2 Bốn biểu đồ bắt buộc (Mục 10 E1). Matplotlib tĩnh để xuất PDF; dữ liệu đã in ở bảng trên.
import matplotlib.pyplot as plt
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # thứ tự cố định
TEXT, GRID = "#333333", "#e6e6e6"
FIG_DIR = SESSION_DIR / "figures"; FIG_DIR.mkdir(exist_ok=True)

def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    for side in ("left", "bottom"): ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT)

def save_show(fig, name):
    fig.tight_layout(); fig.savefig(FIG_DIR / name, dpi=150); plt.show(); plt.close(fig)

vers = [f"V{v}" for v in VERSIONS]
cuda = [v for v in vers if v != "V0"]

# (1) Speedup vs V0 theo version, một đường cho mỗi resolution
fig, ax = plt.subplots(figsize=(7, 4))
for i, size in enumerate(SIZES):
    ys = [MEANS[size][v]["speedup_vs_v0_from_means"] for v in vers]
    ax.plot(vers, ys, color=SERIES[i], linewidth=2, marker="o", markersize=8, label=size)
    ax.annotate(fx(ys[-1]), (len(vers) - 1, ys[-1]), textcoords="offset points", xytext=(8, 0), va="center", color=TEXT)
style(ax, "Speedup E2E so với V0 (trung bình các case)", "× so với V0"); ax.legend(frameon=False)
save_show(fig, "1_speedup_vs_v0.png")

# (2) Phân rã stage: V0 và version tốt nhất — hai panel riêng thang đo (không dùng trục kép)
best = min(cuda, key=lambda v: MEANS[SIZES[-1]][v]["end_to_end_avg_mean"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, v in zip(axes, ["V0", best]):
    bottom = [0.0] * len(SIZES)
    for i, (k, label) in enumerate(STAGES):
        vals = [MEANS[s][v][f"{k}_avg_mean"] for s in SIZES]
        ax.bar(SIZES, vals, bottom=bottom, color=SERIES[i], edgecolor="white", linewidth=2, width=0.55, label=label)
        bottom = [b + x for b, x in zip(bottom, vals)]
    style(ax, f"{v}: thời gian từng stage", "ms")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
save_show(fig, "2_stage_breakdown_v0_vs_best.png")

# (3) H2D + kernels + control + D2H + host residual = E2E cho từng CUDA version × size
parts = [("h2d", "H2D"), ("kernel_total", "Kernels S1–S6"), ("control", "Control"), ("d2h", "D2H")]
labels, stacks = [], {name: [] for _, name in parts + [(None, "Host residual")]}
for s in SIZES:
    for v in cuda:
        e = MEANS[s][v]; labels.append(f"{v}\n{s}")
        used = 0.0
        for k, name in parts:
            stacks[name].append(e[f"{k}_avg_mean"]); used += e[f"{k}_avg_mean"]
        stacks["Host residual"].append(max(0.0, e["end_to_end_avg_mean"] - used))
fig, ax = plt.subplots(figsize=(10, 4.2))
bottom = [0.0] * len(labels)
for i, (name, vals) in enumerate(stacks.items()):
    ax.bar(labels, vals, bottom=bottom, color=SERIES[i], edgecolor="white", linewidth=2, width=0.6, label=name)
    bottom = [b + x for b, x in zip(bottom, vals)]
style(ax, "E2E = H2D + kernels + control + D2H + host residual (Average)", "ms"); ax.legend(frameon=False, fontsize=8)
save_show(fig, "3_transfer_breakdown.png")

# (4) Speedup vs previous cho từng optimization (V2 trở đi; V1 vs V0 đã có ở biểu đồ 1), nhóm theo resolution
opts = [v for v in cuda if v != "V1"]
fig, ax = plt.subplots(figsize=(7, 4))
width = 0.8 / max(1, len(opts))
for i, v in enumerate(opts):
    xs = [j + (i - (len(opts) - 1) / 2) * width for j in range(len(SIZES))]
    ys = [MEANS[s][v]["speedup_vs_parent_from_means"] for s in SIZES]
    ax.bar(xs, ys, width=width * 0.92, color=SERIES[i + 1], edgecolor="white", linewidth=2, label=f"{v} vs parent")
    for x, y in zip(xs, ys):
        ax.annotate(fx(y), (x, y), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8, color=TEXT)
ax.axhline(1.0, color="#888888", linewidth=1, linestyle="--")
ax.annotate("1.0× = không đổi", (len(SIZES) - 0.55, 1.0), textcoords="offset points", xytext=(0, 4), fontsize=8, color="#666666")
ax.set_xticks(range(len(SIZES)), SIZES)
style(ax, "Speedup E2E so với version trước", "× so với parent"); ax.legend(frameon=False, fontsize=8)
save_show(fig, "4_speedup_vs_parent.png")
print("Đã lưu biểu đồ tại", FIG_DIR)
"""

GALLERY_MD = r"""
---
## 10. Gallery kết quả

TODO(F0): mô tả từng site (bối cảnh, overlap), giải thích parallax / repetitive pattern / giới hạn translation fallback;
bổ sung dataset giảng viên (`dataset/provided`, hiện external blocker) và một failure case thật (Mục 18.3).
"""

GALLERY_CELL = r"""
# 10.1 Panorama của version nhanh nhất ở size medium cho mọi case (thumbnail để giữ notebook nhẹ)
from PIL import Image
from IPython.display import display
for case in CASES:
    r = row(case, "medium", best)
    png = SESSION_DIR / best / f"{case}-medium.png"
    print(f"{case} | {best} | status={r['status'] if r else 'N/A'} | model={r['transform_model'] if r else 'N/A'}")
    if png.is_file():
        with Image.open(png) as im:
            im = im.convert("RGBA"); im.thumbnail((1400, 600))
            display(im)
"""

CONCLUSION_MD = r"""
---
## 11. Kết luận, giới hạn, hướng phát triển

TODO(F0): bài học CUDA, giới hạn (PCIe chiếm phần lớn E2E ở 4K, LOW_CONFIDENCE, dataset provided), hướng tiếp theo.

## 12. References, nguồn bên thứ ba và khai báo sử dụng AI

- E. Rosten, T. Drummond — FAST corner detector (2006).
- E. Rublee et al. — ORB: an efficient alternative to SIFT or SURF (ICCV 2011); OpenCV `bit_pattern_31_` (BSD-3-Clause).
- M. Fischler, R. Bolles — RANSAC (1981); R. Hartley, A. Zisserman — Multiple View Geometry (normalized DLT).
- Z. Wang et al. — SSIM (IEEE TIP 2004).
- `stb_image` / `stb_image_write` (public domain / MIT) — xem `THIRD_PARTY_NOTICES.md`.
- NVIDIA CUDA C++ Programming Guide, Nsight Systems, Nsight Compute, Compute Sanitizer documentation.

TODO(F0): AI usage declaration (công cụ, vai trò, phần được hỗ trợ, cách nhóm kiểm chứng), link video YouTube Unlisted,
link dataset, link snapshot source.
"""

PREFLIGHT_CELL = r"""
# 13. Preflight: source/data hash, artifact inventory, không còn TODO, mọi cấu hình PASS (cell này phải PASS trước khi nộp)
import hashlib
problems = []
if SESSION["source_hash"] != SOURCE_HASH: problems.append("source_hash của session khác source hiện tại")
if SESSION["data_hash"] != DATA_HASH: problems.append("data_hash của session khác dataset hiện tại")
if AGG["overall"] != "PASS": problems.append(f"aggregate overall = {AGG['overall']}")
if any(r["cv_over_threshold"] for r in ROWS): problems.append("Còn cấu hình CV > 10% chưa đo lại")
if not SESSION.get("source_sha"): problems.append("Thiếu source_sha (chạy từ snapshot/git có commit)")
inventory = {}
for rel in ["session.json", "aggregate.json", "aggregate.csv", "raw_runs.jsonl", "summary.md",
            *[f"correctness/V{v}_vs_V0.json" for v in VERSIONS if v != 0],
            "figures/1_speedup_vs_v0.png", "figures/2_stage_breakdown_v0_vs_best.png",
            "figures/3_transfer_breakdown.png", "figures/4_speedup_vs_parent.png"]:
    p = SESSION_DIR / rel
    if p.is_file():
        inventory[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    else:
        problems.append(f"Thiếu artifact {rel}")
nb_path = next((p for p in [Path("notebooks/Group19_Final.ipynb"), Path("Group19_Final.ipynb")] if p.is_file()), None)
if nb_path and "TODO(F0)" in nb_path.read_text(encoding="utf-8").split("# 13. Preflight")[0]:
    problems.append("Notebook còn ô TODO(F0) chưa viết")
for rel, h in inventory.items():
    print(f"  {h[:16]}…  {rel}")
print("\nPREFLIGHT:", "PASS" if not problems else "FAIL")
for msg in problems:
    print("  -", msg)
assert not problems, "Preflight chưa đạt — xem danh sách trên"
"""


def build_notebook(session_id: str, source_url, source_sha256, source_hash, manifest_path: Path,
                   cases, sizes, runs: int):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = locked_versions(manifest_path)
    versions = [v["cli_version"] for v in entries]
    primary = manifest.get("primary_speedup_scene", "site2_outdoor")

    nb = nbf.v4.new_notebook()
    nb.metadata = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}}
    cells = [md(TEAM_MD),
             code(CONFIG_TEMPLATE.format(session_id=session_id, source_url=source_url, source_sha256=source_sha256,
                                         source_hash=source_hash, versions=versions, cases=list(cases),
                                         sizes=list(sizes), runs=runs, primary=primary)
                  + "\nVERSION_ENTRIES = " + repr([{k: v.get(k) for k in ("id", "parent", "optimization", "target_stage")}
                                                   for v in entries])),
             md("---\n## 2. Thiết lập mã nguồn bất biến"), code(SETUP_SOURCE),
             md("---\n## 3. Dataset"), code(SETUP_DATASET),
             md("---\n## 4. Môi trường và chính sách đo"), code(ENV_CELL),
             md("---\n## 5. Build, test và benchmark (một phiên GPU, không profiler)"),
             code(BUILD_CELL), code(BENCH_CELL), code(HELPERS_CELL),
             md("---\n## 6. Correctness"), code(CORRECTNESS_CELL),
             md(V0V1_MD), code(V0V1_CELL)]
    for idx, v in enumerate([e for e in entries if e["cli_version"] >= 2], start=1):
        note = f"evidence/optimizations/{v['id'].lower()}_five_part_note.md"
        fields = dict(idx=idx, vid=v["id"], parent=v["parent"], optimization=v["optimization"],
                      target=v.get("target_stage"), note=note)
        cells += [md(OPT_MD_TEMPLATE.format(**fields)), code(OPT_CELL_TEMPLATE.format(**fields))]
    cells += [md(COMPARE_MD), code(COMPARE_CELL), code(CHARTS_CELL),
              md(GALLERY_MD), code(GALLERY_CELL),
              md(CONCLUSION_MD),
              md("---\n## 13. Preflight trước khi nộp"), code(PREFLIGHT_CELL)]
    nb.cells = cells
    return nb


def check_notebook(nb) -> list:
    """Kiểm cấu trúc: nbformat hợp lệ và mọi code cell parse được (bỏ dòng magic !/%)."""
    errors = []
    try:
        nbf.validate(nb)
    except Exception as exc:  # nbformat.ValidationError
        errors.append(f"nbformat: {exc}")
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = "\n".join("" if ln.lstrip().startswith(("!", "%")) else ln for ln in cell.source.splitlines())
        try:
            ast.parse(src)
        except SyntaxError as exc:
            errors.append(f"cell {i}: {exc}")
    return errors


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Console Windows cp1252 không in được tiếng Việt.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    from scripts.benchmark_final import DEFAULT_CASES, DEFAULT_SIZES, sha256_tree, source_files

    p = argparse.ArgumentParser(description="Sinh khung notebooks/Group19_Final.ipynb (Mục 23.1).")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--session-id", default="final-run-a")
    p.add_argument("--source-url", default=None, help="URL snapshot zip theo commit (không dùng nhánh main)")
    p.add_argument("--source-sha256", default=None, help="SHA-256 của file zip snapshot")
    p.add_argument("--no-source-hash", action="store_true", help="Không khóa source_hash hiện tại vào notebook")
    p.add_argument("--version-manifest", default=str(WORKSPACE_ROOT / "version_manifest.json"))
    p.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    p.add_argument("--sizes", nargs="+", default=DEFAULT_SIZES)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--check", action="store_true", help="Chỉ kiểm cấu trúc, không ghi file")
    args = p.parse_args(argv)

    out = Path(args.output)
    if out.name in PROTECTED_NAMES:
        print(f"[Lỗi] Không được ghi đè notebook đã nộp: {out.name}")
        return 2
    if args.source_url and not args.source_sha256:
        print("[Lỗi] --source-url bắt buộc đi kèm --source-sha256 để verify snapshot")
        return 2
    source_hash = None if args.no_source_hash else sha256_tree(source_files())
    nb = build_notebook(args.session_id, args.source_url, args.source_sha256, source_hash,
                        Path(args.version_manifest), args.cases, args.sizes, args.runs)
    errors = check_notebook(nb)
    todo = sum(cell.source.count(TODO_MARK) for cell in nb.cells if cell.cell_type == "markdown")
    print(f"[Notebook] {len(nb.cells)} cell, {sum(c.cell_type == 'code' for c in nb.cells)} code cell, "
          f"{todo} ô {TODO_MARK} cần nhóm viết")
    if errors:
        for e in errors:
            print("[Lỗi]", e)
        return 1
    if args.check:
        print("[OK] Cấu trúc notebook hợp lệ (không ghi file)")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out))
    print(f"[OK] Đã ghi {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
