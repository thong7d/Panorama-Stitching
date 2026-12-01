#!/usr/bin/env python3
"""
============================================================================
CSC14120 - Parallel Programming
Project: Panorama Image Stitching
Script: Harness benchmark chính thức V0/V1/V2/... trong một phiên GPU
        (task V2-B0, project_plan.md Mục 4.3, 4.4, 20.3–20.6, 25.4, 25.8)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
         Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392); reviewer: Thông (biên đo/công thức speedup),
       Tiến (số liệu correctness/chạy lại độc lập)
External sources: Python standard-library (subprocess, hashlib, statistics,
  csv) documentation; NVIDIA nvidia-smi query options. Mã harness là mã gốc.

Chức năng:
  1. Chạy ./stitch cho ma trận versions × cases × sizes trong CÙNG một
     process Python/phiên GPU, thứ tự xen kẽ (case → size → version) để
     jitter nhiệt/tải nền chia đều cho các version.
  2. Lưu stdout/stderr/exit code từng lệnh, JSON metrics và panorama PNG tại
       <output-root>/<session-id>/V<n>/<case>-<size>.{json,png}
       <output-root>/<session-id>/logs/<case>-<size>-v<n>.{stdout,stderr}.txt
  3. Trích xuất raw_runs.jsonl từ [RAW_RUN] JSON cho V0/V1/V2, gồm stage,
     transfers/control/E2E, residual, diagnostics và byte count. Tương thích log
     lịch sử [Vn Run i/N]; dữ liệu cũ thiếu gì ghi thiếu, không bịa số.
  4. Tổng hợp Avg/Median/Min (từ JSON của binary) và CV (từ raw runs khi có),
     speedup_vs_v0 và speedup_vs_parent theo công thức Mục 20.5 (trên avg
     E2E), kèm kernel/stage speedup có nhãn riêng.
  5. Kiểm schema (validate_metrics), parent_version theo version_manifest,
     kích thước PNG == panorama_width × panorama_height, rồi correctness
     V1/V2 vs V0 (validate_cpu_gpu) TRƯỚC khi in bảng speedup.
  6. Ghi session.json (hash source/data/config/binary, GPU/driver/toolkit,
     compiler flags, timing_policy), aggregate.json, aggregate.csv, summary.md.

Không chạy script này dưới nsys/ncu/compute-sanitizer (Mục 20.4.8); harness
từ chối nếu phát hiện môi trường profiler.

Bổ sung V3-P3 (Đào Quốc Tuấn, project_plan.md Mục 26.3) — chỉ thêm, mặc định
giữ nguyên hành vi đã dùng cho V0/V1/V2:
  - Cột S1 (stage1_preprocess) và speedup S1 vs parent trong summary.md /
    by_size_mean_over_cases (V3 tối ưu Stage 1).
  - --pairs case:size ...: chỉ chạy các cặp chỉ định (đo lại 10 runs cho đúng
    cấu hình có CV > 10%, Mục 20.5) thay vì tích Descartes cases × sizes.
  - --parent-reports: ghi thêm correctness/V<n>_vs_V<n-1>.json (so trực tiếp
    với parent, gồm SSIM/IoU) và tính vào overall.

Ví dụ (Colab T4):
  python scripts/benchmark_final.py --versions 0 1 2 \
      --cases synthetic site1_indoor site2_outdoor site3_custom challenging \
      --runs 5 --session-id v2p2-20261129-a --output-root output/final
  python scripts/benchmark_final.py --versions 0 1 2 3 --runs 5 \
      --session-id v3p3-20261202T000000Z --parent-reports
============================================================================
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.validate_metrics import load_version_manifest, validate_metrics_json  # noqa: E402
from scripts import validate_cpu_gpu as vcg  # noqa: E402

DEFAULT_CASES = ["synthetic", "site1_indoor", "site2_outdoor", "site3_custom", "challenging"]
DEFAULT_SIZES = ["small", "medium", "large"]
TIMING_KEYS = ["stage1_preprocess", "stage2_fast_nms_topk", "stage3_orb_descriptor",
               "stage4_matching", "stage5_ransac", "stage6_warping_blending",
               "kernel_total", "h2d", "control", "d2h", "end_to_end", "setup"]
STAGE_KEYS = TIMING_KEYS[:6]
# Ánh xạ trường per-run trên stdout -> tên khóa timing_ms.
RUN_FIELD_MAP = {"S1": "stage1_preprocess", "S2": "stage2_fast_nms_topk",
                 "S3": "stage3_orb_descriptor", "S4": "stage4_matching",
                 "S5": "stage5_ransac", "S6": "stage6_warping_blending",
                 "H2D": "h2d", "Control": "control", "D2H": "d2h", "E2E": "end_to_end"}
RUN_LINE_RE = re.compile(r"^\[(V\d+) Run (\d+)/(\d+)\]\s*(.*)$")
RUN_FIELD_RE = re.compile(r"([A-Za-z][A-Za-z0-9_]*):\s*(-?\d+(?:\.\d+)?)")
RUN_STATUS_RE = re.compile(r"\b(SUCCESS|LOW_CONFIDENCE|FAILURE)\b")
CV_WARN_THRESHOLD = 0.10  # Mục 20.5: CV > 10% phải điều tra và đo lại 10 runs.
PROFILER_ENV_HINTS = ("CUDA_INJECTION64_PATH", "NSYS_PROFILING_SESSION_ID", "NV_COMPUTE_PROFILER_PERFWORKS_DIR")
TIMING_POLICY = ("binary-internal v4.4: 1 warm-up + N timed runs trong mỗi process; "
                 "load/save đĩa ngoài E2E; GPU workspace cấp phát trước warm-up (V1+); "
                 "V0 còn cấp phát trong vòng đo (Mục 4.4)")


# ---------------------------------------------------------------------------
# Hash và metadata môi trường
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(paths) -> str:
    """Hash ổn định cho tập file: sắp xếp theo đường dẫn, chuẩn hóa CRLF -> LF."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: x.as_posix()):
        rel = p.relative_to(WORKSPACE_ROOT).as_posix() if p.is_relative_to(WORKSPACE_ROOT) else p.as_posix()
        h.update(rel.encode("utf-8") + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    return h.hexdigest()


def source_files():
    exts = {".h", ".cuh", ".cpp", ".cu"}
    files = [p for p in (WORKSPACE_ROOT / "src").rglob("*") if p.suffix in exts]
    files.append(WORKSPACE_ROOT / "Makefile")
    return [p for p in files if p.is_file()]


def run_capture(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_info():
    sha = run_capture(["git", "-C", str(WORKSPACE_ROOT), "rev-parse", "HEAD"])
    status = run_capture(["git", "-C", str(WORKSPACE_ROOT), "status", "--porcelain", "--", "src", "Makefile"])
    return {"source_sha": sha, "source_tree_dirty": bool(status) if status is not None else None}


def gpu_info():
    q = run_capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                     "--format=csv,noheader"])
    nvcc = run_capture(["nvcc", "--version"])
    gxx = run_capture(["g++", "--version"])
    return {
        "nvidia_smi": q,
        "nvcc_version": nvcc.splitlines()[-1] if nvcc else None,
        "gxx_version": gxx.splitlines()[0] if gxx else None,
    }


def makefile_flags():
    flags = {}
    mk = WORKSPACE_ROOT / "Makefile"
    if mk.is_file():
        for line in mk.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^(NVCC_FLAGS|CXX_FLAGS)\s*=\s*(.*)$", line)
            if m:
                flags[m.group(1)] = m.group(2).strip()
    return flags


def profiler_environment():
    hits = [k for k in PROFILER_ENV_HINTS if os.environ.get(k)]
    preload = os.environ.get("LD_PRELOAD", "")
    if "sanitizer" in preload.lower() or "nsys" in preload.lower():
        hits.append("LD_PRELOAD")
    return hits


# ---------------------------------------------------------------------------
# Thống kê và parse per-run
# ---------------------------------------------------------------------------
def parse_run_lines(stdout: str):
    """Trích các timed run từ stdout của binary CUDA.

    Trả về list dict: {version_label, run_index, runs_declared, fields{...}, status}.
    Bộ parse đọc mọi cặp "Khóa: số" nên tự nhận thêm trường mới (ví dụ E2E/H2D)
    nếu binary bổ sung sau này mà không cần sửa harness.
    """
    runs = []
    structured = []
    for line in stdout.splitlines():
        if line.startswith('[RAW_RUN] '):
            raw = json.loads(line[len('[RAW_RUN] '):])
            required = set(TIMING_KEYS) - {'setup'}
            timing = raw['timing_ms']
            if raw.get('warmup') is not False or not required <= timing.keys():
                raise ValueError('Structured run missing timing fields or is a warmup')
            if any(not isinstance(v, (int, float)) or not math.isfinite(v) or
                   (v < 0 and k != 'residual_host_overhead') for k, v in timing.items()):
                raise ValueError('Structured run has invalid timing')
            structured.append({'version_label': raw['version'], 'run_index': raw['run_index'],
                               'runs_declared': raw['runs'], 'fields_ms': raw['timing_ms'],
                               'transfer_bytes': raw.get('transfer_bytes'), 'cuda_errors': raw.get('cuda_errors'),
                               'status': raw['status'], 'diagnostics': {k: raw[k] for k in
                               ('keypoints_a', 'keypoints_b', 'matches', 'inliers', 'transform_model', 'homography_a_to_b')}})
    if structured:
        return structured
    for line in stdout.splitlines():
        m = RUN_LINE_RE.match(line.strip())
        if not m:
            continue
        label, idx, total, rest = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        fields = {}
        for key, value in RUN_FIELD_RE.findall(rest):
            mapped = RUN_FIELD_MAP.get(key)
            if mapped:
                fields[mapped] = float(value)
        st = RUN_STATUS_RE.search(rest)
        runs.append({"version_label": label, "run_index": idx, "runs_declared": total,
                     "fields_ms": fields, "status": st.group(1) if st else None})
    return runs


def summarize(values):
    """Avg/Median/Min/Std/CV (std mẫu ddof=1). None nếu không đủ dữ liệu."""
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    avg = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"n": len(vals), "avg": avg, "median": statistics.median(vals), "min": min(vals),
            "max": max(vals), "std": std, "cv": (std / avg) if avg > 0 else None}


def raw_run_stats(per_runs):
    """CV theo từng trường có trong raw runs; kernel_sum = tổng S1..S6 của từng run."""
    if not per_runs:
        return {}
    keys = sorted({k for r in per_runs for k in r["fields_ms"]})
    out = {k: summarize([r["fields_ms"].get(k) for r in per_runs]) for k in keys}
    if all(all(s in r["fields_ms"] for s in STAGE_KEYS) for r in per_runs):
        out["kernel_sum_s1_s6"] = summarize([sum(r["fields_ms"][s] for s in STAGE_KEYS) for r in per_runs])
    return out


def ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


# ---------------------------------------------------------------------------
# Chạy một cấu hình
# ---------------------------------------------------------------------------
def build_command(binary: Path, left: Path, right: Path, png: Path, version: int, runs: int, jsn: Path):
    cmd = [str(binary), str(left), str(right), str(png),
           "--version", str(version), "--runs", str(runs), "--metrics-json", str(jsn)]
    if binary.suffix == ".py":  # Stub kiểm thử harness (tests/test_scripts.py), không dùng cho benchmark thật.
        cmd.insert(0, sys.executable)
    return cmd


def run_config(binary, dataset_root, session_dir, case, size, version, runs, timeout, manifest):
    vdir = session_dir / f"V{version}"
    logs = session_dir / "logs"
    vdir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    tag = f"{case}-{size}"
    left = dataset_root / case / f"left_{size}.jpg"
    right = dataset_root / case / f"right_{size}.jpg"
    png, jsn = vdir / f"{tag}.png", vdir / f"{tag}.json"
    for stale in (png, jsn):
        if stale.exists():
            stale.unlink()
    cmd = build_command(binary, left, right, png, version, runs, jsn)
    rec = {"case": case, "size": size, "version": f"V{version}", "cli_version": version,
           "command": cmd, "checks": [], "ok": True}

    def bad(msg):
        rec["ok"] = False
        rec["checks"].append(msg)

    if not left.is_file() or not right.is_file():
        rec.update(exit_code=None, verdict="NOT_RUN")
        bad(f"Thiếu ảnh đầu vào {left} / {right}")
        return rec, None, []
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        stdout, stderr, code = r.stdout, r.stderr, r.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr, code = f"TIMEOUT sau {timeout}s", None
    stem = f"{tag}-v{version}"
    (logs / f"{stem}.stdout.txt").write_text(stdout or "", encoding="utf-8")
    (logs / f"{stem}.stderr.txt").write_text(stderr or "", encoding="utf-8")
    rec["exit_code"] = code
    rec["stdout_log"] = str(logs / f"{stem}.stdout.txt")
    rec["stderr_log"] = str(logs / f"{stem}.stderr.txt")
    if code != 0:
        bad(f"exit code {code} (kỳ vọng 0)")

    data = None
    if jsn.is_file():
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            schema_ok = validate_metrics_json(str(jsn), manifest)
        rec["schema_log"] = buf.getvalue().strip()
        if not schema_ok:
            bad("validate_metrics thất bại: " + rec["schema_log"].splitlines()[-1] if rec["schema_log"] else "validate_metrics thất bại")
        try:
            data = json.loads(jsn.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            bad(f"JSON không đọc được: {exc}")
    else:
        bad("Binary không ghi metrics JSON")

    if data is not None:
        entry = manifest.get(f"V{version}")
        if data.get("version") != f"V{version}":
            bad(f"JSON version={data.get('version')} khác --version {version}")
        if data.get('runs') != runs:
            bad('JSON runs không khớp --runs')
        if entry and data.get("parent_version") != entry.get("parent"):
            bad(f"parent_version={data.get('parent_version')} khác manifest {entry.get('parent')}")
        if data.get("status") != "FAILURE":
            if png.is_file():
                from PIL import Image
                with Image.open(png) as im:
                    size_png = im.size
                rec["png_size"] = list(size_png)
                if size_png != (data.get("panorama_width"), data.get("panorama_height")):
                    bad(f"PNG {size_png} khác JSON {(data.get('panorama_width'), data.get('panorama_height'))}")
            else:
                bad("Thiếu panorama PNG dù status khác FAILURE")
        rec["status"] = data.get("status")
        rec["transform_model"] = data.get("transform_model")
        rec["device_name"] = data.get("device_name")

    try:
        per_runs = parse_run_lines(stdout or "")
    except (ValueError, KeyError, TypeError) as exc:
        bad(f'Malformed structured per-run record: {type(exc).__name__}')
        per_runs = []
    if per_runs and len(per_runs) != runs:
        bad(f"Số dòng per-run {len(per_runs)} khác --runs {runs}")
    if per_runs:
        if [p['run_index'] for p in per_runs] != list(range(1, runs + 1)):
            bad("Run indices thiếu, lặp hoặc sai thứ tự")
        if any(p['version_label'] != f'V{version}' or p['runs_declared'] != runs for p in per_runs):
            bad("Per-run version/runs_declared không khớp lệnh")
        if any(p['status'] != (data or {}).get('status') for p in per_runs):
            bad("Per-run status không ổn định hoặc khác aggregate diagnostics")
    rec["per_run_available"] = bool(per_runs)
    rec["verdict"] = "PASS" if rec["ok"] else "FAIL"
    return rec, data, per_runs


# ---------------------------------------------------------------------------
# Tổng hợp
# ---------------------------------------------------------------------------
def aggregate(records, manifest):
    """records: dict[(case,size,version_int)] -> {rec, data, per_runs}."""
    rows = []
    for (case, size, v), item in sorted(records.items()):
        data, rec = item["data"], item["rec"]
        row = {"case": case, "size": size, "version": f"V{v}", "exec_verdict": rec["verdict"],
               "exit_code": rec.get("exit_code"), "status": rec.get("status"),
               "transform_model": rec.get("transform_model"),
               "low_confidence": rec.get("status") == "LOW_CONFIDENCE",
               "parent_version": data.get("parent_version") if data else None,
               "timing_ms": {k: data.get("timing_ms", {}).get(k) for k in TIMING_KEYS} if data else None,
               "raw_run_stats": raw_run_stats(item["per_runs"]),
               "per_run_available": bool(item["per_runs"])}
        if data:
            row["counts"] = {k: data.get(k) for k in ("keypoints_a", "keypoints_b", "matches", "inliers")}
        e2e_cv = row["raw_run_stats"].get("end_to_end", {}) or {}
        row["cv_end_to_end"] = e2e_cv.get("cv") if e2e_cv else None
        ksum = row["raw_run_stats"].get("kernel_sum_s1_s6") or {}
        row["cv_kernel_sum"] = ksum.get("cv")
        row["cv_note"] = None
        if row["cv_end_to_end"] is None:
            row["cv_note"] = ("Binary không xuất E2E từng run; CV E2E = N/A"
                              + ("" if row["per_run_available"] else "; không có per-run (V0)"))
        cvs = [c for c in (row["cv_end_to_end"], row["cv_kernel_sum"]) if c is not None]
        row["cv_over_threshold"] = any(c > CV_WARN_THRESHOLD for c in cvs)
        rows.append(row)

    index = {(r["case"], r["size"], r["version"]): r for r in rows}

    def usable(r):
        # Không tính speedup từ cấu hình lỗi/early failure (Mục 20.3, G4).
        return r is not None and r["exec_verdict"] == "PASS" and r["status"] != "FAILURE" and r["timing_ms"]

    def avg(r, key):
        return r["timing_ms"][key]["avg"] if usable(r) else None

    for r in rows:
        v0 = index.get((r["case"], r["size"], "V0"))
        parent_id = (manifest.get(r["version"]) or {}).get("parent")
        parent = index.get((r["case"], r["size"], parent_id)) if parent_id and parent_id != "None" else None
        r["speedup_vs_v0"] = ratio(avg(v0, "end_to_end"), avg(r, "end_to_end")) if usable(r) else None
        r["speedup_vs_parent"] = (ratio(avg(parent, "end_to_end"), avg(r, "end_to_end"))
                                  if parent is not None and usable(r) else None)
        r["parent_measured"] = parent_id if parent is not None else None
        r["kernel_speedup_vs_v0"] = ratio(avg(v0, "kernel_total"), avg(r, "kernel_total")) if usable(r) else None
        r["kernel_speedup_vs_parent"] = (ratio(avg(parent, "kernel_total"), avg(r, "kernel_total"))
                                         if parent is not None and usable(r) else None)
        r["stage_speedup_vs_parent"] = ({k: ratio(avg(parent, k), avg(r, k)) for k in STAGE_KEYS}
                                        if parent is not None and usable(r) else None)
    return rows


def by_size_means(rows, versions, sizes, cases, manifest):
    """Trung bình avg theo các case (cách trình bày Mục 25.8) và speedup từ trung bình."""
    out = {}
    for size in sizes:
        out[size] = {}
        for v in versions:
            vid = f"V{v}"
            sel = [r for r in rows if r["size"] == size and r["version"] == vid and r["case"] in cases]
            ok = [r for r in sel if r["exec_verdict"] == "PASS" and r["status"] != "FAILURE" and r["timing_ms"]]
            entry = {"n_cases": len(ok), "complete": len(ok) == len(cases)}
            if ok:
                for k in TIMING_KEYS:
                    entry[f"{k}_avg_mean"] = statistics.fmean(r["timing_ms"][k]["avg"] for r in ok)
            out[size][vid] = entry
        for v in versions:
            vid = f"V{v}"
            e = out[size][vid]
            v0 = out[size].get("V0", {})
            pid = (manifest.get(vid) or {}).get("parent")
            p = out[size].get(pid, {}) if pid and pid != "None" else {}
            comparable = e.get("complete") and v0.get("complete")
            e["speedup_vs_v0_from_means"] = (ratio(v0.get("end_to_end_avg_mean"), e.get("end_to_end_avg_mean"))
                                             if comparable else None)
            pc = e.get("complete") and p.get("complete")
            e["speedup_vs_parent_from_means"] = (ratio(p.get("end_to_end_avg_mean"), e.get("end_to_end_avg_mean"))
                                                 if pc else None)
            e["kernel_speedup_vs_parent_from_means"] = (ratio(p.get("kernel_total_avg_mean"),
                                                              e.get("kernel_total_avg_mean")) if pc else None)
            e["s5_speedup_vs_parent_from_means"] = (ratio(p.get("stage5_ransac_avg_mean"),
                                                          e.get("stage5_ransac_avg_mean")) if pc else None)
            e["s1_speedup_vs_parent_from_means"] = (ratio(p.get("stage1_preprocess_avg_mean"),
                                                          e.get("stage1_preprocess_avg_mean")) if pc else None)
    return out


def _f(x, spec=".3f"):
    return "N/A" if x is None else format(x, spec)


def _x(x):
    return "N/A" if x is None else f"{x:.2f}×"


def write_csv(rows, path: Path):
    cols = ["case", "size", "version", "parent_version", "exec_verdict", "exit_code", "status",
            "transform_model", "low_confidence"]
    tcols = [f"{k}_{s}" for k in TIMING_KEYS for s in ("avg", "median", "min")]
    scols = ["cv_end_to_end", "cv_kernel_sum", "cv_over_threshold", "speedup_vs_v0", "speedup_vs_parent",
             "kernel_speedup_vs_v0", "kernel_speedup_vs_parent", "correctness"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + tcols + scols)
        for r in rows:
            t = r["timing_ms"] or {}
            w.writerow([r.get(c) for c in cols]
                       + [t.get(k, {}).get(s) if t else None for k in TIMING_KEYS for s in ("avg", "median", "min")]
                       + [r.get(c) for c in scols])


def write_summary_md(path: Path, session: dict, rows, means, correctness, versions, sizes, primary_scene,
                     parent_correctness=None):
    L = []
    L.append(f"# Tóm tắt benchmark — session `{session['session_id']}`\n")
    L.append("> Sinh tự động bởi `scripts/benchmark_final.py` từ JSON metrics; không chỉnh tay số liệu.\n")
    L.append(f"- GPU: `{session['environment'].get('nvidia_smi')}` | nvcc: `{session['environment'].get('nvcc_version')}`")
    L.append(f"- Source SHA: `{session.get('source_sha')}` (dirty={session.get('source_tree_dirty')}) | "
             f"source_hash `{session['source_hash'][:16]}…` | data_hash `{session['data_hash'][:16]}…`")
    L.append(f"- Runs: 1 warm-up + {session['config']['runs']} timed | timing_policy: {session['timing_policy']}\n")

    L.append("## Correctness (chạy trước bảng speedup)\n")
    L.append("| Candidate | Kết luận | PASS | FAIL | NOT_RUN |")
    L.append("|---|---|---:|---:|---:|")
    for vid, rep in correctness.items():
        s = rep.get("summary", {})
        L.append(f"| {vid} vs V0 | **{rep['overall']}** | {s.get('PASS', 0)} | {s.get('FAIL', 0)} | {s.get('NOT_RUN', 0)} |")
    for label, rep in (parent_correctness or {}).items():
        s = rep.get("summary", {})
        L.append(f"| {label.replace('_vs_', ' vs ')} (trực tiếp parent) | **{rep['overall']}** | {s.get('PASS', 0)} | "
                 f"{s.get('FAIL', 0)} | {s.get('NOT_RUN', 0)} |")
    L.append("")

    L.append(f"## Bảng speedup chính — scene `{primary_scene}` (chọn trước theo Mục 20.5)\n")
    L.append("| Size | Version | E2E avg (ms) | E2E min | Kernel avg | S1 avg | S5 avg | vs V0 | vs parent | Status |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for size in sizes:
        for v in versions:
            r = next((x for x in rows if x["case"] == primary_scene and x["size"] == size and x["version"] == f"V{v}"), None)
            if r is None or not r["timing_ms"]:
                L.append(f"| {size} | V{v} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | {r['exec_verdict'] if r else 'NOT_RUN'} |")
                continue
            t = r["timing_ms"]
            L.append(f"| {size} | V{v} | {_f(t['end_to_end']['avg'])} | {_f(t['end_to_end']['min'])} | "
                     f"{_f(t['kernel_total']['avg'])} | {_f(t['stage1_preprocess']['avg'])} | "
                     f"{_f(t['stage5_ransac']['avg'])} | "
                     f"{_x(r['speedup_vs_v0'])} | {_x(r['speedup_vs_parent'])} | {r['status']} |")
    L.append("")

    L.append("## Trung bình trên các case theo size (cách trình bày Mục 25.8)\n")
    L.append("| Size | Version | Số case | S1 (ms) | S5 (ms) | Kernel (ms) | H2D | D2H | E2E (ms) | E2E vs V0 | E2E vs parent | Kernel vs parent | S1 vs parent | S5 vs parent |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for size in sizes:
        for v in versions:
            e = means[size][f"V{v}"]
            L.append(f"| {size} | V{v} | {e['n_cases']} | {_f(e.get('stage1_preprocess_avg_mean'))} | "
                     f"{_f(e.get('stage5_ransac_avg_mean'))} | "
                     f"{_f(e.get('kernel_total_avg_mean'))} | {_f(e.get('h2d_avg_mean'))} | {_f(e.get('d2h_avg_mean'))} | "
                     f"{_f(e.get('end_to_end_avg_mean'))} | {_x(e.get('speedup_vs_v0_from_means'))} | "
                     f"{_x(e.get('speedup_vs_parent_from_means'))} | "
                     f"{_x(e.get('kernel_speedup_vs_parent_from_means'))} | "
                     f"{_x(e.get('s1_speedup_vs_parent_from_means'))} | "
                     f"{_x(e.get('s5_speedup_vs_parent_from_means'))} |")
    L.append("")

    flagged = [r for r in rows if r["cv_over_threshold"]]
    L.append("## Độ ổn định (CV)\n")
    if flagged:
        L.append(f"CV vượt {CV_WARN_THRESHOLD:.0%} ở {len(flagged)} cấu hình — theo Mục 20.5 phải kiểm tải nền/nhiệt "
                 "và đo lại 10 runs cho toàn nhóm so sánh liên quan:\n")
        for r in flagged:
            L.append(f"- {r['case']}/{r['size']}/{r['version']}: CV kernel_sum={_f(r['cv_kernel_sum'], '.3f')}, "
                     f"CV E2E={_f(r['cv_end_to_end'], '.3f')}")
    else:
        L.append(f"Không cấu hình nào có CV đo được vượt {CV_WARN_THRESHOLD:.0%}.")
    L.append("\nGhi chú: CV E2E = N/A khi binary không in E2E từng run; CV kernel_sum tính từ S1..S6 per-run "
             "(độ phân giải 0.01 ms theo stdout). V0 không in per-run nên không có CV.\n")

    issues = [r for r in rows if r["exec_verdict"] != "PASS" or r["status"] in ("FAILURE", "LOW_CONFIDENCE")]
    L.append("## Cấu hình lỗi / low-confidence\n")
    if issues:
        for r in issues:
            L.append(f"- {r['case']}/{r['size']}/{r['version']}: exec={r['exec_verdict']}, exit={r['exit_code']}, "
                     f"status={r['status']}")
    else:
        L.append("Không có.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Harness benchmark Final/V2 (project_plan.md Mục 20.6).")
    p.add_argument("--binary", default=str(WORKSPACE_ROOT / "stitch"), help="Đường dẫn binary ./stitch")
    p.add_argument("--versions", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    p.add_argument("--sizes", nargs="+", default=None, help="Mặc định đọc từ dataset/manifest.json")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--session-id", required=True)
    p.add_argument("--output-root", default=str(WORKSPACE_ROOT / "output" / "final"))
    p.add_argument("--dataset-root", default=str(WORKSPACE_ROOT / "dataset"))
    p.add_argument("--dataset-manifest", default=str(WORKSPACE_ROOT / "dataset" / "manifest.json"))
    p.add_argument("--version-manifest", default=str(WORKSPACE_ROOT / "version_manifest.json"))
    p.add_argument("--gt", default=str(WORKSPACE_ROOT / "dataset" / "synthetic" / "ground_truth.json"))
    p.add_argument("--timeout", type=int, default=900, help="Timeout mỗi lệnh (giây)")
    p.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè session đã tồn tại")
    p.add_argument("--dry-run", action="store_true", help="Chỉ in lệnh sẽ chạy")
    p.add_argument("--pairs", nargs="+", default=None, metavar="CASE:SIZE",
                   help="Chỉ chạy các cặp case:size này (thay cho tích cases × sizes), ví dụ challenging:small")
    p.add_argument("--parent-reports", action="store_true",
                   help="Ghi thêm correctness/V<n>_vs_<parent>.json (so trực tiếp parent) và tính vào overall")
    args = p.parse_args(argv)
    if args.runs <= 0:
        p.error("--runs phải là số nguyên dương")
    if args.pairs is not None:
        parsed = []
        for item in args.pairs:
            case, sep, size = item.partition(":")
            if not sep or not case or not size:
                p.error(f"--pairs cần dạng CASE:SIZE, nhận được {item!r}")
            if (case, size) not in parsed:
                parsed.append((case, size))
        args.pairs = parsed
        args.cases = list(dict.fromkeys(c for c, _ in parsed))
        args.sizes = list(dict.fromkeys(s for _, s in parsed))
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.session_id):
        p.error("--session-id chỉ gồm chữ, số, '.', '_' hoặc '-'")
    return args


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Console Windows cp1252 không in được tiếng Việt.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    binary = Path(args.binary).resolve()
    dataset_root = Path(args.dataset_root).resolve()
    session_dir = Path(args.output_root).resolve() / args.session_id
    manifest = load_version_manifest(args.version_manifest)
    if not manifest:
        print(f"[Lỗi] Không đọc được version manifest: {args.version_manifest}")
        return 2
    for v in args.versions:
        if f"V{v}" not in manifest:
            print(f"[Lỗi] V{v} không có trong version_manifest.json")
            return 2
    sizes = args.sizes
    if sizes is None:
        dm = json.loads(Path(args.dataset_manifest).read_text(encoding="utf-8"))
        sizes = list(dm.get("resolutions", {}).keys()) or DEFAULT_SIZES
    # Danh sách cấu hình (case, size) theo thứ tự chạy: mặc định tích cases × sizes như cũ.
    config_pairs = args.pairs if args.pairs is not None else [(c, s) for c in args.cases for s in sizes]

    if args.dry_run:
        for case, size in config_pairs:
            for v in args.versions:
                print(" ".join(build_command(binary, dataset_root / case / f"left_{size}.jpg",
                                             dataset_root / case / f"right_{size}.jpg",
                                             session_dir / f"V{v}" / f"{case}-{size}.png", v, args.runs,
                                             session_dir / f"V{v}" / f"{case}-{size}.json")))
        return 0

    hits = profiler_environment()
    if hits:
        print(f"[Lỗi] Phát hiện môi trường profiler/sanitizer ({hits}); benchmark sạch phải chạy riêng (Mục 20.4.8).")
        return 2
    if not binary.is_file():
        print(f"[Lỗi] Không tìm thấy binary: {binary} (chạy 'make cuda' trước)")
        return 2
    if session_dir.exists() and any(session_dir.iterdir()) and not args.overwrite:
        print(f"[Lỗi] Session đã tồn tại: {session_dir}. Dùng --session-id mới hoặc --overwrite.")
        return 2
    session_dir.mkdir(parents=True, exist_ok=True)

    inputs = [dataset_root / c / f"{side}_{s}.jpg" for c, s in config_pairs for side in ("left", "right")]
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        print(f"[Lỗi] Thiếu ảnh đầu vào: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        return 2
    config = {"versions": args.versions, "cases": args.cases, "sizes": sizes, "runs": args.runs,
              "warmups": 1, "binary_sha256": sha256_file(binary), "timeout_s": args.timeout}
    if args.pairs is not None:  # Chỉ thêm khóa khi dùng --pairs để config_hash của ma trận đầy đủ không đổi.
        config["pairs"] = [f"{c}:{s}" for c, s in config_pairs]
    session = {
        "schema_version": "1.0",
        "session_id": args.session_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **git_info(),
        "source_hash": sha256_tree(source_files()),
        "data_hash": sha256_tree(inputs),
        "config": config,
        "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest(),
        "timing_policy": TIMING_POLICY,
        "compiler_flags": makefile_flags(),
        "environment": {**gpu_info(), "python": sys.version.split()[0], "platform": platform.platform()},
        "version_manifest_sha256": sha256_file(Path(args.version_manifest)),
    }
    vcg.dump_json(session, session_dir / "session.json")
    print("=========================================================")
    print(f"Session {args.session_id} | GPU: {session['environment']['nvidia_smi']}")
    print(f"Source SHA: {session['source_sha']} (dirty={session['source_tree_dirty']})")
    if args.pairs is not None:
        print(f"Ma trận: {len(args.versions)} version × {len(config_pairs)} cặp {config['pairs']}, runs={args.runs}")
    else:
        print(f"Ma trận: {len(args.versions)} version × {len(args.cases)} case × {len(sizes)} size, runs={args.runs}")
    print("=========================================================")

    records = {}
    raw_path = session_dir / "raw_runs.jsonl"
    with open(raw_path, "w", encoding="utf-8") as raw:
        for case, size in config_pairs:
            for v in args.versions:
                rec, data, per_runs = run_config(binary, dataset_root, session_dir, case, size, v,
                                                 args.runs, args.timeout, manifest)
                records[(case, size, v)] = {"rec": rec, "data": data, "per_runs": per_runs}
                base = {"session_id": args.session_id, "case": case, "size": size, "version": f"V{v}",
                        "exit_code": rec.get("exit_code")}
                if per_runs:
                    for pr in per_runs:
                        raw.write(json.dumps({**base, "warmup": False, "run_index": pr["run_index"],
                                              "runs_declared": pr["runs_declared"], "source": "stdout",
                                              "timing_ms": pr["fields_ms"], "status": pr["status"],
                                              "transfer_bytes": pr.get('transfer_bytes'), 'cuda_errors': pr.get('cuda_errors'),
                                              "diagnostics": pr.get("diagnostics")},
                                             ensure_ascii=False) + "\n")
                else:
                    raw.write(json.dumps({**base, "warmup": None, "run_index": None, "source": "not_available",
                                          "per_run_available": False,
                                          "reason": "Binary không in dòng per-run cho version này; "
                                                    "chỉ có aggregate trong metrics JSON",
                                          "status": rec.get("status")}, ensure_ascii=False) + "\n")
                t = (data or {}).get("timing_ms", {})
                e2e = t.get("end_to_end", {}).get("avg")
                s1 = t.get("stage1_preprocess", {}).get("avg")
                s5 = t.get("stage5_ransac", {}).get("avg")
                print(f"  {case:14s} {size:6s} V{v} | {rec['verdict']:7s} | exit={rec.get('exit_code')} | "
                      f"{str(rec.get('status')):14s} | S1={_f(s1)} | S5={_f(s5)} | E2E={_f(e2e)} ms")
                for msg in rec["checks"]:
                    print(f"      - {msg}")

    rows = aggregate(records, manifest)

    # Correctness trước khi công bố speedup (Mục 20.6).
    correctness = {}
    if 0 in args.versions:
        pairs = list(config_pairs)
        for v in args.versions:
            if v == 0:
                continue
            parent = manifest[f"V{v}"]["parent"]
            ref_dir = session_dir / parent if parent not in ("None", "V0") and int(parent[1:]) in args.versions else None
            rep = vcg.compare_dirs(session_dir / "V0", session_dir / f"V{v}", pairs=pairs,
                                   gt_path=Path(args.gt), reference_dir=ref_dir)
            vcg.dump_json(rep, session_dir / "correctness" / f"V{v}_vs_V0.json")
            correctness[f"V{v}"] = rep
            print()
            vcg.print_report(rep)
    else:
        print("[Cảnh báo] Không có V0 trong session: không kiểm correctness và không có speedup_vs_v0.")
    # Tùy chọn (--parent-reports): so trực tiếp Vn với parent V(n-1) đầy đủ SSIM/IoU/status/model.
    parent_correctness = {}
    if args.parent_reports:
        for v in args.versions:
            parent = (manifest.get(f"V{v}") or {}).get("parent")
            if v == 0 or parent in (None, "None", "V0") or int(parent[1:]) not in args.versions:
                continue
            rep = vcg.compare_dirs(session_dir / parent, session_dir / f"V{v}", pairs=list(config_pairs),
                                   gt_path=Path(args.gt))
            vcg.dump_json(rep, session_dir / "correctness" / f"V{v}_vs_{parent}.json")
            parent_correctness[f"V{v}_vs_{parent}"] = rep
            print()
            vcg.print_report(rep)
    for r in rows:
        rep = correctness.get(r["version"])
        r["correctness"] = None if rep is None else next(
            (x["verdict"] for x in rep["rows"] if x["case"] == r["case"] and x["size"] == r["size"]), "NOT_RUN")

    means = by_size_means(rows, args.versions, sizes, args.cases, manifest)
    exec_ok = all(item["rec"]["verdict"] == "PASS" for item in records.values())
    corr_ok = all(rep["overall"] == "PASS" for rep in [*correctness.values(), *parent_correctness.values()])
    result = {"session_id": args.session_id, "overall": "PASS" if exec_ok and corr_ok else "FAIL",
              "exec_ok": exec_ok, "correctness_ok": corr_ok if correctness else None,
              "speedup_formula": {"speedup_vs_v0": "avg_E2E(V0)/avg_E2E(v)",
                                  "speedup_vs_parent": "avg_E2E(parent(v))/avg_E2E(v)",
                                  "kernel_*": "cùng công thức trên kernel_total.avg (nhãn riêng, không thay E2E)"},
              "rows": rows, "by_size_mean_over_cases": means,
              **({"parent_correctness": {k: {"overall": v["overall"], "summary": v.get("summary")}
                                         for k, v in parent_correctness.items()}} if parent_correctness else {}),
              "runs": [item["rec"] for item in records.values()]}
    vcg.dump_json(result, session_dir / "aggregate.json")
    write_csv(rows, session_dir / "aggregate.csv")
    primary = "site2_outdoor"
    try:
        primary = json.loads(Path(args.version_manifest).read_text(encoding="utf-8")).get("primary_speedup_scene", primary)
    except (OSError, json.JSONDecodeError):
        pass
    write_summary_md(session_dir / "summary.md", session, rows, means, correctness, args.versions, sizes, primary,
                     parent_correctness)

    print("\n=== Speedup trung bình trên các case (E2E avg) ===")
    if correctness and not corr_ok:
        print("[Cảnh báo] Correctness chưa PASS: số speedup dưới đây KHÔNG được dùng cho report.")
    for size in sizes:
        parts = []
        for v in args.versions:
            e = means[size][f"V{v}"]
            parts.append(f"V{v}={_f(e.get('end_to_end_avg_mean'), '.2f')}ms"
                         f"(vsV0={_f(e.get('speedup_vs_v0_from_means'), '.2f')}x,"
                         f" vsParent={_f(e.get('speedup_vs_parent_from_means'), '.2f')}x)")
        print(f"  {size:6s} | " + " | ".join(parts))
    print(f"\n[{'OK' if result['overall'] == 'PASS' else 'FAIL'}] Kết quả lưu tại {session_dir}")
    print(f"  raw_runs.jsonl, aggregate.json, aggregate.csv, summary.md, correctness/, logs/")
    return 0 if result["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
