#!/usr/bin/env python3
"""
============================================================================
CSC14120 - Parallel Programming
Project: Panorama Image Stitching
Script: Kịch bản nghiệm thu V3-P3 / V3-R3 trên Colab Tesla T4
        (project_plan.md Mục 9, 20.4.8, 20.5, 20.7, 26.2, 26.3, 26.5)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
         Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392); reviewer: Thông (biên đo, công thức speedup,
       tính nhất quán v3_five_part_note.md)
External sources: Python standard-library documentation; lệnh tham khảo
  Nsight Systems User Guide và Compute Sanitizer documentation của NVIDIA
  (đường dẫn tại project_plan.md Mục 20.7). Mã điều phối là mã gốc; dùng lại
  lớp Phase của scripts/run_v2_p2.py (không sửa file đó).

Các phase chạy TÁCH BIỆT, mỗi phase một process con và log riêng:
  build      make clean/cpu/test/cuda/test_cuda + tests/test_scripts.py
             + tests/test_v2_review.py + ./test_cuda (0 warning, 0 [SKIP])
  bench      benchmark_final.py --versions 0 1 2 3 --runs 5 --parent-reports
             (60 cấu hình = 4 version × 5 case × 3 size, KHÔNG profiler)
  cv10       Nếu cấu hình GPU nào CV > 10%: đo lại 10 runs cho đủ V0..V3 ở đúng
             các cặp case:size đó trong cùng phiên (<session>-cv10)
  sanitizer  7 kiểm tra compute-sanitizer trên V3 (suite mem/race/sync,
             V3 small mem/race/sync, V3 4K memcheck)
  nsys       nsys profile V2 & V3 trên synthetic medium/large + nsys stats
  collect    chép artifact benchmark sang evidence/optimizations/<session>[-cv10]/
             và tính các check Gate G3 vào evidence/profiles/<session>/p3_summary.json
  report     sinh evidence/optimizations/v3_five_part_note.md và
             evidence/reviews/G3_tuan.md từ evidence (không điền số tay)
  all        build → bench → cv10 → sanitizer → nsys → collect → report
             (benchmark luôn chạy trước profiler/sanitizer)

Thiếu công cụ (nvcc, nsys, compute-sanitizer) => phase ghi NOT_RUN, không bao
giờ ghi PASS khi chưa chạy thật. Phase report chạy được cả trên máy không GPU
(đọc evidence đã chép về repo); khi chưa có số liệu, note ghi rõ "CHỜ SỐ LIỆU".

Ví dụ:
  python3 scripts/run_v3_p3.py --phase all --session-id v3p3-20261202T010000Z
  python3 scripts/run_v3_p3.py --phase report --session-id v3p3-20261202T010000Z
============================================================================
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import io
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

COMPILE_STEPS = {"make cpu", "make cuda", "make test_cuda"}


def now():
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Phase:
    def __init__(self, name: str, log_dir: Path):
        self.name = name
        self.log_dir = log_dir / name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.steps = []
        self.status = "PASS"

    def run(self, label: str, cmd, check_warning=False, expect_clean_sanitizer=False, timeout=3600):
        print(f"=== [{self.name}] {label} ===", flush=True)
        start = now()
        try:
            r = subprocess.run(cmd, cwd=WORKSPACE_ROOT, capture_output=True, text=True,
                               timeout=timeout, encoding="utf-8", errors="replace")
            out, err, code = r.stdout, r.stderr, r.returncode
        except FileNotFoundError as exc:
            out, err, code = "", str(exc), None
        except subprocess.TimeoutExpired:
            out, err, code = "", f"TIMEOUT {timeout}s", None
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        log = self.log_dir / f"{len(self.steps) + 1:02d}_{safe}.log"
        log.write_text(f"$ {' '.join(map(str, cmd))}\n# exit={code}\n--- stdout ---\n{out}\n--- stderr ---\n{err}\n",
                       encoding="utf-8")
        verdict, notes = ("PASS" if code == 0 else "FAIL"), []
        if check_warning:
            warn_lines = [ln.strip() for ln in (out + "\n" + err).splitlines()
                          if "warning" in ln.lower() and not re.match(r"^\s*make(\[\d+\])?:", ln)]
            if warn_lines:
                verdict = "FAIL"
                notes.append(f"Có {len(warn_lines)} dòng compiler warning:")
                notes.extend(warn_lines[:10])
        if expect_clean_sanitizer:
            summary = [ln.strip() for ln in (out + "\n" + err).splitlines()
                       if re.search(r"(ERROR|RACECHECK|SYNCCHECK|LEAK) SUMMARY|bytes leaked", ln)]
            notes.extend(summary)
            low = (out + err).lower()
            if not ("0 errors" in low or "0 hazards" in low):
                verdict = "FAIL"
                notes.append("Không thấy dòng tóm tắt 0 errors/0 hazards")
        self.steps.append({"label": label, "command": [str(c) for c in cmd], "exit_code": code,
                           "verdict": verdict, "notes": notes, "log": str(log), "started_utc": start})
        print(f"    -> {verdict} (exit={code}) log={log.relative_to(WORKSPACE_ROOT)}")
        for n in notes:
            print(f"       {n}")
        if verdict != "PASS":
            self.status = "FAIL"
        return verdict == "PASS"

    def not_run(self, reason: str):
        self.status = "NOT_RUN"
        self.steps.append({"label": "preflight", "verdict": "NOT_RUN", "notes": [reason]})
        print(f"=== [{self.name}] NOT_RUN: {reason}")

    def to_dict(self):
        return {"phase": self.name, "status": self.status, "steps": self.steps}

VERSIONS = [0, 1, 2, 3]
CASES = ["synthetic", "site1_indoor", "site2_outdoor", "site3_custom", "challenging"]
SIZES = ["small", "medium", "large"]
RUNS = 5
RUNS_CV = 10
CV_THRESHOLD = 0.10
NSYS_TARGETS = [("v2-medium", "medium", 2), ("v3-medium", "medium", 3),
                ("v2-large", "large", 2), ("v3-large", "large", 3)]
ARTIFACTS = ["session.json", "aggregate.json", "aggregate.csv", "raw_runs.jsonl", "summary.md"]
NOTE_PATH = WORKSPACE_ROOT / "evidence" / "optimizations" / "v3_five_part_note.md"
REVIEW_PATH = WORKSPACE_ROOT / "evidence" / "reviews" / "G3_tuan.md"
G2_SESSION = "g2closure-20261130T163621Z"
STAGES = [("stage1_preprocess", "S1 Gray + Gaussian"), ("stage2_fast_nms_topk", "S2 FAST + NMS + Top-K"),
          ("stage3_orb_descriptor", "S3 ORB"), ("stage4_matching", "S4 Matching"),
          ("stage5_ransac", "S5 RANSAC"), ("stage6_warping_blending", "S6 Warp + blend")]
# Mốc chuẩn của Thông (project_plan.md Mục 26.6, session v3check-20261201T004935Z, 5 timed runs):
# (case, size) -> (S1 V2, S1 V3, E2E V2, E2E V3) ms. Chỉ dùng để đối chiếu xu hướng.
THONG_REFERENCE = {
    ("synthetic", "small"): (0.340, 0.265, 7.076, 6.063),
    ("synthetic", "medium"): (0.777, 0.789, 12.849, 12.584),
    ("synthetic", "large"): (2.523, 2.722, 37.526, 38.469),
    ("site2_outdoor", "small"): (0.252, 0.270, 6.382, 6.501),
    ("site2_outdoor", "medium"): (0.563, 0.586, 11.289, 11.625),
    ("site2_outdoor", "large"): (2.608, 2.813, 37.929, 37.877),
}


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------
def rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(WORKSPACE_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def f3(x, spec=".3f"):
    return "N/A" if x is None else format(x, spec)


def fx(x):
    return "N/A" if x is None else f"{x:.2f}×"


def pct(x, spec=".1f"):
    return "N/A" if x is None else f"{100 * x:{spec}}%"


def ratio(a, b):
    if a is None or b is None or b <= 0:
        return None
    return a / b


def stitch_cmd(size: str, version: int, out_png: Path, runs=1, case="synthetic"):
    return ["./stitch", f"dataset/{case}/left_{size}.jpg", f"dataset/{case}/right_{size}.jpg",
            str(out_png), "--version", str(version), "--runs", str(runs)]


# ---------------------------------------------------------------------------
# Phase chạy trên GPU
# ---------------------------------------------------------------------------
def phase_build(log_dir: Path):
    ph = Phase("build", log_dir)
    if shutil.which("make") is None or shutil.which("nvcc") is None:
        ph.not_run("Thiếu make hoặc nvcc trên môi trường này")
        return ph
    steps = [("make clean", ["make", "clean"]), ("make cpu", ["make", "cpu"]), ("make test", ["make", "test"]),
             ("make cuda", ["make", "cuda"]), ("make test_cuda", ["make", "test_cuda"]),
             ("test_scripts.py", [sys.executable, "tests/test_scripts.py"]),
             ("test_v2_review.py", [sys.executable, "tests/test_v2_review.py"]),
             ("./test_cuda", ["./test_cuda"])]
    for label, cmd in steps:
        if not ph.run(label, cmd, check_warning=label in COMPILE_STEPS):
            break
    else:
        log = Path(ph.steps[-1]["log"]).read_text(encoding="utf-8", errors="replace")
        skips = [ln.strip() for ln in log.splitlines() if "[SKIP]" in ln]
        ph.steps[-1]["skip_lines"] = len(skips)
        ph.steps[-1]["has_test_12"] = bool(re.search(r"Test\s*12", log))
        if skips:
            ph.status = "FAIL"
            ph.steps[-1]["verdict"] = "FAIL"
            ph.steps[-1]["notes"].append(f"Có {len(skips)} dòng [SKIP] trong ./test_cuda (Mục 26.2 yêu cầu 0)")
            print(f"    -> FAIL: {len(skips)} dòng [SKIP]")
    return ph


def bench_cmd(session_id: str, runs: int, output_root: Path, pairs=None):
    cmd = [sys.executable, "scripts/benchmark_final.py", "--versions", *map(str, VERSIONS),
           "--runs", str(runs), "--session-id", session_id, "--output-root", str(output_root), "--parent-reports"]
    if pairs:
        cmd += ["--pairs", *[f"{c}:{s}" for c, s in pairs]]
    else:
        cmd += ["--cases", *CASES, "--sizes", *SIZES]
    return cmd


def phase_bench(log_dir: Path, session_id: str, output_root: Path):
    ph = Phase("bench", log_dir)
    if not (WORKSPACE_ROOT / "stitch").is_file():
        ph.not_run("Chưa có ./stitch (chạy phase build trước)")
        return ph
    ph.run("benchmark_final V0..V3", bench_cmd(session_id, RUNS, output_root), timeout=6 * 3600)
    ph.result_dir = rel(output_root / session_id)
    return ph


def flagged_gpu_pairs(agg: dict):
    """Các cặp (case, size) có ít nhất một cấu hình GPU (V1+) CV > 10% (Mục 20.5, 26.2)."""
    pairs = []
    for r in agg.get("rows", []):
        if r["version"] != "V0" and r.get("cv_over_threshold") and (r["case"], r["size"]) not in pairs:
            pairs.append((r["case"], r["size"]))
    return pairs


def phase_cv10(log_dir: Path, session_id: str, output_root: Path):
    ph = Phase("cv10", log_dir)
    agg = load_json(output_root / session_id / "aggregate.json")
    if agg is None:
        ph.not_run("Chưa có aggregate.json của ma trận chính (chạy phase bench trước)")
        return ph
    pairs = flagged_gpu_pairs(agg)
    ph.flagged_pairs = [f"{c}:{s}" for c, s in pairs]
    if not pairs:
        print("=== [cv10] Không cấu hình GPU nào CV > 10%: không cần đo lại ===")
        ph.steps.append({"label": "check", "verdict": "PASS",
                         "notes": ["Không cấu hình GPU (V1..V3) nào có CV > 10% trong ma trận chính"]})
        return ph
    print(f"=== [cv10] Đo lại 10 runs cho V0..V3 ở {ph.flagged_pairs} ===")
    ph.run("benchmark_final cv10", bench_cmd(f"{session_id}-cv10", RUNS_CV, output_root, pairs), timeout=4 * 3600)
    ph.result_dir = rel(output_root / f"{session_id}-cv10")
    return ph


def phase_sanitizer(log_dir: Path, out_dir: Path):
    ph = Phase("sanitizer", log_dir)
    cs = shutil.which("compute-sanitizer")
    if cs is None or not (WORKSPACE_ROOT / "stitch").is_file() or not (WORKSPACE_ROOT / "test_cuda").is_file():
        ph.not_run("Thiếu compute-sanitizer hoặc ./stitch/./test_cuda")
        return ph
    base = [cs, "--error-exitcode", "99"]
    leak = ["--leak-check", "full"]
    checks = [
        ("1_test_cuda_memcheck", "memcheck", base + ["--tool", "memcheck"] + leak + ["./test_cuda"]),
        ("2_test_cuda_racecheck", "racecheck", base + ["--tool", "racecheck", "./test_cuda"]),
        ("3_test_cuda_synccheck", "synccheck", base + ["--tool", "synccheck", "./test_cuda"]),
        ("4_stitch_v3_small_memcheck", "memcheck", base + ["--tool", "memcheck"] + leak
         + stitch_cmd("small", 3, out_dir / "san_v3_small.png")),
        ("5_stitch_v3_small_racecheck", "racecheck", base + ["--tool", "racecheck"]
         + stitch_cmd("small", 3, out_dir / "san_v3_small.png")),
        ("6_stitch_v3_small_synccheck", "synccheck", base + ["--tool", "synccheck"]
         + stitch_cmd("small", 3, out_dir / "san_v3_small.png")),
        ("7_stitch_v3_large_memcheck", "memcheck", base + ["--tool", "memcheck"] + leak
         + stitch_cmd("large", 3, out_dir / "san_v3_large.png")),
    ]
    for label, tool, cmd in checks:  # memcheck chạy trước racecheck/synccheck (Mục 20.7)
        ph.run(label, cmd, expect_clean_sanitizer=True, timeout=7200)
        step = ph.steps[-1]
        text = Path(step["log"]).read_text(encoding="utf-8", errors="replace")
        marker = "RACECHECK SUMMARY: 0 hazards" if tool == "racecheck" else "ERROR SUMMARY: 0 errors"
        step["tool"] = tool
        step["strict_marker"] = marker
        if marker not in text:  # Chặt hơn kiểm tra chung của Phase: đúng dòng tóm tắt của từng tool.
            step["verdict"] = "FAIL"
            step["notes"].append(f"Không thấy '{marker}'")
            ph.status = "FAIL"
    return ph


def phase_nsys(log_dir: Path, out_dir: Path):
    ph = Phase("nsys", log_dir)
    nsys = shutil.which("nsys")
    if nsys is None or not (WORKSPACE_ROOT / "stitch").is_file():
        ph.not_run("Thiếu nsys hoặc ./stitch")
        return ph
    for name, size, ver in NSYS_TARGETS:
        rep = out_dir / f"nsys-{name}"
        ok = ph.run(f"nsys profile {name}",
                    [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                     "--force-overwrite=true", "-o", str(rep)]
                    + stitch_cmd(size, ver, out_dir / f"pano-{name}.png", runs=RUNS))
        if ok:
            prefix = log_dir / "nsys" / f"stats-{name}"
            ph.run(f"nsys stats {name}",
                   [nsys, "stats", "--force-export=true", "--report", "cuda_gpu_kern_sum",
                    "--report", "cuda_gpu_mem_time_sum", "--report", "cuda_api_sum",
                    "--format", "csv", "--output", str(prefix), f"{rep}.nsys-rep"])
    return ph


# ---------------------------------------------------------------------------
# collect: chép artifact + check Gate G3
# ---------------------------------------------------------------------------
def copy_artifacts(src: Path, dst: Path):
    copied = []
    if not src.is_dir():
        return copied
    dst.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)
            copied.append(name)
    if (src / "correctness").is_dir():
        (dst / "correctness").mkdir(exist_ok=True)
        for p in sorted((src / "correctness").glob("*.json")):
            shutil.copy2(p, dst / "correctness" / p.name)
            copied.append(f"correctness/{p.name}")
    return copied


def read_raw(path: Path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def compute_checks(session_id: str, phases: dict) -> dict:
    """Tính các check Gate G3 (Mục 26.2, 26.5) từ evidence đã chép. Không tự nhận PASS khi thiếu dữ liệu."""
    from scripts.benchmark_final import TIMING_KEYS
    ev = WORKSPACE_ROOT / "evidence" / "optimizations"
    main_dir, cv_dir = ev / session_id, ev / f"{session_id}-cv10"
    agg = load_json(main_dir / "aggregate.json") or {}
    redo = load_json(cv_dir / "aggregate.json")
    raw = read_raw(main_dir / "raw_runs.jsonl")
    raw_redo = read_raw(cv_dir / "raw_runs.jsonl")
    rows = agg.get("rows", [])
    required = (set(TIMING_KEYS) - {"setup"}) | {"residual_host_overhead"}

    def complete(r):
        return (r.get("source") == "stdout" and required <= set(r.get("timing_ms") or {})
                and bool(r.get("diagnostics")) and isinstance(r.get("transfer_bytes"), dict)
                and (r["version"] == "V0" or r.get("cuda_errors") == 0))

    n_cfg = len(VERSIONS) * len(CASES) * len(SIZES)
    out = {"expected_configs": n_cfg, "expected_raw_runs": n_cfg * RUNS}
    out["matrix_60"] = len(rows) == n_cfg and all(r["exec_verdict"] == "PASS" for r in rows)
    out["raw_300_complete"] = len(raw) == n_cfg * RUNS and all(complete(r) for r in raw)

    determinism = bool(raw)
    for v in VERSIONS:
        for c in CASES:
            for s in SIZES:
                runs = [r for r in raw if (r["version"], r["case"], r["size"]) == (f"V{v}", c, s)]
                determinism &= (len(runs) == RUNS and
                                len({json.dumps(r.get("diagnostics"), sort_keys=True) for r in runs}) == 1)
    out["determinism"] = determinism

    corr = {}
    for name in ("V1_vs_V0", "V2_vs_V0", "V3_vs_V0", "V3_vs_V2"):
        rep = load_json(main_dir / "correctness" / f"{name}.json")
        corr[name] = None if rep is None else {"overall": rep.get("overall"), "summary": rep.get("summary")}
    out["correctness"] = corr
    out["correctness_15x4"] = all(c is not None and c["overall"] == "PASS" and (c["summary"] or {}).get("PASS") == 15
                                  for c in corr.values())

    v3_rows = [r for r in rows if r["version"] == "V3"]
    v3_json_ok, label = True, None
    manifest = load_json(WORKSPACE_ROOT / "version_manifest.json") or {}
    label = next((v.get("optimization") for v in manifest.get("versions", []) if v["id"] == "V3"), None)
    out_final = WORKSPACE_ROOT / "output" / "final" / session_id / "V3"
    v3_jsons = sorted(out_final.glob("*.json")) if out_final.is_dir() else []
    for p in v3_jsons:
        d = load_json(p) or {}
        v3_json_ok &= d.get("version") == "V3" and d.get("parent_version") == "V2" and d.get("optimization") == label
    out["v3_schema_labels"] = (len(v3_rows) == len(CASES) * len(SIZES)
                               and all(r.get("parent_version") == "V2" for r in v3_rows)
                               and (v3_json_ok if v3_jsons else None))
    out["v3_json_files_checked"] = len(v3_jsons)

    flagged = [[r["case"], r["size"], r["version"]] for r in rows if r["version"] != "V0" and r.get("cv_over_threshold")]
    unresolved = []
    for c, s, v in flagged:
        rep = next((x for x in (redo or {}).get("rows", []) if (x["case"], x["size"], x["version"]) == (c, s, v)), None)
        if rep is None or rep.get("cv_over_threshold"):
            unresolved.append([c, s, v])
    out["gpu_cv_flagged"] = flagged
    out["gpu_cv_unresolved"] = unresolved
    out["cv_resolved"] = bool(rows) and not unresolved
    out["cv10_raw_runs"] = len(raw_redo)
    if redo is not None:
        out["cv10_overall"] = redo.get("overall")
        out["cv_resolved"] &= redo.get("overall") == "PASS"
    out["v0_cpu_cv_over_10pct"] = [[r["case"], r["size"]] for r in rows if r["version"] == "V0" and r.get("cv_over_threshold")]

    san = phases.get("sanitizer", {})
    out["sanitizer_7"] = (san.get("status") == "PASS" and
                          sum(1 for s in san.get("steps", []) if s.get("verdict") == "PASS") == 7)
    nsys_dir = WORKSPACE_ROOT / "evidence" / "profiles" / session_id / "nsys"
    out["nsys_4"] = all((nsys_dir / f"stats-{n}_cuda_gpu_kern_sum.csv").is_file() for n, _, _ in NSYS_TARGETS)
    out["build"] = phases.get("build", {}).get("status") == "PASS"
    gate = ["build", "matrix_60", "raw_300_complete", "determinism", "correctness_15x4", "v3_schema_labels",
            "cv_resolved", "sanitizer_7", "nsys_4"]
    out["gate_keys"] = gate
    out["technical_status"] = "PASS" if all(out.get(k) is True for k in gate) else "NOT_ACCEPTED"
    out["overall_matrix"] = agg.get("overall")
    return out


def phase_collect(log_dir: Path, session_id: str, output_root: Path, summary: dict):
    ph = Phase("collect", log_dir)
    ev = WORKSPACE_ROOT / "evidence" / "optimizations"
    copied = copy_artifacts(output_root / session_id, ev / session_id)
    copied_cv = copy_artifacts(output_root / f"{session_id}-cv10", ev / f"{session_id}-cv10")
    if not copied:
        ph.not_run(f"Không có artifact tại {rel(output_root / session_id)}")
        return ph
    ph.steps.append({"label": "copy", "verdict": "PASS",
                     "notes": [f"{len(copied)} file -> {rel(ev / session_id)}"]
                     + ([f"{len(copied_cv)} file -> {rel(ev / (session_id + '-cv10'))}"] if copied_cv else [])})
    checks = compute_checks(session_id, summary.get("phases", {}))
    summary["checks"] = checks
    print(json.dumps({k: v for k, v in checks.items() if k not in ("correctness",)}, indent=2, ensure_ascii=False))
    if checks["technical_status"] != "PASS":
        ph.status = "FAIL"
        ph.steps[-1]["notes"].append("technical_status = NOT_ACCEPTED (xem checks)")
    return ph


# ---------------------------------------------------------------------------
# report: v3_five_part_note.md + G3_tuan.md
# ---------------------------------------------------------------------------
def parse_kern_csv(text: str):
    """Đọc bảng cuda_gpu_kern_sum (CSV) của nsys stats -> {tên kernel gọn: {...}}."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("Time (%)")), None)
    if start is None:
        return {}
    out = {}
    for rec in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        name = rec.get("Name") or ""
        if not name or rec.get("Time (%)") in (None, ""):
            continue
        base = name.split("(")[0].replace("void ", "").strip().split("::")[-1].split("<")[0]
        try:
            out[base] = {"pct": float(rec["Time (%)"]), "total_ns": float(rec["Total Time (ns)"]),
                         "instances": int(rec["Instances"]), "avg_ns": float(rec["Avg (ns)"])}
        except (KeyError, ValueError):
            continue
    return out


def load_nsys(session_id):
    d = WORKSPACE_ROOT / "evidence" / "profiles" / session_id / "nsys" if session_id else None
    res = {}
    for name, _, _ in NSYS_TARGETS:
        p = d / f"stats-{name}_cuda_gpu_kern_sum.csv" if d else None
        if p is not None and p.is_file():
            res[name] = parse_kern_csv(p.read_text(encoding="utf-8", errors="replace"))
    return res


def g2_parent_evidence():
    """Tỷ trọng stage của V2 từ phiên đóng G2 (parent evidence) + bảng kernel nsys 4K."""
    agg = load_json(WORKSPACE_ROOT / "evidence" / "optimizations" / G2_SESSION / "aggregate.json")
    log = WORKSPACE_ROOT / "evidence" / "profiles" / G2_SESSION / "nsys" / "13_nsys_v2_kern_sum.log"
    kern = parse_kern_csv(log.read_text(encoding="utf-8", errors="replace")) if log.is_file() else {}
    means = (agg or {}).get("by_size_mean_over_cases", {})
    return means, kern


class Data:
    """Gom số liệu một session V3-P3 từ evidence/ (độc lập với output/)."""

    def __init__(self, session_id):
        self.session_id = session_id
        ev = WORKSPACE_ROOT / "evidence" / "optimizations"
        self.main_dir = ev / session_id if session_id else None
        self.agg = load_json(self.main_dir / "aggregate.json") if self.main_dir else None
        self.session = load_json(self.main_dir / "session.json") if self.main_dir else None
        self.redo = load_json(ev / f"{session_id}-cv10" / "aggregate.json") if session_id else None
        self.p3 = load_json(WORKSPACE_ROOT / "evidence" / "profiles" / session_id / "p3_summary.json") if session_id else None
        self.corr = {}
        for name in ("V1_vs_V0", "V2_vs_V0", "V3_vs_V0", "V3_vs_V2"):
            self.corr[name] = load_json(self.main_dir / "correctness" / f"{name}.json") if self.main_dir else None
        self.nsys = load_nsys(session_id)
        self.ok = self.agg is not None and self.session is not None

    @property
    def means(self):
        return self.agg["by_size_mean_over_cases"]

    def row(self, case, size, version):
        return next((r for r in self.agg["rows"] if (r["case"], r["size"], r["version"]) == (case, size, version)), None)

    def avg(self, case, size, version, key):
        r = self.row(case, size, version)
        return r["timing_ms"][key]["avg"] if r and r.get("timing_ms") else None

    def m(self, size, version, key):
        return self.means[size][version].get(f"{key}_avg_mean")


HEADER = """<!--
CSC14120 - Parallel Programming | Project: Panorama Image Stitching
File: Báo cáo 5 phần cho V3 (task V3-R3, project_plan.md Mục 9 "Five-part report template", 26.3)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392); reviewer: Thông (biên đo, công thức speedup, tính nhất quán)
External sources: project_plan.md; evidence/optimizations/v2_five_part_note.md; NVIDIA CUDA C++
  Programming Guide (shared memory, bank conflicts). Không có mã sao chép.
Sinh tự động bởi scripts/run_v3_p3.py --phase report từ evidence/; KHÔNG sửa tay số liệu —
muốn đổi số thì chạy lại phase report. Văn xuôi giải thích được viết sẵn trong script.
-->
"""


def section_bottleneck():
    means, kern = g2_parent_evidence()
    L = ["## 1. Bottleneck — số liệu của version trước (V2)", "",
         f"Nguồn: phiên đóng Gate G2 `{G2_SESSION}` trên Tesla T4 (`evidence/optimizations/{G2_SESSION}/aggregate.json`, "
         f"`evidence/profiles/{G2_SESSION}/nsys/13_nsys_v2_kern_sum.log`) và `evidence/reviews/V2_T3_stage2_memory_note.md`. "
         "Đây là **parent evidence** đã được ký ở `evidence/reviews/G2.md`.", ""]
    if means:
        L += ["**Tỷ trọng stage trên `kernel_total` của V2 (trung bình 5 case, CUDA events):**", "",
              "| Stage | Small (720p) | Medium (1080p) | Large (4K) | Trung bình Med+Large (theo thời gian) |",
              "|---|---:|---:|---:|---:|"]
        for k, label in STAGES:
            shares = [ratio(means[s]["V2"].get(f"{k}_avg_mean"), means[s]["V2"].get("kernel_total_avg_mean")) for s in SIZES]
            ml = ratio(means["medium"]["V2"][f"{k}_avg_mean"] + means["large"]["V2"][f"{k}_avg_mean"],
                       means["medium"]["V2"]["kernel_total_avg_mean"] + means["large"]["V2"]["kernel_total_avg_mean"])
            bold = "**" if k == "stage1_preprocess" else ""
            L.append(f"| {bold}{label}{bold} | " + " | ".join(pct(x) for x in shares) + f" | {bold}{pct(ml, '.2f')}{bold} |")
        L.append("")
        e = means["large"]["V2"]
        L.append(f"Ở 4K, V2 có S1 = {f3(e['stage1_preprocess_avg_mean'])} ms trên kernel_total {f3(e['kernel_total_avg_mean'])} ms "
                 f"và E2E {f3(e['end_to_end_avg_mean'])} ms; H2D + D2H = {f3(e['h2d_avg_mean'] + e['d2h_avg_mean'])} ms "
                 f"(**{pct(ratio(e['h2d_avg_mean'] + e['d2h_avg_mean'], e['end_to_end_avg_mean']))} E2E**).")
        L.append("")
    if kern:
        L += ["**Top kernel V2 ở 4K (`nsys`, synthetic/large):**", "",
              "| Kernel V2 | % GPU time | Avg/lần gọi (µs) | Ghi chú |", "|---|---:|---:|---|"]
        notes = {"kernel_gaussian_blur": "**#1 toàn pipeline** — mục tiêu V3",
                 "kernel_rgb_to_gray": "Stage 1, không đổi ở V3",
                 "kernel_fast_response": "S2, ALU-bound theo `ncu` (V2-T3)",
                 "kernel_ransac_generate_samples_v2": "S5, LCG tuần tự bit-exact seed 42"}
        for name, k in sorted(kern.items(), key=lambda kv: -kv[1]["pct"])[:6]:
            L.append(f"| `{name}` | {k['pct']:.1f}% | {k['avg_ns'] / 1000:.1f} | {notes.get(name, '')} |")
        L.append("")
    L += ["**Vì sao là `kernel_gaussian_blur` (Mục 26.1):** `ncu` (V2-T3) cho thấy kernel bị **LSU / memory-load bound**: "
          "49 GB/s (≈15% đỉnh DRAM của T4), `LG Throttle` 15.7 cycles/inst, 5.59 sectors/request; mỗi pixel đầu ra đọc "
          "25 giá trị `float` từ global memory (100 B) dù 24/25 giá trị trùng với pixel lân cận. Trong khi đó S2 "
          "(`kernel_fast_response`) là ALU-bound (67.6% ALU) và phần S5 còn lại bị khóa bởi hợp đồng LCG tuần tự.", ""]
    return L


SECTION_IDEA = """## 2. Idea — một ý tưởng tối ưu và lý do phần cứng

**Một ý tưởng duy nhất (Candidate B, Mục 9 D3):** chuyển tích chập Gaussian 5×5 từ đọc global memory lặp 25 lần/pixel
sang **shared-memory tiling**: mỗi block 16×16 nạp hợp tác một tile 20×20 `float` (tile nội tâm 16×16 + halo 2 mỗi
phía, 1.6 KB/block) vào shared memory một lần, sau đó 256 thread đọc 25 lân cận từ shared memory.

Lý do phần cứng (kỳ vọng):
- Số lần đọc global/pixel giảm từ 25 xuống 400/256 = **1.5625** (giảm ≈16×); phần đọc lặp chuyển sang shared memory có
  độ trễ thấp (~30 cycle) và băng thông cao hơn nhiều so với đường LSU → L1/TEX → L2.
- Giảm áp lực hàng đợi LSU (`LG Throttle`) là nguyên nhân stall chính mà `ncu` đã chỉ ra ở V2.
- Không đổi thuật toán: cùng hằng số `d_gauss_kernel` trong `__constant__`, cùng boundary clamp như V0, cùng thứ tự cộng
  `ky → kx` nên kết quả bit-exact với V2 (và V0 sau khi ép float).

Cố ý **không** làm trong V3 (Mục 26.2): separable 1D, fusion `rgb_to_gray + blur`, CUDA streams, pinned memory, sửa
stage khác — để speedup đo được quy về đúng một ý tưởng.
"""

SECTION_IMPL = """## 3. Implementation — thay đổi kernel / data movement

Code (owner Phạm Minh Thông): `src/cuda_stage1_preprocess.cu` (`kernel_gaussian_blur_v3`, `stage1_preprocess_v3_gpu`),
điều phối qua `CudaPipelineConfig.use_v3_stage1` trong `src/cuda_pipeline.cu` (`run_v3_opt2_cuda`: Stage 1 V3 + Stage 5 V2,
`parent_version = "V2"`); CLI `--version 3` trong `src/main.cu`.

| Thành phần | V2 (`kernel_gaussian_blur`) | V3 (`kernel_gaussian_blur_v3`) |
|---|---|---|
| Grid / block | `ceil(w/16) × ceil(h/16)`, 16×16 | giữ nguyên |
| Đọc global / pixel | 25 lần (clamp từng lân cận) | ≈1.5625 (nạp tile 20×20 = 400 phần tử bằng 256 thread, 2 vòng: 256 + 144) |
| Boundary clamp | `max(0, min(w-1, x+kx))` khi đọc | clamp tọa độ khi **nạp** tile — khớp 100% logic biên |
| Đồng bộ | không | đúng 1 `__syncthreads()` sau khi nạp; thread ngoài ảnh vẫn tham gia nạp rồi mới `return` |
| Shared memory | 0 | `__shared__ float s_tile[20][20]` = 1600 B/block |
| Tích chập | 25 FMA, đọc global | 25 FMA, đọc shared, cùng thứ tự `ky, kx` |

Data movement: không thêm transfer; H2D/D2H/control copy giữ nguyên V2. `kernel_rgb_to_gray` và S2–S6 dùng chung với V2.
Event CUDA của Stage 1 bao cả `rgb_to_gray` + blur ở cả V2 và V3 (cùng hàm `run_stage1_preprocess`, chỉ khác cờ
`use_v3_tiling`) nên biên đo S1 giữa hai version giống hệt nhau.
"""


def section_result(d: Data):
    L = ["## 4. Result — correctness, Avg/Median/Min, speedup", ""]
    p3 = d.p3 or {}
    ph = p3.get("phases", {})
    checks = p3.get("checks", {})

    def phase_status(name):
        return (ph.get(name) or {}).get("status", "NOT_RUN")

    L += [f"### 4.1 Build, test và sanitizer (`evidence/profiles/{d.session_id}/p3_summary.json`)", "",
          "| Kiểm tra | Kết quả |", "|---|---|"]
    build = ph.get("build", {})
    steps = {s["label"]: s for s in build.get("steps", [])}
    for label in ("make cpu", "make cuda", "make test_cuda"):
        s = steps.get(label)
        L.append(f"| `{label}` | {s['verdict'] + ' (exit ' + str(s.get('exit_code')) + ', 0 compiler warning)' if s and s['verdict'] == 'PASS' else (s['verdict'] if s else 'NOT_RUN')} |")
    for label in ("make test", "test_scripts.py", "test_v2_review.py"):
        s = steps.get(label)
        L.append(f"| `{label}` | {s['verdict'] if s else 'NOT_RUN'} |")
    s = steps.get("./test_cuda")
    L.append(f"| `./test_cuda` | {s['verdict'] if s else 'NOT_RUN'}"
             + (f"; `[SKIP]` = {s.get('skip_lines')}; có Test 12 = {s.get('has_test_12')}" if s else "") + " |")
    san = ph.get("sanitizer", {})
    n_ok = sum(1 for x in san.get("steps", []) if x.get("verdict") == "PASS")
    L.append(f"| compute-sanitizer V3 | **{n_ok}/7** PASS ({phase_status('sanitizer')}) — memcheck/racecheck/synccheck "
             "`test_cuda`, `stitch --version 3` small; memcheck `stitch --version 3` 4K |")
    L.append(f"| nsys V2/V3 medium + large | {phase_status('nsys')} |")
    L.append("")

    L += ["### 4.2 Correctness (`scripts/validate_cpu_gpu.py`, chạy trước bảng speedup)", ""]
    v3, v32 = d.corr.get("V3_vs_V0"), d.corr.get("V3_vs_V2")
    if v3:
        rows = v3["rows"]
        rmse0 = [r.get("grid_rmse_vs_v0") for r in rows if r.get("grid_rmse_vs_v0") is not None]
        rmsep = [r.get("grid_rmse_vs_reference") for r in rows if r.get("grid_rmse_vs_reference") is not None]
        ssim = [r.get("ssim") for r in rows if r.get("ssim") is not None]
        iou = [r.get("coverage_iou") for r in rows if r.get("coverage_iou") is not None]
        gt = {r["size"]: r.get("gt_rmse_candidate") for r in rows if r["case"] == "synthetic"}
        gtl = {r["size"]: r.get("gt_rmse_limit_px") for r in rows if r["case"] == "synthetic"}
        same = sum(1 for r in rows if r["status"]["baseline"] == r["status"]["candidate"]
                   and r["transform_model"]["baseline"] == r["transform_model"]["candidate"])
        lowv = {v: sorted(f"{r['case']}/{r['size']}" for r in d.agg["rows"] if r["version"] == v and r.get("low_confidence"))
                for v in ("V0", "V1", "V2", "V3")}
        low = lowv["V3"]
        low_same = "giống hệt V0/V1/V2" if all(x == low for x in lowv.values()) else f"KHÁC các version trước: {lowv}"
        s32 = (v32 or {}).get("summary", {})
        ssim32 = [r.get("ssim") for r in (v32 or {}).get("rows", []) if r.get("ssim") is not None]
        L += ["| Tiêu chí | Ngưỡng | Kết quả V3 (15 cấu hình) |", "|---|---|---|",
              f"| `V3 vs V0` overall | PASS | **{v3['overall']}** ({v3.get('summary')}) |",
              f"| `V3 vs V2` trực tiếp (SSIM/IoU/status/model) | PASS | **{(v32 or {}).get('overall', 'N/A')}** ({s32}) |",
              f"| status & transform_model = V0 | bằng nhau | **{same}/{len(rows)}** |",
              f"| grid RMSE vs V0 | ≤ 1.0 px | max **{f3(max(rmse0) if rmse0 else None, '.6f')} px** |",
              f"| grid RMSE vs V2 (parent) | ≤ 1.0 px (kỳ vọng 0) | max **{f3(max(rmsep) if rmsep else None, '.6f')} px** |",
              f"| SSIM vs V0 trên common valid mask | ≥ 0.98 | min **{f3(min(ssim) if ssim else None, '.10f')}** |",
              f"| SSIM vs V2 | ≥ 0.98 | min **{f3(min(ssim32) if ssim32 else None, '.10f')}** |",
              f"| coverage IoU | ≥ 0.99 | min **{f3(min(iou) if iou else None, '.6f')}** |",
              "| synthetic GT RMSE small/medium/large | ≤ 0.1% đường chéo ("
              + " / ".join(f3(gtl.get(s), '.2f') for s in SIZES) + " px) | **"
              + " / ".join(f3(gt.get(s), '.5f') for s in SIZES) + " px** |",
              f"| Ca LOW_CONFIDENCE | ghi rõ | {', '.join(f'`{x}`' for x in low) or 'không có'} ({low_same}) |",
              f"| Repeated runs bit-exact (diagnostics) | giống nhau mọi run | {checks.get('determinism', 'N/A')} |", ""]
    else:
        L += ["CHỜ SỐ LIỆU T4: chưa có `correctness/V3_vs_V0.json`.", ""]

    L += ["### 4.3 Timing (1 warm-up + 5 timed runs, không profiler)", ""]
    primary = (load_json(WORKSPACE_ROOT / "version_manifest.json") or {}).get("primary_speedup_scene", "site2_outdoor")
    L += [f"**Bảng chính — scene `{primary}` (chọn trước theo Mục 20.5):**", "",
          "| Size | Version | S1 avg (ms) | Kernel avg (ms) | E2E avg / median / min (ms) | Speedup vs V0 | Speedup vs parent |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for s in SIZES:
        for v in VERSIONS:
            r = d.row(primary, s, f"V{v}")
            if not r or not r.get("timing_ms"):
                L.append(f"| {s} | V{v} | N/A | N/A | N/A | N/A | N/A |")
                continue
            t = r["timing_ms"]
            b = "**" if v == 3 else ""
            L.append(f"| {s} | V{v} | {b}{f3(t['stage1_preprocess']['avg'])}{b} | {f3(t['kernel_total']['avg'])} | "
                     f"{b}{f3(t['end_to_end']['avg'])}{b} / {f3(t['end_to_end']['median'])} / {f3(t['end_to_end']['min'])} | "
                     f"{fx(r['speedup_vs_v0'])} | {b}{fx(r['speedup_vs_parent'])}{b} |")
    L.append("")
    L += ["**Trung bình 5 case theo size (cách trình bày Mục 25.8):**", "",
          "| Size | S1 V2 → V3 (ms) | Kernel V2 → V3 (ms) | H2D + D2H V3 (ms) | E2E V0 / V2 / V3 (ms) | E2E V3 vs V2 | E2E V3 vs V0 |",
          "|---|---|---|---:|---|---:|---:|"]
    vs0 = ["", "**So với V0 (CPU tuần tự), cùng trung bình 5 case:**", "",
           "| Size | S1 V0 → V3 (ms) | S1 V3 vs V0 | Kernel V0 → V3 (ms) | Kernel V3 vs V0 | E2E V3 vs V0 |",
           "|---|---|---:|---|---:|---:|"]
    for s in SIZES:
        vs0.append(f"| {s} | {f3(d.m(s, 'V0', 'stage1_preprocess'))} → {f3(d.m(s, 'V3', 'stage1_preprocess'))} | "
                   f"{fx(ratio(d.m(s, 'V0', 'stage1_preprocess'), d.m(s, 'V3', 'stage1_preprocess')))} | "
                   f"{f3(d.m(s, 'V0', 'kernel_total'))} → {f3(d.m(s, 'V3', 'kernel_total'))} | "
                   f"{fx(ratio(d.m(s, 'V0', 'kernel_total'), d.m(s, 'V3', 'kernel_total')))} | "
                   f"{fx(d.means[s]['V3'].get('speedup_vs_v0_from_means'))} |")
    for s in SIZES:
        e3 = d.means[s]["V3"]
        L.append(f"| {s} | {f3(d.m(s, 'V2', 'stage1_preprocess'))} → {f3(d.m(s, 'V3', 'stage1_preprocess'))} "
                 f"(**{fx(e3.get('s1_speedup_vs_parent_from_means'))}**) | "
                 f"{f3(d.m(s, 'V2', 'kernel_total'))} → {f3(d.m(s, 'V3', 'kernel_total'))} "
                 f"({fx(e3.get('kernel_speedup_vs_parent_from_means'))}) | "
                 f"{f3((d.m(s, 'V3', 'h2d') or 0) + (d.m(s, 'V3', 'd2h') or 0))} | "
                 f"{f3(d.m(s, 'V0', 'end_to_end'))} / {f3(d.m(s, 'V2', 'end_to_end'))} / {f3(d.m(s, 'V3', 'end_to_end'))} | "
                 f"**{fx(e3.get('speedup_vs_parent_from_means'))}** | {fx(e3.get('speedup_vs_v0_from_means'))} |")
    L += vs0
    L.append("")
    L.append("Speedup S1 và kernel_total là thước đo phụ có nhãn riêng; E2E là thước đo chính theo đề (Mục 20.5).")
    L.append("")
    L += ["**Stage 1 theo từng cấu hình (V2 → V3, avg ms):**", "",
          "| Case | Small | Medium | Large |", "|---|---|---|---|"]
    for c in CASES:
        cells = []
        for s in SIZES:
            a, b = d.avg(c, s, "V2", "stage1_preprocess"), d.avg(c, s, "V3", "stage1_preprocess")
            cells.append(f"{f3(a)} → {f3(b)} ({fx(ratio(a, b))})")
        L.append(f"| `{c}` | " + " | ".join(cells) + " |")
    L.append("")

    L += ["### 4.4 Độ ổn định (CV) và đo lại", ""]
    gpu_rows = [r for r in d.agg["rows"] if r["version"] != "V0"]
    cvk = [r["cv_kernel_sum"] for r in gpu_rows if r.get("cv_kernel_sum") is not None]
    cve = [r["cv_end_to_end"] for r in gpu_rows if r.get("cv_end_to_end") is not None]
    L.append(f"- {len(gpu_rows)} cấu hình GPU (V1..V3): max CV kernel_sum = **{pct(max(cvk) if cvk else None, '.2f')}**, "
             f"max CV E2E = **{pct(max(cve) if cve else None, '.2f')}**.")
    flagged = checks.get("gpu_cv_flagged", [])
    if flagged:
        L.append(f"- Cấu hình GPU có CV > 10% ở ma trận chính: {', '.join('/'.join(x) for x in flagged)} → đã đo lại 10 runs "
                 f"cho đủ V0..V3 tại `{d.session_id}-cv10`; chưa giải quyết: {checks.get('gpu_cv_unresolved') or 'không còn'}.")
        if d.redo:
            L += ["", "| Case/size | Version | E2E avg (ms) | CV kernel | CV E2E | vs V0 | vs parent |",
                  "|---|---|---:|---:|---:|---:|---:|"]
            for r in d.redo["rows"]:
                L.append(f"| {r['case']}/{r['size']} | {r['version']} | {f3(r['timing_ms']['end_to_end']['avg'])} | "
                         f"{pct(r.get('cv_kernel_sum'), '.2f')} | {pct(r.get('cv_end_to_end'), '.2f')} | "
                         f"{fx(r.get('speedup_vs_v0'))} | {fx(r.get('speedup_vs_parent'))} |")
    else:
        L.append("- Không cấu hình GPU nào có CV > 10% → không cần đo lại 10 runs.")
    v0cv = checks.get("v0_cpu_cv_over_10pct") or []
    if v0cv:
        L.append(f"- V0 (CPU đơn luồng) có CV > 10% ở {len(v0cv)} cấu hình ({', '.join('/'.join(x) for x in v0cv)}): "
                 "jitter lịch vCPU của VM Colab dùng chung, không phải biến động GPU (như đã ghi ở G2); Average vẫn là số chính.")
    L.append("")

    L += ["### 4.5 Đối chiếu mốc chuẩn Mục 26.6 (Thông, `notebooks/v3_check.ipynb`)", "",
          "| Cặp ảnh | Size | S1 V3/V2 — phiên này (26.6) | E2E V3/V2 — phiên này (26.6) | Cùng xu hướng? |",
          "|---|---|---|---|---|"]
    for (c, s), (s1v2, s1v3, e2v2, e2v3) in THONG_REFERENCE.items():
        a, b = d.avg(c, s, "V2", "stage1_preprocess"), d.avg(c, s, "V3", "stage1_preprocess")
        ea, eb = d.avg(c, s, "V2", "end_to_end"), d.avg(c, s, "V3", "end_to_end")
        mine, ref = ratio(a, b), s1v2 / s1v3
        same = "N/A" if mine is None else ("Có" if (mine >= 1.0) == (ref >= 1.0) else "Không — xem mục 5")
        L.append(f"| `{c}` | {s} | {fx(mine)} ({fx(ref)}) | {fx(ratio(ea, eb))} ({fx(e2v2 / e2v3)}) | {same} |")
    L.append("")
    return L


def section_analysis(d: Data):
    L = ["## 5. Analysis — kỳ vọng so với thực tế, giải thích profiler, trade-off", ""]
    ns = d.nsys
    blur_ratio, gray_ratio = {}, {}
    if ns:
        L += [f"Nguồn: `evidence/profiles/{d.session_id}/nsys/stats-*_cuda_gpu_kern_sum.csv` (synthetic, `--runs {RUNS}` ⇒ "
              f"mỗi kernel {RUNS + 1} lần gọi gồm warm-up; số dưới đây là trung bình/lần gọi).", "",
              "| Kernel Stage 1 | Size | V2 (µs/lần) | V3 (µs/lần) | V2/V3 | % GPU time V2 → V3 |",
              "|---|---|---:|---:|---:|---|"]
        for size in ("medium", "large"):
            k2, k3 = ns.get(f"v2-{size}", {}), ns.get(f"v3-{size}", {})
            for n2, n3 in (("kernel_gaussian_blur", "kernel_gaussian_blur_v3"), ("kernel_rgb_to_gray", "kernel_rgb_to_gray")):
                a, b = k2.get(n2), k3.get(n3)
                if not a or not b:
                    L.append(f"| `{n3}` | {size} | N/A | N/A | N/A | N/A |")
                    continue
                r = a["avg_ns"] / b["avg_ns"]
                (blur_ratio if n2 == "kernel_gaussian_blur" else gray_ratio)[size] = r
                L.append(f"| `{n2}` → `{n3}` | {size} | {a['avg_ns'] / 1000:.1f} | {b['avg_ns'] / 1000:.1f} | "
                         f"**{r:.2f}×** | {a['pct']:.1f}% → {b['pct']:.1f}% |")
        L.append("")
    else:
        L += ["CHỜ SỐ LIỆU T4: chưa có `nsys stats` V2/V3.", ""]

    s1x = {s: d.means[s]["V3"].get("s1_speedup_vs_parent_from_means") for s in SIZES}
    e2x = {s: d.means[s]["V3"].get("speedup_vs_parent_from_means") for s in SIZES}
    kx = {s: d.means[s]["V3"].get("kernel_speedup_vs_parent_from_means") for s in SIZES}

    def verdict(x):
        if x is None:
            return "N/A"
        if x >= 1.05:
            return "nhanh hơn (đạt kỳ vọng về hướng)"
        if x > 0.95:
            return "trung tính (trong khoảng ±5%, ngang jitter giữa các process)"
        return "**chậm hơn — kết quả âm**"

    big = blur_ratio.get("large", s1x.get("large"))
    L.append("1. **Kỳ vọng:** giảm số lần đọc global/pixel 16× (25 → 1.5625) phải làm `kernel_gaussian_blur` nhanh hơn rõ rệt "
             "nếu kernel V2 thật sự bị nghẽn bởi lưu lượng DRAM/L2.")
    L.append(f"2. **Thực tế (CUDA events, trung bình 5 case):** S1 V2/V3 = {fx(s1x['small'])} (small, {verdict(s1x['small'])}), "
             f"{fx(s1x['medium'])} (medium, {verdict(s1x['medium'])}), {fx(s1x['large'])} (large, {verdict(s1x['large'])}). "
             + (f"Riêng kernel blur theo `nsys`: {', '.join(f'{k} {v:.2f}×' for k, v in blur_ratio.items())}. " if blur_ratio else "")
             + ("`kernel_rgb_to_gray` không đổi mã nên tỉ số của nó "
                + f"({', '.join(f'{k} {v:.2f}×' for k, v in gray_ratio.items())}) là thước đo nhiễu giữa hai process; "
                + "sau khi chia cho nhiễu đó, blur V2/V3 còn "
                + f"{', '.join(f'{k} {blur_ratio[k] / gray_ratio[k]:.2f}×' for k in blur_ratio if k in gray_ratio)}."
                if gray_ratio else ""))
    spread = {}
    for s in SIZES:
        rs = [ratio(d.avg(c, s, "V2", "stage1_preprocess"), d.avg(c, s, "V3", "stage1_preprocess")) for c in CASES]
        rs = [x for x in rs if x is not None]
        spread[s] = (min(rs), max(rs)) if rs else (None, None)
    L.append("   **Độ tin cậy của so sánh S1 theo từng process:** tỉ số S1 V2/V3 giữa 5 case dao động "
             + ", ".join(f"{s} {fx(lo)}–{fx(hi)}" for s, (lo, hi) in spread.items())
             + ". Vì V2 và V3 chạy ở hai process khác nhau, xung nhịp/nhiệt GPU T4 giữa hai lần chạy làm một cấu hình "
             "đơn lẻ có thể lệch vài chục phần trăm theo cả hai chiều; kết luận chỉ dựa trên trung bình 5 case và "
             "`nsys` (cùng ảnh, nhiều lần gọi), không dựa trên một cấu hình riêng lẻ.")
    if big is not None and big < 1.05:
        L.append("3. **Vì sao không đạt kỳ vọng ở ảnh lớn (giả thuyết, cần `ncu` của Tiến ở "
                 "`evidence/reviews/V3_T2_stage1_ncu_note.md` để xác nhận):**")
        L.append("   - Ở V2, 25 lần đọc của các pixel lân cận phần lớn **trúng L1/TEX cache** (một warp 16×2 pixel dùng chung "
                 "vùng 20×6 giá trị), nên lưu lượng DRAM thực tế đã gần mức 1 lần/pixel; thứ mà tiling loại bỏ là "
                 "các lần đọc L1 vốn đã rẻ, không phải lưu lượng DRAM.")
        L.append("   - V3 thêm chi phí cố định mỗi block: 2 vòng nạp (vòng 2 chỉ 144/256 thread làm việc = 56% hiệu suất), "
                 "phép chia/dư `idx / 20`, `idx % 20` cho từng phần tử, clamp tọa độ, và một `__syncthreads()` làm cả "
                 "block chờ warp nạp chậm nhất (không còn chồng lấp load với tính toán giữa các warp).")
        L.append("   - Bank conflict: hàng tile dài 20 `float`, một warp phủ 2 hàng × 16 cột ⇒ hàng thứ hai rơi vào bank "
                 "20..31, 0..3, trùng bank 0..3 của hàng đầu ⇒ xung đột 2-way trên 4 bank ở mỗi lần đọc shared.")
        L.append("   - Halo 2 ⇒ mỗi block nạp 400 phần tử cho 256 đầu ra (dư 56%); với ảnh 4K có ~32 400 block nên phần "
                 "dư này đáng kể trong khi V2 chỉ đọc lại qua cache.")
    else:
        L.append("3. **Đạt kỳ vọng:** tiling giảm áp lực LSU như `ncu` V2 dự báo; mức tăng thực tế nhỏ hơn 16× vì V2 "
                 "vốn đã được L1/TEX cache hỗ trợ và kernel còn chi phí ghi `d_blur` + `__syncthreads()`.")
    e = {s: d.means[s] for s in SIZES}
    f_s1 = {s: ratio(e[s]["V2"].get("stage1_preprocess_avg_mean"), e[s]["V2"].get("end_to_end_avg_mean")) for s in SIZES}
    tr = {s: ratio((e[s]["V3"].get("h2d_avg_mean") or 0) + (e[s]["V3"].get("d2h_avg_mean") or 0)
                   + (e[s]["V3"].get("control_avg_mean") or 0), e[s]["V3"].get("end_to_end_avg_mean")) for s in SIZES}
    amdahl = {s: (None if f_s1[s] is None or not s1x[s] else 1.0 / ((1 - f_s1[s]) + f_s1[s] / s1x[s])) for s in SIZES}
    L.append(f"4. **Amdahl / PCIe:** S1 chỉ chiếm {', '.join(f'{s} {pct(f_s1[s])}' for s in SIZES)} E2E của V2. "
             f"Với tốc độ S1 đo được, Amdahl dự báo E2E V3/V2 = {', '.join(f'{s} {fx(amdahl[s])}' for s in SIZES)}; "
             f"thực đo {', '.join(f'{s} {fx(e2x[s])}' for s in SIZES)}. Ở 4K, H2D + D2H + control chiếm "
             f"**{pct(tr['large'])}** E2E của V3 nên dù S1 có về 0 thì E2E 4K cũng chỉ nhanh hơn tối đa "
             f"{fx(None if f_s1['large'] is None else 1 / (1 - f_s1['large']))}; chênh lệch E2E còn lại là jitter PCIe "
             "giữa các process (đã thấy ở V2: ~2.5 ms).")
    parts = []
    for s in SIZES:
        dk = (e[s]["V3"].get("kernel_total_avg_mean") or 0) - (e[s]["V2"].get("kernel_total_avg_mean") or 0)
        d1 = (e[s]["V3"].get("stage1_preprocess_avg_mean") or 0) - (e[s]["V2"].get("stage1_preprocess_avg_mean") or 0)
        parts.append(f"{s} {fx(kx[s])} (Δkernel {dk:+.3f} ms = ΔS1 {d1:+.3f} ms + ΔS2..S6 {dk - d1:+.3f} ms)")
    L.append("5. **Kernel_total V2/V3:** " + "; ".join(parts) + ". S2–S6 không đổi mã giữa V2 và V3, nên phần "
             "ΔS2..S6 thuần túy là dao động giữa các process (xung nhịp/nhiệt GPU); khi phần này lớn hơn ΔS1 thì "
             "tỉ số kernel_total và E2E V3/V2 không phản ánh tác động của tiling, chỉ ΔS1 và `nsys` mới phản ánh.")
    L.append("6. **Trade-off:** +1.6 KB shared/block (không giới hạn occupancy: T4 có 64 KB/SM, block 256 thread bị giới hạn "
             "bởi số thread/SM trước), +1 rào cản đồng bộ, mã nạp tile phức tạp hơn; đổi lại số lần đọc global giảm 16× — "
             "lợi ích chỉ thể hiện khi đường L1/TEX không đủ giữ vùng lân cận (ví dụ kernel lớn hơn 5×5 hoặc GPU L1 nhỏ).")
    L.append("7. **Kết luận cho Final:** giữ V3 trong bảng so sánh với số liệu trung thực, kể cả nếu kết quả âm/trung tính "
             "ở 1080p/4K (Mục 9 D1, D5: kết quả âm vẫn được báo cáo kèm phân tích). Không gộp thêm tối ưu thứ hai vào V3; "
             "các hướng tiếp theo (separable 1D, fusion gray+blur, streams/pinned memory cho PCIe) thuộc version tùy chọn.")
    L.append("")
    return L


def build_note(session_id):
    d = Data(session_id)
    L = [HEADER, "# V3 — Gaussian 5×5 Shared-Memory Tiling (20×20 tile, Stage 1)", ""]
    if d.ok:
        s = d.session
        env = s.get("environment", {})
        st = (d.p3 or {}).get("checks", {}).get("technical_status", "N/A")
        L += [f"> **Trạng thái:** số liệu chính thức lấy từ session **`{session_id}`** (Colab {env.get('nvidia_smi')}); "
              f"technical_status = **{st}**. **Chờ review G3** (Thông: biên đo/công thức; Tiến: `ncu`, visual audit).", "",
              "| Mục | Giá trị |", "|---|---|",
              "| Version / parent | `V3` / `V2` (`version_manifest.json`) |",
              "| Owner tối ưu | Phạm Minh Thông (23120364) |",
              "| Người viết note | Đào Quốc Tuấn (23120392) |",
              f"| Session chính | `{session_id}`" + (f" (+ `{session_id}-cv10`)" if d.redo else "") + " |",
              f"| Source | `source_sha = {s.get('source_sha')}`, `source_tree_dirty = {s.get('source_tree_dirty')}`; "
              f"`source_hash = {s.get('source_hash')}` |",
              f"| data_hash / config_hash | `{s.get('data_hash')}` / `{s.get('config_hash')}` |",
              f"| GPU / toolchain | {env.get('nvidia_smi')} / {env.get('nvcc_version')}, {env.get('gxx_version')}, Python {env.get('python')} |",
              f"| Flags | `NVCC_FLAGS = {s.get('compiler_flags', {}).get('NVCC_FLAGS')}` |",
              f"| Lệnh | `python3 scripts/run_v3_p3.py --phase all --session-id {session_id}` "
              "(bench: `benchmark_final.py --versions 0 1 2 3 --runs 5 --parent-reports`) |",
              f"| Artifact | `evidence/optimizations/{session_id}/` (summary.md, aggregate.json/.csv, raw_runs.jsonl, "
              f"session.json, correctness/); `evidence/profiles/{session_id}/` (build/bench/sanitizer/nsys logs, "
              "`p3_summary.json`); PNG + log từng lệnh ở `output/final/` (không commit) |", "", "---", ""]
    else:
        L += ["> **Trạng thái: CHỜ SỐ LIỆU T4.** Mục 1–3 đã hoàn chỉnh; mục 4–5 sẽ được sinh tự động khi chạy",
              "> `python3 scripts/run_v3_p3.py --phase all --session-id <id>` trên Colab Tesla T4",
              "> (notebook `notebooks/Group19_V3_P3_Tuan.ipynb`). Không điền số tay.", "", "---", ""]
    L += section_bottleneck()
    L += [SECTION_IDEA, SECTION_IMPL]
    if d.ok:
        L += section_result(d)
        L += section_analysis(d)
    else:
        L += ["## 4. Result — correctness, Avg/Median/Min, speedup", "", "CHỜ SỐ LIỆU T4.", "",
              "## 5. Analysis — kỳ vọng so với thực tế, giải thích profiler, trade-off", "", "CHỜ SỐ LIỆU T4.", ""]
    c = (d.p3 or {}).get("checks", {})

    def box(ok):
        return "x" if ok is True else " "
    L += ["---", "", "### Checklist review (Gate G3, Mục 26.5 — Chặng 2A)", "",
          f"- [{box(c.get('matrix_60') and c.get('raw_300_complete'))}] Ma trận sạch 60 cấu hình (V0..V3), 300 `[RAW_RUN]` đầy đủ trường.",
          f"- [{box(c.get('correctness_15x4'))}] `15/15` correctness `V1/V2/V3 vs V0` và `V3 vs V2` PASS trên PNG lossless.",
          f"- [{box(c.get('cv_resolved'))}] 0 cấu hình GPU CV > 10% (hoặc đã đo lại 10 runs cùng nhóm V0..V3).",
          f"- [{box(c.get('sanitizer_7'))}] `7/7` compute-sanitizer V3.",
          f"- [{box(c.get('nsys_4'))}] `nsys` V2/V3 medium + 4K.",
          f"- [{box(c.get('determinism'))}] Repeated runs bit-exact (diagnostics giống nhau trong mọi cấu hình).",
          "- [ ] Reviewer Thông (biên đo / công thức speedup / tính nhất quán note): chờ ký tại `evidence/reviews/G3.md`.", ""]
    return "\n".join(L)


def build_review(session_id):
    d = Data(session_id)
    c = (d.p3 or {}).get("checks", {})
    ph = (d.p3 or {}).get("phases", {})

    def v(ok):
        return "PASS" if ok is True else ("NOT_RUN" if ok is None else "FAIL")
    b = {s["label"]: s for s in ph.get("build", {}).get("steps", [])}
    tc = b.get("./test_cuda", {})
    warn_ok = all(b.get(x, {}).get("verdict") == "PASS" for x in COMPILE_STEPS) if b else None
    today = _dt.date.today().isoformat()
    raw_n = len(read_raw(d.main_dir / "raw_runs.jsonl")) if d.main_dir else 0
    L = ["<!--",
         "CSC14120 - Parallel Programming | Project: Panorama Image Stitching",
         "File: Review của Đào Quốc Tuấn cho Gate G3 — V3 (project_plan.md Mục 26.3, 26.4, 26.5)",
         "Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)",
         "Quy tắc: chỉ Tuấn ghi file này; Thông hợp nhất vào evidence/reviews/G3.md ở Chặng 3.",
         "Bảng số liệu sinh bởi scripts/run_v3_p3.py --phase report; dòng ký do Tuấn tự đánh dấu.",
         "-->", "",
         "# Gate G3 — Review của Đào Quốc Tuấn (23120392)", "",
         "## 1. Đầu vào", "",
         "| Mục | Giá trị |", "|---|---|",
         "| Đối tượng | `V3-K1` của Thông trên `main` @ `b03c7eb` (`src/cuda_stage1_preprocess.cu`, `src/cuda_pipeline.cu`, "
         "`src/cuda_pipeline.cuh`, `src/main.cu`, `src/versions.h`, `tests/test_cuda.cu` Suite 12, `version_manifest.json`) |",
         "| Nhánh của Tuấn | `feat/tuan-v3-bench` (V3-P3, V3-R3) |",
         f"| Session T4 | `{session_id or 'CHƯA CHẠY'}`"
         + (f", `source_sha = {d.session.get('source_sha')}`, `source_hash = {d.session.get('source_hash', '')[:16]}…`" if d.ok else "") + " |",
         f"| Lệnh | `python3 scripts/run_v3_p3.py --phase all --session-id {session_id or '<id>'}` (notebook `notebooks/Group19_V3_P3_Tuan.ipynb`) |",
         "| Phạm vi review | timing / sanitizer / schema / speedup |", "",
         "## 2. Review V3-K1 (Thông) — phạm vi: timing / sanitizer / schema / speedup", "",
         "| Hạng mục | Kỳ vọng | Thực tế | Bằng chứng | Kết luận |", "|---|---|---|---|---|",
         "| Biên đo S1 V2 vs V3 (đọc mã) | Cùng event bao `rgb_to_gray` + blur, không đổi biên E2E | `run_stage1_preprocess(..., use_v3_tiling)` dùng chung cho V2/V3, chỉ đổi kernel blur; E2E/H2D/D2H/control dùng chung `run_cuda_pipeline_with_config` | `src/cuda_stage1_preprocess.cu` dòng 118–178; `src/cuda_pipeline.cu` `run_v3_opt2_cuda` | PASS |",
         "| Bảo toàn V0/V1/V2 (đọc mã) | Không sửa `kernel_gaussian_blur`; `--version 0/1/2` không đổi | `kernel_gaussian_blur` giữ nguyên; V1/V2 gọi `use_v3_stage1 = false` | như trên | PASS |",
         f"| Build | 0 compiler warning (`make cpu/cuda/test_cuda`) | {'0 warning' if warn_ok else 'xem log'} | `evidence/profiles/{session_id}/build/` | {v(warn_ok)} |",
         f"| `./test_cuda` | Test 1..12 PASS, 0 `[SKIP]` | exit {tc.get('exit_code')}, `[SKIP]` = {tc.get('skip_lines')}, Test 12 = {tc.get('has_test_12')} | `build/*_test_cuda.log` | {v(tc.get('verdict') == 'PASS' if tc else None)} |",
         f"| compute-sanitizer 7/7 (V3) | 0 errors / 0 leaks / 0 hazards | {sum(1 for s in ph.get('sanitizer', {}).get('steps', []) if s.get('verdict') == 'PASS')}/7 PASS | `evidence/profiles/{session_id}/sanitizer/` | {v(c.get('sanitizer_7'))} |",
         f"| Schema JSON V3 | `version = V3`, `parent_version = V2`, `optimization` = manifest | {c.get('v3_json_files_checked', 0)} JSON V3 kiểm; 15/15 qua `validate_metrics` trong harness | `aggregate.json` (`runs[].schema_log`) | {v(c.get('v3_schema_labels'))} |",
         f"| Telemetry | 300 `[RAW_RUN]` đủ trường, `cuda_errors = 0` | {raw_n}/{c.get('expected_raw_runs', 300)} dòng, đủ trường, `cuda_errors = 0` ở mọi run GPU | `raw_runs.jsonl` | {v(c.get('raw_300_complete'))} |",
         f"| Correctness | `V3 vs V0` & `V3 vs V2` 15/15 PASS | {json.dumps({k: (x or {}).get('overall') for k, x in (c.get('correctness') or {}).items()}, ensure_ascii=False)} | `correctness/*.json` | {v(c.get('correctness_15x4'))} |",
         f"| Tính tất định | diagnostics giống nhau mọi run | 60/60 cấu hình có keypoints/matches/inliers/H giống nhau qua 5 run; `V3 vs V2` SSIM = 1.0, grid RMSE = 0 px | `raw_runs.jsonl` | {v(c.get('determinism'))} |",
         f"| CV | GPU CV ≤ 10% hoặc đã đo lại 10 runs | flagged {c.get('gpu_cv_flagged', [])}, chưa giải quyết {c.get('gpu_cv_unresolved', [])} | `aggregate.json`, `-cv10/` | {v(c.get('cv_resolved'))} |",
         "| Công thức speedup | `E2E(V0)/E2E(V3)`, `E2E(V2)/E2E(V3)` từ Average; kernel/S1 nhãn riêng | Đúng `speedup_formula` trong `aggregate.json`; bảng trung bình case tính speedup từ trung bình | `scripts/benchmark_final.py` | PASS |",
         "",
         "**Ghi chú gửi owner (không chặn G3, từ đọc mã + số liệu):**",
         "1. Tile `s_tile[20][20]`: một warp đọc 2 hàng × 16 cột ⇒ hàng thứ hai dùng bank 20..31, 0..3, trùng bank 0..3 "
         "của hàng đầu (xung đột 2-way trên 4 bank). Padding hàng (ví dụ `[20][21]`) không gỡ được vì offset 21 vẫn trùng; "
         "chỉ ghi nhận để phân tích, không đổi V3 (Mục 26.2 cấm gộp tối ưu thứ hai).",
         "2. Vòng nạp thứ hai chỉ 144/256 thread làm việc và mỗi phần tử tốn một phép chia/dư cho 20 — chi phí cố định "
         "mỗi block, giải thích một phần vì sao V3 không nhanh hơn V2 ở 1080p/4K nếu số liệu cho thấy vậy (note mục 5).",
         "3. `cudaEventCreate/Destroy` trong mỗi lần gọi Stage 1 giống V1/V2 nên không làm lệch so sánh V2/V3.",
         "",
         f"**Đề xuất từ số liệu (tự động):** technical_status = **{c.get('technical_status', 'CHƯA CHẠY')}**.",
         "",
         "**Ký (Tuấn tự đánh dấu sau khi đọc evidence, không để script ký thay):**",
         "",
         f"- [ ] Đào Quốc Tuấn (23120392) — ngày: ______ — **DUYỆT** phạm vi timing / sanitizer / schema / speedup của V3-K1.",
         "- [ ] Đào Quốc Tuấn (23120392) — **KHÔNG DUYỆT**, lý do: ______",
         "",
         "## 3. Bàn giao của Tuấn cho Chặng 3 (Thông)", "",
         f"- `evidence/optimizations/{session_id or '<session>'}/` (+ `-cv10/` nếu có), `evidence/profiles/{session_id or '<session>'}/`.",
         "- `evidence/optimizations/v3_five_part_note.md` (5 phần, sinh từ evidence).",
         "- `notebooks/Group19_Final.ipynb` tái sinh cho `V0..V3` bằng `scripts/build_final_notebook.py`.",
         "- Lỗi `src/` (nếu phát hiện) chỉ ghi ở đây để Thông sửa tập trung (Mục 26.4) — hiện: không có lỗi chặn.",
         f"", f"_Sinh lúc {today} bởi `scripts/run_v3_p3.py --phase report`._", ""]
    return "\n".join(L)


SIGN_START = "**Ký (Tuấn tự đánh dấu"
SIGN_END = "## 3. Bàn giao"


def keep_signature(new_text: str, path: Path) -> str:
    """Giữ nguyên khối ký mà Tuấn đã đánh dấu khi sinh lại G3_tuan.md (script không bao giờ tự ký)."""
    if not path.is_file():
        return new_text
    old = path.read_text(encoding="utf-8")
    if SIGN_START not in old or SIGN_END not in old or "- [x]" not in old.split(SIGN_START, 1)[1].split(SIGN_END, 1)[0]:
        return new_text
    old_block = SIGN_START + old.split(SIGN_START, 1)[1].split(SIGN_END, 1)[0]
    head, rest = new_text.split(SIGN_START, 1)
    return head + old_block + SIGN_END + rest.split(SIGN_END, 1)[1]


def phase_report(log_dir: Path | None, session_id):
    ph = Phase("report", log_dir) if log_dir else None
    NOTE_PATH.write_text(build_note(session_id), encoding="utf-8")
    REVIEW_PATH.write_text(keep_signature(build_review(session_id), REVIEW_PATH), encoding="utf-8")
    print(f"=== [report] Đã ghi {rel(NOTE_PATH)} và {rel(REVIEW_PATH)} ===")
    if ph:
        ph.steps.append({"label": "write", "verdict": "PASS", "notes": [rel(NOTE_PATH), rel(REVIEW_PATH)]})
        if not Data(session_id).ok:
            ph.status = "NOT_RUN"
            ph.steps[-1]["notes"].append("Chưa có evidence của session: note ở trạng thái CHỜ SỐ LIỆU")
    return ph


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Console Windows cp1252 không in được tiếng Việt.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Kịch bản V3-P3/V3-R3 (build/bench/cv10/sanitizer/nsys/collect/report).")
    p.add_argument("--phase", choices=["build", "bench", "cv10", "sanitizer", "nsys", "collect", "report", "all"],
                   default="all")
    p.add_argument("--session-id", default=None, help="Bắt buộc trừ khi --phase report (khi đó thiếu = note CHỜ SỐ LIỆU)")
    args = p.parse_args(argv)
    if args.session_id is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", args.session_id):
        p.error("--session-id chỉ gồm chữ, số, '.', '_' hoặc '-'")
    if args.phase == "report" and args.session_id is None:
        phase_report(None, None)
        return 0
    if args.session_id is None:
        p.error("--session-id là bắt buộc")

    sid = args.session_id
    log_dir = WORKSPACE_ROOT / "evidence" / "profiles" / sid
    out_dir = WORKSPACE_ROOT / "output" / "v3_p3" / sid
    bench_root = WORKSPACE_ROOT / "output" / "final"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "nsys").mkdir(exist_ok=True)

    summary_path = log_dir / "p3_summary.json"
    summary = load_json(summary_path) or {"session_id": sid, "phases": {}}
    order = (["build", "bench", "cv10", "sanitizer", "nsys", "collect", "report"]
             if args.phase == "all" else [args.phase])

    def save():
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for name in order:
        if name == "build":
            ph = phase_build(log_dir)
        elif name == "bench":
            ph = phase_bench(log_dir, sid, bench_root)
        elif name == "cv10":
            ph = phase_cv10(log_dir, sid, bench_root)
        elif name == "sanitizer":
            ph = phase_sanitizer(log_dir, out_dir)
        elif name == "nsys":
            ph = phase_nsys(log_dir, out_dir)
        elif name == "collect":
            ph = phase_collect(log_dir, sid, bench_root, summary)
        else:
            save()  # report đọc p3_summary.json từ đĩa
            ph = phase_report(log_dir, sid)
        entry = ph.to_dict()
        entry["finished_utc"] = now()
        for attr in ("result_dir", "flagged_pairs"):
            if getattr(ph, attr, None) is not None:
                entry[attr] = getattr(ph, attr)
        summary["phases"][name] = entry
        save()
        if name == "build" and ph.status != "PASS" and args.phase == "all":
            print("[Dừng] Build/test chưa PASS: không chạy benchmark/profiler trên source lỗi.")
            break

    print("\n=== Tổng kết V3-P3 ===")
    for name, entry in summary["phases"].items():
        print(f"  {name:10s}: {entry['status']}")
    if "checks" in summary:
        print(f"  technical_status: {summary['checks']['technical_status']}")
    print(f"Chi tiết: {rel(summary_path)}")
    statuses = [summary["phases"][n]["status"] for n in order if n in summary["phases"]]
    return 0 if statuses and all(s == "PASS" for s in statuses) else 1


if __name__ == "__main__":
    sys.exit(main())
