#!/usr/bin/env python3
"""
============================================================================
CSC14120 - Parallel Programming
Project: Panorama Image Stitching
Script: Kịch bản nghiệm thu V2-P2 trên Colab Tesla T4
        (project_plan.md Mục 20.4.8, 20.7, 25.4, 25.8)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
         Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392)
External sources: Python standard-library documentation; lệnh tham khảo
  Nsight Systems User Guide, Nsight Compute CLI và Compute Sanitizer
  documentation của NVIDIA (đường dẫn tại project_plan.md Mục 20.7).
  Mã điều phối là mã gốc.

Các phase chạy TÁCH BIỆT, mỗi phase một process con và log riêng:
  build      make clean/cpu/test/cuda/test_cuda + tests/test_scripts.py + ./test_cuda
             (bắt buộc 0 compiler warning, giống notebooks/v2_check.ipynb)
  bench      scripts/benchmark_final.py — ma trận sạch V0/V1/V2, KHÔNG profiler
  sanitizer  7 kiểm tra compute-sanitizer bắt buộc ở Mục 25.8.2
  nsys       nsys profile V1-large, V2-medium, V2-large (synthetic) + nsys stats
  ncu        (tùy chọn) Nsight Compute cho các kernel Stage 5 của V2
  all        build → bench → sanitizer → nsys (benchmark luôn chạy trước profiler)

Kết quả: evidence/profiles/<session>/p2_summary.json + log từng lệnh;
file .nsys-rep/.ncu-rep lớn nằm ở output/v2_p2/<session>/ (bị Git ignore).
Thiếu công cụ (nvcc, nsys, ncu, compute-sanitizer) => phase ghi NOT_RUN,
không bao giờ ghi PASS khi chưa chạy thật.

Ví dụ:
  python3 scripts/run_v2_p2.py --phase all --session-id v2p2-20261129-a
============================================================================
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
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
            # Chỉ tính warning của compiler; bỏ thông báo của chính make (ví dụ
            # "make: warning: Clock skew detected" khi mtime file giải nén lệch múi giờ).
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


def stitch_cmd(size: str, version: int, out_png: Path, case="synthetic"):
    return ["./stitch", f"dataset/{case}/left_{size}.jpg", f"dataset/{case}/right_{size}.jpg",
            str(out_png), "--version", str(version), "--runs", "1"]


def phase_build(log_dir: Path):
    ph = Phase("build", log_dir)
    if shutil.which("make") is None or shutil.which("nvcc") is None:
        ph.not_run("Thiếu make hoặc nvcc trên môi trường này")
        return ph
    steps = [("make clean", ["make", "clean"]), ("make cpu", ["make", "cpu"]), ("make test", ["make", "test"]),
             ("make cuda", ["make", "cuda"]), ("make test_cuda", ["make", "test_cuda"]),
             ("test_scripts.py", [sys.executable, "tests/test_scripts.py"]), ("./test_cuda", ["./test_cuda"])]
    for label, cmd in steps:
        if not ph.run(label, cmd, check_warning=label in COMPILE_STEPS):
            break
    return ph


def phase_bench(log_dir: Path, session_id: str, runs: int, output_root: Path):
    ph = Phase("bench", log_dir)
    if not (WORKSPACE_ROOT / "stitch").is_file():
        ph.not_run("Chưa có ./stitch (chạy phase build trước)")
        return ph
    ph.run("benchmark_final V0/V1/V2", [sys.executable, "scripts/benchmark_final.py", "--versions", "0", "1", "2",
                                        "--runs", str(runs), "--session-id", session_id,
                                        "--output-root", str(output_root)], timeout=4 * 3600)
    ph.result_dir = str(output_root / session_id)
    return ph


def phase_sanitizer(log_dir: Path, out_dir: Path):
    ph = Phase("sanitizer", log_dir)
    cs = shutil.which("compute-sanitizer")
    if cs is None or not (WORKSPACE_ROOT / "stitch").is_file() or not (WORKSPACE_ROOT / "test_cuda").is_file():
        ph.not_run("Thiếu compute-sanitizer hoặc ./stitch/./test_cuda")
        return ph
    base = [cs, "--error-exitcode", "99"]
    checks = [
        ("1_test_cuda_memcheck", base + ["--tool", "memcheck", "--leak-check", "full", "./test_cuda"]),
        ("2_test_cuda_racecheck", base + ["--tool", "racecheck", "./test_cuda"]),
        ("3_test_cuda_synccheck", base + ["--tool", "synccheck", "./test_cuda"]),
        ("4_stitch_v2_small_memcheck", base + ["--tool", "memcheck", "--leak-check", "full"]
         + stitch_cmd("small", 2, out_dir / "san_v2_small.png")),
        ("5_stitch_v2_small_racecheck", base + ["--tool", "racecheck"] + stitch_cmd("small", 2, out_dir / "san_v2_small.png")),
        ("6_stitch_v2_small_synccheck", base + ["--tool", "synccheck"] + stitch_cmd("small", 2, out_dir / "san_v2_small.png")),
        ("7_stitch_v2_large_memcheck", base + ["--tool", "memcheck", "--leak-check", "full"]
         + stitch_cmd("large", 2, out_dir / "san_v2_large.png")),
    ]
    for label, cmd in checks:  # memcheck chạy trước racecheck/synccheck (Mục 20.7)
        ph.run(label, cmd, expect_clean_sanitizer=True, timeout=7200)
    return ph


def phase_nsys(log_dir: Path, out_dir: Path):
    ph = Phase("nsys", log_dir)
    nsys = shutil.which("nsys")
    if nsys is None or not (WORKSPACE_ROOT / "stitch").is_file():
        ph.not_run("Thiếu nsys hoặc ./stitch")
        return ph
    targets = [("v1-large", "large", 1), ("v2-medium", "medium", 2), ("v2-large", "large", 2)]
    for name, size, ver in targets:
        rep = out_dir / f"nsys-{name}"
        ok = ph.run(f"nsys profile {name}",
                    [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                     "--force-overwrite=true", "-o", str(rep)] + stitch_cmd(size, ver, out_dir / f"pano-{name}.png"))
        if ok:
            stats_csv_prefix = log_dir / "nsys" / f"stats-{name}"
            ph.run(f"nsys stats {name}",
                   [nsys, "stats", "--force-export=true", "--report", "cuda_gpu_kern_sum", "--report", "cuda_gpu_mem_time_sum",
                    "--report", "cuda_api_sum", "--format", "csv", "--output", str(stats_csv_prefix), f"{rep}.nsys-rep"])
    return ph


def phase_ncu(log_dir: Path, out_dir: Path):
    ph = Phase("ncu", log_dir)
    ncu = shutil.which("ncu")
    if ncu is None or not (WORKSPACE_ROOT / "stitch").is_file():
        ph.not_run("Thiếu ncu hoặc ./stitch")
        return ph
    for size in ("medium", "large"):
        ph.run(f"ncu stage5 v2 {size}",
               [ncu, "--set", "basic", "--kernel-name", "regex:ransac", "--launch-count", "8", "--force-overwrite",
                "-o", str(out_dir / f"ncu-v2-s5-{size}")] + stitch_cmd(size, 2, out_dir / f"ncu-{size}.png"),
               timeout=7200)
    return ph


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Console Windows cp1252 không in được tiếng Việt.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Kịch bản V2-P2 (build/bench/sanitizer/nsys tách biệt).")
    p.add_argument("--phase", choices=["build", "bench", "sanitizer", "nsys", "ncu", "all"], default="all")
    p.add_argument("--session-id", required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--with-ncu", action="store_true", help="Trong --phase all, chạy thêm ncu sau nsys")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.session_id):
        p.error("--session-id chỉ gồm chữ, số, '.', '_' hoặc '-'")

    log_dir = WORKSPACE_ROOT / "evidence" / "profiles" / args.session_id
    out_dir = WORKSPACE_ROOT / "output" / "v2_p2" / args.session_id
    bench_root = WORKSPACE_ROOT / "output" / "final"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "nsys").mkdir(exist_ok=True)

    summary_path = log_dir / "p2_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {
        "session_id": args.session_id, "phases": {}}
    order = {"all": ["build", "bench", "sanitizer", "nsys"] + (["ncu"] if args.with_ncu else [])}.get(
        args.phase, [args.phase])
    for name in order:
        if name == "build":
            ph = phase_build(log_dir)
        elif name == "bench":
            ph = phase_bench(log_dir, args.session_id, args.runs, bench_root)
        elif name == "sanitizer":
            ph = phase_sanitizer(log_dir, out_dir)
        elif name == "nsys":
            ph = phase_nsys(log_dir, out_dir)
        else:
            ph = phase_ncu(log_dir, out_dir)
        entry = ph.to_dict()
        entry["finished_utc"] = now()
        if getattr(ph, "result_dir", None):
            entry["result_dir"] = ph.result_dir
        summary["phases"][name] = entry
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if name == "build" and ph.status != "PASS" and args.phase == "all":
            print("[Dừng] Build/test chưa PASS: không chạy benchmark/profiler trên source lỗi.")
            break

    print("\n=== Tổng kết V2-P2 ===")
    for name, entry in summary["phases"].items():
        print(f"  {name:10s}: {entry['status']}")
    print(f"Chi tiết: {summary_path.relative_to(WORKSPACE_ROOT)}")
    statuses = [summary["phases"][n]["status"] for n in order if n in summary["phases"]]
    return 0 if statuses and all(s == "PASS" for s in statuses) else 1


if __name__ == "__main__":
    sys.exit(main())
