#!/usr/bin/env python3
"""
============================================================================
CSC14120 - Parallel Programming
Project: Panorama Image Stitching
Script: Đối chiếu tự động phiên bản CUDA (V1/V2/...) với V0 và synthetic GT
        (task V2-B0, project_plan.md Mục 11.2, 20.2, 25.3, 25.8)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
         Dao Quoc Tuan (23120392)
Owner: Đào Quốc Tuấn (23120392); reviewer: Thông (timing/biên đo), Tiến (số liệu)
External sources: Python standard-library, NumPy and Pillow documentation.
  SSIM theo Wang et al., "Image Quality Assessment: From Error Visibility to
  Structural Similarity", IEEE TIP 13(4), 2004; tham số mặc định (cửa sổ đều
  7×7, K1=0.01, K2=0.03, sample covariance) được chọn trùng với
  skimage.metrics.structural_similarity (BSD-3-Clause) để khớp số liệu
  notebooks/v2_check.ipynb. Không sao chép mã nguồn scikit-image; cài đặt
  bằng NumPy là mã gốc của nhóm.

Mô tả:
  - Đọc cặp <case>-<size>.json/.png của baseline (V0) và candidate (V1/V2).
  - Dùng trực tiếp canvas_origin_x/y từ JSON để đặt hai panorama lên cùng
    canvas frame A (không tự tính lại origin, không resize/register).
  - Kiểm tra: cùng status, cùng transform_model, projected-grid RMSE so với V0
    <= 1.0 px, SSIM >= 0.98 trên vùng hợp lệ chung, coverage IoU >= 0.99,
    kích thước PNG khớp panorama_width × panorama_height, và synthetic GT
    RMSE <= 0.1% đường chéo.
  - Mọi số xuất JSON được ép về int/float/bool chuẩn của Python
    (không còn numpy.int64/float64) và cấm NaN/Inf trong file kết quả.
  - Từ chối so sánh hai session khác nhau (session.json khác session_id,
    data_hash, source_hash hoặc timing_policy) trừ khi có --allow-cross-session.

Ví dụ:
  python scripts/validate_cpu_gpu.py \
      --baseline output/final/<session>/V0 --candidate output/final/<session>/V2 \
      --reference output/final/<session>/V1 --json-out evidence/correctness/v2.json
============================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GT = WORKSPACE_ROOT / "dataset" / "synthetic" / "ground_truth.json"

# Ngưỡng nghiệm thu khóa trong project_plan.md Mục 11.2 / 20.2 / 25.3.
TOLERANCES = {
    "grid_rmse_vs_v0_px_max": 1.0,
    "synthetic_gt_rmse_diag_fraction_max": 0.001,
    "ssim_min": 0.98,
    "coverage_iou_min": 0.99,
}
SSIM_WIN = 7
SSIM_K1 = 0.01
SSIM_K2 = 0.03
SSIM_DATA_RANGE = 255.0
SSIM_STRIP_ROWS = 256
GRID_N = 10
SESSION_KEYS = ("session_id", "data_hash", "source_hash", "timing_policy")


# ---------------------------------------------------------------------------
# Tiện ích JSON an toàn kiểu dữ liệu
# ---------------------------------------------------------------------------
def to_builtin(obj):
    """Ép đệ quy kiểu NumPy về kiểu Python chuẩn để json.dumps không lỗi.

    NaN/Inf được đổi thành None; người gọi phải dùng trường status để
    biểu diễn số đo thiếu (không dùng 0 thay cho giá trị thiếu, Mục 20.3).
    """
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_builtin(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_builtin(obj), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Hình học: projected-grid RMSE
# ---------------------------------------------------------------------------
def homography_from_json(data: dict) -> np.ndarray:
    H = np.asarray(data["homography_a_to_b"], dtype=np.float64).reshape(3, 3)
    if not np.isfinite(H).all():
        raise ValueError("homography_a_to_b chứa giá trị không hữu hạn")
    try:
        inverse = np.linalg.inv(H)
    except np.linalg.LinAlgError as exc:
        raise ValueError("homography_a_to_b không khả nghịch") from exc
    if not np.isfinite(inverse).all():
        raise ValueError("Nghịch đảo homography không hữu hạn")
    return H


def default_grid(width: int, height: int, n: int = GRID_N) -> np.ndarray:
    """Lưới n×n điểm tâm ô trong frame A (giống notebooks/v2_check.ipynb)."""
    return np.array([[(x + 0.5) * width / n, (y + 0.5) * height / n]
                     for y in range(n) for x in range(n)], dtype=np.float64)


def project_points(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    q = np.column_stack([points, np.ones(len(points))]) @ H.T
    if not np.isfinite(q).all() or np.any(np.abs(q[:, 2]) < 1e-12):
        raise ValueError("Phép chiếu lưới không hữu hạn hoặc đi qua pole")
    return q[:, :2] / q[:, 2:]


def grid_rmse(H_first: np.ndarray, H_second: np.ndarray, points: np.ndarray) -> float:
    diff = project_points(H_first, points) - project_points(H_second, points)
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))


# ---------------------------------------------------------------------------
# SSIM cục bộ bằng NumPy (cửa sổ đều 7×7, tương đương skimage mặc định)
# ---------------------------------------------------------------------------
def _box_sum_valid(x: np.ndarray, win: int) -> np.ndarray:
    """Tổng cửa sổ win×win cho mọi tâm có cửa sổ nằm trọn trong mảng."""
    c = np.zeros((x.shape[0] + 1, x.shape[1] + 1), dtype=np.float64)
    c[1:, 1:] = np.cumsum(np.cumsum(x, axis=0, dtype=np.float64), axis=1)
    return c[win:, win:] - c[:-win, win:] - c[win:, :-win] + c[:-win, :-win]


def _ssim_map_valid(a: np.ndarray, b: np.ndarray, win: int = SSIM_WIN) -> np.ndarray:
    """Bản đồ SSIM một kênh cho các tâm 'valid' (shape giảm win-1 mỗi chiều)."""
    n = float(win * win)
    cov_norm = n / (n - 1.0)
    c1 = (SSIM_K1 * SSIM_DATA_RANGE) ** 2
    c2 = (SSIM_K2 * SSIM_DATA_RANGE) ** 2
    ux = _box_sum_valid(a, win) / n
    uy = _box_sum_valid(b, win) / n
    uxx = _box_sum_valid(a * a, win) / n
    uyy = _box_sum_valid(b * b, win) / n
    uxy = _box_sum_valid(a * b, win) / n
    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)
    num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    return num / den


def masked_mean_ssim(a_rgb: np.ndarray, b_rgb: np.ndarray, common: np.ndarray,
                     win: int = SSIM_WIN, strip_rows: int = SSIM_STRIP_ROWS):
    """SSIM trung bình (trung bình 3 kênh) trên các tâm có cả cửa sổ 7×7 hợp lệ.

    Một pixel chỉ được tính khi toàn bộ cửa sổ win×win quanh nó nằm trong mask
    chung ``common`` (tương đương minimum_filter(..., mode='constant') của
    v2_check), nên không có padding/reflect nào ảnh hưởng tới kết quả.
    Trả về (ssim_mean, số pixel được tính).
    """
    rows, cols = common.shape
    half = win // 2
    if rows < win or cols < win:
        return None, 0
    total, count = 0.0, 0
    for y0 in range(half, rows - half, strip_rows):
        y1 = min(rows - half, y0 + strip_rows)
        ya, yb = y0 - half, y1 + half
        mask_sum = _box_sum_valid(common[ya:yb].astype(np.float64), win)
        eligible = mask_sum >= (win * win) - 0.5
        if not eligible.any():
            continue
        acc = np.zeros(eligible.shape, dtype=np.float64)
        for ch in range(3):
            acc += _ssim_map_valid(a_rgb[ya:yb, :, ch].astype(np.float64),
                                   b_rgb[ya:yb, :, ch].astype(np.float64), win)
        acc /= 3.0
        total += float(acc[eligible].sum())
        count += int(eligible.sum())
    if count == 0:
        return None, 0
    return total / count, count


def compare_panoramas(img_a: np.ndarray, img_b: np.ndarray, origin_a, origin_b) -> dict:
    """Đặt hai panorama RGBA lên cùng canvas frame A theo origin từ JSON."""
    ax, ay = int(origin_a[0]), int(origin_a[1])
    bx, by = int(origin_b[0]), int(origin_b[1])
    x0, y0 = max(ax, bx), max(ay, by)
    x1 = min(ax + img_a.shape[1], bx + img_b.shape[1])
    y1 = min(ay + img_a.shape[0], by + img_b.shape[0])
    valid_a = img_a[..., 3] > 0
    valid_b = img_b[..., 3] > 0
    union_total = int(valid_a.sum()) + int(valid_b.sum())
    if x1 - x0 < SSIM_WIN or y1 - y0 < SSIM_WIN:
        return {"ssim": None, "coverage_iou": 0.0, "common_valid_pixels": 0,
                "union_valid_pixels": union_total, "ssim_pixels": 0,
                "error": "Vùng chung quá nhỏ để tính SSIM"}
    crop_a = img_a[y0 - ay:y1 - ay, x0 - ax:x1 - ax]
    crop_b = img_b[y0 - by:y1 - by, x0 - bx:x1 - bx]
    common = (crop_a[..., 3] > 0) & (crop_b[..., 3] > 0)
    intersection = int(common.sum())
    union = union_total - intersection
    ssim, ssim_pixels = masked_mean_ssim(crop_a[..., :3], crop_b[..., :3], common)
    return {
        "ssim": ssim,
        "coverage_iou": (intersection / union) if union else 0.0,
        "common_valid_pixels": intersection,
        "union_valid_pixels": union,
        "ssim_pixels": ssim_pixels,
        "common_roi": [x0, y0, x1 - x0, y1 - y0],
        "error": None if ssim is not None else "Không có cửa sổ SSIM hợp lệ",
    }


def load_rgba(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        if 'A' not in im.getbands():
            raise ValueError("PNG thiếu alpha mask thật; không được tự tạo mask toàn 1")
        return np.asarray(im.convert("RGBA"))


# ---------------------------------------------------------------------------
# Session guard
# ---------------------------------------------------------------------------
def load_session(version_dir: Path):
    path = version_dir.parent / "session.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_same_session(baseline_dir: Path, candidate_dir: Path):
    """Trả về (ok, lý do). Thiếu session.json thì ok nhưng có cảnh báo."""
    sa, sb = load_session(baseline_dir), load_session(candidate_dir)
    if sa is None or sb is None:
        return True, "Thiếu session.json ở baseline hoặc candidate; không xác minh được cùng session"
    diffs = [k for k in SESSION_KEYS if sa.get(k) != sb.get(k)]
    if diffs:
        return False, f"Khác session ở các khóa {diffs}"
    return True, None


def discover_pairs(version_dir: Path):
    """Liệt kê (case, size) từ các file <case>-<size>.json trong thư mục version."""
    pairs = []
    for p in sorted(version_dir.glob("*.json")):
        stem = p.stem
        if "-" not in stem:
            continue
        case, size = stem.rsplit("-", 1)
        pairs.append((case, size))
    return pairs


# ---------------------------------------------------------------------------
# So sánh một cấu hình
# ---------------------------------------------------------------------------
def compare_pair(baseline_dir: Path, candidate_dir: Path, case: str, size: str,
                 gt: dict | None, reference_dir: Path | None = None) -> dict:
    tag = f"{case}-{size}"
    row = {"case": case, "size": size, "verdict": "PASS", "failures": [], "notes": []}

    def fail(msg):
        row["verdict"] = "FAIL"
        row["failures"].append(msg)

    paths = {
        "baseline_json": baseline_dir / f"{tag}.json",
        "candidate_json": candidate_dir / f"{tag}.json",
        "baseline_png": baseline_dir / f"{tag}.png",
        "candidate_png": candidate_dir / f"{tag}.png",
    }
    row["paths"] = {k: str(v) for k, v in paths.items()}
    for key in ("baseline_json", "candidate_json"):
        if not paths[key].is_file():
            row["verdict"] = "NOT_RUN"
            row["failures"].append(f"Thiếu {key}: {paths[key]}")
            return row

    d0 = json.loads(paths["baseline_json"].read_text(encoding="utf-8"))
    dv = json.loads(paths["candidate_json"].read_text(encoding="utf-8"))
    row["baseline_version"] = d0.get("version")
    row["candidate_version"] = dv.get("version")
    row["status"] = {"baseline": d0.get("status"), "candidate": dv.get("status")}
    row["transform_model"] = {"baseline": d0.get("transform_model"),
                              "candidate": dv.get("transform_model")}
    row["counts"] = {k: {"baseline": d0.get(k), "candidate": dv.get(k)}
                     for k in ("keypoints_a", "keypoints_b", "matches", "inliers")}

    if d0.get("status") != dv.get("status"):
        fail(f"status khác: {dv.get('status')} != {d0.get('status')}")
    if d0.get("transform_model") != dv.get("transform_model"):
        fail(f"transform_model khác: {dv.get('transform_model')} != {d0.get('transform_model')}")
    for key, counts in row['counts'].items():
        if counts['baseline'] != counts['candidate']:
            fail(f"{key} khác V0: {counts['candidate']} != {counts['baseline']}; cần reviewer phân tích stage diff")
    if (d0.get("image_width"), d0.get("image_height")) != (dv.get("image_width"), dv.get("image_height")):
        fail("Kích thước ảnh đầu vào khác nhau giữa baseline và candidate")
        return row

    both_failed = d0.get("status") == "FAILURE" and dv.get("status") == "FAILURE"
    if both_failed:
        row["verdict"] = "NOT_RUN"
        row["notes"].append("Cả hai đều FAILURE: chỉ khớp failure semantics, không chứng minh correctness/G2")
        return row
    if d0.get("status") == "FAILURE" or dv.get("status") == "FAILURE":
        fail("Pipeline FAILURE: không được dùng H/panorama để nghiệm thu correctness")
        return row

    w, h = int(d0["image_width"]), int(d0["image_height"])
    diag = math.hypot(w, h)
    try:
        H0, Hv = homography_from_json(d0), homography_from_json(dv)
        row["grid_rmse_vs_v0"] = grid_rmse(H0, Hv, default_grid(w, h))
        if row["grid_rmse_vs_v0"] > TOLERANCES["grid_rmse_vs_v0_px_max"]:
            fail(f"grid_rmse_vs_v0={row['grid_rmse_vs_v0']:.6f} px > "
                 f"{TOLERANCES['grid_rmse_vs_v0_px_max']} px")
    except (ValueError, KeyError) as exc:
        fail(f"Không tính được grid RMSE vs V0: {exc}")

    if reference_dir is not None:
        ref_json = reference_dir / f"{tag}.json"
        if ref_json.is_file():
            dr = json.loads(ref_json.read_text(encoding="utf-8"))
            try:
                row["grid_rmse_vs_reference"] = grid_rmse(
                    homography_from_json(dr), homography_from_json(dv), default_grid(w, h))
                row["reference_version"] = dr.get("version")
                if row["grid_rmse_vs_reference"] > TOLERANCES["grid_rmse_vs_v0_px_max"]:
                    fail("grid_rmse_vs_reference vượt 1.0 px")
                if any(dr.get(k) != dv.get(k) for k in ("status", "transform_model")):
                    fail("status/transform_model khác parent reference")
            except (ValueError, KeyError) as exc:
                fail(f"Không tính được grid RMSE vs reference: {exc}")
        else:
            fail(f"Thiếu reference JSON đã yêu cầu: {ref_json}")

    if case == "synthetic" and (gt is None or size not in gt):
        fail("Thiếu synthetic ground truth cho size được nghiệm thu; không được bỏ qua GT gate")

    if case == "synthetic" and gt is not None and size in gt:
        truth = np.asarray(gt[size]["H_A_to_B"], dtype=np.float64).reshape(3, 3)
        pts = np.asarray(gt[size]["validation_grid_A"], dtype=np.float64)
        limit = TOLERANCES["synthetic_gt_rmse_diag_fraction_max"] * diag
        try:
            row["gt_rmse_baseline"] = grid_rmse(H0, truth, pts)
            row["gt_rmse_candidate"] = grid_rmse(Hv, truth, pts)
            row["gt_rmse_limit_px"] = limit
            if row["gt_rmse_baseline"] > min(1.0, limit):
                fail("Synthetic V0 không qua GT gate <=1px và <=0.1% đường chéo")
            if row["gt_rmse_candidate"] > limit:
                fail(f"Synthetic GT RMSE={row['gt_rmse_candidate']:.5f} px > {limit:.5f} px")
        except (ValueError, NameError) as exc:
            fail(f"Không tính được synthetic GT RMSE: {exc}")
        if dv.get("transform_model") != "homography":
            fail("Synthetic phải dùng transform_model homography")

    # Panorama: dùng origin thật từ JSON, không suy luận lại.
    missing_canvas = [k for k in ("canvas_origin_x", "canvas_origin_y",
                                  "panorama_width", "panorama_height")
                      if k not in d0 or k not in dv]
    if missing_canvas:
        fail(f"JSON thiếu trường canvas {missing_canvas}; không được tự suy origin")
        return row
    for key in ("baseline_png", "candidate_png"):
        if not paths[key].is_file():
            fail(f"Thiếu panorama {key}: {paths[key]}")
            return row
    try:
        img0, imgv = load_rgba(paths["baseline_png"]), load_rgba(paths["candidate_png"])
    except (ValueError, OSError) as exc:
        fail(f"Không đọc được mask PNG: {exc}")
        return row
    for label, img, data in (("baseline", img0, d0), ("candidate", imgv, dv)):
        actual = (img.shape[1], img.shape[0])
        declared = (data["panorama_width"], data["panorama_height"])
        if actual != declared:
            fail(f"PNG {label} {actual[0]}x{actual[1]} != JSON {declared[0]}x{declared[1]}")
    origin0 = (d0["canvas_origin_x"], d0["canvas_origin_y"])
    originv = (dv["canvas_origin_x"], dv["canvas_origin_y"])
    row["canvas"] = {"baseline_origin": list(origin0), "candidate_origin": list(originv),
                     "baseline_size": [img0.shape[1], img0.shape[0]],
                     "candidate_size": [imgv.shape[1], imgv.shape[0]]}
    sim = compare_panoramas(img0, imgv, origin0, originv)
    row.update({k: sim[k] for k in ("ssim", "coverage_iou", "common_valid_pixels",
                                    "union_valid_pixels", "ssim_pixels")})
    row["common_roi_xywh"] = sim.get("common_roi")
    if sim["ssim"] is None:
        fail(sim["error"] or "Không tính được SSIM")
    elif sim["ssim"] < TOLERANCES["ssim_min"]:
        fail(f"SSIM={sim['ssim']:.6f} < {TOLERANCES['ssim_min']}")
    if sim["coverage_iou"] < TOLERANCES["coverage_iou_min"]:
        fail(f"coverage_iou={sim['coverage_iou']:.6f} < {TOLERANCES['coverage_iou_min']}")
    return row


def compare_dirs(baseline_dir: Path, candidate_dir: Path, pairs=None, gt_path: Path | None = DEFAULT_GT,
                 reference_dir: Path | None = None, allow_cross_session: bool = False) -> dict:
    baseline_dir, candidate_dir = Path(baseline_dir), Path(candidate_dir)
    ok, reason = check_same_session(baseline_dir, candidate_dir)
    report = {
        "tool": "scripts/validate_cpu_gpu.py",
        "baseline_dir": str(baseline_dir),
        "candidate_dir": str(candidate_dir),
        "reference_dir": str(reference_dir) if reference_dir else None,
        "tolerances": dict(TOLERANCES),
        "ssim_method": "NumPy, cửa sổ đều 7×7, K1=0.01, K2=0.03, sample covariance, "
                       "data_range=255, trung bình 3 kênh RGB trên tâm có cửa sổ nằm trọn vùng hợp lệ chung",
        "grid": f"{GRID_N}x{GRID_N} tâm ô trong frame A (synthetic GT dùng validation_grid_A)",
        "session_check": {"ok": ok, "detail": reason},
        "rows": [],
    }
    if not ok and not allow_cross_session:
        report["overall"] = "REFUSED"
        return report

    gt = None
    if gt_path is not None and Path(gt_path).is_file():
        gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    if pairs is None:
        pairs = discover_pairs(baseline_dir)
    if not pairs:
        report["overall"] = "NOT_RUN"
        report["rows"] = []
        return report
    for case, size in pairs:
        report["rows"].append(compare_pair(baseline_dir, candidate_dir, case, size, gt, reference_dir))
    verdicts = [r["verdict"] for r in report["rows"]]
    if all(v == "PASS" for v in verdicts):
        report["overall"] = "PASS"
    elif any(v == "FAIL" for v in verdicts):
        report["overall"] = "FAIL"
    else:
        report["overall"] = "NOT_RUN"
    report["summary"] = {v: verdicts.count(v) for v in ("PASS", "FAIL", "NOT_RUN")}
    return report


def _fmt(value, spec):
    return "N/A" if value is None else format(value, spec)


def print_report(report: dict) -> None:
    print(f"=== Đối chiếu {report['candidate_dir']} với baseline {report['baseline_dir']} ===")
    sc = report["session_check"]
    if sc["detail"]:
        print(f"[{'Cảnh báo' if sc['ok'] else 'Lỗi'}] {sc['detail']}")
    for r in report["rows"]:
        line = (f"  {r['case']:14s} {r['size']:6s} | {r['verdict']:7s} | "
                f"rmse_v0={_fmt(r.get('grid_rmse_vs_v0'), '.6f')} px | "
                f"ssim={_fmt(r.get('ssim'), '.5f')} | iou={_fmt(r.get('coverage_iou'), '.5f')}")
        if "grid_rmse_vs_reference" in r:
            line += f" | vs_{r.get('reference_version')}={r['grid_rmse_vs_reference']:.6f} px"
        if "gt_rmse_candidate" in r:
            line += f" | GT={r['gt_rmse_candidate']:.5f} px"
        print(line)
        for msg in r["failures"]:
            print(f"      - {msg}")
    print(f"Kết luận: {report['overall']}")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Console Windows cp1252 không in được tiếng Việt.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.split("Ví dụ:")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True, help="Thư mục kết quả V0 (<case>-<size>.json/.png)")
    parser.add_argument("--candidate", required=True, help="Thư mục kết quả version cần kiểm")
    parser.add_argument("--reference", default=None,
                        help="Thư mục parent (ví dụ V1 khi kiểm V2) để báo thêm grid RMSE vs parent")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="ground_truth.json của synthetic")
    parser.add_argument("--json-out", default=None, help="Ghi báo cáo JSON ra đường dẫn này")
    parser.add_argument("--allow-cross-session", action="store_true",
                        help="Cho phép so sánh khác session (chỉ để debug, không dùng cho report)")
    args = parser.parse_args(argv)

    report = compare_dirs(Path(args.baseline), Path(args.candidate),
                          gt_path=Path(args.gt) if args.gt else None,
                          reference_dir=Path(args.reference) if args.reference else None,
                          allow_cross_session=args.allow_cross_session)
    print_report(report)
    if args.json_out:
        dump_json(report, Path(args.json_out))
        print(f"[OK] Đã ghi báo cáo: {args.json_out}")
    if report["overall"] == "REFUSED":
        return 2
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
