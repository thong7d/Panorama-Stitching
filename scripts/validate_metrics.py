#!/usr/bin/env python3
"""
============================================================================
CSC14120 - Parallel Programming
Script: Validate JSON Metrics against Schema (Plan v4 Section 4.3)
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
         Dao Quoc Tuan (23120392)
External sources: Python standard-library documentation; no copied code.
Description:
  - Validates output JSON metrics from benchmark runs.
  - Ensures required keys, datatypes, and value constraints are met.
  - V2-B0 (Đào Quốc Tuấn): kiểm tra chuỗi kế thừa parent_version
    (V0->None, V1->V0, V2->V1, V3->V2), đối chiếu version_manifest.json và
    kiểm tra contract canvas_origin_x/y, panorama_width/height khi có mặt
    (project_plan.md Mục 3.2, 4.3, 25.1 [H2]).
  - Exits with 0 if valid, non-zero on failure.
============================================================================
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

REQUIRED_TOP_KEYS = [
    "schema_version", "timestamp", "version", "parent_version", "optimization",
    "device_name", "image_width", "image_height", "runs", "warmups",
    "status", "warning", "keypoints_a", "keypoints_b", "matches", "inliers",
    "inlier_ratio", "transform_model", "homography_a_to_b", "timing_ms", "amdahl_model",
    "amdahl_parallel_fraction", "amdahl_smax"
]

REQUIRED_TIMING_STAGES = [
    "stage1_preprocess", "stage2_fast_nms_topk", "stage3_orb_descriptor",
    "stage4_matching", "stage5_ransac", "stage6_warping_blending",
    "kernel_total", "h2d", "control", "d2h", "end_to_end", "setup"
]

# Các trường canvas do V2-0 bổ sung; tương thích ngược nên chỉ kiểm khi có mặt,
# nhưng nếu có một trường thì bắt buộc đủ cả bốn.
CANVAS_KEYS = ["canvas_origin_x", "canvas_origin_y", "panorama_width", "panorama_height"]

# Giới hạn canvas an toàn (project_plan.md Mục 3.2): tối đa 4× mỗi chiều và
# 16× số pixel của ảnh A.
CANVAS_MAX_DIM_FACTOR = 4
CANVAS_MAX_PIXEL_FACTOR = 16

VERSION_RE = re.compile(r"^V(\d+)$")
DEFAULT_MANIFEST = Path(__file__).resolve().parent.parent / "version_manifest.json"


def expected_parent(version: str):
    """Trả về parent bắt buộc theo chuỗi kế thừa tuyến tính Mục 9 D1.

    V0 -> "None", Vn -> "V(n-1)". Trả về None nếu chuỗi version sai định dạng.
    """
    m = VERSION_RE.match(version)
    if not m:
        return None
    n = int(m.group(1))
    return "None" if n == 0 else f"V{n - 1}"


def load_version_manifest(path=None):
    """Đọc version_manifest.json; trả về dict id -> entry, hoặc {} nếu không có file."""
    manifest_path = Path(path) if path else DEFAULT_MANIFEST
    if not manifest_path.is_file():
        return {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {entry["id"]: entry for entry in data.get("versions", [])}


def _is_int(value) -> bool:
    # bool là lớp con của int trong Python; không chấp nhận true/false làm số đếm.
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _check_parent_chain(data, manifest) -> bool:
    version = data["version"]
    parent = data["parent_version"]
    want = expected_parent(version) if isinstance(version, str) else None
    if want is None:
        print(f"[Lỗi] 'version' phải có dạng V<số>, nhận được: {version!r}")
        return False
    if parent != want:
        print(f"[Lỗi] parent_version sai chuỗi kế thừa: {version} phải có parent "
              f"'{want}', nhận được '{parent}'")
        return False
    entry = manifest.get(version)
    if entry is not None:
        if entry.get("parent") != want:
            print(f"[Lỗi] version_manifest.json khai báo parent '{entry.get('parent')}' "
                  f"cho {version}, mâu thuẫn chuỗi kế thừa '{want}'")
            return False
        label = entry.get("optimization")
        if label and data["optimization"] != label:
            # Nhãn tối ưu chỉ là metadata hiển thị; cảnh báo để đồng bộ manifest,
            # không chặn số liệu đo.
            print(f"[Cảnh báo] optimization của {version} trong JSON ('{data['optimization']}') "
                  f"khác version_manifest.json ('{label}')")
    return True


def _check_canvas(data) -> bool:
    present = [k for k in CANVAS_KEYS if k in data]
    if not present:
        return True
    missing = [k for k in CANVAS_KEYS if k not in data]
    if missing:
        print(f"[Lỗi] Có {present} nhưng thiếu các trường canvas: {missing}")
        return False
    for k in CANVAS_KEYS:
        if not _is_int(data[k]):
            print(f"[Lỗi] '{k}' phải là số nguyên, nhận được: {data[k]!r}")
            return False

    ox, oy = data["canvas_origin_x"], data["canvas_origin_y"]
    pw, ph = data["panorama_width"], data["panorama_height"]
    w, h = data["image_width"], data["image_height"]

    if data["status"] == "FAILURE":
        # Pipeline thất bại không được báo một canvas như thể đã render thành công.
        if (ox, oy, pw, ph) != (0, 0, 0, 0):
            print(f"[Lỗi] status FAILURE nhưng canvas khác 0: origin=({ox},{oy}), size={pw}x{ph}")
            return False
        return True

    if pw <= 0 or ph <= 0:
        print(f"[Lỗi] status {data['status']} nhưng panorama_width/height không dương: {pw}x{ph}")
        return False
    # Canvas nằm trong frame A và luôn bao trọn ảnh A (Mục 3.1).
    if ox > 0 or oy > 0:
        print(f"[Lỗi] canvas_origin phải <= 0 trong frame A, nhận được ({ox},{oy})")
        return False
    if ox + pw < w or oy + ph < h:
        print(f"[Lỗi] Canvas origin=({ox},{oy}) size={pw}x{ph} không bao trọn ảnh A {w}x{h}")
        return False
    if (pw > CANVAS_MAX_DIM_FACTOR * w or ph > CANVAS_MAX_DIM_FACTOR * h or
            pw * ph > CANVAS_MAX_PIXEL_FACTOR * w * h):
        print(f"[Lỗi] Canvas {pw}x{ph} vượt giới hạn an toàn 4×/16× của ảnh {w}x{h}")
        return False
    return True


def validate_metrics_json(json_path: str, manifest=None) -> bool:
    if not os.path.isfile(json_path):
        print(f"[Lỗi] Không tìm thấy tệp: {json_path}")
        return False

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[Lỗi] Phân tích JSON thất bại trong {json_path}: {e}")
        return False

    if manifest is None:
        try:
            manifest = load_version_manifest()
        except Exception as e:
            print(f"[Lỗi] Không đọc được version_manifest.json: {e}")
            return False

    # Kiểm tra các khóa cấp cao nhất
    for k in REQUIRED_TOP_KEYS:
        if k not in data:
            print(f"[Lỗi] Thiếu khóa bắt buộc cấp cao nhất: '{k}'")
            return False

    # Kiểm tra mảng homography
    H = data["homography_a_to_b"]
    if (not isinstance(H, list) or len(H) != 9 or
            not all(_is_finite_number(v) for v in H)):
        print(f"[Lỗi] 'homography_a_to_b' phải là danh sách 9 số hữu hạn, nhận được: {H}")
        return False

    for key in ["image_width", "image_height", "runs", "warmups",
                "keypoints_a", "keypoints_b", "matches", "inliers"]:
        if not _is_int(data[key]) or data[key] < 0:
            print(f"[Lỗi] '{key}' phải là số nguyên không âm")
            return False
    if data["image_width"] <= 0 or data["image_height"] <= 0 or data["runs"] <= 0:
        print("[Lỗi] Kích thước ảnh và số lần chạy runs phải là số dương")
        return False

    if not _check_parent_chain(data, manifest):
        return False

    p = data["amdahl_parallel_fraction"]
    smax = data["amdahl_smax"]
    if not _is_finite_number(p) or p < 0.0 or p >= 1.0:
        print(f"[Lỗi] Tỷ lệ song song hóa Amdahl p không hợp lệ: {p}")
        return False
    if (not _is_finite_number(smax) or
            abs(smax - 1.0 / (1.0 - p)) > max(0.01, 0.002 * smax)):
        print(f"[Lỗi] Giá trị Amdahl S_max không nhất quán với p: p={p}, S_max={smax}")
        return False

    # Kiểm tra cấu trúc timing
    timing = data["timing_ms"]
    if not isinstance(timing, dict):
        print("[Lỗi] 'timing_ms' phải là object")
        return False
    for stage in REQUIRED_TIMING_STAGES:
        if stage not in timing:
            print(f"[Lỗi] Thiếu giai đoạn đo thời gian: '{stage}'")
            return False
        stage_timing = timing[stage]
        if (not isinstance(stage_timing, dict) or
                not all(k in stage_timing for k in ["avg", "median", "min"])):
            print(f"[Lỗi] Giai đoạn '{stage}' phải chứa đủ các trường 'avg', 'median', và 'min'")
            return False
        values = [stage_timing[k] for k in ["avg", "median", "min"]]
        if not all(_is_finite_number(v) and v >= 0 for v in values):
            print(f"[Lỗi] Thời gian của giai đoạn '{stage}' phải là số hữu hạn không âm")
            return False
        if stage_timing["min"] > stage_timing["median"] + 1e-6:
            print(f"[Lỗi] Giai đoạn '{stage}' có min > median")
            return False
        if stage_timing["min"] > stage_timing["avg"] + 1e-6:
            print(f"[Lỗi] Giai đoạn '{stage}' có min > avg")
            return False

    # Kiểm tra các giá trị status
    if data["status"] not in ["SUCCESS", "LOW_CONFIDENCE", "FAILURE"]:
        print(f"[Lỗi] Trạng thái '{data['status']}' không hợp lệ, kỳ vọng SUCCESS, LOW_CONFIDENCE, hoặc FAILURE")
        return False

    if data["transform_model"] not in ["homography", "translation_fallback"]:
        print(
            f"[Lỗi] transform_model '{data['transform_model']}' không hợp lệ; "
            "kỳ vọng homography hoặc translation_fallback"
        )
        return False

    if data["inliers"] > data["matches"]:
        print("[Lỗi] Số lượng inlier không thể vượt quá số lượng matches")
        return False
    if not _is_finite_number(data["inlier_ratio"]):
        print("[Lỗi] inlier_ratio phải là số hữu hạn")
        return False
    expected_ratio = data["inliers"] / data["matches"] if data["matches"] else 0.0
    if abs(data["inlier_ratio"] - expected_ratio) > 5e-4:
        print("[Lỗi] inlier_ratio không nhất quán với inliers/matches")
        return False

    if not _check_canvas(data):
        return False

    print(f"[OK] Số liệu JSON hợp lệ: {json_path}")
    return True


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Console Windows cp1252 không in được tiếng Việt.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Kiểm tra JSON metrics theo schema Mục 4.3 và chuỗi parent_version.")
    parser.add_argument("json_paths", nargs="+", help="Một hoặc nhiều file metrics JSON")
    parser.add_argument("--manifest", default=None,
                        help="Đường dẫn version_manifest.json (mặc định: gốc repository)")
    args = parser.parse_args(argv)

    try:
        manifest = load_version_manifest(args.manifest)
    except Exception as e:
        print(f"[Lỗi] Không đọc được version manifest: {e}")
        return 1
    if args.manifest and not manifest:
        print(f"[Lỗi] Không tìm thấy hoặc rỗng version manifest: {args.manifest}")
        return 1

    all_valid = True
    for p in args.json_paths:
        if not validate_metrics_json(p, manifest):
            all_valid = False
    return 0 if all_valid else 1


if __name__ == '__main__':
    sys.exit(main())
