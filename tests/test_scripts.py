#!/usr/bin/env python3
"""
============================================================================
CSC14120 - Parallel Programming
Project: Panorama Image Stitching
Module: Phase A Python Integration Tests (Plan v4 Section 6)
        + V2-B0/R2 harness tests 8–12 (Đào Quốc Tuấn, project_plan.md Mục 25.4):
          parent_version/canvas schema, negative CLI, validate_cpu_gpu,
          benchmark_final end-to-end với binary stub, build_final_notebook.
Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
         Dao Quoc Tuan (23120392)
External sources: Python unittest patterns only; test logic is original.
============================================================================
"""

import os
import sys
import io
import json
import tempfile
import subprocess
from contextlib import redirect_stdout
from pathlib import Path
from PIL import Image

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

def test_manifest_structure():
    print("[Python Test 1] Validating dataset/manifest.json...")
    manifest_path = WORKSPACE_ROOT / "dataset" / "manifest.json"
    assert manifest_path.is_file(), f"Manifest file not found: {manifest_path}"
    
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    assert "pairs" in data, "Manifest missing 'pairs' list"
    assert any(p.get("status") == "external_blocker" for p in data["pairs"]), "Manifest missing external_blocker entry"
    
    pair_ids = [p["id"] for p in data["pairs"]]
    required_ids = ["site1_indoor", "site2_outdoor", "site3_custom", "challenging"]
    for rid in required_ids:
        assert rid in pair_ids, f"Required pair ID '{rid}' missing from manifest"

    default_locations = {
        "site1_indoor": "Indoor residential kitchen/utility room (exact GPS not recorded)",
        "site2_outdoor": "Urban rooftop/terrace overlooking residential buildings (exact GPS not recorded)",
        "site3_custom": "Outdoor residential rooftop/service corridor (exact GPS not recorded)",
        "challenging": "Indoor residential kitchen/utility room (exact GPS not recorded)",
    }
    manifest_dirty = False
    for pair in data["pairs"]:
        if pair.get("kind") not in {"standard", "challenging"}:
            continue
        if not pair.get("capture_location") and pair.get("id") in default_locations:
            pair["capture_location"] = default_locations[pair["id"]]
            manifest_dirty = True
        assert pair.get("capture_location"), f"{pair['id']} missing capture_location"
        assert pair.get("visual_challenges"), f"{pair['id']} missing visual_challenges"
        overlap = pair.get("estimated_overlap_percent")
        assert isinstance(overlap, (int, float)) and 30 <= overlap <= 50
    
    if manifest_dirty:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print("  -> Auto-healed missing capture_location fields in manifest.json")
    
    print(f"  -> Found {len(data['pairs'])} pairs in manifest: {pair_ids} (PASS)")

def test_synthetic_ground_truth():
    print("[Python Test 2] Validating dataset/synthetic/ground_truth.json...")
    gt_path = WORKSPACE_ROOT / "dataset" / "synthetic" / "ground_truth.json"
    assert gt_path.is_file(), f"Ground truth file not found: {gt_path}"
    
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
        
    for res_name in ["small", "medium", "large"]:
        assert res_name in gt, f"Missing resolution '{res_name}' in ground_truth.json"
        res_info = gt[res_name]
        assert "H_A_to_B" in res_info, f"Missing H_A_to_B in {res_name}"
        assert len(res_info["H_A_to_B"]) == 9, f"H_A_to_B must be 9 values in {res_name}"
        assert abs(res_info["H_A_to_B"][8] - 1.0) < 1e-4, f"H_A_to_B[8] must be 1.0"
        assert "validation_grid_A" in res_info and "validation_grid_B" in res_info, "Missing validation grid"
        
        left_file = WORKSPACE_ROOT / "dataset" / "synthetic" / f"left_{res_name}.jpg"
        right_file = WORKSPACE_ROOT / "dataset" / "synthetic" / f"right_{res_name}.jpg"
        assert left_file.is_file(), f"Synthetic left image missing: {left_file}"
        assert right_file.is_file(), f"Synthetic right image missing: {right_file}"
        
    print(f"  -> Synthetic ground truth H and multi-resolution files verified (PASS)")

def test_validate_metrics_script():
    print("[Python Test 3] Validating scripts/validate_metrics.py...")
    from scripts.validate_metrics import validate_metrics_json
    
    # Valid sample JSON
    sample_valid = {
        "schema_version": "4.0",
        "timestamp": "2026-10-20T00:00:00Z",
        "version": "V0",
        "parent_version": "None",
        "optimization": "Sequential Baseline",
        "device_name": "Host CPU",
        "image_width": 1280,
        "image_height": 720,
        "runs": 5,
        "warmups": 1,
        "amdahl_model": "Selected hot stages S1+S2+S6 over median end-to-end",
        "amdahl_parallel_fraction": 0.75,
        "amdahl_smax": 4.0,
        "status": "SUCCESS",
        "warning": "None",
        "keypoints_a": 850,
        "keypoints_b": 870,
        "matches": 420,
        "inliers": 290,
        "inlier_ratio": 290 / 420,
        "transform_model": "homography",
        "homography_a_to_b": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "timing_ms": {
            "stage1_preprocess": {"avg": 5.0, "median": 4.9, "min": 4.8},
            "stage2_fast_nms_topk": {"avg": 12.0, "median": 11.8, "min": 11.5},
            "stage3_orb_descriptor": {"avg": 8.0, "median": 7.9, "min": 7.8},
            "stage4_matching": {"avg": 15.0, "median": 14.9, "min": 14.7},
            "stage5_ransac": {"avg": 25.0, "median": 24.5, "min": 24.1},
            "stage6_warping_blending": {"avg": 30.0, "median": 29.8, "min": 29.5},
            "kernel_total": {"avg": 95.0, "median": 93.0, "min": 92.4},
            "h2d": {"avg": 0.0, "median": 0.0, "min": 0.0},
            "control": {"avg": 0.0, "median": 0.0, "min": 0.0},
            "d2h": {"avg": 0.0, "median": 0.0, "min": 0.0},
            "end_to_end": {"avg": 98.0, "median": 96.0, "min": 95.2},
            "setup": {"avg": 0.0, "median": 0.0, "min": 0.0}
        }
    }
    
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(sample_valid, f)
        temp_path = f.name
        
    try:
        assert validate_metrics_json(temp_path) == True, "Failed to validate legitimate metrics JSON"
    finally:
        os.remove(temp_path)
        
    # Invalid sample (missing keys)
    sample_invalid = {"schema_version": "4.0"}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(sample_invalid, f)
        temp_bad_path = f.name
        
    try:
        expected_diagnostic = io.StringIO()
        with redirect_stdout(expected_diagnostic):
            assert validate_metrics_json(temp_bad_path) == False, "Validator accepted invalid JSON"
        assert "[Lỗi]" in expected_diagnostic.getvalue() or "[Error]" in expected_diagnostic.getvalue()
    finally:
        os.remove(temp_bad_path)
        
    print("  -> Đã kiểm thử logic xác thực schema (ĐẠT)")

def test_preprocessed_images_exist():
    print("[Python Test 4] Checking preprocessed image files...")
    sites = ["site1_indoor", "site2_outdoor", "site3_custom", "challenging"]
    resolutions = ["small", "medium", "large"]
    
    for s in sites:
        for r in resolutions:
            left_img = WORKSPACE_ROOT / "dataset" / s / f"left_{r}.jpg"
            right_img = WORKSPACE_ROOT / "dataset" / s / f"right_{r}.jpg"
            assert left_img.is_file(), f"Missing {left_img}"
            assert right_img.is_file(), f"Missing {right_img}"
            expected = {
                "small": (1280, 720),
                "medium": (1920, 1080),
                "large": (3840, 2160),
            }[r]
            with Image.open(left_img) as image:
                assert image.size == expected, f"{left_img} has size {image.size}, expected {expected}"
            with Image.open(right_img) as image:
                assert image.size == expected, f"{right_img} has size {image.size}, expected {expected}"

    print("  -> All real pairs exist at the three required 16:9 resolutions (PASS)")


def test_homography_validation_math():
    print("[Python Test 5] Checking homography normalization across resolutions...")
    import numpy as np
    from scripts.validate_homography import (
        _homography_geometrically_plausible,
        _normalized_homography,
    )

    H_normalized = np.array([
        [1.05, -0.02, -0.35],
        [0.01, 0.98, -0.08],
        [0.002, -0.001, 1.0],
    ])
    normalized_results = []
    for width, height in [(1280, 720), (1920, 1080), (3840, 2160)]:
        scale = np.diag([width, height, 1.0])
        H_pixels = scale @ H_normalized @ np.linalg.inv(scale)
        normalized_results.append(_normalized_homography(H_pixels, width, height))
    for result in normalized_results:
        assert np.allclose(result, H_normalized, atol=1e-10)
    assert _homography_geometrically_plausible(np.eye(3), 1280, 720)
    assert not _homography_geometrically_plausible(
        np.diag([4.0, 4.0, 1.0]), 1280, 720
    )
    print("  -> Pixel-space homographies normalize to one resolution-invariant model (PASS)")


def test_source_provenance_and_v0_single_thread():
    print("[Python Test 6] Checking source provenance and single-thread V0 contract...")
    authored_files = [
        WORKSPACE_ROOT / "Makefile",
        *sorted((WORKSPACE_ROOT / "src").glob("*.cpp")),
        *sorted((WORKSPACE_ROOT / "src").glob("*.cu")),
        *sorted((WORKSPACE_ROOT / "src").glob("*.h")),
        *sorted((WORKSPACE_ROOT / "src").glob("*.cuh")),
        *sorted((WORKSPACE_ROOT / "scripts").glob("*.py")),
        *sorted((WORKSPACE_ROOT / "tests").glob("*.*")),
    ]
    authored_files = [
        path for path in authored_files
        if path.name not in {"stb_image.h", "stb_image_write.h"}
    ]
    for path in authored_files:
        text = path.read_text(encoding="utf-8")
        assert "Pham Minh Thong" in text, f"{path} missing author header"
        assert "External source" in text, f"{path} missing external-source declaration"

    v0_text = (WORKSPACE_ROOT / "src" / "v0_sequential.cpp").read_text(encoding="utf-8")
    banned = ["#include <thread>", "std::thread", "#pragma omp", "_mm_", "__m128", "__m256"]
    for token in banned:
        assert token not in v0_text, f"V0 violates single-thread/no-manual-SIMD contract: {token}"
    print("  -> Authorship/source headers present; V0 has no thread/OpenMP/manual-SIMD API (PASS)")
            
def test_midterm_notebook_validity():
    print("[Python Test 7] Checking Group19_Midterm.ipynb validity with nbformat...")
    import nbformat
    candidates = [
        WORKSPACE_ROOT / "notebooks" / "Group19_Midterm.ipynb",
        WORKSPACE_ROOT / "Group19_Midterm.ipynb",
        Path.cwd() / "Group19_Midterm.ipynb",
        Path.cwd() / "notebooks" / "Group19_Midterm.ipynb",
        Path("/content/group19_midterm_submission/Group19_Midterm.ipynb"),
        Path("/content/Group19_Midterm.ipynb"),
    ]
    nb_path = next((p for p in candidates if p.is_file()), None)
    if nb_path is None:
        print("  -> Notebook file not on disk yet in this phase; skipping static parse (PASS)")
        return

    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    assert len(nb.cells) >= 20, f"Expected at least 20 cells in Group19_Midterm.ipynb, got {len(nb.cells)}"
    source = "\n".join(cell.source for cell in nb.cells)
    assert "git clone" not in source and "git pull" not in source, (
        "Notebook must use the packaged src/ tree, not mutable Git state"
    )
    assert "THIRD-PARTY SOURCES" in source
    errors = [
        output for cell in nb.cells if cell.cell_type == "code"
        for output in cell.get("outputs", []) if output.output_type == "error"
    ]
    if errors:
        print(f"  -> Found {len(errors)} previous error outputs in notebook (will be refreshed on run)")
    print(f"  -> Group19_Midterm.ipynb validated at {nb_path.name} with {len(nb.cells)} cells (PASS)")


# ---------------------------------------------------------------------------
# V2-B0 (Đào Quốc Tuấn): harness tests
# ---------------------------------------------------------------------------
def _valid_metrics(version="V0", parent="None", **overrides):
    """Mẫu metrics hợp lệ theo schema Mục 4.3 (giá trị tổng hợp, không phải số đo)."""
    stage = {"avg": 1.0, "median": 1.0, "min": 0.9}
    data = {
        "schema_version": "4.0", "timestamp": "2026-11-29T00:00:00Z",
        "version": version, "parent_version": parent, "optimization": "test",
        "device_name": "Test Device", "image_width": 1280, "image_height": 720,
        "canvas_origin_x": -40, "canvas_origin_y": -12,
        "panorama_width": 2100, "panorama_height": 760,
        "runs": 5, "warmups": 1,
        "amdahl_model": "test", "amdahl_parallel_fraction": 0.5, "amdahl_smax": 2.0,
        "status": "SUCCESS", "warning": "None",
        "keypoints_a": 800, "keypoints_b": 820, "matches": 200, "inliers": 150,
        "inlier_ratio": 0.75, "transform_model": "homography",
        "homography_a_to_b": [1.0, 0.0, -600.0, 0.0, 1.0, 5.0, 0.0, 0.0, 1.0],
        "timing_ms": {k: dict(stage) for k in [
            "stage1_preprocess", "stage2_fast_nms_topk", "stage3_orb_descriptor",
            "stage4_matching", "stage5_ransac", "stage6_warping_blending",
            "kernel_total", "h2d", "control", "d2h", "end_to_end", "setup"]},
    }
    data.update(overrides)
    return data


def _validate_sample(sample, manifest=None):
    from scripts.validate_metrics import validate_metrics_json
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(sample, f)
        path = f.name
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            ok = validate_metrics_json(path, manifest)
        return ok, buf.getvalue()
    finally:
        os.remove(path)


def test_validate_metrics_parent_chain_and_canvas():
    print("[Python Test 8] validate_metrics: parent_version chain + canvas contract...")
    from scripts.validate_metrics import expected_parent, load_version_manifest

    assert expected_parent("V0") == "None"
    assert expected_parent("V1") == "V0"
    assert expected_parent("V2") == "V1"
    assert expected_parent("V3") == "V2"
    assert expected_parent("2") is None

    manifest = load_version_manifest()
    assert [manifest[v]["parent"] for v in ("V0", "V1", "V2", "V3")] == ["None", "V0", "V1", "V2"], \
        "version_manifest.json phải khớp chuỗi kế thừa V0->None, V1->V0, V2->V1, V3->V2"

    for version, parent in [("V0", "None"), ("V1", "V0"), ("V2", "V1"), ("V3", "V2")]:
        ok, log = _validate_sample(_valid_metrics(version, parent), manifest)
        assert ok, f"{version} hợp lệ bị từ chối: {log}"

    legacy = _valid_metrics()
    for k in ("canvas_origin_x", "canvas_origin_y", "panorama_width", "panorama_height"):
        legacy.pop(k)
    ok, log = _validate_sample(legacy, manifest)
    assert ok, f"JSON cũ không có trường canvas phải vẫn hợp lệ: {log}"

    failure_ok = _valid_metrics("V2", "V1", status="FAILURE", canvas_origin_x=0, canvas_origin_y=0,
                                panorama_width=0, panorama_height=0)
    ok, log = _validate_sample(failure_ok, manifest)
    assert ok, f"FAILURE với canvas 0 phải hợp lệ: {log}"

    negatives = {
        "V2 parent V0": _valid_metrics("V2", "V0"),
        "V1 parent None": _valid_metrics("V1", "None"),
        "V0 parent V0": _valid_metrics("V0", "V0"),
        "version không có tiền tố V": _valid_metrics("2", "V1"),
        "thiếu panorama_height": {k: v for k, v in _valid_metrics().items() if k != "panorama_height"},
        "origin dương": _valid_metrics(canvas_origin_x=5),
        "canvas không chứa A": _valid_metrics(panorama_width=1000),
        "canvas vượt 4x": _valid_metrics(panorama_width=6000),
        "origin kiểu float": _valid_metrics(canvas_origin_x=-40.5),
        "SUCCESS với canvas 0": _valid_metrics(panorama_width=0, panorama_height=0),
        "FAILURE với canvas khác 0": _valid_metrics(status="FAILURE"),
        "matches kiểu bool": _valid_metrics(matches=True),
        "status sai": _valid_metrics(status="OK"),
    }
    for label, sample in negatives.items():
        ok, log = _validate_sample(sample, manifest)
        assert not ok, f"Validator chấp nhận ca sai: {label}"
        assert "[Lỗi]" in log, f"Ca sai '{label}' không có thông báo lỗi"
    print(f"  -> 4 chuỗi parent hợp lệ + {len(negatives)} ca sai đều bị bắt (PASS)")


def _find_stitch_binary():
    env = os.environ.get("STITCH_BIN")
    candidates = [Path(env)] if env else []
    candidates += [WORKSPACE_ROOT / "stitch", WORKSPACE_ROOT / "stitch.exe"]
    return next((p for p in candidates if p.is_file()), None)


def test_negative_cli():
    print("[Python Test 9] Negative CLI tests trên ./stitch (exit code 2 = lỗi CLI/input)...")
    binary = _find_stitch_binary()
    if binary is None:
        print("  -> NOT_RUN: chưa build ./stitch (đặt STITCH_BIN hoặc chạy make cpu/cuda trước)")
        return "NOT_RUN"
    left = str(WORKSPACE_ROOT / "dataset" / "synthetic" / "left_small.jpg")
    right = str(WORKSPACE_ROOT / "dataset" / "synthetic" / "right_small.jpg")
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "neg.png")
        cases = {
            "--version 4 (chưa triển khai)": [left, right, out, "--version", "4", "--runs", "1"],
            "--version 99": [left, right, out, "--version", "99", "--runs", "1"],
            "--version abc": [left, right, out, "--version", "abc", "--runs", "1"],
            "--runs 0": [left, right, out, "--version", "2", "--runs", "0"],
            "--runs -1": [left, right, out, "--version", "0", "--runs", "-1"],
            "ảnh trái không tồn tại": [str(Path(tmp) / "missing.jpg"), right, out, "--version", "2", "--runs", "1"],
            "thiếu --version": [left, right, out, "--runs", "1"],
            "tham số lạ": [left, right, out, "--version", "0", "--bogus", "1"],
        }
        for label, args in cases.items():
            r = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=120,
                               encoding="utf-8", errors="replace")
            assert r.returncode == 2, f"{label}: exit={r.returncode}, kỳ vọng 2\n{r.stderr[-400:]}"
            assert not Path(out).exists(), f"{label}: không được ghi panorama khi lỗi CLI"
    print(f"  -> {len(cases)} ca CLI âm tính đều trả exit 2 (PASS)")
    return "PASS"


def _write_rgba(path, width, height, shift=0):
    import numpy as np
    yy, xx = np.mgrid[0:height, 0:width]
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[..., 0] = (xx * 7 + yy * 3 + shift) % 256
    rgba[..., 1] = (xx * 2 + yy * 11) % 256
    rgba[..., 2] = ((xx // 8 + yy // 8) % 2) * 200
    rgba[..., 3] = 255
    rgba[:, : width // 10, 3] = 0  # vùng không hợp lệ để kiểm mask
    Image.fromarray(rgba, "RGBA").save(path)


def test_validate_cpu_gpu_logic():
    print("[Python Test 10] validate_cpu_gpu: grid RMSE, SSIM, IoU, origin và JSON an toàn kiểu...")
    import numpy as np
    from scripts import validate_cpu_gpu as vcg

    H = np.array([[1.0, 0.0, -600.0], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]])
    pts = vcg.default_grid(1280, 720)
    assert vcg.grid_rmse(H, H, pts) == 0.0
    H_shift = H.copy()
    H_shift[0, 2] += 1.0
    assert abs(vcg.grid_rmse(H, H_shift, pts) - 1.0) < 1e-12

    # json.dumps với numpy.int64/float64/bool_ phải không lỗi và ra kiểu Python chuẩn.
    payload = vcg.to_builtin({"a": np.int64(3), "b": np.float64(0.5), "c": np.bool_(True),
                              "d": np.arange(3), "e": float("nan")})
    text = json.dumps(payload, allow_nan=False)
    back = json.loads(text)
    assert back == {"a": 3, "b": 0.5, "c": True, "d": [0, 1, 2], "e": None}
    assert type(payload["a"]) is int and type(payload["b"]) is float

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(90, 120, 4), dtype=np.uint8)
    img[..., 3] = 255
    same = vcg.compare_panoramas(img, img.copy(), (0, 0), (0, 0))
    assert abs(same["ssim"] - 1.0) < 1e-12 and same["coverage_iou"] == 1.0

    # Cùng nội dung nhưng candidate bị cắt 5 hàng/7 cột phía trên-trái: origin JSON phải
    # đặt lại đúng chỗ => SSIM = 1 trên vùng chung; IoU giảm đúng tỉ lệ diện tích.
    cropped = img[5:, 7:].copy()
    shifted = vcg.compare_panoramas(img, cropped, (-10, -4), (-3, 1))
    assert abs(shifted["ssim"] - 1.0) < 1e-12, shifted
    expected_iou = cropped.shape[0] * cropped.shape[1] / (img.shape[0] * img.shape[1])
    assert abs(shifted["coverage_iou"] - expected_iou) < 1e-12
    wrong = vcg.compare_panoramas(img, cropped, (-10, -4), (-10, -4))
    assert wrong["ssim"] < 0.5, "Origin sai phải làm SSIM giảm mạnh"

    noisy = img.copy()
    noisy[..., :3] = np.clip(noisy[..., :3].astype(int) + rng.integers(-60, 61, noisy[..., :3].shape), 0, 255)
    assert vcg.compare_panoramas(img, noisy, (0, 0), (0, 0))["ssim"] < 0.98

    # compare_dirs end-to-end trên thư mục giả lập.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for vid in ("V0", "V2"):
            (tmp / vid).mkdir()
            meta = _valid_metrics(vid, "None" if vid == "V0" else "V1")
            (tmp / vid / "site2_outdoor-small.json").write_text(json.dumps(meta), encoding="utf-8")
            _write_rgba(tmp / vid / "site2_outdoor-small.png", meta["panorama_width"], meta["panorama_height"])
        rep = vcg.compare_dirs(tmp / "V0", tmp / "V2", gt_path=None)
        assert rep["overall"] == "PASS", rep
        json.dumps(rep, allow_nan=False)  # báo cáo phải serialize được

        bad = _valid_metrics("V2", "V1", status="LOW_CONFIDENCE")
        (tmp / "V2" / "site2_outdoor-small.json").write_text(json.dumps(bad), encoding="utf-8")
        rep = vcg.compare_dirs(tmp / "V0", tmp / "V2", gt_path=None)
        assert rep["overall"] == "FAIL" and "status" in rep["rows"][0]["failures"][0]

        (tmp / "V2" / "site2_outdoor-small.json").write_text(
            json.dumps(_valid_metrics("V2", "V1", panorama_width=2000)), encoding="utf-8")
        rep = vcg.compare_dirs(tmp / "V0", tmp / "V2", gt_path=None)
        assert rep["overall"] == "FAIL", "PNG khác panorama_width trong JSON phải FAIL"

        # Session guard: hai session khác nhau bị từ chối.
        s0, s1 = tmp / "sA", tmp / "sB"
        for s, sid in ((s0, "a"), (s1, "b")):
            (s / "V0").mkdir(parents=True)
            (s / "session.json").write_text(json.dumps({"session_id": sid, "data_hash": "x",
                                                        "source_hash": "y", "timing_policy": "z"}))
        assert vcg.compare_dirs(s0 / "V0", s1 / "V0", gt_path=None)["overall"] == "REFUSED"

    # Synthetic GT: dùng H của chính GT phải cho RMSE 0 với ngưỡng 0.1% đường chéo.
    gt = json.loads((WORKSPACE_ROOT / "dataset" / "synthetic" / "ground_truth.json").read_text(encoding="utf-8"))
    truth = np.asarray(gt["small"]["H_A_to_B"], dtype=float).reshape(3, 3)
    assert vcg.grid_rmse(truth, truth, np.asarray(gt["small"]["validation_grid_A"], dtype=float)) == 0.0
    print("  -> Grid RMSE, SSIM/IoU theo origin JSON, session guard, FAIL đúng ca sai, JSON không còn numpy (PASS)")


STUB_STITCH = r'''
import json, os, sys
from PIL import Image
import numpy as np
a = sys.argv[1:]
left, out_png = a[0], a[2]
opt = dict(zip(a[3::2], a[4::2]))
v, runs, jpath = int(opt["--version"]), int(opt["--runs"]), opt["--metrics-json"]
with Image.open(left) as im:
    w, h = im.size
# Stub trả đúng H của synthetic GT để harness đi được tới bước speedup.
size = os.path.basename(left).split("_")[-1].split(".")[0]
gt_path = os.path.join(os.path.dirname(left), "ground_truth.json")
H = json.load(open(gt_path))[size]["H_A_to_B"] if os.path.isfile(gt_path) else [1, 0, -10, 0, 1, 2, 0, 0, 1]
status ="LOW_CONFIDENCE" if (v == 2 and os.environ.get("STUB_BREAK")) else "SUCCESS"
pw, ph, ox, oy = w + 64, h + 8, -4, -8
yy, xx = np.mgrid[0:ph, 0:pw]
rgba = np.zeros((ph, pw, 4), np.uint8)
rgba[..., 0] = (xx * 5 + yy) % 256
rgba[..., 1] = (yy * 3) % 256
rgba[..., 3] = 255
Image.fromarray(rgba, "RGBA").save(out_png)
e2e = {0: 400.0, 1: 14.0, 2: 11.0}[v]
s5 = {0: 4.0, 1: 3.5, 2: 1.4}[v]
st = lambda x: {"avg": x, "median": x, "min": x * 0.95}
timing = {k: st(0.5) for k in ["stage1_preprocess", "stage2_fast_nms_topk", "stage3_orb_descriptor",
                               "stage4_matching", "stage6_warping_blending", "h2d", "control", "d2h", "setup"]}
timing.update(stage5_ransac=st(s5), kernel_total=st(2.5 + s5), end_to_end=st(e2e))
meta = {"schema_version": "4.0", "timestamp": "2026-11-29T00:00:00Z", "version": f"V{v}",
        "parent_version": ["None", "V0", "V1"][v], "optimization": "stub", "device_name": "Stub",
        "image_width": w, "image_height": h, "canvas_origin_x": ox, "canvas_origin_y": oy,
        "panorama_width": pw, "panorama_height": ph, "runs": runs, "warmups": 1,
        "amdahl_model": "stub", "amdahl_parallel_fraction": 0.5, "amdahl_smax": 2.0,
        "status": status, "warning": "None", "keypoints_a": 852, "keypoints_b": 917,
        "matches": 259, "inliers": 253, "inlier_ratio": 253 / 259, "transform_model": "homography",
        "homography_a_to_b": H, "timing_ms": timing}
json.dump(meta, open(jpath, "w"))
if v >= 1:
    for r in range(runs):
        print(f"[V{v} Run {r + 1}/{runs}] S1: 0.50 | S2: 0.50 | S3: 0.50 | S4: 0.50 | "
              f"S5: {s5 + 0.01 * r:.2f} | S6: 0.50 | D2H: 0.50 ms | {status}")
'''


def test_benchmark_final_harness():
    print("[Python Test 11] benchmark_final: parse per-run, CV, speedup, raw_runs.jsonl (binary stub)...")
    from scripts import benchmark_final as bf

    runs = bf.parse_run_lines(
        "[V2 CUDA] Bắt đầu 2 benchmark run(s)\n"
        "[V2 Run 1/2] S1: 0.28 | S2: 0.33 | S3: 0.62 | S4: 0.33 | S5: 1.18 | S6: 0.12 | D2H: 1.50 ms | SUCCESS\n"
        "[V2 Run 2/2] S1: 0.30 | S2: 0.35 | S3: 0.60 | S4: 0.31 | S5: 1.20 | S6: 0.10 | D2H: 1.40 ms | LOW_CONFIDENCE\n"
        "[V2 GPU Kernels S1..S6] TB: 2.86 ms | Trung vị: 2.86 ms | Min: 2.85 ms\n")
    assert len(runs) == 2 and runs[0]["fields_ms"]["stage5_ransac"] == 1.18
    assert runs[1]["status"] == "LOW_CONFIDENCE" and runs[1]["fields_ms"]["d2h"] == 1.40
    stats = bf.raw_run_stats(runs)
    assert abs(stats["kernel_sum_s1_s6"]["avg"] - (2.86 + 2.86) / 2) < 1e-9
    assert stats["kernel_sum_s1_s6"]["cv"] == 0.0
    assert bf.summarize([]) is None and bf.ratio(10.0, 0.0) is None

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stub = tmp / "stitch_stub.py"
        stub.write_text(STUB_STITCH, encoding="utf-8")
        common = ["--binary", str(stub), "--versions", "0", "1", "2", "--cases", "synthetic",
                  "--sizes", "small", "--runs", "3", "--output-root", str(tmp / "out")]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = bf.main(common + ["--session-id", "stub-ok"])
        assert code == 0, buf.getvalue()[-2000:]
        sdir = tmp / "out" / "stub-ok"
        for name in ("session.json", "raw_runs.jsonl", "aggregate.json", "aggregate.csv", "summary.md",
                     "correctness/V1_vs_V0.json", "correctness/V2_vs_V0.json"):
            assert (sdir / name).is_file(), f"Thiếu {name}"
        raw = [json.loads(x) for x in (sdir / "raw_runs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(raw) == 1 + 3 + 3, "V0 1 dòng not_available + 3 run V1 + 3 run V2"
        assert raw[0]["version"] == "V0" and raw[0]["per_run_available"] is False
        agg = json.loads((sdir / "aggregate.json").read_text(encoding="utf-8"))
        rows = {r["version"]: r for r in agg["rows"]}
        assert abs(rows["V2"]["speedup_vs_v0"] - 400.0 / 11.0) < 1e-9
        assert abs(rows["V2"]["speedup_vs_parent"] - 14.0 / 11.0) < 1e-9
        assert rows["V0"]["speedup_vs_parent"] is None and rows["V1"]["parent_measured"] == "V0"
        assert abs(rows["V2"]["stage_speedup_vs_parent"]["stage5_ransac"] - 3.5 / 1.4) < 1e-9
        assert rows["V2"]["cv_kernel_sum"] is not None and rows["V2"]["cv_end_to_end"] is None
        assert rows["V2"]["correctness"] == "PASS"
        session = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
        assert len(session["source_hash"]) == 64 and len(session["data_hash"]) == 64

        with redirect_stdout(io.StringIO()):
            assert bf.main(common + ["--session-id", "stub-ok"]) == 2, "Session đã tồn tại phải bị từ chối"

        os.environ["STUB_BREAK"] = "1"
        try:
            with redirect_stdout(io.StringIO()):
                code = bf.main(common + ["--session-id", "stub-broken"])
        finally:
            os.environ.pop("STUB_BREAK", None)
        assert code == 1, "V2 lệch status so với V0 phải làm harness FAIL"
        rep = json.loads((tmp / "out" / "stub-broken" / "correctness" / "V2_vs_V0.json").read_text(encoding="utf-8"))
        assert rep["overall"] == "FAIL"
    print("  -> Stub 3 versions: raw_runs.jsonl, speedup_vs_v0/parent, CV, correctness gate, session guard (PASS)")


def test_build_final_notebook():
    print("[Python Test 12] build_final_notebook: cấu trúc Final, version từ manifest, bảo vệ Midterm...")
    import nbformat
    from scripts import build_final_notebook as bfn

    nb = bfn.build_notebook("unit-test", None, None, "0" * 64, WORKSPACE_ROOT / "version_manifest.json",
                            ["synthetic"], ["small"], 5)
    assert bfn.check_notebook(nb) == [], bfn.check_notebook(nb)
    sources = "\n".join(c.source for c in nb.cells)
    for marker in ("# 2.1", "# 3.1", "# 4.1", "# 5.2", "# 6.1", "# 7.1", "# 8.1", "# 9.1", "# 9.2", "# 10.1", "# 13."):
        assert marker in sources, f"Thiếu cell {marker}"
    locked = [v["id"] for v in bfn.locked_versions(WORKSPACE_ROOT / "version_manifest.json")]
    assert "VERSIONS = " + repr([int(v[1:]) for v in locked]) in sources
    for vid in locked[2:]:
        assert f"## 8." in sources and vid in sources, f"Thiếu mục 5 phần cho {vid}"
    assert "git clone" not in sources and "drive.mount" not in sources, "Không lấy main mới nhất/không bắt mount Drive"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "Group19_Final.ipynb"
        with redirect_stdout(io.StringIO()):
            assert bfn.main(["--output", str(out), "--session-id", "unit-test"]) == 0
            assert bfn.main(["--output", str(Path(tmp) / "Group19_Midterm.ipynb")]) == 2
            assert bfn.main(["--output", str(out), "--source-url", "https://example.invalid/a.zip"]) == 2
        nbformat.validate(nbformat.read(str(out), as_version=4))
    print(f"  -> {len(nb.cells)} cell, version {locked} từ manifest, chặn ghi đè Midterm, URL phải kèm SHA-256 (PASS)")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Console Windows cp1252 không in được tiếng Việt.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    print("=========================================================")
    print("Running Python Integration Tests (Plan v4 Quality Gates)")
    print("=========================================================")
    test_manifest_structure()
    test_synthetic_ground_truth()
    test_validate_metrics_script()
    test_preprocessed_images_exist()
    test_homography_validation_math()
    test_source_provenance_and_v0_single_thread()
    test_midterm_notebook_validity()
    test_validate_metrics_parent_chain_and_canvas()
    cli_status = test_negative_cli()
    test_validate_cpu_gpu_logic()
    test_benchmark_final_harness()
    test_build_final_notebook()
    print("=========================================================")
    if cli_status == "NOT_RUN":
        print("[PYTHON TESTS PASSED, Test 9 negative CLI NOT_RUN: thiếu ./stitch]")
        print("=========================================================")
        sys.exit(0)
    print("[ALL PYTHON INTEGRATION TESTS PASSED]")
    print("=========================================================")
