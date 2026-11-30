#!/usr/bin/env python3
# ============================================================================
# CSC14120 - Parallel Programming | Project: Panorama Image Stitching
# File: Công cụ V2-T3 — thống kê truy cập bộ nhớ Stage 2 (FAST-9 + NMS) theo dữ liệu
# Author: Nguyen Le Tan Tien (23120369)
# External sources: NumPy/Pillow. Bản sao vector hoá của Stage 1 (gray BT.601 +
#   Gaussian 5x5 clamp, hệ số khóa trong src/cuda_stage1_preprocess.cu) và Stage 2
#   (src/cuda_stage2_fast_nms_topk.cu) chỉ để ĐẾM số pixel đi qua từng nhánh;
#   không thay thế kernel. Float32 giống GPU nhưng thứ tự cộng có thể khác ở
#   mức 1 ULP, nên số đếm là xấp xỉ sát. Kiểm chéo: với ảnh có n_cand < 2000,
#   n_cand ở đây khớp keypoints_a/b của V0 trong ±3 (ví dụ site1_indoor/small
#   left 1092 = 1092, challenging/small right 767 = 767).
#
# Dùng: python3 evidence/reviews/v2_t3_stage2_memory/tools/stage2_access_stats.py --repo . \
#          [--cases synthetic,site3_custom] [--sizes small,large]
# ============================================================================

import argparse
import json
import os

import numpy as np
from PIL import Image

G = np.array([
    [0.003765, 0.015019, 0.023792, 0.015019, 0.003765],
    [0.015019, 0.059912, 0.094907, 0.059912, 0.015019],
    [0.023792, 0.094907, 0.150342, 0.094907, 0.023792],
    [0.015019, 0.059912, 0.094907, 0.059912, 0.015019],
    [0.003765, 0.015019, 0.023792, 0.015019, 0.003765]], dtype=np.float32)
CX = [0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1]
CY = [-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3]
T = np.float32(20.0)
BORDER = 20


def blur_of(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    gray = (np.float32(0.299) * rgb[..., 0] + np.float32(0.587) * rgb[..., 1]
            + np.float32(0.114) * rgb[..., 2]).astype(np.float32)
    h, w = gray.shape
    p = np.pad(gray, 2, mode="edge")
    out = np.zeros_like(gray)
    for ky in range(5):  # cùng thứ tự ky, kx như kernel
        for kx in range(5):
            out += p[ky:ky + h, kx:kx + w] * G[ky, kx]
    return out


def stats(blur):
    h, w = blur.shape
    y0, y1, x0, x1 = BORDER, h - BORDER, BORDER, w - BORDER
    c = blur[y0:y1, x0:x1]
    ring = [blur[y0 + dy:y1 + dy, x0 + dx:x1 + dx] for dx, dy in zip(CX, CY)]
    hi, lo = c + T, c - T
    card = [0, 4, 8, 12]
    bright = sum((ring[i] > hi).astype(np.int32) for i in card)
    dark = sum((ring[i] < lo).astype(np.int32) for i in card)
    passed = (bright >= 2) | (dark >= 2)
    # full arc (31 bước, wrap) — giống kernel
    bmax = np.zeros(c.shape, np.int32); dmax = np.zeros(c.shape, np.int32)
    brun = np.zeros(c.shape, np.int32); drun = np.zeros(c.shape, np.int32)
    for i in range(31):
        v = ring[i % 16]
        b = v > hi; d = v < lo
        brun = np.where(b, brun + 1, 0); drun = np.where(d, drun + 1, 0)
        bmax = np.maximum(bmax, brun); dmax = np.maximum(dmax, drun)
    corner = passed & ((bmax >= 9) | (dmax >= 9))
    score = np.zeros(c.shape, np.float32)
    for i in range(16):
        diff = np.abs(ring[i] - c)
        score += np.where(diff > T, diff - T, np.float32(0))
    resp = np.zeros((h, w), np.float32)
    resp[y0:y1, x0:x1] = np.where(corner, score, np.float32(0))
    # NMS 3x3 strict (neighbor >= r -> not max), chỉ xét r > 0
    r = resp[y0:y1, x0:x1]
    ismax = r > 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            ismax &= ~(resp[y0 + dy:y1 + dy, x0 + dx:x1 + dx] >= r)
    interior = c.size
    # Phân kỳ warp: warp = 32 pixel liên tiếp trong một hàng (w chia hết cho 32 ở mọi size)
    def warp_frac(mask_interior):
        full = np.zeros((h, w), bool)
        full[y0:y1, x0:x1] = mask_interior
        wr = full.reshape(h, w // 32, 32).any(axis=2)
        return float(wr.mean())
    return {
        "w": w, "h": h, "pixels": w * h, "interior": int(interior),
        "shortcut_pass": int(passed.sum()),
        "shortcut_pass_frac": round(float(passed.sum()) / interior, 5),
        "fast_corners": int(corner.sum()),
        "fast_corner_frac": round(float(corner.sum()) / interior, 5),
        "n_cand_after_nms": int(ismax.sum()),
        "warps_with_any_shortcut_pass": round(warp_frac(passed), 4),
        "warps_with_any_corner": round(warp_frac(corner), 4),
        "warps_with_any_positive_resp_for_nms": round(warp_frac(r > 0), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cases", default="synthetic,site1_indoor,site2_outdoor,site3_custom,challenging")
    ap.add_argument("--sizes", default="small,medium,large")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for case in a.cases.split(","):
        for size in a.sizes.split(","):
            for side in ("left", "right"):
                s = stats(blur_of(os.path.join(a.repo, "dataset", case, f"{side}_{size}.jpg")))
                s.update(case=case, size=size, image=side)
                rows.append(s)
                print(json.dumps(s, ensure_ascii=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"tool": "evidence/reviews/v2_t3_stage2_memory/tools/stage2_access_stats.py",
                       "rows": rows}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
