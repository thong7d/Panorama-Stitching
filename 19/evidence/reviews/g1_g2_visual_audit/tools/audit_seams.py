#!/usr/bin/env python3
# ============================================================================
# CSC14120 - Parallel Programming | Project: Panorama Image Stitching
# File: Công cụ kiểm định V2-T2 — đo lệch vùng nối, chẩn đoán mô hình, crop ảnh
# Author: Nguyen Le Tan Tien (23120369)
# External sources: NumPy, OpenCV (cv2.findHomography, cv2.phaseCorrelate,
#   cv2.warpPerspective) chỉ dùng làm công cụ đo/tham chiếu độc lập; không
#   thay thế hay sửa pipeline V0/V1/V2.
#
# Đầu vào (trong --work): với mỗi <case>-<size>:
#   <case>-<size>.png / .json   : output của ./stitch --version 0 --metrics-json
#   <case>-<size>.feat.txt      : output của tools/dump_v0_features
# Đầu ra (trong --out): audit_metrics.json, crops/*.jpg, contact_sheet.jpg
#
# Dùng (từ gốc repo):
#   python3 evidence/reviews/g1_g2_visual_audit/tools/audit_seams.py \
#       --repo . --work <dir> --out evidence/reviews/g1_g2_visual_audit
# ============================================================================

import argparse
import json
import math
import os

import cv2
import numpy as np

CASES = ["synthetic", "site1_indoor", "site2_outdoor", "site3_custom", "challenging"]
SIZES = ["small", "medium", "large"]


def read_feat(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    w, h = map(int, lines[0].split())
    i = 1

    def block(tag):
        nonlocal i
        head = lines[i].split()
        assert head[0] == tag, (tag, head)
        n = int(head[1])
        rows = [list(map(float, lines[i + 1 + k].split())) for k in range(n)]
        i += 1 + n
        return np.array(rows, dtype=np.float64).reshape(n, -1)

    kpa = block("KPA")
    kpb = block("KPB")
    m = block("MATCHES").astype(np.int64)
    hl = lines[i].split()
    H = np.array(list(map(float, hl[4:13])), dtype=np.float64).reshape(3, 3)
    return {"w": w, "h": h, "kpa": kpa, "kpb": kpb, "matches": m,
            "ok": hl[1] == "1", "fallback": hl[2] == "1", "inliers": int(hl[3]), "H": H}


def plausible(H, w, h):
    """Bản sao Python của homography_geometry_plausible (src/v0_sequential.cpp)."""
    corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    proj, dens = [], []
    for x, y in corners:
        den = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        if not math.isfinite(den) or abs(den) < 1e-4:
            return False, "pole/den~0"
        dens.append(den)
        proj.append(((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / den,
                     (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / den))
    if any(d * dens[0] <= 0 for d in dens):
        return False, "pole crosses image"
    area = 0.5 * sum(proj[k][0] * proj[(k + 1) % 4][1] - proj[(k + 1) % 4][0] * proj[k][1]
                     for k in range(4))
    scale = area / (w * h)
    xs = [p[0] for p in proj]
    ys = [p[1] for p in proj]
    ratio = max(abs(d) for d in dens) / min(abs(d) for d in dens)
    reasons = []
    if not (0.35 <= scale <= 3.0):
        reasons.append(f"area_scale={scale:.3f}")
    if max(xs) - min(xs) > 3 * w:
        reasons.append("span_x")
    if max(ys) - min(ys) > 3 * h:
        reasons.append("span_y")
    if ratio > 6.0:
        reasons.append(f"den_ratio={ratio:.2f}")
    return (not reasons), (";".join(reasons) if reasons else f"area_scale={scale:.3f}")


def opencv_projective_probe(feat):
    """Tham chiếu độc lập: RANSAC OpenCV trên đúng tập match V0 (ngưỡng 3 px, 2000 iters)."""
    m = feat["matches"]
    n = len(m)
    floor = max(12, int(0.15 * n))
    out = {"n_matches": n, "confidence_floor": floor}
    if n < 4:
        out.update(inliers=0, reason="<4 matches")
        return out
    pa = feat["kpa"][m[:, 0], :2].astype(np.float32)
    pb = feat["kpb"][m[:, 1], :2].astype(np.float32)
    best = None
    for seed in range(5):  # vài seed để không phụ thuộc may rủi lấy mẫu
        cv2.setRNGSeed(seed)
        H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0, maxIters=2000, confidence=0.999)
        if H is None:
            continue
        k = int(mask.sum())
        if best is None or k > best[1]:
            best = (H, k)
    if best is None:
        out.update(inliers=0, reason="findHomography failed")
        return out
    H, k = best
    ok_geom, geom = plausible(H, feat["w"], feat["h"])
    reasons = []
    if k < floor:
        reasons.append(f"inliers {k} < floor {floor}")
    if not ok_geom:
        reasons.append(f"implausible ({geom})")
    out.update(inliers=k, geometry=geom, geometry_ok=ok_geom,
               would_accept=(k >= floor and ok_geom),
               reason="; ".join(reasons) if reasons else "accepted by V0 rules",
               H=[round(float(v), 9) for v in H.reshape(-1)])
    return out


def residual_in_frame_a(A, B, H, scale):
    """Độ lệch dư đo trong khung ảnh A (cùng lưới cho mọi mô hình H, để so táo-với-táo)."""
    a, b, mask = overlap_layers(A, B, H, (0, 0), A.shape)
    if mask.sum() < 1000:
        return {"overlap_px": int(mask.sum())}
    tiles, _tile, zncc, _mae, _bbox = tile_misalignment(a, b, mask, scale)
    mags = np.array([t[4] for t in tiles]) if tiles else np.array([np.nan])
    return {"tiles": len(tiles),
            "median_px": round(float(np.nanmedian(mags)), 2),
            "p90_px": round(float(np.nanpercentile(mags, 90)), 2),
            "gradient_zncc": round(zncc, 4)}


def translation_spread(feat):
    """Độ phân tán dịch chuyển (dx,dy) quanh nghiệm tịnh tiến của các inlier fallback."""
    m = feat["matches"]
    if len(m) == 0:
        return {}
    d = feat["kpb"][m[:, 1], :2] - feat["kpa"][m[:, 0], :2]
    t = np.array([feat["H"][0, 2], feat["H"][1, 2]])
    r = np.linalg.norm(d - t, axis=1)
    thr = 1.5 * max(12.0, 0.03 * math.sqrt(feat["w"] * feat["h"]))
    inl = r <= thr
    if inl.sum() == 0:
        return {"inlier_thr_px": thr}
    di = d[inl]
    return {"inlier_thr_px": round(thr, 2),
            "n_inliers_recomputed": int(inl.sum()),
            "inlier_residual_median_px": round(float(np.median(r[inl])), 2),
            "inlier_residual_p90_px": round(float(np.percentile(r[inl], 90)), 2),
            "inlier_dy_range_px": [round(float(di[:, 1].min()), 1), round(float(di[:, 1].max()), 1)],
            "inlier_dx_range_px": [round(float(di[:, 0].min()), 1), round(float(di[:, 0].max()), 1)]}


def overlap_layers(A, B, H, origin, pano_shape):
    """Đưa A và B (đã chiếu bằng H của pipeline) lên đúng lưới canvas panorama."""
    ox, oy = origin
    ph, pw = pano_shape[:2]
    T = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], dtype=np.float64)  # canvas -> frame A
    # A: canvas(cx,cy) = A(cx+ox, cy+oy)  -> warp với M = T (inverse map)
    a = cv2.warpPerspective(A, T, (pw, ph), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ma = cv2.warpPerspective(np.full(A.shape[:2], 255, np.uint8), T, (pw, ph),
                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    HB = H @ T  # canvas -> frame B
    b = cv2.warpPerspective(B, HB, (pw, ph), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mb = cv2.warpPerspective(np.full(B.shape[:2], 255, np.uint8), HB, (pw, ph),
                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    mb = cv2.erode(mb, np.ones((3, 3), np.uint8))
    return a, b, (ma > 0) & (mb > 0)


def tile_misalignment(a, b, mask, scale):
    """Phase correlation theo ô trên vùng chồng lấn: độ lệch dư còn lại sau khi ghép."""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tile = int(128 * scale)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    win = cv2.createHanningWindow((tile, tile), cv2.CV_32F)
    res = []
    for ty in range(y0, y1 - tile + 1, tile):
        for tx in range(x0, x1 - tile + 1, tile):
            if not mask[ty:ty + tile, tx:tx + tile].all():
                continue
            pa = ga[ty:ty + tile, tx:tx + tile]
            pb = gb[ty:ty + tile, tx:tx + tile]
            if pa.std() < 8 or pb.std() < 8:  # bỏ ô phẳng (trời, tường trơn)
                continue
            (sx, sy), resp = cv2.phaseCorrelate(pa - pa.mean(), pb - pb.mean(), win)
            if resp < 0.08:
                continue
            res.append((tx, ty, float(sx), float(sy), float(math.hypot(sx, sy)), float(resp)))
    gx_a = cv2.Sobel(ga, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(ga, cv2.CV_32F, 0, 1) ** 2
    gx_b = cv2.Sobel(gb, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(gb, cv2.CV_32F, 0, 1) ** 2
    va, vb = np.sqrt(gx_a[mask]), np.sqrt(gx_b[mask])
    zncc = float(np.corrcoef(va, vb)[0, 1])
    mae = float(np.abs(ga[mask] - gb[mask]).mean())
    return res, tile, zncc, mae, (x0, y0, x1, y1)


def draw_crops(pano, a, b, mask, tiles, tile, bbox, out_prefix, scale):
    x0, y0, x1, y1 = bbox
    pad = int(40 * scale)
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(pano.shape[1], x1 + pad), min(pano.shape[0], y1 + pad)
    crop = pano[Y0:Y1, X0:X1].copy()
    diff = np.zeros_like(crop)
    d = cv2.absdiff(a, b)
    d = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
    d[~mask] = 0
    diff = cv2.applyColorMap(cv2.convertScaleAbs(d[Y0:Y1, X0:X1], alpha=3.0), cv2.COLORMAP_INFERNO)
    for (tx, ty, sx, sy, mag, _r) in tiles:
        col = (0, 200, 0) if mag < 1.5 else ((0, 200, 255) if mag < 4 else (0, 0, 255))
        cv2.rectangle(crop, (tx - X0, ty - Y0), (tx - X0 + tile - 1, ty - Y0 + tile - 1), col,
                      max(1, int(2 * scale)))
    both = np.concatenate([crop, diff], axis=1)
    maxw = 1600
    if both.shape[1] > maxw:
        f = maxw / both.shape[1]
        both = cv2.resize(both, (maxw, int(both.shape[0] * f)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_prefix + "_overlap.jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 82])
    # Crop 1:1 tại ô lệch lớn nhất (bằng chứng ghosting ở độ phân giải gốc)
    if tiles:
        tx, ty, sx, sy, mag, _r = max(tiles, key=lambda t: t[4])
        c = int(1.5 * tile)
        cx, cy = tx + tile // 2, ty + tile // 2
        r0, r1 = max(0, cy - c), min(pano.shape[0], cy + c)
        c0, c1 = max(0, cx - c), min(pano.shape[1], cx + c)
        p1 = pano[r0:r1, c0:c1]
        da = a[r0:r1, c0:c1]
        db = b[r0:r1, c0:c1]
        strip = np.concatenate([da, db, p1], axis=1)
        cv2.imwrite(out_prefix + "_worst_tile_1to1.jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    crops = os.path.join(args.out, "crops")
    os.makedirs(crops, exist_ok=True)
    results = []
    thumbs = []
    for case in CASES:
        row_th = []
        for size in SIZES:
            key = f"{case}-{size}"
            meta = json.load(open(os.path.join(args.work, key + ".json"), encoding="utf-8"))
            feat = read_feat(os.path.join(args.work, key + ".feat.txt"))
            pano = cv2.imread(os.path.join(args.work, key + ".png"), cv2.IMREAD_COLOR)
            A = cv2.imread(os.path.join(args.repo, "dataset", case, f"left_{size}.jpg"), cv2.IMREAD_COLOR)
            B = cv2.imread(os.path.join(args.repo, "dataset", case, f"right_{size}.jpg"), cv2.IMREAD_COLOR)
            H = np.array(meta["homography_a_to_b"], dtype=np.float64).reshape(3, 3)
            assert np.allclose(H, feat["H"], atol=1e-3), key  # dump khớp JSON của ./stitch
            scale = A.shape[1] / 1280.0
            a, b, mask = overlap_layers(A, B, H, (meta["canvas_origin_x"], meta["canvas_origin_y"]),
                                        pano.shape)
            tiles, tile, zncc, mae, bbox = tile_misalignment(a, b, mask, scale)
            mags = np.array([t[4] for t in tiles]) if tiles else np.array([np.nan])
            draw_crops(pano, a, b, mask, tiles, tile, bbox, os.path.join(crops, key), scale)
            rec = {
                "case": case, "size": size,
                "status": meta["status"], "transform_model": meta["transform_model"],
                "keypoints": [meta["keypoints_a"], meta["keypoints_b"]],
                "matches": meta["matches"], "inliers": meta["inliers"],
                "translation_norm": [round(H[0, 2] / A.shape[1], 4), round(H[1, 2] / A.shape[0], 4)]
                if meta["transform_model"] == "translation_fallback" else None,
                "overlap_px": int(mask.sum()),
                "overlap_width_frac": round((bbox[2] - bbox[0] + 1) / A.shape[1], 3),
                "tiles_measured": len(tiles), "tile_px": tile,
                "residual_shift_median_px": round(float(np.nanmedian(mags)), 2),
                "residual_shift_p90_px": round(float(np.nanpercentile(mags, 90)), 2),
                "residual_shift_max_px": round(float(np.nanmax(mags)), 2),
                "residual_shift_median_px_at_720p": round(float(np.nanmedian(mags)) / scale, 2),
                "tiles_over_4px": int((mags > 4).sum()),
                "gradient_zncc_overlap": round(zncc, 4),
                "gray_mae_overlap": round(mae, 2),
                "opencv_projective_probe": opencv_projective_probe(feat),
                "translation_inlier_spread": translation_spread(feat)
                if meta["transform_model"] == "translation_fallback" else None,
            }
            probe = rec["opencv_projective_probe"]
            rec["residual_frame_a_pipeline_H"] = residual_in_frame_a(A, B, H, scale)
            if "H" in probe:
                rec["residual_frame_a_probe_H"] = residual_in_frame_a(
                    A, B, np.array(probe["H"], dtype=np.float64).reshape(3, 3), scale)
            results.append(rec)
            print(key, rec["transform_model"], "tiles", len(tiles), "median", rec["residual_shift_median_px"],
                  "p90", rec["residual_shift_p90_px"], "max", rec["residual_shift_max_px"], "zncc", rec["gradient_zncc_overlap"],
                  "| probe:", rec["opencv_projective_probe"].get("inliers"), "/", rec["opencv_projective_probe"]["n_matches"],
                  rec["opencv_projective_probe"].get("reason"),
                  "| frameA pipeline", rec["residual_frame_a_pipeline_H"].get("median_px"),
                  "probe", rec.get("residual_frame_a_probe_H", {}).get("median_px"),
                  rec.get("residual_frame_a_probe_H", {}).get("gradient_zncc"))
            th = cv2.resize(pano, (480, int(480 * pano.shape[0] / pano.shape[1])), interpolation=cv2.INTER_AREA)
            canvas = np.full((200, 480, 3), 255, np.uint8)
            canvas[:th.shape[0]] = th[:200]
            cv2.putText(canvas, f"{key} {meta['status']} {meta['transform_model']}", (4, 196),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            row_th.append(canvas)
        thumbs.append(np.concatenate(row_th, axis=1))
    cv2.imwrite(os.path.join(args.out, "contact_sheet.jpg"), np.concatenate(thumbs, axis=0),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.join(args.out, "audit_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"tool": "evidence/reviews/g1_g2_visual_audit/tools/audit_seams.py",
                   "opencv": cv2.__version__, "numpy": np.__version__,
                   "note": "Panorama do ./stitch --version 0 (g++) tạo; V1/V2 khớp V0 15/15 về counts/status/model/canvas và SSIM>=0.99996 theo evidence/optimizations/v2p2-20261130-b/correctness.",
                   "rows": results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
