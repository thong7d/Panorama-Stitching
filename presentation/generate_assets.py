"""Generate clean, large-text presentation diagrams (white / charcoal / navy academic style)."""
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

F_REG = "C:/Windows/Fonts/segoeui.ttf"
F_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
F_MONO = "C:/Windows/Fonts/consolab.ttf"
F_MONO_REG = "C:/Windows/Fonts/consola.ttf"

BG = (255, 255, 255)
INK = (17, 24, 39)
MUTED = (75, 85, 99)
NAVY = (30, 58, 95)
TINT = (248, 250, 252)
TINT_ALT = (232, 238, 246)
LINE = (148, 163, 184)
DARK = (51, 65, 85)
RED = (153, 27, 27)
GREY = (148, 163, 184)


def font(size, bold=False, mono=False):
    path = (F_MONO if bold else F_MONO_REG) if mono else (F_BOLD if bold else F_REG)
    return ImageFont.truetype(path, size)


def box(d, xy, fill=BG, outline=DARK, width=3):
    d.rectangle(xy, fill=fill, outline=outline, width=width)


def arrow(d, p1, p2, color=INK, width=5, head=20):
    d.line([p1, p2], fill=color, width=width)
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    pts = [p2]
    for s in (0.82, -0.82):
        a = ang + math.pi * s
        pts.append((p2[0] + head * math.cos(a), p2[1] + head * math.sin(a)))
    d.polygon(pts, fill=color)


def text_c(d, xy, lines, fonts, fills, gap=10):
    x0, y0, x1, y1 = xy
    hs = [d.textbbox((0, 0), t, font=f)[3] - d.textbbox((0, 0), t, font=f)[1] for t, f in zip(lines, fonts)]
    y = y0 + (y1 - y0 - (sum(hs) + gap * (len(lines) - 1))) / 2
    for t, f, c, h in zip(lines, fonts, fills, hs):
        w = d.textlength(t, font=f)
        d.text((x0 + (x1 - x0 - w) / 2, y - d.textbbox((0, 0), t, font=f)[1]), t, font=f, fill=c)
        y += h + gap


def build_problem_visual():
    W, H = 2000, 700
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    left = Image.open(ROOT / "dataset/synthetic/left_medium.jpg").convert("RGB")
    right = Image.open(ROOT / "dataset/synthetic/right_medium.jpg").convert("RGB")
    pano = Image.open(ROOT / "output/synthetic/pano_medium.jpg").convert("RGB")

    tw, th = 480, 270
    im.paste(left.resize((tw, th), Image.Resampling.LANCZOS), (20, 10))
    d.text((20, 285), "Ảnh A (bên trái)", font=font(36, True), fill=INK)
    im.paste(right.resize((tw, th), Image.Resampling.LANCZOS), (20, 350))
    d.text((20, 628), "Ảnh B (bên phải)", font=font(36, True), fill=INK)

    box(d, (600, 230, 960, 470), TINT, NAVY, 4)
    text_c(d, (600, 230, 960, 470), ["Ghép ảnh", "CPU (4K): 1,27 s", "GPU (4K): 36 ms"],
           [font(42, True), font(34), font(34, True)], [INK, RED, NAVY])
    arrow(d, (510, 175), (595, 320), DARK, 5)
    arrow(d, (510, 525), (595, 380), DARK, 5)
    arrow(d, (965, 350), (1030, 350), NAVY, 7)

    pw = 930
    ph = int(pw * pano.height / pano.width)
    im.paste(pano.resize((pw, ph), Image.Resampling.LANCZOS), (1050, 350 - ph // 2))
    d.text((1050, 350 + ph // 2 + 20), "Ảnh Panorama kết quả", font=font(36, True), fill=INK)
    im.save(ASSETS / "problem_stitch_visual.png")


def build_arch():
    W, H = 2000, 860
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    fb, fr = font(38, True), font(30)

    d.text((260, 36), "Xử lý độc lập từng ảnh (Stage 1–3)", font=font(32, True), fill=NAVY)
    d.text((1310, 276), "Xử lý chung hai ảnh (Stage 4–6)", font=font(32, True), fill=NAVY)

    for y, name in ((90, "Ảnh A"), (600, "Ảnh B")):
        box(d, (20, y, 210, y + 170), TINT, DARK)
        text_c(d, (20, y, 210, y + 170), [name], [font(40, True)], [INK])
        arrow(d, (212, y + 85), (258, y + 85), NAVY, 5)

    stages = [
        ("Stage 1", "Xám + làm mờ"),
        ("Stage 2", "Tìm góc (FAST)"),
        ("Stage 3", "Mô tả ORB 256 bit"),
    ]
    xs = [260, 610, 960]
    for y in (90, 600):
        for i, (a, b) in enumerate(stages):
            box(d, (xs[i], y, xs[i] + 300, y + 170))
            lines = [a, b] + (["1 thread / keypoint"] if i == 2 else [])
            fonts = [fb, fr] + ([font(28)] if i == 2 else [])
            text_c(d, (xs[i], y, xs[i] + 300, y + 170), lines, fonts, [INK, MUTED, MUTED])
            if i < 2:
                arrow(d, (xs[i] + 302, y + 85), (xs[i + 1] - 2, y + 85), DARK, 5)

    d.line([(1262, 175), (1286, 175), (1286, 385)], fill=DARK, width=5)
    arrow(d, (1286, 385), (1308, 385), DARK, 5)
    d.line([(1262, 685), (1286, 685), (1286, 455)], fill=DARK, width=5)
    arrow(d, (1286, 455), (1308, 455), DARK, 5)

    box(d, (1310, 330, 1610, 500))
    text_c(d, (1310, 330, 1610, 500), ["Stage 4", "So khớp điểm"], [fb, fr], [INK, MUTED])
    box(d, (1660, 330, 1960, 500), TINT_ALT, NAVY, 4)
    text_c(d, (1660, 330, 1960, 500), ["Stage 5", "RANSAC", "tìm ma trận 3×3"], [fb, fr, font(28)], [INK, NAVY, MUTED])
    box(d, (1660, 600, 1960, 770))
    text_c(d, (1660, 600, 1960, 770), ["Stage 6", "Warp + hòa trộn"], [fb, fr], [INK, MUTED])
    box(d, (1310, 600, 1610, 770), TINT, NAVY, 4)
    text_c(d, (1310, 600, 1610, 770), ["Ảnh Panorama", "(kết quả)"], [fb, fr], [NAVY, MUTED])
    arrow(d, (1612, 415), (1658, 415), DARK, 5)
    arrow(d, (1810, 502), (1810, 598), DARK, 5)
    arrow(d, (1658, 685), (1612, 685), DARK, 5)

    d.text((260, 805), "Chép dữ liệu qua PCIe chỉ 2 lần: ảnh A, B vào GPU (H2D) và Panorama ra CPU (D2H)",
           font=font(32), fill=MUTED)
    im.save(ASSETS / "arch_6stage_pipeline.png")


def build_workspace():
    W, H = 2000, 840
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    box(d, (20, 20, 1980, 340), TINT, RED, 3)
    d.text((50, 38), "Cách thông thường: cấp phát và giải phóng ở mỗi lần chạy", font=font(40, True), fill=RED)
    for g, x0 in enumerate((50, 690, 1330)):
        for k, (lbl, bad) in enumerate((("Cấp phát", True), ("Chạy", False), ("Giải phóng", True))):
            x = x0 + k * 200
            box(d, (x, 130, x + 190, 240), BG, RED if bad else DARK, 3)
            text_c(d, (x, 130, x + 190, 240), [lbl], [font(32, bad)], [RED if bad else INK])
    d.text((50, 268), "Mỗi lần chạy đều tốn thêm thời gian cấp phát bộ nhớ GPU", font=font(34), fill=MUTED)

    box(d, (20, 370, 1980, 820), TINT, NAVY, 4)
    d.text((50, 388), "CudaWorkspace (nhóm thiết kế): cấp phát 1 lần, dùng lại", font=font(40, True), fill=NAVY)
    items = [("Cấp phát", "1 lần"), ("Chạy thử", "(warm-up)"), ("Đo 5 lần", "chỉ reset bộ đếm"), ("Giải phóng", "1 lần")]
    for i, (a, b) in enumerate(items):
        x = 50 + i * 480
        box(d, (x, 470, x + 440, 590), BG, NAVY, 3)
        text_c(d, (x, 470, x + 440, 590), [a, b], [font(36, True), font(30)], [NAVY, MUTED])
        if i < 3:
            arrow(d, (x + 442, 530), (x + 478, 530), DARK, 4, 14)
    for j, t in enumerate(["• Không cấp phát bộ nhớ trong vòng đo",
                           "• Hỗ trợ tối đa ảnh 4K (3840×2160)",
                           "• 0 byte rò rỉ bộ nhớ GPU (kiểm tra bằng Compute Sanitizer)"]):
        d.text((60, 625 + j * 62), t, font=font(36), fill=INK)
    im.save(ASSETS / "diag_cuda_workspace.png")


def build_v2():
    W, H = 2000, 860
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    cols = [
        (20, "V1 (cơ bản)", RED, [
            ("kernel_ransac_generate_samples", "<<<1, 1>>>", "Sinh mẫu bằng 1 thread"),
            ("kernel_ransac_hypotheses_and_inliers", "<<<2000, 128>>>", "2000 block, đồng bộ nhiều lần"),
            ("kernel_ransac_refit_and_finalize", "<<<1, 1>>>", "1 thread tính toàn bộ ma trận"),
        ], "Stage 5: 3,090 ms (1080p)", False),
        (1020, "V2 (tối ưu)", NAVY, [
            ("kernel_ransac_generate_samples_v2", "<<<1, 1>>>", "Giữ chỉ số mẫu trong thanh ghi"),
            ("kernel_ransac_hypotheses_and_inliers_v2", "<<<250, 256>>>", "1 warp (32 thread) / 1 giả thuyết"),
            ("kernel_ransac_refit_and_finalize_v2", "<<<1, 256>>>", "256 thread cùng tính, khớp CPU"),
        ], "Stage 5: 1,118 ms — nhanh hơn 2,76×", True),
    ]
    for x0, title, col, rows, result, dark in cols:
        box(d, (x0, 20, x0 + 960, 840), TINT, col, 4)
        d.text((x0 + 30, 36), title, font=font(42, True), fill=col)
        for i, (name, cfg, desc) in enumerate(rows):
            y = 110 + i * 195
            box(d, (x0 + 25, y, x0 + 935, y + 180), BG, LINE, 2)
            d.text((x0 + 45, y + 12), name, font=font(27, True, True), fill=INK)
            d.text((x0 + 45, y + 60), cfg, font=font(32, True, True), fill=col)
            d.text((x0 + 45, y + 110), desc, font=font(34), fill=MUTED)
        box(d, (x0 + 25, 710, x0 + 935, 810), col if dark else BG, col, 3)
        text_c(d, (x0 + 25, 710, x0 + 935, 810), [result], [font(36, True)], [BG if dark else col])
    arrow(d, (982, 430), (1018, 430), NAVY, 8, 24)
    im.save(ASSETS / "diag_v2_warp_ransac.png")


def build_v3():
    W, H = 2000, 860
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    box(d, (20, 20, 760, 840), TINT, LINE, 2)
    d.text((45, 38), "Tile 20×20 trong shared memory", font=font(36, True), fill=NAVY)
    cell = 24
    for r in range(20):
        for c in range(20):
            halo = r < 2 or r >= 18 or c < 2 or c >= 18
            x, y = 140 + c * cell, 110 + r * cell
            d.rectangle([x, y, x + cell - 2, y + cell - 2], fill=TINT_ALT if halo else (180, 205, 235),
                        outline=MUTED if halo else NAVY)
    for j, (t, c) in enumerate([("Xanh: 16×16 pixel cần tính", NAVY), ("Xám: viền thêm 2 pixel", MUTED)]):
        d.text((45, 610 + j * 48), t, font=font(32), fill=c)
    d.text((45, 725), "Xung đột bank: stride = 20", font=font(34, True), fill=RED)
    d.text((45, 772), "→ 2 hàng của warp trùng 4 bank", font=font(32), fill=RED)

    d.text((800, 30), "Số liệu Nsight Compute (ảnh 4K, Tesla T4)", font=font(38, True), fill=NAVY)
    cols = [800, 1330, 1640, 1980]
    hdr = ["Chỉ số", "V2", "V3"]
    rows = [
        ("Lượt đọc Global Memory", "6.480.000", "421.200 (−93,5%)", NAVY),
        ("Chờ nạp dữ liệu (LG Throttle)", "15,75", "~0", NAVY),
        ("Tỷ lệ trúng cache L1", "90,3%", "9,1%", INK),
        ("Xung đột bank (shared)", "0", "6.480.000", RED),
        ("Thời gian kernel", "1,363 ms", "1,383 ms (+1,5%)", INK),
    ]
    y = 100
    box(d, (800, y, 1980, y + 90), NAVY, NAVY, 1)
    for i, h in enumerate(hdr):
        d.text((cols[i] + 14, y + 22), h, font=font(34, True), fill=BG)
    for r, (a, b, c, col) in enumerate(rows):
        y = 190 + r * 110
        box(d, (800, y, 1980, y + 110), BG if r % 2 == 0 else TINT, LINE, 1)
        d.text((cols[0] + 14, y + 32), a, font=font(30, True), fill=col)
        d.text((cols[1] + 14, y + 32), b, font=font(32, False, True), fill=INK)
        d.text((cols[2] + 14, y + 32), c, font=font(32, True, True), fill=col)
    d.text((800, 770), "V3 giảm đọc Global nhưng không nhanh hơn: V2 đã trúng cache L1 90,3%,", font=font(30), fill=MUTED)
    d.text((800, 808), "còn V3 bị xung đột bank và thêm chi phí đồng bộ.", font=font(30), fill=MUTED)
    im.save(ASSETS / "diag_v3_shared_tiling.png")


def build_pcie():
    W, H = 2000, 840
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((40, 20), "Thời gian xử lý ảnh 4K (V3): tổng 35,97 ms", font=font(44, True), fill=INK)
    parts = [("H2D", 14.395, NAVY, BG), ("GPU", 7.857, GREY, INK), ("D2H", 13.468, DARK, BG), ("", 0.253, LINE, INK)]
    total = sum(p[1] for p in parts)
    x, y0, y1, tw = 40, 110, 270, 1920
    for name, val, col, tc in parts:
        w = int(round(tw * val / total))
        d.rectangle([x, y0, x + w - 3, y1], fill=col, outline=BG, width=2)
        if name:
            text_c(d, (x, y0, x + w, y1), [name, f"{val:.2f} ms".replace(".", ",")], [font(46, True), font(40)], [tc, tc])
        x += w
    d.text((40, 290), "H2D: chép ảnh từ CPU vào GPU   |   D2H: chép Panorama từ GPU về CPU   |   GPU: 6 giai đoạn tính toán",
           font=font(30), fill=MUTED)

    cards = [
        ("77,5%", "thời gian dành cho chép dữ liệu qua PCIe (27,86 ms)", RED),
        ("21,8%", "thời gian tính toán của GPU (7,86 ms)", NAVY),
        ("1,28×", "mức nhanh hơn tối đa, kể cả khi GPU tính xong trong 0 ms (định luật Amdahl)", INK),
    ]
    for i, (big, txt, col) in enumerate(cards):
        x0 = 40 + i * 660
        box(d, (x0, 360, x0 + 600, 810), TINT, col, 4)
        text_c(d, (x0, 380, x0 + 600, 560), [big], [font(120, True)], [col])
        words, line, lines = txt.split(), "", []
        for w in words:
            if d.textlength((line + " " + w).strip(), font=font(34)) > 540:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        lines.append(line)
        for j, l in enumerate(lines):
            w = d.textlength(l, font=font(34))
            d.text((x0 + (600 - w) / 2, 580 + j * 50), l, font=font(34), fill=INK)
    im.save(ASSETS / "diag_amdahl_4k.png")


def build_v0_vs_v1():
    agg = json.loads((ROOT / "evidence/optimizations/v3p3-20261201T073733Z/aggregate.json").read_text(encoding="utf-8"))
    by_size = agg["by_size_mean_over_cases"]
    sizes = [("small", "720p"), ("medium", "1080p"), ("large", "4K")]
    keys = [
        ("stage1_preprocess_avg_mean", "S1 Xám + làm mờ", (30, 58, 95)),
        ("stage2_fast_nms_topk_avg_mean", "S2 Tìm góc", (71, 85, 105)),
        ("stage3_orb_descriptor_avg_mean", "S3 Mô tả ORB", (100, 116, 139)),
        ("stage4_matching_avg_mean", "S4 So khớp", (148, 163, 184)),
        ("stage5_ransac_avg_mean", "S5 RANSAC", (153, 27, 27)),
        ("stage6_warping_blending_avg_mean", "S6 Warp + hòa trộn", (203, 213, 225)),
    ]
    W, H = 1500, 900
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    def sub(x0, ver, title, ymax, ticks):
        d.text((x0, 15), title, font=font(36, True), fill=INK)
        ax0, ay0, ax1, ay1 = x0 + 90, 100, x0 + 700, 700
        d.line([(ax0, ay0), (ax0, ay1), (ax1, ay1)], fill=INK, width=3)
        for t in ticks:
            yy = ay1 - int(t / ymax * (ay1 - ay0))
            d.line([(ax0, yy), (ax1, yy)], fill=(226, 232, 240), width=1)
            lbl = f"{t:g}"
            d.text((ax0 - d.textlength(lbl, font=font(26)) - 10, yy - 16), lbl, font=font(26), fill=MUTED)
        d.text((x0, 62), "ms", font=font(26, True), fill=MUTED)
        slot = (ax1 - ax0) / 3
        for i, (sz, lab) in enumerate(sizes):
            cx = int(ax0 + slot * (i + 0.5))
            cur, tot = ay1, 0.0
            for k, _, col in keys:
                v = by_size[sz][ver][k]
                tot += v
                h = int(round(v / ymax * (ay1 - ay0)))
                if h > 0:
                    d.rectangle([cx - 80, cur - h, cx + 80, cur], fill=col, outline=BG, width=2)
                    cur -= h
            t = f"{tot:.0f}" if tot >= 100 else f"{tot:.1f}".replace(".", ",")
            d.text((cx - d.textlength(t, font=font(32, True)) / 2, cur - 44), t, font=font(32, True), fill=INK)
            d.text((cx - d.textlength(lab, font=font(30, True)) / 2, ay1 + 14), lab, font=font(30, True), fill=INK)

    sub(20, "V0", "V0 — CPU tuần tự", 1400.0, [0, 400, 800, 1200])
    sub(770, "V1", "V1 — CUDA cơ bản", 10.5, [0, 2, 4, 6, 8, 10])
    lx, ly = 30, 790
    for n, (_, lbl, col) in enumerate(keys):
        x = lx + (n % 3) * 490
        y = ly + (n // 3) * 50
        d.rectangle([x, y + 4, x + 32, y + 36], fill=col, outline=DARK)
        d.text((x + 44, y), lbl, font=font(30, n == 4), fill=RED if n == 4 else INK)
    im.save(ASSETS / "fig_v0_vs_v1_breakdown.png")


if __name__ == "__main__":
    build_problem_visual()
    build_arch()
    build_workspace()
    build_v2()
    build_v3()
    build_pcie()
    build_v0_vs_v1()
    print("Generated 7 large-text diagrams in", ASSETS)
