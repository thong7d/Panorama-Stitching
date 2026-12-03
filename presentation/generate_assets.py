"""Generate crisp high-DPI engineering diagrams for Group 19 CSC14120 presentations."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

FONT_REG = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_MONO = "C:/Windows/Fonts/consolab.ttf"
FONT_MONO_REG = "C:/Windows/Fonts/consola.ttf"

# Consistent Corporate Tech Palette (NVIDIA/CUDA inspired on clean white)
BG = (255, 255, 255)
INK = (15, 23, 42)         # #0F172A Slate 900
MUTED = (71, 85, 105)      # #475569 Slate 600
LIGHT_BG = (248, 250, 252) # #F8FAFC
BORDER = (203, 213, 225)   # #CBD5E1

BLUE = (29, 78, 216)       # #1D4ED8
BLUE_LT = (239, 246, 255)  # #EFF6FF
BLUE_BD = (147, 197, 253)

TEAL = (13, 148, 136)      # #0D9488
TEAL_LT = (240, 253, 250)
TEAL_BD = (94, 234, 212)

GREEN = (22, 163, 74)      # #16A34A (NVIDIA-ish green)
GREEN_LT = (240, 253, 244)
GREEN_BD = (134, 239, 172)

ORANGE = (234, 88, 12)     # #EA580C
ORANGE_LT = (255, 247, 237)
ORANGE_BD = (253, 186, 116)

RED = (220, 38, 38)        # #DC2626
RED_LT = (254, 242, 242)
RED_BD = (252, 165, 165)

PURPLE = (124, 58, 237)    # #7C3AED
PURPLE_LT = (245, 243, 255)
PURPLE_BD = (196, 181, 253)


def font(size, bold=False, mono=False):
    path = FONT_MONO if (mono and bold) else (FONT_MONO_REG if mono else (FONT_BOLD if bold else FONT_REG))
    return ImageFont.truetype(path, size)


def draw_round_box(draw, xy, fill, outline, radius=20, width=3):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_arrow(draw, p1, p2, color=INK, width=5, head=16):
    x1, y1 = p1
    x2, y2 = p2
    draw.line([p1, p2], fill=color, width=width)
    import math
    ang = math.atan2(y2 - y1, x2 - x1)
    a1 = ang + math.pi * 0.82
    a2 = ang - math.pi * 0.82
    pts = [
        (x2, y2),
        (x2 + head * math.cos(a1), y2 + head * math.sin(a1)),
        (x2 + head * math.cos(a2), y2 + head * math.sin(a2)),
    ]
    draw.polygon(pts, fill=color)


def center_text(draw, box, lines, fonts, fills):
    x0, y0, x1, y1 = box
    heights = []
    for txt, f in zip(lines, fonts):
        bb = draw.textbbox((0, 0), txt, font=f)
        heights.append(bb[3] - bb[1])
    gap = 8
    total_h = sum(heights) + gap * (len(lines) - 1)
    cy = y0 + (y1 - y0 - total_h) / 2
    for txt, f, col, h in zip(lines, fonts, fills, heights):
        bb = draw.textbbox((0, 0), txt, font=f)
        tw = bb[2] - bb[0]
        cx = x0 + (x1 - x0 - tw) / 2
        draw.text((cx, cy), txt, font=f, fill=col)
        cy += h + gap


def build_problem_visual():
    W, H = 2400, 920
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    left = Image.open(ROOT / "dataset/synthetic/left_medium.jpg").convert("RGB")
    right = Image.open(ROOT / "dataset/synthetic/right_medium.jpg").convert("RGB")
    pano = Image.open(ROOT / "output/synthetic/pano_medium.jpg").convert("RGB")

    # Left and Right stacked on left side
    thumb_w, thumb_h = 640, 360
    left_r = left.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    right_r = right.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)

    draw_round_box(d, (30, 35, 700, 445), LIGHT_BG, BLUE_BD, radius=18, width=3)
    im.paste(left_r, (45, 50))
    d.text((50, 415), "Image A (Reference Left) — 1920x1080", font=font(24, bold=True), fill=BLUE)

    draw_round_box(d, (30, 475, 700, 885), LIGHT_BG, TEAL_BD, radius=18, width=3)
    im.paste(right_r, (45, 490))
    d.text((50, 855), "Image B (Right, 30-50% overlap) — 1920x1080", font=font(24, bold=True), fill=TEAL)

    # Center GPU box
    draw_round_box(d, (775, 310, 1145, 610), GREEN_LT, GREEN, radius=24, width=4)
    center_text(
        d,
        (775, 310, 1145, 610),
        [
            "6-Stage Pipeline",
            "CPU V0: 1.27s (4K)",
            "GPU V3: 36 ms (4K)",
            "Speedup ~35.3x",
        ],
        [font(30, bold=True), font(26), font(28, bold=True), font(30, bold=True)],
        [INK, RED, GREEN, GREEN],
    )
    draw_arrow(d, (705, 240), (770, 420), BLUE, width=6, head=18)
    draw_arrow(d, (705, 680), (770, 500), TEAL, width=6, head=18)
    draw_arrow(d, (1150, 460), (1230, 460), GREEN, width=7, head=20)

    # Output panorama on right
    pano_box_w = 1100
    pano_box_h = int(pano_box_w * pano.height / pano.width)
    pano_r = pano.resize((pano_box_w, pano_box_h), Image.Resampling.LANCZOS)
    px, py = 1245, 220
    draw_round_box(d, (px - 15, py - 55, px + pano_box_w + 15, py + pano_box_h + 75), LIGHT_BG, GREEN_BD, radius=20, width=3)
    d.text((px, py - 42), "Panorama Output (RGBA) — 3150x1131 | GT RMSE = 0.32 px", font=font(26, bold=True), fill=INK)
    im.paste(pano_r, (px, py))
    d.text((px, py + pano_box_h + 18), "Độ tương đồng CPU vs GPU: SSIM >= 0.99996 | Coverage IoU = 1.0000", font=font(24, bold=True), fill=MUTED)

    im.save(ASSETS / "problem_stitch_visual.png", quality=95)


def build_arch_6stage():
    W, H = 3000, 1280
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    # Title banner inside diagram
    d.text((60, 25), "Kiến trúc Luồng dữ liệu 6-Stage: Host (CPU)  ↔  Device (GPU CudaWorkspace)", font=font(36, bold=True), fill=INK)
    d.text((60, 76), "Toàn bộ 6 stage chạy liên tiếp trên GPU; chỉ truyền ảnh đầu vào (H2D) và panorama đầu ra (D2H) qua PCIe", font=font(25), fill=MUTED)

    # Host Left
    draw_round_box(d, (40, 170, 355, 1140), LIGHT_BG, BORDER, radius=24, width=3)
    d.text((100, 200), "HOST (CPU)", font=font(30, bold=True), fill=MUTED)
    draw_round_box(d, (65, 290, 330, 470), BLUE_LT, BLUE, radius=18, width=3)
    center_text(d, (65, 290, 330, 470), ["Image A (RGB)", "1280x720 -> 4K", "Decode ngoài E2E"], [font(26, bold=True), font(21, mono=True), font(20)], [BLUE, INK, MUTED])
    draw_round_box(d, (65, 740, 330, 920), TEAL_LT, TEAL, radius=18, width=3)
    center_text(d, (65, 740, 330, 920), ["Image B (RGB)", "1280x720 -> 4K", "Decode ngoài E2E"], [font(26, bold=True), font(21, mono=True), font(20)], [TEAL, INK, MUTED])

    # GPU Container
    draw_round_box(d, (515, 145, 2500, 1185), (245, 250, 255), BLUE, radius=28, width=4)
    d.text((555, 172), "GPU GLOBAL MEMORY — Preallocated RAII CudaWorkspace (Zero cudaMalloc trong vòng đo)", font=font(29, bold=True), fill=BLUE)

    # H2D arrows
    draw_arrow(d, (338, 380), (562, 380), BLUE, width=6, head=18)
    d.text((370, 334), "H2D (PCIe)", font=font(23, bold=True), fill=BLUE)
    draw_arrow(d, (338, 830), (562, 830), TEAL, width=6, head=18)
    d.text((370, 784), "H2D (PCIe)", font=font(23, bold=True), fill=TEAL)

    # Track A (Top) & Track B (Bottom) for Stages 1..3
    s_boxes = [
        ("Stage 1: Gray + Blur 5x5", "2D Grid (16x16)", "V3: Shared tile 20x20"),
        ("Stage 2: FAST-9+NMS+TopK", "2D Grid + CUB RadixSort", "Deterministic Top 2000"),
        ("Stage 3: ORB 256-bit", "1 Block / Keypoint (256 th)", "Rotated BRIEF pattern"),
    ]
    x_starts = [570, 980, 1390]
    bw = 355
    for idx, (title, sub1, sub2) in enumerate(s_boxes):
        x0 = x_starts[idx]
        # Track A
        draw_round_box(d, (x0, 270, x0 + bw, 495), BG, BLUE, radius=18, width=3)
        center_text(d, (x0, 270, x0 + bw, 495), [f"{title} (A)", sub1, sub2], [font(22, bold=True), font(20, mono=True), font(20)], [INK, BLUE, MUTED])
        # Track B
        draw_round_box(d, (x0, 720, x0 + bw, 945), BG, TEAL, radius=18, width=3)
        center_text(d, (x0, 720, x0 + bw, 945), [f"{title} (B)", sub1, sub2], [font(22, bold=True), font(20, mono=True), font(20)], [INK, TEAL, MUTED])
        if idx < 2:
            draw_arrow(d, (x0 + bw + 5, 382), (x_starts[idx + 1] - 6, 382), BLUE, width=5, head=15)
            draw_arrow(d, (x0 + bw + 5, 832), (x_starts[idx + 1] - 6, 832), TEAL, width=5, head=15)

    # Merge into Stage 4
    draw_arrow(d, (1750, 382), (1818, 455), BLUE, width=5, head=16)
    draw_arrow(d, (1750, 832), (1818, 695), TEAL, width=5, head=16)

    # Stage 4
    draw_round_box(d, (1822, 270, 2135, 480), ORANGE_LT, ORANGE, radius=18, width=3)
    center_text(d, (1822, 270, 2135, 480), ["Stage 4: Matching", "256-bit __popc()", "Lowe Ratio 0.75"], [font(24, bold=True), font(21, mono=True), font(20)], [INK, ORANGE, MUTED])
    draw_arrow(d, (1978, 485), (1978, 548), ORANGE, width=5, head=15)

    # Stage 5
    draw_round_box(d, (1822, 555, 2135, 785), PURPLE_LT, PURPLE, radius=18, width=4)
    center_text(d, (1822, 555, 2135, 785), ["Stage 5: RANSAC+Refit", "2000 Hypo | LCG seed=42", "V2: Warp + 256-th Refit"], [font(24, bold=True), font(20, mono=True), font(20, bold=True)], [INK, MUTED, PURPLE])

    # Tiny Ctrl Sync + Canvas Bounds callout
    draw_round_box(d, (1822, 845, 2135, 1020), LIGHT_BG, BORDER, radius=16, width=2)
    center_text(d, (1822, 845, 2135, 1020), ["Control Sync + Bounds", "D2H Homography (9 float)", "Check <= 16x pixels"], [font(22, bold=True), font(20), font(20)], [INK, MUTED, MUTED])
    draw_arrow(d, (1978, 790), (1978, 840), PURPLE, width=4, head=13)
    draw_arrow(d, (2140, 932), (2180, 670), GREEN, width=5, head=15)

    # Stage 6
    draw_round_box(d, (2170, 445, 2465, 730), GREEN_LT, GREEN, radius=18, width=4)
    center_text(d, (2170, 445, 2465, 730), ["Stage 6: Warp+Blend", "2D Grid trên Canvas", "Inverse Bilinear +", "Symmetric Feathering"], [font(24, bold=True), font(21, mono=True), font(20), font(20)], [INK, GREEN, MUTED, MUTED])

    # Host Right (D2H -> Panorama)
    draw_round_box(d, (2645, 170, 2960, 1140), LIGHT_BG, BORDER, radius=24, width=3)
    d.text((2700, 200), "HOST (CPU)", font=font(30, bold=True), fill=MUTED)
    draw_round_box(d, (2670, 445, 2935, 730), GREEN_LT, GREEN, radius=18, width=3)
    center_text(d, (2670, 445, 2935, 730), ["Panorama (RGBA)", "Encode PNG/JPG", "ngoài vùng đo E2E"], [font(26, bold=True), font(22), font(20)], [GREEN, INK, MUTED])

    draw_arrow(d, (2470, 587), (2662, 587), ORANGE, width=7, head=20)
    d.text((2505, 535), "D2H (PCIe)", font=font(23, bold=True), fill=ORANGE)

    # Bottom Legend Strip inside GPU
    draw_round_box(d, (570, 1055, 2465, 1145), BG, BORDER, radius=16, width=2)
    center_text(
        d,
        (570, 1055, 2465, 1145),
        ["Tính chất song song:   [S1, S2, S6] Data-parallel 2D theo pixel   |   [S3, S4] Song song theo Keypoint / Match   |   [S5] Warp Shuffle + Binary-Tree Reduction"],
        [font(23, bold=True)],
        [INK],
    )

    im.save(ASSETS / "arch_6stage_pipeline.png", quality=95)


def build_cuda_workspace():
    W, H = 2600, 1150
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 25), "Quản lý bộ nhớ GPU: CudaWorkspace RAII & Zero-Malloc trong vòng đo", font=font(34, bold=True), fill=INK)
    d.text((50, 74), "Tách chi phí cudaMalloc/cudaFree ra ngoài vùng benchmark -> loại nhiễu cấp phát, ngăn rò rỉ VRAM (0 bytes leaked)", font=font(23), fill=MUTED)

    # Top: Naive vs CudaWorkspace Timeline
    draw_round_box(d, (50, 140, 2550, 315), RED_LT, RED_BD, radius=18, width=3)
    d.text((80, 160), "CÁCH THÔNG THƯỜNG (Gây nhiễu & Chậm):", font=font(25, bold=True), fill=RED)
    x = 80
    for r in range(4):
        draw_round_box(d, (x, 215, x + 210, 285), RED, RED, radius=10, width=1)
        center_text(d, (x, 215, x + 210, 285), ["cudaMalloc"], [font(21, bold=True, mono=True)], [BG])
        draw_round_box(d, (x + 220, 215, x + 440, 285), BLUE_LT, BLUE, radius=10, width=2)
        center_text(d, (x + 220, 215, x + 440, 285), [f"Run {r+1}"], [font(21, bold=True)], [BLUE])
        draw_round_box(d, (x + 450, 215, x + 590, 285), ORANGE, ORANGE, radius=10, width=1)
        center_text(d, (x + 450, 215, x + 590, 285), ["cudaFree"], [font(20, bold=True, mono=True)], [BG])
        x += 615

    draw_round_box(d, (50, 345, 2550, 520), GREEN_LT, GREEN_BD, radius=18, width=3)
    d.text((80, 365), "THIẾT KẾ NHÓM 19 — CudaWorkspace RAII (Sạch & Xác định):", font=font(25, bold=True), fill=GREEN)
    draw_round_box(d, (80, 420, 470, 495), BLUE, BLUE, radius=12, width=1)
    center_text(d, (80, 420, 470, 495), ["ws.allocate(w, h) [1 lần]"], [font(22, bold=True, mono=True)], [BG])
    draw_arrow(d, (475, 457), (525, 457), INK, width=4, head=14)
    draw_round_box(d, (530, 420, 790, 495), LIGHT_BG, MUTED, radius=12, width=2)
    center_text(d, (530, 420, 790, 495), ["Warm-up (1x)"], [font(22, bold=True)], [MUTED])
    draw_arrow(d, (795, 457), (840, 457), GREEN, width=4, head=14)
    rx = 845
    for r in range(5):
        draw_round_box(d, (rx, 420, rx + 245, 495), BG, GREEN, radius=12, width=3)
        center_text(d, (rx, 420, rx + 245, 495), [f"Reset + Run {r+1}"], [font(21, bold=True)], [GREEN])
        rx += 265
    draw_arrow(d, (2170, 457), (2215, 457), INK, width=4, head=14)
    draw_round_box(d, (2220, 420, 2520, 495), INK, INK, radius=12, width=1)
    center_text(d, (2220, 420, 2520, 495), ["ws.free_all() [RAII]"], [font(22, bold=True, mono=True)], [BG])

    # Bottom: 6 Buffer Groups inside CudaWorkspace
    d.text((50, 560), "Bố cục các vùng đệm tĩnh (Preallocated Buffers | Giới hạn an toàn tối đa 4K: 3840×2160 = 8.29M px):", font=font(25, bold=True), fill=INK)
    groups = [
        ("1. Input & Output", "d_imgA, d_imgB (uchar4)", "d_pano, d_pano_mask", "Pano cap = 8x w*h", BLUE),
        ("2. Stage 1 Preprocess", "d_grayA, d_grayB (float)", "d_blurA, d_blurB (float)", "[MAX_PIXELS]", TEAL),
        ("3. Stage 2 FAST+Sort", "d_respA/B, d_candA/B", "d_sort_tmp (CUB scratch)", "d_sort_keys/vals", ORANGE),
        ("4. Stage 3 & 4", "d_kpA/B, d_descA/B", "d_matches, d_nmatches", "Max K = 2000", PURPLE),
        ("5. Stage 5 RANSAC", "d_sample_indices (2000x4)", "d_all_H, d_inlier_counts", "d_ransac_result", RED),
        ("6. Lifecycle Guard", "Kiểm tra VRAM khả dụng", "reset_counters() O(1)", "0 leaks (Sanitizer)", GREEN),
    ]
    gw, gh = 795, 220
    for i, (t, l1, l2, l3, col) in enumerate(groups):
        col_i = i % 3
        row_i = i // 3
        gx = 50 + col_i * 845
        gy = 620 + row_i * 255
        draw_round_box(d, (gx, gy, gx + gw, gy + gh), LIGHT_BG, col, radius=18, width=3)
        center_text(d, (gx, gy, gx + gw, gy + gh), [t, l1, l2, l3], [font(25, bold=True), font(21, mono=True), font(21, mono=True), font(21, bold=True)], [col, INK, MUTED, col])

    im.save(ASSETS / "diag_cuda_workspace.png", quality=95)


def build_v2_warp_ransac():
    W, H = 2600, 1150
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 25), "Tối ưu V2 (Stage 5): Từ 1-Thread Bottleneck sang Warp/Block Parallel", font=font(34, bold=True), fill=INK)
    d.text((50, 74), "Stage 5 chiếm 38.09% kernel time ở V1 (nsys: 90% nằm ở 2 kernel <<<1,1>>>) -> tăng tốc Stage 5 lên 2.0x–2.8x", font=font(23), fill=MUTED)

    # Left: V1
    draw_round_box(d, (50, 150, 1240, 1080), RED_LT, RED, radius=24, width=3)
    d.text((90, 180), "V1 BASELINE — Nghẽn tuần tự & Synchronization", font=font(28, bold=True), fill=RED)
    v1_cards = [
        ("1. Generate Samples <<<1, 1>>> (9.3% GPU Med)", "1 thread đọc/ghi global d_sample_indices liên tục trong vòng loại trùng"),
        ("2. Hypotheses & Inliers <<<2000, 128>>> (3.5%)", "2000 block nhỏ; dùng __syncthreads() + shared reduction để đếm inlier"),
        ("3. Refit & Finalize <<<1, 1>>> (57.8% GPU Med)", "CHỈ 1/2560 CUDA core chạy! Duyệt n_matches 3 lần, tích lũy FP64 tuần tự"),
    ]
    y = 260
    for t, desc in v1_cards:
        draw_round_box(d, (90, y, 1200, y + 185), BG, RED_BD, radius=16, width=2)
        center_text(d, (110, y, 1180, y + 185), [t, desc], [font(25, bold=True, mono=True), font(22)], [RED, INK])
        y += 220
    draw_round_box(d, (90, 935, 1200, 1040), RED, RED, radius=16, width=1)
    center_text(d, (90, 935, 1200, 1040), ["Hiệu năng V1 Stage 5: 3.090 ms (Med) | 2.504 ms (4K)"], [font(26, bold=True)], [BG])

    # Arrow middle
    draw_arrow(d, (1255, 610), (1345, 610), GREEN, width=10, head=26)

    # Right: V2
    draw_round_box(d, (1360, 150, 2550, 1080), GREEN_LT, GREEN, radius=24, width=3)
    d.text((1400, 180), "V2 OPTIMIZED — Warp Shuffle & Tree Reduction", font=font(28, bold=True), fill=GREEN)
    v2_cards = [
        ("1. Generate Samples _v2 <<<1, 1>>>", "Giữ 4 chỉ số mẫu trong thanh ghi chosen[4], ghi global đúng 1 lần (giữ LCG seed=42)"),
        ("2. Hypotheses _v2 <<<250, 256>>> (8 warp/block)", "1 warp (32 thread) / giả thuyết; đếm inlier bằng __shfl_down_sync(), 0 __syncthreads()"),
        ("3. Refit & Finalize _v2 <<<1, 256>>>", "256 thread chia nhau cộng ma trận 8x9 FP64 qua cây nhị phân cố định -> bit-exact V0"),
    ]
    y = 260
    for t, desc in v2_cards:
        draw_round_box(d, (1400, y, 2510, y + 185), BG, GREEN_BD, radius=16, width=2)
        center_text(d, (1420, y, 2490, y + 185), [t, desc], [font(25, bold=True, mono=True), font(22)], [GREEN, INK])
        y += 220
    draw_round_box(d, (1400, 935, 2510, 1040), GREEN, GREEN, radius=16, width=1)
    center_text(d, (1400, 935, 2510, 1040), ["V2 Stage 5: 1.118 ms (2.76x Med) | 1.269 ms (1.97x 4K) | RMSE = 0.000 px"], [font(25, bold=True)], [BG])

    im.save(ASSETS / "diag_v2_warp_ransac.png", quality=95)


def build_v3_shared_tiling():
    W, H = 2600, 1200
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 25), "Tối ưu V3 (Stage 1): Shared-Memory Tiling 20×20 & Phân tích Nsight Compute (ncu)", font=font(34, bold=True), fill=INK)
    d.text((50, 74), "Vì sao giảm 93.5% Global Load Requests nhưng kernel Gaussian Blur 4K (1.363 -> 1.383 ms) không nhanh hơn trên Tesla T4?", font=font(23), fill=MUTED)

    # Top-left: Tile geometry
    draw_round_box(d, (50, 145, 1180, 690), LIGHT_BG, BLUE_BD, radius=22, width=3)
    d.text((85, 172), "Cơ chế Shared-Memory Tile: s_tile[20][20] (1.6 KB/block)", font=font(26, bold=True), fill=BLUE)
    # Draw outer 20x20 grid representation
    tx0, ty0, cell = 110, 240, 19
    for r in range(20):
        for c in range(20):
            is_halo = (r < 2 or r >= 18 or c < 2 or c >= 18)
            col = ORANGE_LT if is_halo else BLUE_LT
            bd = ORANGE if is_halo else BLUE
            cx = tx0 + c * cell
            cy = ty0 + r * cell
            d.rectangle([cx, cy, cx + cell - 2, cy + cell - 2], fill=col, outline=bd, width=1)
    # Annotations next to grid
    ax = 530
    notes = [
        ("• Core output:", "16×16 = 256 threads/block", BLUE),
        ("• Halo 2px mỗi biên:", "20×20 = 400 floats nạp từ Global", ORANGE),
        ("• Pha nạp tile:", "2 vòng (256 + 144 thread -> 56% ở vòng 2)", MUTED),
        ("• Giảm Global Loads:", "25 -> 1.56 lần/pixel (-93.5% ncu)", GREEN),
        ("• Bank Conflict 2-way:", "1 warp (32 th) phủ 2 hàng (stride = 20)", RED),
        ("  Lane 0..15 vs 16..31:", "Bank b..b+15 đụng b+20..b+35 mod 32!", RED),
    ]
    ny = 250
    for k, v, c in notes:
        d.text((ax, ny), k, font=font(22, bold=True), fill=c)
        d.text((ax + 20, ny + 28), v, font=font(21), fill=INK)
        ny += 70

    # Bottom-left: Bank conflict visual bar
    draw_round_box(d, (50, 720, 1180, 1140), RED_LT, RED, radius=22, width=3)
    d.text((85, 750), "Xung đột Shared Memory (2-way Bank Conflict trên 4 banks)", font=font(26, bold=True), fill=RED)
    d.text((85, 800), "Địa chỉ đọc = (ty + 2 + ky) * 20 + (tx + 2 + kx)   |   32 Shared Memory Banks (mod 32)", font=font(22, mono=True), fill=INK)
    # Draw 32 banks
    bx0, by0, bw = 85, 870, 32
    for b in range(32):
        bx = bx0 + b * (bw + 1)
        conflict = (b < 4)
        row1 = (b < 16)
        row2 = (b >= 20 or b < 4)
        fill_c = RED if conflict else (BLUE if row1 else (PURPLE if row2 else BG))
        txt_c = BG if (conflict or row1 or row2) else MUTED
        d.rectangle([bx, by0, bx + bw - 2, by0 + 70], fill=fill_c, outline=INK, width=1)
        d.text((bx + 5, by0 + 22), f"{b}", font=font(16, bold=True, mono=True), fill=txt_c)
    d.text((85, 970), "■ Bank 0..15: Lane 0..15 (hàng y)       ■ Bank 20..31: Lane 16..31       ■ Bank 0..3: ĐỤNG ĐỘ 2-WAY!", font=font(21, bold=True), fill=INK)
    d.text((85, 1020), "Hệ quả đo được (ncu): 6.48M shared requests -> 12.96M wavefronts (gấp 2x) -> MIO Throttle 15.87 cyc/inst!", font=font(21, bold=True), fill=RED)
    d.text((85, 1070), "Hướng sửa tương lai: Padding s_tile[20][21] hoặc block 32×8 để stride ≠ 20 mod 32.", font=font(21), fill=MUTED)

    # Right: Nsight Compute Metric Table Card
    draw_round_box(d, (1220, 145, 2550, 1140), LIGHT_BG, INK, radius=22, width=3)
    d.text((1260, 175), "Bằng chứng Nsight Compute (ncu) — 4K mỗi ảnh (Tesla T4)", font=font(27, bold=True), fill=INK)
    rows = [
        ("Chỉ số phần cứng (ncu)", "V2 (Global)", "V3 (Shared 20×20)", "Diễn giải kỹ thuật", INK),
        ("Global Load Requests", "6,480,000", "421,200 (-93.5%)", "Tiling cắt giảm truy cập Global đúng dự kiến", GREEN),
        ("Stall: LG Throttle", "15.75 cyc/inst", "~0 cyc/inst", "Hết nghẽn hàng đợi LSU (Global Load/Store)", GREEN),
        ("L1 / TEX Cache Hit Rate", "90.3 %", "9.1 %", "L1 của V2 vốn đã tái sử dụng lân cận cực tốt!", BLUE),
        ("Shared Bank Conflicts", "0", "6,480,000 (2-way)", "Stride 20 làm 4 bank đụng độ mỗi lần đọc", RED),
        ("Stall: MIO Throttle + Barrier", "0 + 0", "15.87 + 3.73", "Nghẽn chuyển từ Global sang Shared Pipe", RED),
        ("Warp Cycles / Issued Inst", "22.5", "30.6 (+36%)", "Chi phí chia idx/20, barrier & bank conflict", ORANGE),
        ("Thời gian Kernel Blur (ncu)", "1.363 ms", "1.383 ms (+1.5%)", "Âm/trung tính có cơ sở khoa học rõ ràng", INK),
    ]
    ry = 245
    col_x = [1255, 1600, 1800, 2045]
    for i, (c0, c1, c2, c3, col) in enumerate(rows):
        bg_r = INK if i == 0 else (BG if i % 2 == 1 else (241, 245, 249))
        fg_r = BG if i == 0 else INK
        draw_round_box(d, (1245, ry, 2525, ry + 95), bg_r, BORDER, radius=10, width=1)
        d.text((col_x[0], ry + 30), c0, font=font(20, bold=True), fill=fg_r if i == 0 else col)
        d.text((col_x[1], ry + 30), c1, font=font(19, mono=(i > 0), bold=(i == 0)), fill=fg_r)
        d.text((col_x[2], ry + 30), c2, font=font(19, mono=(i > 0), bold=True), fill=fg_r if i == 0 else col)
        d.text((col_x[3], ry + 30), c3, font=font(18, bold=(i == 0)), fill=fg_r if i == 0 else MUTED)
        ry += 106

    im.save(ASSETS / "diag_v3_shared_tiling.png", quality=95)


def build_amdahl_4k():
    W, H = 2400, 1050
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 25), "Định luật Amdahl ở 4K (3840×2160): Nút thắt truyền tải PCIe (V3 = 35.973 ms)", font=font(33, bold=True), fill=INK)
    d.text((50, 74), "Trung bình 5 bộ ảnh trên Tesla T4 — Phần truyền dữ liệu H2D + D2H chiếm 77.5% tổng thời gian End-to-End", font=font(23), fill=MUTED)

    # Stacked proportional horizontal bar
    bx0, by0, total_w, bh = 60, 160, 2280, 130
    parts = [
        ("H2D Transfer\n14.395 ms (40.0%)", 14.395 / 35.973, BLUE),
        ("GPU Kernels (S1–S6)\n7.857 ms (21.8%)", 7.857 / 35.973, ORANGE),
        ("D2H Transfer\n13.468 ms (37.4%)", 13.468 / 35.973, RED),
        ("Ctrl\n0.7%", 0.253 / 35.973, MUTED),
    ]
    cx = bx0
    for label, frac, col in parts:
        pw = int(round(total_w * frac))
        d.rectangle([cx, by0, cx + pw - 3, by0 + bh], fill=col, outline=BG, width=2)
        if pw > 160:
            lines = label.split("\n")
            center_text(d, (cx, by0, cx + pw, by0 + bh), lines, [font(24, bold=True), font(23, mono=True)], [BG, BG])
        cx += pw

    d.text((60, 305), "Host/Control Sync: 0.253 ms (0.7%)  |  Tổng End-to-End 4K (V3) = 35.973 ms  |  Tỷ trọng truyền tải PCIe (H2D + D2H) = 77.5%", font=font(22, bold=True), fill=MUTED)

    # Two insight boxes below (left-aligned bullets for readability)
    draw_round_box(d, (60, 365, 1170, 990), RED_LT, RED, radius=22, width=3)
    d.text((100, 395), "GIỚI HẠN AMDAHL HIỆN TẠI", font=font(30, bold=True), fill=RED)
    left_lines = [
        ("• Tính toán GPU (S1–S6):", "Chỉ mất 7.86 ms để ghép 4K (~161x nhanh hơn CPU).", INK, MUTED),
        ("• Truyền tải PCIe (H2D+D2H):", "Chiếm tới 27.86 ms (77.5% tổng thời gian E2E).", RED, RED),
        ("• Trần tối ưu hóa toàn hệ thống:", "Nếu 6 kernel về 0 ms -> Speedup E2E tối đa 1.28x.", INK, RED),
        ("• Trần tối ưu riêng Stage 1:", "Nếu Stage 1 (2.37 ms) về 0 ms -> Speedup tối đa 1.07x.", INK, PURPLE),
    ]
    ly = 470
    for h_txt, b_txt, hc, bc in left_lines:
        d.text((100, ly), h_txt, font=font(25, bold=True), fill=hc)
        d.text((125, ly + 36), b_txt, font=font(24, bold=(bc != MUTED)), fill=bc)
        ly += 120

    draw_round_box(d, (1230, 365, 2340, 990), GREEN_LT, GREEN, radius=22, width=3)
    d.text((1270, 395), "HƯỚNG GIẢI QUYẾT TIẾP THEO (V4+)", font=font(30, bold=True), fill=GREEN)
    right_lines = [
        ("1. Pinned Host Memory (cudaMallocHost):", "Tăng tốc độ truyền DMA cho khung ảnh 4K qua PCIe.", BLUE, INK),
        ("2. CUDA Streams (Async Pipeline):", "Gối đầu truyền H2D ảnh B trong khi chạy S1 ảnh A.", BLUE, INK),
        ("3. Batching / Video Stream:", "Giữ khung hình trung gian trên VRAM qua nhiều frame.", BLUE, INK),
        ("4. Tối ưu bổ sung S1 & S2:", "Separable 1D Gaussian blur + shared padding [20][21].", TEAL, INK),
    ]
    ry = 470
    for h_txt, b_txt, hc, bc in right_lines:
        d.text((1270, ry), h_txt, font=font(25, bold=True), fill=hc)
        d.text((1295, ry + 36), b_txt, font=font(24), fill=bc)
        ry += 120

    im.save(ASSETS / "diag_amdahl_4k.png", quality=95)


def build_cli_demo_card():
    W, H = 2400, 1050
    im = Image.new("RGB", (W, H), (15, 23, 42))
    d = ImageDraw.Draw(im)

    # Window title bar
    d.rounded_rectangle([25, 20, W - 25, 85], radius=14, fill=(30, 41, 59))
    for i, col in enumerate([(239, 68, 68), (234, 179, 8), (34, 197, 94)]):
        d.ellipse([55 + i * 38, 40, 77 + i * 38, 62], fill=col)
    d.text((195, 36), "Google Colab T4 Terminal — Session v3p3-20261201T073733Z (Verbatim Excerpts)", font=font(24, bold=True, mono=True), fill=(226, 232, 240))

    lines = [
        ("$ make cuda && make test && make test_cuda && ./test_cuda", (56, 189, 248)),
        ("  [OK] NVCC -O3 -arch=sm_75 | 0 warnings | ./test_cuda PASS (0 skipped, Test 1..13)", (134, 239, 172)),
        ("$ compute-sanitizer --tool memcheck/racecheck/synccheck ./stitch ... --version 3", (56, 189, 248)),
        ("  [OK] 7/7 checks PASS: 0 errors, 0 bytes leaked, 0 race/sync hazards", (134, 239, 172)),
        ("$ python3 scripts/benchmark_final.py --versions 0 1 2 3 --runs 5 --session-id v3p3-...", (56, 189, 248)),
        ("  Session v3p3-20261201T073733Z | GPU: Tesla T4, 580.82.07, 15360 MiB | 60 configs", (248, 250, 252)),
        ("  site2_outdoor large V0 | PASS | exit=0 | SUCCESS | S1=418.786 | S5=2.621 | E2E=1267.427 ms", (253, 186, 116)),
        ("  site2_outdoor large V1 | PASS | exit=0 | SUCCESS | S1=  2.448 | S5=2.049 | E2E=  36.863 ms", (248, 250, 252)),
        ("  site2_outdoor large V2 | PASS | exit=0 | SUCCESS | S1=  2.130 | S5=1.132 | E2E=  34.896 ms", (248, 250, 252)),
        ("  site2_outdoor large V3 | PASS | exit=0 | SUCCESS | S1=  2.348 | S5=1.187 | E2E=  34.968 ms", (134, 239, 172)),
        ("  site3_custom  large V3 | PASS | exit=0 | LOW_CONFIDENCE (15 matches, 8 inliers < 12)", (252, 165, 165)),
        ("=== Correctness Validation: V1/V2/V3 vs V0 (scripts/validate_cpu_gpu.py) ===", (250, 204, 21)),
        ("  15/15 PASS | grid_rmse = 0.000000 px | SSIM >= 0.999959 | coverage IoU = 1.00000", (134, 239, 172)),
        ("  synthetic GT RMSE: small=0.49578 px | medium=0.31865 px | large=0.23763 px", (134, 239, 172)),
    ]
    y = 115
    for txt, col in lines:
        d.text((55, y), txt, font=font(27, bold=True, mono=True), fill=col)
        y += 63

    im.save(ASSETS / "cli_demo_card.png", quality=95)


if __name__ == "__main__":
    build_problem_visual()
    build_arch_6stage()
    build_cuda_workspace()
    build_v2_warp_ransac()
    build_v3_shared_tiling()
    build_amdahl_4k()
    build_cli_demo_card()
    print("Generated 7 diagrams in", ASSETS)
