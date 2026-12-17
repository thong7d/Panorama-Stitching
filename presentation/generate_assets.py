"""Generate clean, minimalist engineering diagrams (classic white-and-navy academic style)."""
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

FONT_REG = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_MONO = "C:/Windows/Fonts/consolab.ttf"
FONT_MONO_REG = "C:/Windows/Fonts/consola.ttf"

# Basic Classic Engineering Palette (White canvas, charcoal ink, 1 deep navy accent)
BG = (255, 255, 255)
INK = (17, 24, 39)         # Charcoal black
MUTED = (75, 85, 99)       # Dark slate gray
NAVY = (30, 58, 95)        # Classic deep navy (#1E3A5F)
TINT = (248, 250, 252)     # Very subtle off-white
TINT_ALT = (241, 245, 249) # Subtle slate tint
LINE = (148, 163, 184)     # Thin frame border
DARK_LINE = (51, 65, 85)   # Crisp dark outline
ACCENT_RED = (153, 27, 27) # Muted brick red for bottleneck emphasis only


def font(size, bold=False, mono=False):
    path = FONT_MONO if (mono and bold) else (FONT_MONO_REG if mono else (FONT_BOLD if bold else FONT_REG))
    return ImageFont.truetype(path, size)


def draw_box(draw, xy, fill=BG, outline=DARK_LINE, width=2):
    draw.rectangle(xy, fill=fill, outline=outline, width=width)


def draw_arrow(draw, p1, p2, color=INK, width=4, head=14):
    x1, y1 = p1
    x2, y2 = p2
    draw.line([p1, p2], fill=color, width=width)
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
    W, H = 2400, 900
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    left = Image.open(ROOT / "dataset/synthetic/left_medium.jpg").convert("RGB")
    right = Image.open(ROOT / "dataset/synthetic/right_medium.jpg").convert("RGB")
    pano = Image.open(ROOT / "output/synthetic/pano_medium.jpg").convert("RGB")

    thumb_w, thumb_h = 620, 349
    left_r = left.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    right_r = right.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)

    draw_box(d, (30, 30, 680, 430), BG, LINE, width=2)
    im.paste(left_r, (45, 42))
    d.text((45, 396), "Ảnh A (khung tham chiếu trái) — 1920×1080", font=font(22, bold=True), fill=INK)

    draw_box(d, (30, 465, 680, 865), BG, LINE, width=2)
    im.paste(right_r, (45, 477))
    d.text((45, 831), "Ảnh B (khung phải, chồng lấn 30–50%) — 1920×1080", font=font(22, bold=True), fill=INK)

    draw_box(d, (760, 315, 1135, 585), TINT, NAVY, width=3)
    center_text(
        d,
        (760, 315, 1135, 585),
        [
            "Pipeline 6 giai đoạn",
            "CPU V0 (4K): 1.27 s",
            "GPU V3 (4K): 36 ms",
            "Tăng tốc: ~35.3×",
        ],
        [font(28, bold=True), font(24), font(25, bold=True), font(28, bold=True)],
        [INK, MUTED, NAVY, NAVY],
    )
    draw_arrow(d, (685, 230), (755, 415), DARK_LINE, width=4, head=16)
    draw_arrow(d, (685, 665), (755, 485), DARK_LINE, width=4, head=16)
    draw_arrow(d, (1140, 450), (1215, 450), NAVY, width=5, head=18)

    pano_box_w = 1120
    pano_box_h = int(pano_box_w * pano.height / pano.width)
    pano_r = pano.resize((pano_box_w, pano_box_h), Image.Resampling.LANCZOS)
    px, py = 1235, 215
    draw_box(d, (px - 15, py - 55, px + pano_box_w + 15, py + pano_box_h + 70), BG, LINE, width=2)
    d.text((px, py - 42), "Ảnh Panorama đầu ra — 3150×1131 | Sai số hình học chuẩn: 0.32 px", font=font(23, bold=True), fill=INK)
    im.paste(pano_r, (px, py))
    d.text((px, py + pano_box_h + 16), "Khớp đầu ra CPU V0: SSIM >= 0.99996 | Độ phủ khung hình IoU = 1.0000", font=font(22), fill=MUTED)

    im.save(ASSETS / "problem_stitch_visual.png", quality=95)


def build_arch_6stage():
    W, H = 3000, 1260
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 22), "Luồng dữ liệu tổng quan từ Host (CPU) đến Device (GPU)", font=font(32, bold=True), fill=INK)
    d.text((50, 68), "Tất cả 6 giai đoạn chạy trực tiếp trên vùng nhớ GPU CudaWorkspace; chỉ truyền dữ liệu qua PCIe hai lần (H2D ở đầu và D2H ở cuối)", font=font(22), fill=MUTED)

    # Host Left
    draw_box(d, (45, 145, 355, 1140), TINT, LINE, width=2)
    d.text((105, 175), "HOST (CPU)", font=font(28, bold=True), fill=NAVY)
    draw_box(d, (70, 275, 330, 455), BG, DARK_LINE, width=2)
    center_text(d, (70, 275, 330, 455), ["Ảnh A (RGB)", "1280×720 → 4K", "Đọc đĩa ngoài E2E"], [font(26, bold=True), font(21, mono=True), font(20)], [INK, MUTED, MUTED])
    draw_box(d, (70, 725, 330, 905), BG, DARK_LINE, width=2)
    center_text(d, (70, 725, 330, 905), ["Ảnh B (RGB)", "1280×720 → 4K", "Đọc đĩa ngoài E2E"], [font(26, bold=True), font(21, mono=True), font(20)], [INK, MUTED, MUTED])

    # GPU Container
    draw_box(d, (515, 130, 2500, 1165), TINT, NAVY, width=3)
    d.text((550, 155), "GPU GLOBAL MEMORY — CudaWorkspace cấp phát tĩnh trước vòng đo", font=font(27, bold=True), fill=NAVY)

    # H2D arrows
    draw_arrow(d, (335, 365), (562, 365), NAVY, width=5, head=16)
    d.text((370, 322), "H2D (PCIe)", font=font(22, bold=True), fill=NAVY)
    draw_arrow(d, (335, 815), (562, 815), NAVY, width=5, head=16)
    d.text((370, 772), "H2D (PCIe)", font=font(22, bold=True), fill=NAVY)

    s_boxes = [
        ("Stage 1: Xám + Gaussian 5×5", "Lưới 2D (16×16)", "V3: Shared tile 20×20"),
        ("Stage 2: FAST-9 + NMS + Top-K", "Lưới 2D + CUB RadixSort", "Giữ thứ tự tất định 2000 điểm"),
        ("Stage 3: Mô tả ORB 256-bit", "1 thread / keypoint (block 128)", "Tính 256 bit từ __constant__"),
    ]
    x_starts = [570, 980, 1390]
    bw = 355
    for idx, (title, sub1, sub2) in enumerate(s_boxes):
        x0 = x_starts[idx]
        draw_box(d, (x0, 255, x0 + bw, 480), BG, DARK_LINE, width=2)
        center_text(d, (x0, 255, x0 + bw, 480), [f"{title} (A)", sub1, sub2], [font(21, bold=True), font(20, mono=True), font(19)], [INK, NAVY, MUTED])
        draw_box(d, (x0, 705, x0 + bw, 930), BG, DARK_LINE, width=2)
        center_text(d, (x0, 705, x0 + bw, 930), [f"{title} (B)", sub1, sub2], [font(21, bold=True), font(20, mono=True), font(19)], [INK, NAVY, MUTED])
        if idx < 2:
            draw_arrow(d, (x0 + bw + 5, 367), (x_starts[idx + 1] - 6, 367), DARK_LINE, width=4, head=14)
            draw_arrow(d, (x0 + bw + 5, 817), (x_starts[idx + 1] - 6, 817), DARK_LINE, width=4, head=14)

    # Connect Stage 3 (A) and Stage 3 (B) BOTH into Stage 4 (Matching)
    draw_arrow(d, (1750, 367), (1818, 367), DARK_LINE, width=4, head=14)
    # Clean orthogonal routing from Stage 3 (B) up into Stage 4 left side
    d.line([(1745, 817), (1784, 817), (1784, 415)], fill=DARK_LINE, width=4)
    draw_arrow(d, (1784, 415), (1818, 415), DARK_LINE, width=4, head=14)

    # Stage 4
    draw_box(d, (1822, 255, 2135, 465), BG, DARK_LINE, width=2)
    center_text(d, (1822, 255, 2135, 465), ["Stage 4: So khớp", "256-bit __popc()", "Ngưỡng Lowe 0.75"], [font(23, bold=True), font(20, mono=True), font(19)], [INK, NAVY, MUTED])
    draw_arrow(d, (1978, 470), (1978, 535), DARK_LINE, width=4, head=14)

    # Stage 5
    draw_box(d, (1822, 540, 2135, 770), TINT_ALT, NAVY, width=3)
    center_text(d, (1822, 540, 2135, 770), ["Stage 5: RANSAC + Refit", "2000 giả thuyết | seed=42", "V2: Warp + 256-th Refit"], [font(22, bold=True), font(19, mono=True), font(19, bold=True)], [INK, MUTED, NAVY])

    # Control sync
    draw_box(d, (1822, 830, 2135, 1005), BG, LINE, width=2)
    center_text(d, (1822, 830, 2135, 1005), ["Kiểm tra kích thước canvas", "Chép 9 phần tử H về CPU", "Giới hạn an toàn <= 16x"], [font(20, bold=True), font(19), font(19)], [INK, MUTED, MUTED])
    draw_arrow(d, (1978, 775), (1978, 825), DARK_LINE, width=4, head=12)
    draw_arrow(d, (2140, 918), (2180, 655), DARK_LINE, width=4, head=14)

    # Stage 6
    draw_box(d, (2170, 430, 2465, 715), BG, DARK_LINE, width=2)
    center_text(d, (2170, 430, 2465, 715), ["Stage 6: Warp + Hòa trộn", "Lưới 2D trên toàn canvas", "Nội suy song tuyến tính +", "Hòa trộn biên đều hai phía"], [font(22, bold=True), font(19, mono=True), font(19), font(19)], [INK, NAVY, MUTED, MUTED])

    # Host Right
    draw_box(d, (2645, 145, 2955, 1140), TINT, LINE, width=2)
    d.text((2705, 175), "HOST (CPU)", font=font(28, bold=True), fill=NAVY)
    draw_box(d, (2670, 430, 2930, 715), BG, DARK_LINE, width=2)
    center_text(d, (2670, 430, 2930, 715), ["Panorama (RGBA)", "Ghi file PNG / JPG", "Ngoài vùng đo E2E"], [font(25, bold=True), font(21), font(19)], [INK, MUTED, MUTED])

    draw_arrow(d, (2470, 572), (2662, 572), NAVY, width=6, head=18)
    d.text((2505, 526), "D2H (PCIe)", font=font(22, bold=True), fill=NAVY)

    # Legend bar
    draw_box(d, (570, 1045, 2465, 1130), BG, LINE, width=2)
    center_text(
        d,
        (570, 1045, 2465, 1130),
        ["Phân loại song song:   [Stage 1, 2, 6] Song song theo pixel   |   [Stage 3, 4] Song song theo đặc trưng/cặp khớp   |   [Stage 5] Mức warp & cây nhị phân"],
        [font(21, bold=True)],
        [INK],
    )

    im.save(ASSETS / "arch_6stage_pipeline.png", quality=95)


def build_cuda_workspace():
    W, H = 2600, 1120
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 20), "Vòng đời quản lý bộ nhớ GPU: Cấp phát lặp lại vs CudaWorkspace RAII", font=font(31, bold=True), fill=INK)
    d.text((50, 68), "Tách cudaMalloc / cudaFree ra ngoài vòng đo giúp loại bỏ độ trễ hệ thống và tránh rò rỉ bộ nhớ", font=font(22), fill=MUTED)

    # Naive row
    draw_box(d, (50, 130, 2550, 305), TINT, LINE, width=2)
    d.text((80, 148), "Cách thông thường (cấp phát và giải phóng trong từng lần chạy):", font=font(23, bold=True), fill=ACCENT_RED)
    x = 80
    for r in range(4):
        draw_box(d, (x, 202, x + 210, 272), TINT_ALT, ACCENT_RED, width=2)
        center_text(d, (x, 202, x + 210, 272), ["cudaMalloc"], [font(20, bold=True, mono=True)], [ACCENT_RED])
        draw_box(d, (x + 220, 202, x + 440, 272), BG, DARK_LINE, width=2)
        center_text(d, (x + 220, 202, x + 440, 272), [f"Lần chạy {r+1}"], [font(20, bold=True)], [INK])
        draw_box(d, (x + 450, 202, x + 590, 272), TINT_ALT, ACCENT_RED, width=2)
        center_text(d, (x + 450, 202, x + 590, 272), ["cudaFree"], [font(19, bold=True, mono=True)], [ACCENT_RED])
        x += 615

    # CudaWorkspace row
    draw_box(d, (50, 335, 2550, 510), TINT, NAVY, width=3)
    d.text((80, 353), "Thiết kế của nhóm — CudaWorkspace RAII (cấp phát 1 lần trước warm-up, tái sử dụng toàn bộ):", font=font(23, bold=True), fill=NAVY)
    draw_box(d, (80, 410, 470, 482), NAVY, NAVY, width=1)
    center_text(d, (80, 410, 470, 482), ["ws.allocate(w, h) [1 lần]"], [font(21, bold=True, mono=True)], [BG])
    draw_arrow(d, (475, 446), (525, 446), DARK_LINE, width=4, head=12)
    draw_box(d, (530, 410, 790, 482), BG, LINE, width=2)
    center_text(d, (530, 410, 790, 482), ["Warm-up (1x)"], [font(21, bold=True)], [MUTED])
    draw_arrow(d, (795, 446), (840, 446), DARK_LINE, width=4, head=12)
    rx = 845
    for r in range(5):
        draw_box(d, (rx, 410, rx + 245, 482), BG, NAVY, width=2)
        center_text(d, (rx, 410, rx + 245, 482), [f"Reset + Đo {r+1}"], [font(20, bold=True)], [NAVY])
        rx += 265
    draw_arrow(d, (2170, 446), (2215, 446), DARK_LINE, width=4, head=12)
    draw_box(d, (2220, 410, 2520, 482), INK, INK, width=1)
    center_text(d, (2220, 410, 2520, 482), ["ws.free_all() [RAII]"], [font(21, bold=True, mono=True)], [BG])

    d.text((50, 548), "Cấu trúc 6 nhóm vùng nhớ cấp phát sẵn trong CudaWorkspace (hỗ trợ tối đa ảnh 4K: 3840×2160):", font=font(24, bold=True), fill=INK)
    groups = [
        ("1. Đầu vào & Stage 6 (Panorama)", "d_imgA, d_imgB (uchar4)", "d_pano, d_pano_mask", "Canvas Stage 6 tối đa = 8x"),
        ("2. Stage 1 (Tiền xử lý)", "d_grayA, d_grayB (float)", "d_blurA, d_blurB (float)", "Kích thước <= 8.29 triệu px"),
        ("3. Stage 2 (FAST + Sort)", "d_respA/B, d_candA/B", "d_sort_tmp (CUB scratch)", "d_sort_keys / vals (64-bit)"),
        ("4. Stage 3 & 4 (ORB + Match)", "d_kpA/B, d_descA/B", "d_matches, d_nmatches", "Top-K tối đa = 2000 điểm"),
        ("5. Stage 5 (RANSAC)", "d_sample_indices (2000×4)", "d_all_H, d_inlier_counts", "d_ransac_result"),
        ("6. Bảo vệ vòng đời VRAM", "Kiểm tra VRAM trống trước khi xin", "reset_counters() trong O(1)", "0 bytes rò rỉ (Compute Sanitizer)"),
    ]
    gw, gh = 795, 215
    for i, (t, l1, l2, l3) in enumerate(groups):
        col_i = i % 3
        row_i = i // 3
        gx = 50 + col_i * 845
        gy = 605 + row_i * 245
        draw_box(d, (gx, gy, gx + gw, gy + gh), TINT, LINE, width=2)
        center_text(d, (gx, gy, gx + gw, gy + gh), [t, l1, l2, l3], [font(23, bold=True), font(20, mono=True), font(20, mono=True), font(20)], [NAVY, INK, MUTED, INK])

    im.save(ASSETS / "diag_cuda_workspace.png", quality=95)


def build_v2_warp_ransac():
    W, H = 2600, 1120
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 20), "So sánh thực thi Stage 5: Phiên bản V1 vs Phiên bản tối ưu V2", font=font(31, bold=True), fill=INK)
    d.text((50, 68), "Loại bỏ cấu hình <<<1,1>>> bằng thu gọn mức warp (__shfl_down_sync) và cây nhị phân 256 thread", font=font(22), fill=MUTED)

    # Left: V1
    draw_box(d, (50, 135, 1235, 1065), TINT, ACCENT_RED, width=2)
    d.text((85, 165), "V1 (Cơ bản) — Nghẽn tuần tự và đồng bộ mức block", font=font(26, bold=True), fill=ACCENT_RED)
    v1_cards = [
        ("1. kernel_ransac_generate_samples <<<1, 1>>> (9.3% GPU 1080p)", "1 thread đọc/ghi trực tiếp Global Memory trong vòng lặp kiểm tra trùng mẫu"),
        ("2. kernel_ransac_hypotheses_and_inliers <<<2000, 128>>>", "Phóng 2000 block nhỏ; dùng __syncthreads() + shared reduction để đếm inlier"),
        ("3. kernel_ransac_refit_and_finalize <<<1, 1>>> (57.8% GPU 1080p)", "Chỉ 1/2560 nhân CUDA chạy; duyệt lặp toàn bộ matches bằng FP64 (1/32 FP32)"),
    ]
    y = 240
    for t, desc in v1_cards:
        draw_box(d, (85, y, 1200, y + 190), BG, LINE, width=2)
        center_text(d, (105, y, 1180, y + 190), [t, desc], [font(22, bold=True, mono=True), font(21)], [INK, MUTED])
        y += 225
    draw_box(d, (85, 930, 1200, 1025), TINT_ALT, ACCENT_RED, width=2)
    center_text(d, (85, 930, 1200, 1025), ["Thời gian Stage 5 của V1: 3.090 ms (1080p) | 2.504 ms (4K)"], [font(24, bold=True)], [ACCENT_RED])

    draw_arrow(d, (1250, 595), (1345, 595), NAVY, width=8, head=22)

    # Right: V2
    draw_box(d, (1360, 135, 2550, 1065), TINT, NAVY, width=3)
    d.text((1395, 165), "V2 (Tối ưu) — Song song mức Warp và Cây nhị phân cố định", font=font(26, bold=True), fill=NAVY)
    v2_cards = [
        ("1. kernel_ransac_generate_samples_v2 <<<1, 1>>>", "Giữ 4 chỉ số trong thanh ghi chosen[4], chỉ ghi ra Global Memory đúng 1 lần"),
        ("2. kernel_ransac_hypotheses_and_inliers_v2 <<<250, 256>>>", "8 warp/block (1 warp / giả thuyết); đếm theo lane + cộng qua __shfl_down_sync()"),
        ("3. kernel_ransac_refit_and_finalize_v2 <<<1, 256>>>", "256 thread tích lũy ma trận 8×9 FP64 theo cây nhị phân cố định -> khớp tuyệt đối V0"),
    ]
    y = 240
    for t, desc in v2_cards:
        draw_box(d, (1395, y, 2515, y + 190), BG, LINE, width=2)
        center_text(d, (1415, y, 2495, y + 190), [t, desc], [font(22, bold=True, mono=True), font(21)], [NAVY, INK])
        y += 225
    draw_box(d, (1395, 930, 2515, 1025), NAVY, NAVY, width=1)
    center_text(d, (1395, 930, 2515, 1025), ["Stage 5 V2: 1.118 ms (nhanh hơn 2.76x ở 1080p) | 1.269 ms (1.97x ở 4K)"], [font(23, bold=True)], [BG])

    im.save(ASSETS / "diag_v2_warp_ransac.png", quality=95)


def build_v3_shared_tiling():
    W, H = 2600, 1180
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 20), "Cơ chế Shared-Memory Tiling 20×20 (V3) và số liệu Nsight Compute trên Tesla T4", font=font(31, bold=True), fill=INK)
    d.text((50, 68), "Số lượt đọc Global giảm 93.5%, nhưng kernel blur 4K chậm nhẹ (+1.5%) do L1 cache V2 đã rất cao và xung đột bank 2-way", font=font(22), fill=MUTED)

    # Top-left: Tile geometry
    draw_box(d, (50, 130, 1180, 675), TINT, LINE, width=2)
    d.text((80, 155), "Bố cục khối tile trong Shared Memory: s_tile[20][20] (1.6 KB/block)", font=font(24, bold=True), fill=NAVY)
    tx0, ty0, cell = 100, 220, 19
    for r in range(20):
        for c in range(20):
            is_halo = (r < 2 or r >= 18 or c < 2 or c >= 18)
            col = TINT_ALT if is_halo else (219, 234, 254)
            bd = MUTED if is_halo else NAVY
            cx = tx0 + c * cell
            cy = ty0 + r * cell
            d.rectangle([cx, cy, cx + cell - 2, cy + cell - 2], fill=col, outline=bd, width=1)

    ax = 520
    notes = [
        ("• Vùng tính toán:", "Block 16×16 = 256 threads", NAVY),
        ("• Viền halo 2 pixel:", "Tile 20×20 = 400 floats từ Global", MUTED),
        ("• Số lượt nạp tile:", "2 vòng lặp (256 + 144 thread)", INK),
        ("• Giảm đọc Global:", "25 -> 1.56 lần/pixel (-93.5%)", NAVY),
        ("• Xung đột bank (2-way):", "1 warp phủ 2 hàng (stride = 20)", ACCENT_RED),
        ("  Lane 0..15 vs 16..31:", "Trùng địa chỉ modulo 32 ở 4 bank!", ACCENT_RED),
    ]
    ny = 225
    for k, v, c in notes:
        d.text((ax, ny), k, font=font(21, bold=True), fill=c)
        d.text((ax + 20, ny + 28), v, font=font(20), fill=INK)
        ny += 70

    # Bottom-left: Bank conflict bar
    draw_box(d, (50, 705, 1180, 1130), TINT, ACCENT_RED, width=2)
    d.text((80, 730), "Cơ chế xung đột bộ nhớ chia sẻ (2-way bank conflict trên 4 bank)", font=font(24, bold=True), fill=ACCENT_RED)
    d.text((80, 778), "Chỉ số shared = (ty + 2 + ky) * 20 + (tx + 2 + kx)   |   32 bank (chia lấy dư 32)", font=font(21, mono=True), fill=INK)
    bx0, by0, bw = 80, 845, 32
    for b in range(32):
        bx = bx0 + b * (bw + 1)
        conflict = (b < 4)
        row1 = (b < 16)
        row2 = (b >= 20 or b < 4)
        fill_c = ACCENT_RED if conflict else (NAVY if row1 else (MUTED if row2 else BG))
        txt_c = BG if (conflict or row1 or row2) else MUTED
        d.rectangle([bx, by0, bx + bw - 2, by0 + 68], fill=fill_c, outline=INK, width=1)
        d.text((bx + 5, by0 + 21), f"{b}", font=font(15, bold=True, mono=True), fill=txt_c)
    d.text((80, 945), "■ Bank 0..15: Lane 0..15     ■ Bank 20..31: Lane 16..31     ■ Bank 0..3: Đụng độ 2-way!", font=font(20, bold=True), fill=INK)
    d.text((80, 995), "Hệ quả đo được (ncu): 6.48M yêu cầu tạo 12.96M wavefront (gấp 2x) -> nghẽn MIO Throttle!", font=font(20, bold=True), fill=ACCENT_RED)
    d.text((80, 1045), "Hướng khắc phục: thêm padding s_tile[20][48] (stride ≡ 16 mod 32) hoặc dùng block 32×8.", font=font(20), fill=MUTED)

    # Right: Nsight Compute table
    draw_box(d, (1220, 130, 2550, 1130), BG, DARK_LINE, width=2)
    d.text((1255, 158), "So sánh chỉ số phần cứng (ncu) — 4K mỗi ảnh (Tesla T4)", font=font(25, bold=True), fill=NAVY)
    rows = [
        ("Chỉ số phần cứng (ncu)", "V2 (Global)", "V3 (Shared 20×20)", "Diễn giải kỹ thuật", INK),
        ("Số yêu cầu đọc Global", "6,480,000", "421,200 (-93.5%)", "Tiling giảm truy cập Global đúng dự kiến", NAVY),
        ("Nghẽn LG Throttle", "15.75 cyc/inst", "~0 cyc/inst", "Giải phóng hoàn toàn hàng đợi nạp Global", NAVY),
        ("Tỷ lệ trúng cache L1/TEX", "90.3 %", "9.1 %", "V2 vốn đã tái sử dụng rất tốt nhờ L1", INK),
        ("Shared bank conflicts", "0", "6,480,000 (2-way)", "Stride = 20 gây đụng độ ở 4 bank mỗi lệnh", ACCENT_RED),
        ("Nghẽn MIO Throttle + Barrier", "0 + 0", "15.87 + 3.73", "Nghẽn chuyển từ Global sang Shared Pipe", ACCENT_RED),
        ("Chu kỳ / lệnh (Warp cycles)", "22.5", "30.6 (+36%)", "Thêm chi phí barrier, chia idx/20 và conflict", MUTED),
        ("Thời gian kernel blur (ncu)", "1.363 ms", "1.383 ms (+1.5%)", "Âm nhẹ nhưng hoàn toàn hợp lý về phần cứng", INK),
    ]
    ry = 225
    col_x = [1250, 1605, 1805, 2045]
    for i, (c0, c1, c2, c3, col) in enumerate(rows):
        bg_r = NAVY if i == 0 else (BG if i % 2 == 1 else TINT)
        fg_r = BG if i == 0 else INK
        draw_box(d, (1245, ry, 2525, ry + 95), bg_r, LINE, width=1)
        d.text((col_x[0], ry + 30), c0, font=font(19, bold=True), fill=fg_r if i == 0 else col)
        d.text((col_x[1], ry + 30), c1, font=font(18, mono=(i > 0), bold=(i == 0)), fill=fg_r)
        d.text((col_x[2], ry + 30), c2, font=font(18, mono=(i > 0), bold=True), fill=fg_r if i == 0 else col)
        d.text((col_x[3], ry + 30), c3, font=font(18, bold=(i == 0)), fill=fg_r if i == 0 else MUTED)
        ry += 108

    im.save(ASSETS / "diag_v3_shared_tiling.png", quality=95)


def build_amdahl_4k():
    W, H = 2400, 1020
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((50, 20), "Phân rã thời gian End-to-End ở 4K (V3 = 35.973 ms) theo định luật Amdahl", font=font(31, bold=True), fill=INK)
    d.text((50, 68), "Trung bình 5 bộ ảnh trên Tesla T4 — Truyền tải PCIe (H2D + D2H) chiếm 77.5% tổng thời gian", font=font(22), fill=MUTED)

    bx0, by0, total_w, bh = 60, 145, 2280, 125
    parts = [
        ("H2D Transfer\n14.395 ms (40.0%)", 14.395 / 35.973, NAVY),
        ("GPU Kernels (S1–S6)\n7.857 ms (21.8%)", 7.857 / 35.973, (100, 116, 139)),
        ("D2H Transfer\n13.468 ms (37.4%)", 13.468 / 35.973, (51, 65, 85)),
        ("Ctrl\n0.7%", 0.253 / 35.973, LINE),
    ]
    cx = bx0
    for label, frac, col in parts:
        pw = int(round(total_w * frac))
        d.rectangle([cx, by0, cx + pw - 2, by0 + bh], fill=col, outline=BG, width=2)
        if pw > 160:
            lines = label.split("\n")
            center_text(d, (cx, by0, cx + pw, by0 + bh), lines, [font(23, bold=True), font(22, mono=True)], [BG, BG])
        cx += pw

    d.text((60, 290), "Host/Control Sync: 0.253 ms (0.7%)  |  Tổng thời gian 4K V3 = 35.973 ms  |  Tỷ trọng truyền tải PCIe = 77.5%", font=font(21, bold=True), fill=MUTED)

    draw_box(d, (60, 355, 1170, 975), TINT, ACCENT_RED, width=2)
    d.text((95, 385), "Giới hạn định luật Amdahl ở 4K", font=font(27, bold=True), fill=ACCENT_RED)
    left_lines = [
        ("• Tính toán trên GPU (S1–S6):", "Chỉ mất 7.86 ms (nhanh gấp 161x so với CPU 1265.9 ms).", INK, MUTED),
        ("• Truyền tải qua bus PCIe:", "H2D + D2H mất tới 27.86 ms (77.5% thời gian tổng).", INK, ACCENT_RED),
        ("• Trần tối ưu toàn bộ kernel:", "Ngay cả khi 6 kernel giảm về 0 ms -> E2E tối đa 1.28x.", INK, ACCENT_RED),
        ("• Trần tối ưu riêng Stage 1:", "Nếu Stage 1 (2.37 ms) về 0 ms -> E2E tối đa 1.07x.", INK, NAVY),
    ]
    ly = 460
    for h_txt, b_txt, hc, bc in left_lines:
        d.text((95, ly), h_txt, font=font(24, bold=True), fill=hc)
        d.text((120, ly + 35), b_txt, font=font(22, bold=(bc != MUTED)), fill=bc)
        ly += 120

    draw_box(d, (1230, 355, 2340, 975), TINT, NAVY, width=2)
    d.text((1265, 385), "Hướng cải tiến tiếp theo (V4+)", font=font(27, bold=True), fill=NAVY)
    right_lines = [
        ("1. Pinned Host Memory (cudaMallocHost):", "Khóa trang RAM để tăng băng thông truyền DMA qua PCIe.", NAVY, INK),
        ("2. CUDA Streams bất đồng bộ:", "Gối đầu truyền H2D ảnh B trong lúc chạy Stage 1 ảnh A.", NAVY, INK),
        ("3. Xử lý theo lô (batching):", "Giữ dữ liệu trung gian trên VRAM qua nhiều khung hình.", NAVY, INK),
        ("4. Tối ưu tiếp Stage 1 và 2:", "Separable 1D blur và thêm padding xóa bank conflict.", NAVY, INK),
    ]
    ry = 460
    for h_txt, b_txt, hc, bc in right_lines:
        d.text((1265, ry), h_txt, font=font(24, bold=True), fill=hc)
        d.text((1290, ry + 35), b_txt, font=font(22), fill=bc)
        ry += 120

    im.save(ASSETS / "diag_amdahl_4k.png", quality=95)


def build_cli_demo_card():
    W, H = 2400, 1020
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    # Clean classic monochrome terminal window (no fake macOS colored dots)
    draw_box(d, (20, 20, W - 20, H - 20), (248, 250, 252), DARK_LINE, width=2)
    draw_box(d, (20, 20, W - 20, 82), NAVY, NAVY, width=1)
    d.text((48, 36), "Terminal Output — Google Colab NVIDIA Tesla T4 (CUDA 13.0, sm_75)", font=font(24, bold=True, mono=True), fill=BG)

    lines = [
        ("$ make cuda && make test && make test_cuda && ./test_cuda", NAVY),
        ("  [OK] Biên dịch nvcc -O3 -arch=sm_75 (0 warnings); toàn bộ unit test C++/CUDA đạt yêu cầu.", INK),
        ("$ compute-sanitizer --tool memcheck/racecheck/synccheck ./stitch ... --version 3", NAVY),
        ("  [OK] 7 kịch bản kiểm tra đều sạch: 0 lỗi truy cập, 0 bytes rò rỉ VRAM, 0 xung đột đồng bộ.", INK),
        ("$ python3 scripts/benchmark_final.py --versions 0 1 2 3 --runs 5 --session-id final", NAVY),
        ("  GPU: Tesla T4 (15360 MiB) | 60 cấu hình (4 versions x 5 scenes x 3 sizes)", MUTED),
        ("  site2_outdoor large V0 | exit=0 | SUCCESS | S1=418.786 | S5=2.621 | E2E=1267.427 ms", ACCENT_RED),
        ("  site2_outdoor large V1 | exit=0 | SUCCESS | S1=  2.448 | S5=2.049 | E2E=  36.863 ms", INK),
        ("  site2_outdoor large V2 | exit=0 | SUCCESS | S1=  2.130 | S5=1.132 | E2E=  34.896 ms", INK),
        ("  site2_outdoor large V3 | exit=0 | SUCCESS | S1=  2.348 | S5=1.187 | E2E=  34.968 ms", NAVY),
        ("  site3_custom  large V3 | exit=0 | LOW_CONFIDENCE (15 matches, 8 inliers < 12)", ACCENT_RED),
        ("=== Đối chiếu tự động CPU V0 vs GPU V1/V2/V3 (scripts/validate_cpu_gpu.py) ===", INK),
        ("  Đạt yêu cầu 15/15 cặp ảnh | grid_rmse = 0.000000 px | SSIM >= 0.999959 | IoU = 1.00000", NAVY),
        ("  synthetic GT RMSE: small=0.49578 px | medium=0.31865 px | large=0.23763 px", MUTED),
    ]
    y = 112
    for txt, col in lines:
        d.text((48, y), txt, font=font(25, bold=True, mono=True), fill=col)
        y += 62

    im.save(ASSETS / "cli_demo_card.png", quality=95)


def build_v0_vs_v1_breakdown():
    """Draw a clean V0 (CPU) vs V1 (Basic CUDA) stacked per-stage bar chart from aggregate.json."""
    import json
    agg = json.loads((ROOT / "evidence/optimizations/v3p3-20261201T073733Z/aggregate.json").read_text(encoding="utf-8"))
    by_size = agg["by_size_mean_over_cases"]
    sizes = ["small", "medium", "large"]
    stage_keys = [
        ("stage1_preprocess_avg_mean", "S1 Gray+Blur", (30, 58, 95)),
        ("stage2_fast_nms_topk_avg_mean", "S2 FAST+NMS+TopK", (71, 85, 105)),
        ("stage3_orb_descriptor_avg_mean", "S3 ORB", (100, 116, 139)),
        ("stage4_matching_avg_mean", "S4 Matching", (148, 163, 184)),
        ("stage5_ransac_avg_mean", "S5 RANSAC (Bottleneck V1)", (153, 27, 27)),
        ("stage6_warping_blending_avg_mean", "S6 Warp+Blend", (203, 213, 225)),
    ]

    W, H = 2200, 960
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    def draw_subplot(x0, y0, pw, ph, ver, title, y_max, y_ticks):
        d.text((x0, y0 - 48), title, font=font(27, bold=True), fill=INK)
        # Axes
        ax_x0, ax_y0, ax_x1, ax_y1 = x0 + 95, y0 + 20, x0 + pw - 20, y0 + ph - 75
        d.line([(ax_x0, ax_y0), (ax_x0, ax_y1)], fill=INK, width=3)
        d.line([(ax_x0, ax_y1), (ax_x1, ax_y1)], fill=INK, width=3)
        # Grid & Y labels
        for yt in y_ticks:
            yy = ax_y1 - int((yt / y_max) * (ax_y1 - ax_y0))
            d.line([(ax_x0, yy), (ax_x1, yy)], fill=(226, 232, 240), width=1)
            lbl = f"{yt:g}"
            bb = d.textbbox((0, 0), lbl, font=font(20))
            d.text((ax_x0 - (bb[2] - bb[0]) - 14, yy - 12), lbl, font=font(20), fill=MUTED)
        d.text((x0, ax_y0 - 28), "Time (ms)", font=font(20, bold=True), fill=MUTED)

        # Bars
        bar_w = 155
        slot = (ax_x1 - ax_x0) / len(sizes)
        for idx, sz in enumerate(sizes):
            cx = int(ax_x0 + slot * (idx + 0.5))
            bx0, bx1 = cx - bar_w // 2, cx + bar_w // 2
            cur_y = ax_y1
            total_ms = 0.0
            for k, _, col in stage_keys:
                val = by_size[sz][ver][k]
                total_ms += val
                h_px = int(round((val / y_max) * (ax_y1 - ax_y0)))
                if h_px > 0:
                    d.rectangle([bx0, cur_y - h_px, bx1, cur_y], fill=col, outline=BG, width=2)
                    cur_y -= h_px
            # Total label above bar
            t_lbl = f"{total_ms:.1f}" if total_ms >= 20 else f"{total_ms:.2f}"
            bb = d.textbbox((0, 0), t_lbl, font=font(21, bold=True))
            d.text((cx - (bb[2] - bb[0]) // 2, cur_y - 30), t_lbl, font=font(21, bold=True), fill=INK)
            # X label
            bbx = d.textbbox((0, 0), sz, font=font(23, bold=True))
            d.text((cx - (bbx[2] - bbx[0]) // 2, ax_y1 + 14), sz, font=font(23, bold=True), fill=INK)

    draw_subplot(40, 80, 1020, 760, "V0", "Phân rã thời gian 6 stage — V0 (CPU tuần tự)", 1400.0, [0, 200, 400, 600, 800, 1000, 1200, 1400])
    draw_subplot(1130, 80, 1020, 760, "V1", "Phân rã thời gian 6 stage — V1 (CUDA cơ bản)", 10.5, [0, 2, 4, 6, 8, 10])

    # Shared Legend at bottom
    lx = 75
    ly = 885
    for _, lbl, col in stage_keys:
        d.rectangle([lx, ly + 4, lx + 26, ly + 26], fill=col, outline=DARK_LINE, width=1)
        d.text((lx + 34, ly), lbl, font=font(21, bold=("S5" in lbl)), fill=ACCENT_RED if "S5" in lbl else INK)
        bb = d.textbbox((0, 0), lbl, font=font(21, bold=("S5" in lbl)))
        lx += (bb[2] - bb[0]) + 72

    im.save(ASSETS / "fig_v0_vs_v1_breakdown.png", quality=95)


if __name__ == "__main__":
    build_problem_visual()
    build_arch_6stage()
    build_cuda_workspace()
    build_v2_warp_ransac()
    build_v3_shared_tiling()
    build_amdahl_4k()
    build_cli_demo_card()
    build_v0_vs_v1_breakdown()
    print("Generated 8 clean basic diagrams in", ASSETS)
