"""Build 16:9 PowerPoint decks for Group 19 (25-minute video & 10-minute Q&A)."""
from pathlib import Path
from PIL import Image as PILImage
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent.parent
PRES_DIR = Path(__file__).resolve().parent
ASSETS = PRES_DIR / "assets"
FIGS = ROOT / "evidence/optimizations/v3p3-20261201T073733Z/figures"
AUDIT = ROOT / "evidence/reviews/g1_g2_visual_audit"

# Theme Colors
C_NAVY = RGBColor(15, 23, 42)       # #0F172A
C_INK = RGBColor(30, 41, 59)        # #1E293B
C_MUTED = RGBColor(100, 116, 139)   # #64748B
C_BLUE = RGBColor(29, 78, 216)      # #1D4ED8
C_BLUE_LT = RGBColor(239, 246, 255) # #EFF6FF
C_TEAL = RGBColor(13, 148, 136)     # #0D9488
C_GREEN = RGBColor(22, 163, 74)     # #16A34A
C_GREEN_LT = RGBColor(240, 253, 244)
C_ORANGE = RGBColor(234, 88, 12)    # #EA580C
C_ORANGE_LT = RGBColor(255, 247, 237)
C_RED = RGBColor(220, 38, 38)       # #DC2626
C_RED_LT = RGBColor(254, 242, 242)
C_PURPLE = RGBColor(124, 58, 237)   # #7C3AED
C_PURPLE_LT = RGBColor(245, 243, 255)
C_LIGHT = RGBColor(248, 250, 252)   # #F8FAFC
C_BORDER = RGBColor(203, 213, 225)  # #CBD5E1
C_WHITE = RGBColor(255, 255, 255)

FONT_MAIN = "Segoe UI"
FONT_MONO = "Consolas"


def new_pres():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def blank_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def add_header(slide, title_upper, slide_num=1, total_slides=17):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(12.23), Inches(0.50))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_upper.upper()
    r.font.name = FONT_MAIN
    r.font.size = Pt(18.5)
    r.font.bold = True
    r.font.color.rgb = C_NAVY

    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.78), Inches(12.23), Inches(0.015))
    div.fill.solid()
    div.fill.fore_color.rgb = C_BORDER
    div.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.14), Inches(10.0), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = "CSC14120 — Lập trình Song song  |  Nhóm 19: Ghép ảnh Panorama trên CPU & GPU CUDA"
    fr.font.name = FONT_MAIN
    fr.font.size = Pt(10)
    fr.font.color.rgb = C_MUTED

    pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.14), Inches(1.0), Inches(0.28))
    ptf = pg.text_frame
    ptf.margin_right = ptf.margin_top = 0
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pr = pp.add_run()
    pr.text = f"{slide_num} / {total_slides}"
    pr.font.name = FONT_MAIN
    pr.font.size = Pt(10.5)
    pr.font.bold = True
    pr.font.color.rgb = C_NAVY


def add_picture_fit(slide, img_path, left, top, max_w, max_h, center_v=True):
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = w / ratio
    else:
        h = max_h
        w = h * ratio
    x = left + (max_w - w) / 2
    y = top + ((max_h - h) / 2 if center_v else 0)
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), Inches(w), Inches(h))


def add_card(slide, left, top, width, height, title, bullets, fill=C_LIGHT, border=C_BORDER, title_color=C_NAVY, font_size=13.5, mono_first=False):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = border
    box.line.width = Pt(1.25)

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.36), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(6)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(font_size + 2)
    r0.font.bold = True
    r0.font.color.rgb = title_color

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4.5)
        if isinstance(b, tuple):
            lead, rest = b
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT_MONO if mono_first else FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = C_INK
        else:
            r = p.add_run()
            r.text = b
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = C_INK


def add_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=11.5, header_bg=C_NAVY):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.margin_left = tf.margin_right = Inches(0.08)
        tf.margin_top = tf.margin_bottom = Inches(0.04)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for i, row in enumerate(rows):
        bg = C_WHITE if i % 2 == 0 else C_LIGHT
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.margin_left = tf.margin_right = Inches(0.08)
            tf.margin_top = tf.margin_bottom = Inches(0.03)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = (j == 0 or ("35." in val or "PASS" in val or "2.76x" in val or "38.09%" in val or "28.7%" in val))
            if "PASS" in val or "35.26x" in val or "161.13x" in val:
                r.font.color.rgb = C_GREEN
            elif "38.09%" in val or "LOW_CONFIDENCE" in val:
                r.font.color.rgb = C_RED
            else:
                r.font.color.rgb = C_INK


# ==============================================================================
# SHARED SLIDE BUILDERS (aligned 1-to-1 between 25m and 10m decks)
# ==============================================================================

def slide_title(prs):
    s = blank_slide(prs)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_NAVY
    bg.line.fill.background()

    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_GREEN
    bar.line.fill.background()

    badge = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.75), Inches(5.6), Inches(0.45))
    badge.fill.solid()
    badge.fill.fore_color.rgb = RGBColor(30, 58, 138)
    badge.line.color.rgb = RGBColor(96, 165, 250)
    btf = badge.text_frame
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = btf.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    br = bp.add_run()
    br.text = "CSC14120 — LẬP TRÌNH SONG SONG (VNU-HCM US)"
    br.font.name = FONT_MAIN
    br.font.size = Pt(13)
    br.font.bold = True
    br.font.color.rgb = RGBColor(191, 219, 254)

    tb = s.shapes.add_textbox(Inches(0.8), Inches(1.45), Inches(11.7), Inches(1.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.space_after = Pt(8)
    r = p.add_run()
    r.text = "Ghép ảnh Panorama trên CPU và GPU CUDA"
    r.font.name = FONT_MAIN
    r.font.size = Pt(40)
    r.font.bold = True
    r.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = "Kiến trúc Pipeline 6 Stage, Quản lý Bộ nhớ RAII & Tối ưu Hóa Dựa trên Profiling (V0 → V3)"
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(18)
    r2.font.color.rgb = RGBColor(148, 163, 184)

    g_lbl = s.shapes.add_textbox(Inches(0.8), Inches(3.25), Inches(11.7), Inches(0.4))
    gp = g_lbl.text_frame.paragraphs[0]
    gr = gp.add_run()
    gr.text = "NHÓM 19"
    gr.font.name = FONT_MAIN
    gr.font.size = Pt(15)
    gr.font.bold = True
    gr.font.color.rgb = RGBColor(134, 239, 172)

    members = [
        ("Phạm Minh Thông", "23120364", "Stage 1, Stage 5, CudaWorkspace\nTối ưu V2 & V3, Tích hợp hệ thống"),
        ("Nguyễn Lê Tấn Tiến", "23120369", "Stage 2, Stage 3, Dataset\nUnit test CUDA, Phân tích ncu & Visual"),
        ("Đào Quốc Tuấn", "23120392", "Stage 4, Stage 6, Harness V0..V3\nSanitizer, nsys & Báo cáo phân tích"),
    ]
    for i, (name, mssv, scope) in enumerate(members):
        mx = 0.8 + i * 3.98
        card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(mx), Inches(3.75), Inches(3.72), Inches(1.85))
        card.adjustments[0] = 0.06
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(30, 41, 59)
        card.line.color.rgb = RGBColor(71, 85, 105)
        ctf = card.text_frame
        ctf.word_wrap = True
        ctf.margin_left = Inches(0.2)
        ctf.margin_top = Inches(0.18)

        cp0 = ctf.paragraphs[0]
        cp0.space_after = Pt(4)
        cr0 = cp0.add_run()
        cr0.text = name
        cr0.font.name = FONT_MAIN
        cr0.font.size = Pt(17)
        cr0.font.bold = True
        cr0.font.color.rgb = C_WHITE

        cp1 = ctf.add_paragraph()
        cp1.space_after = Pt(8)
        cr1 = cp1.add_run()
        cr1.text = mssv
        cr1.font.name = FONT_MAIN
        cr1.font.size = Pt(12.5)
        cr1.font.bold = True
        cr1.font.color.rgb = RGBColor(96, 165, 250)

        cp2 = ctf.add_paragraph()
        cr2 = cp2.add_run()
        cr2.text = scope
        cr2.font.name = FONT_MAIN
        cr2.font.size = Pt(12)
        cr2.font.color.rgb = RGBColor(203, 213, 225)

    strip = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(6.05), Inches(11.7), Inches(0.72))
    strip.fill.solid()
    strip.fill.fore_color.rgb = RGBColor(20, 83, 45)
    strip.line.color.rgb = C_GREEN
    stf = strip.text_frame
    stf.vertical_anchor = MSO_ANCHOR.MIDDLE
    sp = stf.paragraphs[0]
    sp.alignment = PP_ALIGN.CENTER
    sr = sp.add_run()
    sr.text = "Môi trường thực nghiệm: NVIDIA Tesla T4 (16 GB)  •  CUDA 13.0 (sm_75)  •  60 cấu hình (4 Version × 5 Scene × 3 Size)  •  Speedup 4K: 35.26x"
    sr.font.name = FONT_MAIN
    sr.font.size = Pt(13)
    sr.font.bold = True
    sr.font.color.rgb = RGBColor(220, 252, 231)


def slide_problem(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "1. BÀI TOÁN GHÉP ẢNH PANORAMA & ĐỘNG LỰC SONG SONG HÓA", num, total)
    add_picture_fit(s, ASSETS / "problem_stitch_visual.png", 0.55, 0.94, 12.23, 4.30)

    cards = [
        ("Tại sao CPU Tuần tự Chậm?", ["• Mỗi khung 4K có 8.294.400 pixels.", "• V0 CPU tuần tự mất ~1.27 giây / cặp ảnh 4K.", "• Không đáp ứng xử lý tốc độ cao."], C_RED_LT, RGBColor(252, 165, 165), C_RED),
        ("Tính Song song Tự nhiên", ["• Pixel độc lập ở Stage 1, 2, 6 (Data-parallel).", "• 2.000 Keypoint / Match độc lập ở Stage 3, 4.", "• 2.000 giả thuyết RANSAC độc lập ở Stage 5."], C_BLUE_LT, RGBColor(147, 197, 253), C_BLUE),
        ("Mục tiêu Đồ án (V0 → V3)", ["• Giữ nguyên 100% thuật toán & tham số giữa CPU/GPU.", "• Tăng tốc End-to-End bằng CUDA trên Tesla T4.", "• Kiểm chứng kết quả khớp V0: RMSE = 0.000 px."], C_GREEN_LT, RGBColor(134, 239, 172), C_GREEN),
    ]
    for i, (t, b, f, bd, tc) in enumerate(cards):
        add_card(s, 0.55 + i * 4.15, 5.40, 3.93, 1.56, t, b, fill=f, border=bd, title_color=tc, font_size=12)


def slide_architecture(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "2. KIẾN TRÚC PIPELINE 6-STAGE & LUỒNG DỮ LIỆU HOST ↔ DEVICE", num, total)
    add_picture_fit(s, ASSETS / "arch_6stage_pipeline.png", 0.50, 0.94, 12.33, 5.25)
    add_card(
        s, 0.55, 6.30, 12.23, 0.68,
        "Luồng thực thi VRAM:   S1–S3 chạy độc lập trên Ảnh A & B  →  S4–S5 tìm Homography 3×3  →  S6 Warp Canvas (≤ 16× pixel); chỉ copy H2D/D2H 1 lần",
        [], fill=C_LIGHT, border=C_BLUE, title_color=C_NAVY, font_size=12,
    )


def slide_scope_matrix(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "2. PHÂN CÔNG KỸ THUẬT & MA TRẬN THỰC NGHIỆM CÔNG BẰNG", num, total)
    add_table(
        s, 0.55, 1.02, 7.35, 3.85,
        ["Phiên bản", "Cơ sở & Tối ưu chính", "Phụ trách kỹ thuật"],
        [
            ["V0 (Baseline)", "C++17 tuần tự 1 luồng trên Host CPU (chuẩn đối chiếu)", "Thông (S1/S5), Tiến (S2/S3), Tuấn (S4/S6)"],
            ["V1 (CUDA Base)", "Port cả 6 Stage lên GPU + CudaWorkspace RAII zero-malloc", "Thông (tích hợp, S1/S5), Tiến (S2/S3), Tuấn (S4/S6)"],
            ["V2 (Stage 5 Opt)", "Warp-per-Hypothesis (__shfl_down_sync) + 256-th Refit", "Phạm Minh Thông (tối ưu), Tuấn & Tiến (profile/audit)"],
            ["V3 (Stage 1 Opt)", "Gaussian 5×5 Shared-Memory Tiling (tile 20×20) + V2 S5", "Phạm Minh Thông (kernel), Tiến (ncu), Tuấn (bench)"],
        ],
        col_widths=[1.45, 3.45, 2.45], font_size=11.5,
    )
    add_card(
        s, 8.15, 1.02, 4.63, 3.85,
        "Ma trận Dataset & Quy tắc Đo chuẩn",
        [
            ("• 3 Độ phân giải (16:9):", "Small 1280×720 (0.92 MP) | Med 1920×1080 (2.07 MP) | Large 3840×2160 (8.29 MP)."),
            ("• 5 Bộ ảnh đa dạng:", "site2_outdoor (chính), site1_indoor, site3_custom, challenging, synthetic (có Ground Truth)."),
            ("• Tổng cộng:", "4 Versions × 5 Scenes × 3 Sizes = 60 cấu hình."),
            ("• Tham số khóa & Đo chuẩn:", "Top-K=2000, RANSAC=2000; 1 warm-up + 5 timed runs; Load/Save đĩa ngoài E2E."),
        ],
        fill=C_BLUE_LT, border=RGBColor(147, 197, 253), title_color=C_BLUE, font_size=12,
    )
    add_card(
        s, 0.55, 5.08, 12.23, 1.88,
        "Nguyên tắc Kỹ thuật xuyên suốt:  Kiểm chứng Đúng đắn TRƯỚC khi so Tốc độ",
        [
            ("• Khớp CPU V0 15/15:", "Mọi version GPU (V1, V2, V3) phải đạt grid RMSE ≤ 1.0 px, SSIM ≥ 0.98, Coverage IoU ≥ 0.99 mới được tính điểm tăng tốc."),
            ("• Kiểm soát biến thiên (CV) & Bộ nhớ:", "Đo lại 10 runs nếu CV > 10%; mọi kernel V1–V3 đều vượt qua Compute Sanitizer (memcheck, racecheck, synccheck)."),
        ],
        fill=C_GREEN_LT, border=RGBColor(134, 239, 172), title_color=C_GREEN, font_size=12.5,
    )


def slide_v1_mapping(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "3. V1 BASELINE: CHIẾN LƯỢC SONG SONG HÓA 6 STAGE TRÊN GPU CUDA", num, total)
    add_table(
        s, 0.55, 1.00, 12.23, 4.55,
        ["Stage", "Nhiệm vụ xử lý", "Chiến lược Song song trên GPU (V1)", "Kernel / Thư viện tiêu biểu"],
        [
            ["Stage 1", "RGB → Gray & Gaussian 5×5", "Data-parallel 2D: 1 thread / 1 pixel ảnh (block 16×16)", "kernel_rgb_to_gray, kernel_gaussian_blur"],
            ["Stage 2", "FAST-9, 3×3 NMS & Top-2000", "2D Grid tính góc + Atomic compaction + CUB RadixSort tất định", "kernel_fast_response, nms_compact, CUB"],
            ["Stage 3", "Tính góc & Mô tả ORB 256-bit", "1 Block (256 threads) xử lý 1 keypoint để tính bit pattern song song", "kernel_orb_descriptors<<<nKp, 256>>>"],
            ["Stage 4", "So khớp Hamming + Lowe 0.75", "1 thread / 1 descriptor A duyệt toàn bộ B dùng lệnh phần cứng __popc()", "kernel_stage4_matching"],
            ["Stage 5", "RANSAC 2000 vòng & Refit FP64", "2000 blocks đếm inlier; hạn chế: GenSamples & Refit chạy <<<1,1>>>", "kernel_ransac_hypotheses_and_inliers"],
            ["Stage 6", "Inverse Bilinear Warp & Blend", "Data-parallel 2D trên toàn bộ kích thước Canvas đầu ra", "kernel_stage6_warp_blend<<<grid, 16x16>>>"],
        ],
        col_widths=[1.1, 2.65, 5.15, 3.33], font_size=12,
    )
    add_card(
        s, 0.55, 5.73, 12.23, 1.24,
        "Tại sao dùng CUB RadixSort với khóa 64-bit ở Stage 2?",
        ["• Nếu chỉ sort theo score, các keypoint bằng điểm sẽ đổi thứ tự không xác định trên GPU → dùng khóa ghép (score, -y, -x) giúp Top-2000 khớp 100% V0."],
        fill=C_ORANGE_LT, border=RGBColor(253, 186, 116), title_color=C_ORANGE, font_size=12.5,
    )


def slide_workspace(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "3. QUẢN LÝ BỘ NHỚ: CUDAWORKSPACE RAII & ZERO-MALLOC TRONG VÒNG ĐO", num, total)
    add_picture_fit(s, ASSETS / "diag_cuda_workspace.png", 0.55, 0.94, 12.23, 6.04)


def slide_v1_bottleneck(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "3. ĐÁNH GIÁ V0 → V1 & PHÁT HIỆN NÚT THẮT STAGE 5 (38.09%)", num, total)
    add_picture_fit(s, FIGS / "2_stage_breakdown_v0_vs_best.png", 0.55, 1.08, 7.55, 4.30)
    add_card(
        s, 8.28, 1.00, 4.50, 5.96,
        "Profiling V1 (T4, nsys + CUDA events)",
        [
            ("• Tỷ trọng Stage trên V1 kernel_total:", "Stage 5 chiếm 49.58% (1080p) và 26.60% (4K), trung bình Med+Large = 38.09% (#1)."),
            ("• Kernel gây nghẽn chính (nsys):", "kernel_ransac_refit_and_finalize<<<1,1>>> chiếm 57.8% GPU time ở 1080p (chỉ 1/2560 CUDA core chạy!)."),
            ("• Gánh nặng FP64 trên T4:", "Nhân tốc độ FP64 trên Tesla T4 chỉ bằng 1/32 FP32; 1 thread tự cộng ma trận 8×9 lặp 3 lần."),
            ("• Giao thức đồng bộ thô:", "2000 blocks đếm inlier dùng shared memory + __syncthreads() gây lãng phí đồng bộ."),
            ("→ Quyết định V2:", "Tập trung song song hóa triệt để Stage 5!"),
        ],
        fill=C_RED_LT, border=RGBColor(252, 165, 165), title_color=C_RED, font_size=12.5,
    )
    add_card(
        s, 0.55, 5.73, 7.55, 1.24,
        "Bước nhảy V0 → V1 (Trung bình 5 bộ ảnh):",
        ["• Small: 217.4 ms → 8.06 ms (27.0x)   |   Medium: 381.0 ms → 13.70 ms (27.8x)   |   4K Large: 1268.3 ms → 37.49 ms (33.8x)"],
        fill=C_LIGHT, border=C_BLUE, title_color=C_BLUE, font_size=12,
    )


def slide_v2_design(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "4. TỐI ƯU V2 (STAGE 5): WARP-PER-HYPOTHESIS & BLOCK REFIT 256-THREAD", num, total)
    add_picture_fit(s, ASSETS / "diag_v2_warp_ransac.png", 0.55, 0.94, 12.23, 6.04)


def slide_v2_result(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "4. KẾT QUẢ V2 (2.0X–2.8X) & PROFILING NSYS CHỈ RA STAGE 1 Ở 4K", num, total)
    add_picture_fit(s, FIGS / "4_speedup_vs_parent.png", 0.55, 1.00, 7.70, 4.15)
    add_table(
        s, 0.55, 5.36, 7.70, 1.60,
        ["Tỷ trọng Kernel V2 (5 cases)", "Small", "Med 1080p", "Large 4K", "TB Med+4K"],
        [
            ["S1 Gray + Gaussian Blur", "8.6%", "14.6%", "28.7%", "24.35% (#1)"],
            ["S2 FAST + NMS + Top-K", "12.8%", "17.2%", "27.0%", "24.01% (#2)"],
            ["S5 RANSAC (sau khi tối ưu)", "39.8%", "31.2%", "15.4%", "20.28% (#3)"],
        ],
        col_widths=[2.7, 1.15, 1.25, 1.25, 1.35], font_size=11,
    )
    add_card(
        s, 8.42, 1.00, 4.36, 5.96,
        "Phân tích Bước chuyển V2 → V3",
        [
            ("• Thành quả V2 (Stage 5):", "Small 2.04x | Medium 2.76x | Large 1.97x. E2E đạt 32.6x–34.7x so với CPU."),
            ("• Xác định Target cho V3 (nsys):", "Ở 4K, kernel_gaussian_blur đứng #1 toàn pipeline (22.0% GPU time, 889.9 µs/call)."),
            ("• Bằng chứng Nsight Compute (ncu):", "Blur V2 bị nghẽn hàng đợi tải/lưu (LG Throttle = 15.75 cyc/inst) do mỗi pixel đọc lặp 25 lần từ Global Memory."),
            ("→ Giả thuyết cho V3:", "Dùng Shared-Memory Tiling để nạp mỗi pixel 1 lần, cắt giảm Global Loads!"),
        ],
        fill=C_BLUE_LT, border=RGBColor(147, 197, 253), title_color=C_BLUE, font_size=12.5,
    )


def slide_v3_design(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "5. TỐI ƯU V3 (STAGE 1): SHARED-MEMORY TILING 20×20 CHO GAUSSIAN 5×5", num, total)
    add_table(
        s, 0.55, 1.02, 7.65, 4.45,
        ["Thành phần Kiến trúc", "V2 (kernel_gaussian_blur)", "V3 (kernel_gaussian_blur_v3)"],
        [
            ["Grid / Block", "ceil(W/16) × ceil(H/16), block 16×16", "Giữ nguyên (256 threads / block)"],
            ["Đọc Global / pixel", "25 lần đọc từ Global (clamp từng điểm)", "400 / 256 = 1.5625 lần/pixel (giảm ~16×)"],
            ["Shared Memory / block", "0 bytes", "__shared__ float s_tile[20][20] = 1.6 KB"],
            ["Cơ chế nạp Tile", "Đọc trực tiếp khi tích chập", "2 vòng nạp (256 + 144 thread), chia idx/20"],
            ["Đồng bộ trong Block", "Không cần (__syncthreads = 0)", "Đúng 1 __syncthreads() sau khi nạp tile"],
            ["Tính toàn vẹn dữ liệu", "Clamp biên + hệ số __constant__", "Giữ 100% thứ tự cộng ky→kx (bit-exact)"],
        ],
        col_widths=[2.1, 2.75, 2.8], font_size=12,
    )
    add_card(
        s, 8.40, 1.02, 4.38, 4.45,
        "Kỷ luật Thực nghiệm (Cô lập Biến)",
        [
            ("• Chỉ 1 thay đổi duy nhất:", "V3 giữ nguyên Stage 2–6 của V2 và chỉ bật cờ use_v3_tiling ở Stage 1."),
            ("• Không trộn tối ưu khác:", "Cố ý chưa làm Separable 1D blur hay CUDA Streams để quy kết chính xác hiệu quả của Shared Memory Tiling."),
            ("• Occupancy trên Tesla T4:", "1.6 KB shared/block không giới hạn số block chạy đồng thời (T4 có 64 KB SM; đạt 94.7% occupancy)."),
        ],
        fill=C_PURPLE_LT, border=RGBColor(196, 181, 253), title_color=C_PURPLE, font_size=12.5,
    )
    add_card(
        s, 0.55, 5.70, 12.23, 1.26,
        "Kỳ vọng lý thuyết trước khi đo:",
        ["• Nếu kernel bị nghẽn băng thông Global/DRAM → giảm 16× lượt đọc từ Global vào Shared Memory (~30 cycles) sẽ rút ngắn rõ rệt thời gian Stage 1."],
        fill=C_LIGHT, border=C_BLUE, title_color=C_INK, font_size=12.5,
    )


def slide_v3_ncu(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "5. KẾT QUẢ V3 & GIẢI MÃ PHẦN CỨNG BẰNG NSIGHT COMPUTE (NCU)", num, total)
    add_picture_fit(s, ASSETS / "diag_v3_shared_tiling.png", 0.50, 0.94, 12.33, 6.04)


def slide_overall_speedup(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. TỔNG HỢP HIỆU NĂNG V0 → V3 TRÊN TESLA T4 (5 BỘ ẢNH)", num, total)
    add_picture_fit(s, FIGS / "1_speedup_vs_v0.png", 0.55, 1.02, 6.20, 4.25)
    add_table(
        s, 6.95, 1.02, 5.83, 4.25,
        ["Size", "Ver", "E2E (ms)", "Kernel (ms)", "vs V0 (E2E)"],
        [
            ["Small (720p)", "V0", "217.415", "217.406", "1.00x"],
            ["Small (720p)", "V1", "8.062", "4.692", "26.97x"],
            ["Small (720p)", "V2", "6.665", "3.210", "32.62x"],
            ["Small (720p)", "V3", "6.587", "3.219", "33.01x"],
            ["Med (1080p)", "V0", "381.025", "381.012", "1.00x"],
            ["Med (1080p)", "V3", "11.120", "4.016", "34.27x"],
            ["Large (4K)", "V0", "1268.295", "1265.942", "1.00x"],
            ["Large (4K)", "V1", "37.489", "9.400", "33.83x"],
            ["Large (4K)", "V2", "36.581", "8.141", "34.67x"],
            ["Large (4K)", "V3", "35.973", "7.857", "35.26x"],
        ],
        col_widths=[1.3, 0.72, 1.25, 1.28, 1.28], font_size=11,
    )
    add_card(
        s, 0.55, 5.48, 12.23, 1.50,
        "Nhận xét Cốt lõi về Tăng tốc (Tesla T4, session v3p3-20261201T073733Z):",
        [
            ("• Thời gian Kernel 4K giảm 161.13×:", "1265.942 ms (CPU V0) → 7.857 ms (GPU V3). Scene chính site2_outdoor 4K đạt 36.25× E2E."),
            ("• Tại sao E2E dừng ở ~35.26× dù Kernel nhanh 161×?", "Do chi phí truyền dữ liệu PCIe (H2D + D2H = 27.86 ms ở 4K) chi phối hoàn toàn thời gian tổng!"),
        ],
        fill=C_GREEN_LT, border=RGBColor(134, 239, 172), title_color=C_GREEN, font_size=12.5,
    )


def slide_pcie_amdahl(prs, num, total, compact=False):
    s = blank_slide(prs)
    title_txt = (
        "6. ĐỊNH LUẬT AMDAHL Ở 4K: TRUYỀN TẢI PCIE CHIẾM 77.5% END-TO-END"
        if not compact
        else "6. TỔNG HỢP SPEEDUP (35.3×) & NÚT THẮT PCIE Ở 4K (77.5%)"
    )
    add_header(s, title_txt, num, total)
    if not compact:
        add_picture_fit(s, FIGS / "3_transfer_breakdown.png", 0.55, 0.94, 12.23, 3.00)
        add_picture_fit(s, ASSETS / "diag_amdahl_4k.png", 0.55, 4.03, 12.23, 2.95)
    else:
        add_picture_fit(s, FIGS / "1_speedup_vs_v0.png", 0.55, 0.98, 5.85, 3.65)
        add_picture_fit(s, FIGS / "3_transfer_breakdown.png", 6.60, 0.98, 6.18, 3.65)
        add_card(
            s, 0.55, 4.80, 6.0, 2.16,
            "Tổng hợp Speedup (Trung bình 5 bộ ảnh)",
            [
                ("• Small (720p):", "217.4 → 6.59 ms (33.01× E2E | 67.5× Kernel)."),
                ("• Medium (1080p):", "381.0 → 11.12 ms (34.27× E2E | 94.9× Kernel)."),
                ("• Large (4K):", "1268.3 → 35.97 ms (35.26× E2E | 161.1× Kernel)."),
            ],
            fill=C_GREEN_LT, border=RGBColor(134, 239, 172), title_color=C_GREEN, font_size=12.5,
        )
        add_card(
            s, 6.75, 4.80, 6.03, 2.16,
            "Định luật Amdahl ở 4K (V3 = 35.97 ms)",
            [
                ("• H2D + D2H = 27.86 ms (77.5%):", "GPU tính chỉ mất 7.86 ms (21.8%)."),
                ("• Trần tối ưu hóa kernel:", "Nếu 6 kernel về 0 ms → Speedup E2E tối đa 1.28×."),
                ("• Hướng giải quyết V4+:", "Pinned Memory + CUDA Streams chồng lấp copy/compute."),
            ],
            fill=C_RED_LT, border=RGBColor(252, 165, 165), title_color=C_RED, font_size=12.5,
        )


def slide_correctness_visual(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. KIỂM CHỨNG TÍNH ĐÚNG ĐẮN CPU ≡ GPU & VISUAL AUDIT", num, total)
    add_picture_fit(s, AUDIT / "contact_sheet.jpg", 0.55, 0.98, 6.75, 4.85)
    add_picture_fit(s, AUDIT / "crops/synthetic-large_overlap.jpg", 7.48, 0.98, 2.55, 2.35)
    add_picture_fit(s, AUDIT / "crops/site3_custom-large_overlap.jpg", 10.20, 0.98, 2.55, 2.35)

    add_card(s, 7.48, 3.43, 2.55, 0.78, "synthetic/large (Chuẩn)", ["Lệch dư 0.17 px | |A-B| đen tuyệt đối"], fill=C_GREEN_LT, border=RGBColor(134, 239, 172), title_color=C_GREEN, font_size=10.5)
    add_card(s, 10.20, 3.43, 2.55, 0.78, "site3_custom/large (Edge)", ["LOW_CONFIDENCE: 8/15 inliers < 12"], fill=C_ORANGE_LT, border=RGBColor(253, 186, 116), title_color=C_ORANGE, font_size=10.5)

    add_card(
        s, 7.48, 4.36, 5.27, 2.60,
        "Chỉ số Kiểm chứng V1, V2, V3 vs V0",
        [
            ("• Correctness 15/15 PASS:", "Trạng thái, số keypoints/inliers khớp 100% V0."),
            ("• Hình học & Pixel:", "grid RMSE = 0.000000 px | SSIM ≥ 0.999959 | IoU = 1.000."),
            ("• Synthetic Ground Truth:", "GT RMSE 0.496 / 0.319 / 0.238 px (≤ 0.1% đường chéo)."),
            ("• An toàn bộ nhớ:", "Compute Sanitizer 7/7 PASS (0 errors, 0 bytes leaked)."),
        ],
        fill=C_BLUE_LT, border=RGBColor(147, 197, 253), title_color=C_BLUE, font_size=12,
    )
    add_card(
        s, 0.55, 6.00, 6.75, 0.96,
        "Contact Sheet 15 cấu hình (3 ảnh synthetic homography chuẩn; 12 ảnh thật kích hoạt translation_fallback theo bộ lọc hình học bảo thủ của V0, tái lập đồng nhất trên V1–V3)",
        [], fill=C_LIGHT, border=C_BORDER, title_color=C_MUTED, font_size=11,
    )


def slide_demo_repro(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. DEMO THỰC THI & QUY TRÌNH TÁI LẬP TRÊN GOOGLE COLAB", num, total)
    add_picture_fit(s, ASSETS / "cli_demo_card.png", 0.55, 0.98, 8.20, 5.95)
    add_card(
        s, 8.95, 1.02, 3.83, 5.90,
        "Quy trình Demo Thực tế",
        [
            ("1. Build sạch (0 warnings):", "nvcc -O3 -arch=sm_75 -std=c++17."),
            ("2. Unit Test & Sanitizer:", "make test & ./test_cuda (Test 1–13) + 7/7 memcheck/racecheck/synccheck."),
            ("3. Benchmark 60 cấu hình:", "benchmark_final.py chạy đơn phiên để tránh nhiễu chuyển môi trường."),
            ("4. Kiểm định & Notebook:", "validate_cpu_gpu.py + Group19_Final.ipynb xuất biểu đồ và ảnh trực quan."),
        ],
        fill=C_LIGHT, border=C_BLUE, title_color=C_BLUE, font_size=12.5,
    )


def slide_conclusion(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "7. KẾT LUẬN & HƯỚNG PHÁT TRIỂN TIẾP THEO", num, total)
    add_card(
        s, 0.55, 1.12, 6.0, 5.70,
        "Bài học Cốt lõi về Lập trình Song song",
        [
            ("1. Profiling dẫn dắt tối ưu:", "Đừng đoán mò bottlenecks — V2 tăng tốc Stage 5 2.76× nhờ nsys chỉ ra kernel <<<1,1>>>."),
            ("2. Quản lý bộ nhớ quyết định độ sạch:", "CudaWorkspace RAII loại bỏ nhiễu cudaMalloc và đạt 0 bytes leaked."),
            ("3. Hiểu vi kiến trúc GPU (ncu):", "Shared memory không mặc định thắng L1/TEX cache nếu dính bank conflict & chi phí chia chỉ số."),
            ("4. Định luật Amdahl luôn đúng:", "Ở 4K, PCIe H2D+D2H chiếm 77.5% → trần speedup compute là 1.28×."),
        ],
        fill=C_BLUE_LT, border=RGBColor(147, 197, 253), title_color=C_BLUE, font_size=14,
    )
    add_card(
        s, 6.78, 1.12, 6.0, 5.70,
        "Hướng Phát triển Tiếp theo (V4+)",
        [
            ("1. Phá vỡ nút thắt PCIe (Ưu tiên #1):", "Dùng Pinned Host Memory (cudaMallocHost) + CUDA Streams để chồng lấp copy H2D/D2H với tính toán."),
            ("2. Sửa triệt để Shared Tiling (Stage 1):", "Thêm padding s_tile[20][21] hoặc block 32×8 để xóa 2-way bank conflict, kết hợp Separable 1D Gaussian."),
            ("3. Nâng cấp thuật toán Stage 5:", "Mở rộng ngưỡng area_scale cho ảnh thật góc rộng để giảm phụ thuộc vào translation_fallback."),
        ],
        fill=C_GREEN_LT, border=RGBColor(134, 239, 172), title_color=C_GREEN, font_size=14,
    )


def slide_thank_you(prs):
    s = blank_slide(prs)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_NAVY
    bg.line.fill.background()

    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_GREEN
    bar.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.55), Inches(2.25), Inches(12.23), Inches(3.0))
    tf = tb.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Thank You"
    r.font.name = FONT_MAIN
    r.font.size = Pt(72)
    r.font.bold = True
    r.font.color.rgb = C_WHITE


def build_deck_25m():
    prs = new_pres()
    T = 17
    slide_title(prs)                         # S1
    slide_problem(prs, 2, T)                 # S2
    slide_architecture(prs, 3, T)            # S3
    slide_scope_matrix(prs, 4, T)            # S4
    slide_v1_mapping(prs, 5, T)              # S5
    slide_workspace(prs, 6, T)               # S6
    slide_v1_bottleneck(prs, 7, T)           # S7
    slide_v2_design(prs, 8, T)               # S8
    slide_v2_result(prs, 9, T)               # S9
    slide_v3_design(prs, 10, T)              # S10
    slide_v3_ncu(prs, 11, T)                 # S11
    slide_overall_speedup(prs, 12, T)        # S12
    slide_pcie_amdahl(prs, 13, T, compact=False) # S13
    slide_correctness_visual(prs, 14, T)     # S14
    slide_demo_repro(prs, 15, T)             # S15
    slide_conclusion(prs, 16, T)             # S16
    slide_thank_you(prs)                     # S17
    out = PRES_DIR / "Group19_Presentation_25m.pptx"
    prs.save(out)
    return out


def build_deck_10m():
    prs = new_pres()
    T = 10
    slide_title(prs)                         # S1
    slide_architecture(prs, 2, T)            # S2
    slide_workspace(prs, 3, T)               # S3
    slide_v1_bottleneck(prs, 4, T)           # S4
    slide_v2_design(prs, 5, T)               # S5
    slide_v3_ncu(prs, 6, T)                  # S6
    slide_pcie_amdahl(prs, 7, T, compact=True) # S7
    slide_correctness_visual(prs, 8, T)      # S8
    slide_conclusion(prs, 9, T)              # S9
    slide_thank_you(prs)                     # S10
    out = PRES_DIR / "Group19_QA_10m.pptx"
    prs.save(out)
    return out


if __name__ == "__main__":
    p1 = build_deck_25m()
    p2 = build_deck_10m()
    print("Built:", p1, "| slides:", len(Presentation(p1).slides))
    print("Built:", p2, "| slides:", len(Presentation(p2).slides))
