"""Build 16:9 PowerPoint decks for Group 19 in a clean, basic academic style."""
from pathlib import Path
import json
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
MEANS = json.loads((ROOT / 'evidence/optimizations/v3p3-20261201T073733Z/aggregate.json').read_text(encoding='utf8'))['by_size_mean_over_cases']

def stage_share(version, size, key):
    row = MEANS[size][version]
    return 100.0 * row[key + '_avg_mean'] / row['kernel_total_avg_mean']

def combined_share(version, key):
    return 100.0 * sum(MEANS[s][version][key + '_avg_mean'] for s in ('medium','large')) / sum(MEANS[s][version]['kernel_total_avg_mean'] for s in ('medium','large'))

# Minimalist Classic Academic Palette
C_NAVY = RGBColor(30, 58, 95)       # #1E3A5F Primary dark navy accent
C_INK = RGBColor(17, 24, 39)        # #111827 Charcoal black text
C_MUTED = RGBColor(75, 85, 99)      # #4B5563 Slate gray text
C_TINT = RGBColor(248, 250, 252)    # #F8FAFC Subtle table zebra / light box
C_BORDER = RGBColor(203, 213, 225)  # #CBD5E1 Thin hairline border
C_RED = RGBColor(153, 27, 27)       # #991B1B Muted brick red for bottleneck data only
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
    # Subtle thin navy top rule
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    # Single compact UPPERCASE Header
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(12.23), Inches(0.50))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_upper.upper()
    r.font.name = FONT_MAIN
    r.font.size = Pt(19.5)
    r.font.bold = True
    r.font.color.rgb = C_NAVY

    # Clean hairline divider
    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.78), Inches(12.23), Inches(0.015))
    div.fill.solid()
    div.fill.fore_color.rgb = C_BORDER
    div.line.fill.background()

    # Minimal footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.14), Inches(10.0), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = "CSC14120 — Nhóm 19 | Benchmark: v3p3-20261201T073733Z (Tesla T4); không trộn phiên notebook 02/12"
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
    pr.font.size = Pt(10)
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


def add_panel(slide, left, top, width, height, title, bullets, fill=C_WHITE, border=C_BORDER, title_color=C_NAVY, font_size=13.0, left_accent=False):
    # Flat clean rectangle instead of pastel rounded pills
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = border
    box.line.width = Pt(1.0)

    if left_accent:
        acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.05), Inches(height))
        acc.fill.solid()
        acc.fill.fore_color.rgb = title_color
        acc.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.11), Inches(width - 0.30), Inches(height - 0.20))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(5)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(font_size + 1.5)
    r0.font.bold = True
    r0.font.color.rgb = title_color

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4)
        if isinstance(b, tuple):
            lead, rest = b
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_INK
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = C_MUTED
        else:
            r = p.add_run()
            r.text = b
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = C_INK


def add_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=11.5):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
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
        bg = C_WHITE if i % 2 == 0 else C_TINT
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
            is_emph = (j == 0 or "35.26x" in val or "2.76x" in val or "38.09%" in val or "24.35%" in val)
            r.font.bold = is_emph
            if "38.09%" in val:
                r.font.color.rgb = C_RED
            elif "35.26x" in val or "24.35%" in val:
                r.font.color.rgb = C_NAVY
            else:
                r.font.color.rgb = C_INK


# ==============================================================================
# SLIDES
# ==============================================================================

def slide_title(prs):
    s = blank_slide(prs)
    # Crisp academic white layout with top & bottom navy rules
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    # Course label
    cb = s.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(11.7), Inches(0.40))
    cp = cb.text_frame.paragraphs[0]
    cr = cp.add_run()
    cr.text = "CSC14120 — LẬP TRÌNH SONG SONG (TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN, ĐHQG-HCM)"
    cr.font.name = FONT_MAIN
    cr.font.size = Pt(13)
    cr.font.bold = True
    cr.font.color.rgb = C_NAVY

    # Main Title
    tb = s.shapes.add_textbox(Inches(0.8), Inches(1.30), Inches(11.7), Inches(1.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.space_after = Pt(8)
    r = p.add_run()
    r.text = "Ghép ảnh Panorama trên CPU và GPU CUDA"
    r.font.name = FONT_MAIN
    r.font.size = Pt(38)
    r.font.bold = True
    r.font.color.rgb = C_INK

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = "Kiến trúc pipeline 6 giai đoạn, quản lý bộ nhớ RAII và tối ưu hóa dựa trên profiling (V0 → V3)"
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(18)
    r2.font.color.rgb = C_MUTED

    # Horizontal divider
    div = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.98), Inches(11.73), Inches(0.02))
    div.fill.solid()
    div.fill.fore_color.rgb = C_NAVY
    div.line.fill.background()

    # Group 19 table instead of colorful floating cards
    gl = s.shapes.add_textbox(Inches(0.8), Inches(3.22), Inches(11.7), Inches(0.40))
    gp = gl.text_frame.paragraphs[0]
    gr = gp.add_run()
    gr.text = "NHÓM 19"
    gr.font.name = FONT_MAIN
    gr.font.size = Pt(15)
    gr.font.bold = True
    gr.font.color.rgb = C_NAVY

    add_table(
        s, 0.8, 3.68, 11.73, 2.25,
        ["Họ và tên", "MSSV", "Nhiệm vụ phụ trách"],
        [
            ["Phạm Minh Thông", "23120364", "Stage 1, Stage 5, thiết kế CudaWorkspace, tối ưu V2 & V3, tích hợp hệ thống"],
            ["Nguyễn Lê Tấn Tiến", "23120369", "Stage 2, Stage 3, tiền xử lý bộ dữ liệu, kiểm thử CUDA và phân tích Nsight Compute"],
            ["Đào Quốc Tuấn", "23120392", "Stage 4, Stage 6, hệ thống benchmark V0..V3, Compute Sanitizer và Nsight Systems"],
        ],
        col_widths=[2.6, 1.5, 7.63], font_size=13,
    )

    # Plain summary line at bottom
    sb = s.shapes.add_textbox(Inches(0.8), Inches(6.35), Inches(11.73), Inches(0.45))
    sp = sb.text_frame.paragraphs[0]
    sr = sp.add_run()
    sr.text = "Môi trường thực nghiệm: NVIDIA Tesla T4 (16 GB)  |  CUDA 13.0 (sm_75)  |  60 cấu hình (4 phiên bản × 5 bộ ảnh × 3 kích thước)"
    sr.font.name = FONT_MAIN
    sr.font.size = Pt(12.5)
    sr.font.color.rgb = C_MUTED


def slide_problem(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "1. BÀI TOÁN GHÉP ẢNH PANORAMA VÀ ĐỘNG LỰC SONG SONG HÓA", num, total)
    add_picture_fit(s, ASSETS / "problem_stitch_visual.png", 0.55, 0.96, 12.23, 4.30)

    panels = [
        ("Tại sao CPU tuần tự chậm?", ["• Mỗi khung ảnh 4K gồm 8.294.400 điểm ảnh.", "• Phiên bản CPU tuần tự (V0) mất ~1.27 giây cho một cặp ảnh 4K.", "• Thời gian xử lý lớn khi tăng độ phân giải."], C_RED),
        ("Tính song song tự nhiên của bài toán", ["• Các điểm ảnh độc lập ở Stage 1, 2, 6 (song song dữ liệu).", "• 2.000 đặc trưng và cặp khớp xử lý độc lập ở Stage 3, 4.", "• 2.000 giả thuyết RANSAC đánh giá độc lập ở Stage 5."], C_NAVY),
        ("Mục tiêu đồ án (V0 → V3)", ["• Giữ nguyên 100% logic thuật toán giữa CPU và GPU.", "• Song song hóa bằng CUDA và đo trên Tesla T4.", "• Kết quả GPU phải khớp đầu ra CPU (sai số lưới 0.000 px)."], C_NAVY),
    ]
    for i, (t, b, tc) in enumerate(panels):
        add_panel(s, 0.55 + i * 4.15, 5.42, 3.93, 1.56, t, b, fill=C_TINT, border=C_BORDER, title_color=tc, font_size=11.5, left_accent=True)


def slide_architecture(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "2. KIẾN TRÚC PIPELINE 6 GIAI ĐOẠN VÀ LUỒNG DỮ LIỆU HOST ↔ DEVICE", num, total)
    add_picture_fit(s, ASSETS / "arch_6stage_pipeline.png", 0.50, 0.94, 12.33, 5.30)
    add_panel(
        s, 0.55, 6.32, 12.23, 0.65,
        "Luồng thực thi trên VRAM:  Stage 1–3 xử lý độc lập ảnh A và ảnh B  →  Stage 4–5 đối chiếu và tìm ma trận biến đổi 3×3  →  Stage 6 warp toàn bộ canvas",
        [], fill=C_TINT, border=C_BORDER, title_color=C_INK, font_size=11.5, left_accent=True,
    )


def slide_scope_matrix(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "2. PHÂN CÔNG KỸ THUẬT VÀ MA TRẬN THỰC NGHIỆM", num, total)
    add_table(
        s, 0.55, 1.04, 7.35, 3.85,
        ["Phiên bản", "Cơ sở và kỹ thuật tối ưu", "Phụ trách thực hiện"],
        [
            ["V0 (Tuần tự)", "C++17 đơn luồng trên CPU (làm chuẩn đối chiếu đúng đắn)", "Thông (S1/S5), Tiến (S2/S3), Tuấn (S4/S6)"],
            ["V1 (CUDA cơ bản)", "Đưa cả 6 stage lên GPU và thiết kế CudaWorkspace RAII", "Thông (tích hợp, S1/S5), Tiến (S2/S3), Tuấn (S4/S6)"],
            ["V2 (Tối ưu Stage 5)", "Warp-per-hypothesis (__shfl_down_sync) và refit 256 thread", "Phạm Minh Thông (tối ưu), Tuấn và Tiến (đo/kiểm chứng)"],
            ["V3 (Tối ưu Stage 1)", "Gaussian 5×5 shared-memory tiling (tile 20×20) + V2 Stage 5", "Phạm Minh Thông (kernel), Tiến (ncu), Tuấn (benchmark)"],
        ],
        col_widths=[1.55, 3.35, 2.45], font_size=11.5,
    )
    add_panel(
        s, 8.15, 1.04, 4.63, 3.85,
        "Bộ dữ liệu và quy tắc đo chuẩn",
        [
            ("• Ba độ phân giải 16:9:", "Small 1280×720, Medium 1920×1080, Large 3840×2160."),
            ("• Năm cảnh thử nghiệm:", "site2_outdoor (chính), site1_indoor, site3_custom, challenging và synthetic (có nghiệm chuẩn)."),
            ("• Tổng ma trận đánh giá:", "4 phiên bản × 5 bộ ảnh × 3 kích thước = 60 cấu hình."),
            ("• Điều kiện đo công bằng:", "1 lần warm-up + 5 lần chạy tính giờ; đọc/ghi đĩa ngoài E2E."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=11.5, left_accent=True,
    )
    add_panel(
        s, 0.55, 5.10, 12.23, 1.86,
        "Nguyên tắc thực nghiệm: kiểm chứng đúng đắn trước khi so sánh tốc độ",
        [
            ("• Đối chiếu CPU V0 trên 15 cấu hình:", "Các bản GPU V1, V2, V3 phải đạt sai số lưới ≤ 1.0 px, chỉ số tương đồng cấu trúc SSIM ≥ 0.98 và độ phủ khung hình IoU ≥ 0.99."),
            ("• Kiểm soát độ ổn định và bộ nhớ:", "Tự động đo lại 10 lần nếu độ biến thiên CV > 10%; kiểm tra không có lỗi truy cập bộ nhớ hay xung đột đồng bộ bằng Compute Sanitizer."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=12.5, left_accent=True,
    )


def slide_v1_mapping(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "3. PHIÊN BẢN V1: CHIẾN LƯỢC SONG SONG HÓA 6 GIAI ĐOẠN TRÊN CUDA", num, total)
    add_table(
        s, 0.55, 1.02, 12.23, 4.55,
        ["Giai đoạn", "Nhiệm vụ xử lý", "Cách ánh xạ song song trên GPU (V1)", "Kernel / công cụ chính"],
        [
            ["Stage 1", "Chuyển xám và làm mờ Gaussian 5×5", "Song song dữ liệu 2D: 1 thread xử lý 1 pixel (block 16×16)", "kernel_rgb_to_gray, kernel_gaussian_blur"],
            ["Stage 2", "Góc FAST-9, 3×3 NMS và chọn Top-2000", "Lưới 2D + nén bằng atomic + sắp xếp tất định CUB RadixSort", "kernel_fast_response, nms_compact, CUB"],
            ["Stage 3", "Tính hướng và bộ mô tả ORB 256-bit", "1 thread / 1 keypoint (block 128 threads), đọc pattern từ __constant__", "kernel_orb_descriptors<<<grid, 128>>>"],
            ["Stage 4", "So khớp Hamming và kiểm tra Lowe 0.75", "1 thread / descriptor A duyệt mảng B dùng lệnh __popc()", "kernel_stage4_matching"],
            ["Stage 5", "RANSAC 2000 vòng và tinh chỉnh FP64", "2000 blocks đếm inlier; bước sinh mẫu và refit vẫn chạy <<<1,1>>>", "kernel_ransac_hypotheses_and_inliers"],
            ["Stage 6", "Warp phối cảnh ngược và hòa trộn biên", "Song song dữ liệu 2D trên toàn bộ lưới pixel của canvas", "kernel_stage6_warp_blend<<<grid, 16x16>>>"],
        ],
        col_widths=[1.1, 2.75, 5.05, 3.33], font_size=11.5,
    )
    add_panel(
        s, 0.55, 5.75, 12.23, 1.22,
        "Tại sao cần khóa sắp xếp 64-bit trong CUB RadixSort ở Stage 2?",
        ["• Nếu chỉ sắp xếp theo điểm số, các keypoint đồng điểm có thể đảo thứ tự trên GPU. Ghép thêm tọa độ (-y, -x) vào khóa 64-bit giúp Top-2000 khớp tuyệt đối với CPU V0."],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=12, left_accent=True,
    )


def slide_workspace(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "3. QUẢN LÝ BỘ NHỚ: CUDAWORKSPACE RAII VÀ ZERO-MALLOC TRONG VÒNG ĐO", num, total)
    add_picture_fit(s, ASSETS / "diag_cuda_workspace.png", 0.55, 0.96, 12.23, 6.02)


def slide_v1_bottleneck(prs, num, total):
    s = blank_slide(prs)
    add_header(s, f"3. ĐÁNH GIÁ V0 → V1: STAGE 5 ({combined_share('V1', 'stage5_ransac'):.2f}% GỘP MED+4K)", num, total)
    add_picture_fit(s, ASSETS / "fig_v0_vs_v1_breakdown.png", 0.55, 1.04, 7.55, 4.55)
    add_panel(
        s, 8.28, 1.02, 4.50, 5.95,
        "Phân tích hiệu năng V1 (Nsight Systems)",
        [
            ("• Tỷ trọng thời gian Stage 5:", f"Chiếm {stage_share('V1','medium','stage5_ransac'):.2f}% ở 1080p và {stage_share('V1','large','stage5_ransac'):.2f}% ở 4K; gộp theo thời gian kernel: {combined_share('V1','stage5_ransac'):.2f}%."),
            ("• Kernel gây nghẽn chính (nsys):", "kernel_ransac_refit_and_finalize<<<1,1>>> chiếm 57.8% thời gian GPU ở 1080p do chỉ 1/2560 nhân CUDA hoạt động."),
            ("• Giới hạn phần cứng FP64 trên T4:", "Năng lực tính FP64 của Tesla T4 chỉ bằng 1/32 FP32; 1 thread tích lũy ma trận 8×9 lặp 3 lần gây nghẽn nặng."),
            ("• Chi phí đồng bộ:", "2000 blocks đếm inlier phải dùng __syncthreads() liên tục trong vòng đếm."),
            ("→ Hướng tối ưu cho V2:", "Song song hóa toàn bộ bước đánh giá và refit Stage 5."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_RED, font_size=12, left_accent=True,
    )
    add_panel(
        s, 0.55, 5.75, 7.55, 1.22,
        "Kết quả tăng tốc End-to-End từ V0 lên V1 (trung bình 5 bộ ảnh):",
        ["• Small: 217.4 ms → 8.06 ms (27.0x)   |   Medium: 381.0 ms → 13.70 ms (27.8x)   |   4K Large: 1268.3 ms → 37.49 ms (33.8x)"],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=11.5, left_accent=True,
    )


def slide_v2_design(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "4. TỐI ƯU V2 (STAGE 5): SONG SONG MỨC WARP VÀ REFIT 256 THREAD", num, total)
    add_picture_fit(s, ASSETS / "diag_v2_warp_ransac.png", 0.55, 0.96, 12.23, 6.02)


def slide_v2_result(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "4. KẾT QUẢ V2 VÀ PROFILING XÁC ĐỊNH MỤC TIÊU V3 Ở 4K", num, total)
    add_picture_fit(s, FIGS / "4_speedup_vs_parent.png", 0.55, 1.02, 7.70, 4.15)
    add_table(
        s, 0.55, 5.38, 7.70, 1.58,
        ["Tỷ trọng kernel V2 (5 bộ ảnh)", "Small", "Med 1080p", "Large 4K", "Gộp Med+4K"],
        [
            ["Stage 1 (Xám + Gaussian blur)", *[f"{stage_share('V2', s, 'stage1_preprocess'):.1f}%" for s in ('small','medium','large')], f"{combined_share('V2','stage1_preprocess'):.2f}%"],
            ["Stage 2 (FAST + NMS + Top-K)", *[f"{stage_share('V2', s, 'stage2_fast_nms_topk'):.1f}%" for s in ('small','medium','large')], f"{combined_share('V2','stage2_fast_nms_topk'):.2f}%"],
            ["Stage 5 (RANSAC sau tối ưu)", *[f"{stage_share('V2', s, 'stage5_ransac'):.1f}%" for s in ('small','medium','large')], f"{combined_share('V2','stage5_ransac'):.2f}%"],
        ],
        col_widths=[2.75, 1.10, 1.25, 1.25, 1.35], font_size=11,
    )
    add_panel(
        s, 8.42, 1.02, 4.36, 5.95,
        "Phân tích bước chuyển V2 → V3",
        [
            ("• Mức tăng tốc Stage 5 của V2:", "Small 2.04x, Medium 2.76x, Large 1.97x. Tốc độ E2E đạt 32.6x–34.7x so với V0."),
            ("• Điểm nghẽn kế tiếp (nsys ở 4K):", "kernel_gaussian_blur vươn lên đứng #1 toàn pipeline (22.0% thời gian GPU)."),
            ("• Nguyên nhân phần cứng (ncu):", "Nghẽn hàng đợi tải dữ liệu (LG Throttle = 15.75 chu kỳ/lệnh) do mỗi pixel đọc lặp 25 lần từ Global Memory."),
            ("→ Giả thuyết cho V3:", "Áp dụng shared-memory tiling để giảm số lần đọc từ Global Memory."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=12, left_accent=True,
    )


def slide_v3_design(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "5. TỐI ƯU V3 (STAGE 1): SHARED-MEMORY TILING 20×20 CHO GAUSSIAN 5×5", num, total)
    add_table(
        s, 0.55, 1.04, 7.65, 4.45,
        ["Thành phần thiết kế", "V2 (kernel_gaussian_blur)", "V3 (kernel_gaussian_blur_v3)"],
        [
            ["Kích thước lưới và block", "ceil(W/16) × ceil(H/16), block 16×16", "Giữ nguyên (256 threads / block)"],
            ["Số lượt đọc Global / pixel", "25 lần đọc trực tiếp từ Global Memory", "400 / 256 = 1.5625 lần/pixel (giảm ~16×)"],
            ["Shared memory / block", "0 bytes", "__shared__ float s_tile[20][20] = 1.6 KB"],
            ["Cơ chế nạp dữ liệu", "Đọc trực tiếp khi tính tích chập", "2 vòng nạp (256 + 144 thread), chia idx/20"],
            ["Đồng bộ trong block", "Không dùng __syncthreads()", "Đúng 1 __syncthreads() sau khi nạp tile"],
            ["Tính toàn vẹn thuật toán", "Clamp biên + trọng số __constant__", "Giữ nguyên thứ tự cộng ky→kx (khớp bit)"],
        ],
        col_widths=[2.15, 2.70, 2.80], font_size=11.5,
    )
    add_panel(
        s, 8.40, 1.04, 4.38, 4.45,
        "Kỷ luật thực nghiệm (cô lập biến)",
        [
            ("• Chỉ thay đổi một kỹ thuật:", "V3 giữ nguyên Stage 2–6 của V2 và chỉ kích hoạt tile shared memory ở Stage 1."),
            ("• Tách biệt các tối ưu khác:", "Chưa gộp separable 1D blur hay CUDA streams để đo chính xác tác động riêng của tiling."),
            ("• Mức chiếm dụng trên Tesla T4:", "1.6 KB shared memory rất nhỏ so với 64 KB/SM của T4 nên đạt occupancy 94.7%."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=12, left_accent=True,
    )
    add_panel(
        s, 0.55, 5.72, 12.23, 1.25,
        "Kỳ vọng lý thuyết trước khi đo kiểm:",
        ["• Nếu kernel bị giới hạn bởi băng thông Global/DRAM, việc giảm 16× số lần đọc từ Global xuống thay bằng Shared Memory (~30 chu kỳ) sẽ rút ngắn rõ rệt Stage 1."],
        fill=C_TINT, border=C_BORDER, title_color=C_INK, font_size=12, left_accent=True,
    )


def slide_v3_ncu(prs, num, total, compact=False):
    s = blank_slide(prs)
    if compact:
        add_header(s, "5. TỐI ƯU V3 (STAGE 1): SHARED-MEMORY TILING 20×20 VÀ NSIGHT COMPUTE", num, total)
        add_panel(
            s, 0.55, 0.90, 12.23, 0.44,
            "Chuyển từ V2 sang V3:  Sau khi V2 tối ưu Stage 5, Stage 1 (Gaussian blur 5×5) là điểm nghẽn chính ở 4K (LG Throttle = 15.75) → V3 thử dùng shared-memory tiling 20×20",
            [], fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=10.5, left_accent=True,
        )
        add_picture_fit(s, ASSETS / "diag_v3_shared_tiling.png", 0.50, 1.40, 12.33, 5.62)
    else:
        add_header(s, "5. KẾT QUẢ V3 VÀ PHÂN TÍCH PHẦN CỨNG BẰNG NSIGHT COMPUTE", num, total)
        add_picture_fit(s, ASSETS / "diag_v3_shared_tiling.png", 0.50, 0.96, 12.33, 6.02)


def slide_overall_speedup(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. TỔNG HỢP HIỆU NĂNG V0 → V3 TRÊN TESLA T4 (TRUNG BÌNH 5 BỘ ẢNH)", num, total)
    add_picture_fit(s, FIGS / "1_speedup_vs_v0.png", 0.55, 1.04, 6.20, 4.25)
    add_table(
        s, 6.95, 1.04, 5.83, 4.25,
        ["Kích thước", "Bản", "E2E (ms)", "Kernel (ms)", "vs V0 (E2E)"],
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
    add_panel(
        s, 0.55, 5.50, 12.23, 1.48,
        "Nhận xét về mức tăng tốc (NVIDIA Tesla T4, 1 warm-up + 5 lần đo tính giờ):",
        [
            ("• Riêng thời gian GPU kernel ở 4K giảm 161.13×:", "Từ 1265.942 ms (CPU V0) xuống còn 7.857 ms (GPU V3). Riêng cảnh chính site2_outdoor 4K đạt 36.25× E2E."),
            ("• Vì sao tổng E2E dừng ở ~35.26× dù kernel nhanh 161×?", "Do thời gian chép dữ liệu qua PCIe (H2D + D2H = 27.86 ms ở 4K) chi phối phần lớn thời gian thực thi."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=12, left_accent=True,
    )


def slide_pcie_amdahl(prs, num, total, compact=False):
    s = blank_slide(prs)
    title_txt = (
        "6. ĐỊNH LUẬT AMDAHL Ở 4K: TRUYỀN TẢI PCIE CHIẾM 77.5% THỜI GIAN END-TO-END"
        if not compact
        else "6. TỔNG HỢP HIỆU NĂNG (35.3×) VÀ NÚT THẮT PCIE Ở 4K (77.5%)"
    )
    add_header(s, title_txt, num, total)
    if not compact:
        add_picture_fit(s, FIGS / "3_transfer_breakdown.png", 0.55, 0.96, 12.23, 3.00)
        add_picture_fit(s, ASSETS / "diag_amdahl_4k.png", 0.55, 4.05, 12.23, 2.95)
    else:
        add_picture_fit(s, FIGS / "1_speedup_vs_v0.png", 0.55, 1.00, 5.85, 3.65)
        add_picture_fit(s, FIGS / "3_transfer_breakdown.png", 6.60, 1.00, 6.18, 3.65)
        add_panel(
            s, 0.55, 4.82, 6.0, 2.15,
            "Tổng hợp tốc độ tăng tốc (trung bình 5 bộ ảnh)",
            [
                ("• Small (720p):", "217.4 → 6.59 ms (33.01× E2E | 67.5× kernel)."),
                ("• Medium (1080p):", "381.0 → 11.12 ms (34.27× E2E | 94.9× kernel)."),
                ("• Large (4K):", "1268.3 → 35.97 ms (35.26× E2E | 161.1× kernel)."),
            ],
            fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=12, left_accent=True,
        )
        add_panel(
            s, 6.75, 4.82, 6.03, 2.15,
            "Giới hạn định luật Amdahl ở 4K (V3 = 35.97 ms)",
            [
                ("• H2D + D2H = 27.86 ms (77.5%):", "Cả 6 GPU kernel chỉ tốn 7.86 ms (21.8%)."),
                ("• Trần tăng tốc tối đa:", "Nếu toàn bộ kernel về 0 ms → E2E chỉ nhanh thêm tối đa 1.28×."),
                ("• Hướng giải quyết V4+:", "Dùng pinned memory và CUDA streams chồng lấp copy/tính toán."),
            ],
            fill=C_TINT, border=C_BORDER, title_color=C_RED, font_size=12, left_accent=True,
        )


def slide_correctness_visual(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. KIỂM CHỨNG TÍNH ĐÚNG ĐẮN CPU ≡ GPU VÀ KẾT QUẢ HÌNH ẢNH", num, total)
    add_picture_fit(s, AUDIT / "contact_sheet.jpg", 0.55, 1.00, 6.75, 4.85)
    add_picture_fit(s, AUDIT / "crops/synthetic-large_overlap.jpg", 7.48, 1.00, 2.55, 2.35)
    add_picture_fit(s, AUDIT / "crops/site3_custom-large_overlap.jpg", 10.20, 1.00, 2.55, 2.35)

    add_panel(s, 7.48, 3.45, 2.55, 0.78, "Ảnh giả lập (synthetic 4K)", ["Lệch vùng nối 0.17 px (rất khít)"], fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=10)
    add_panel(s, 10.20, 3.45, 2.55, 0.78, "Ảnh lưới lặp (site3_custom 4K)", ["Ít đặc trưng: chỉ 8/15 inlier (< 12)"], fill=C_TINT, border=C_BORDER, title_color=C_RED, font_size=10)

    add_panel(
        s, 7.48, 4.38, 5.27, 2.58,
        "Chỉ số kiểm chứng đối chiếu CPU V0 và GPU (V1, V2, V3)",
        [
            ("• Tái lập đúng đầu ra CPU:", "Khớp trạng thái, số điểm đặc trưng và phép biến đổi trên cả 15/15 cặp ảnh (5 cảnh × 3 cỡ)."),
            ("• Sai số hình học và pixel:", "Sai số lưới tọa độ = 0.000 px | SSIM ≥ 0.999959 | Độ phủ IoU = 1.000."),
            ("• Đối chiếu nghiệm chuẩn (synthetic):", "Sai số 0.496 / 0.319 / 0.238 px (nhỏ hơn ngưỡng 0.1% đường chéo)."),
            ("• Kiểm tra an toàn bộ nhớ (Compute Sanitizer):", "memcheck, racecheck, synccheck: 0 lỗi truy cập, 0 rò rỉ VRAM, 0 xung đột đồng bộ."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=11, left_accent=True,
    )
    add_panel(
        s, 0.55, 6.02, 6.75, 0.94,
        "Tổng hợp 15 cặp ảnh (3 ảnh synthetic dùng ma trận phối cảnh chuẩn; 12 ảnh chụp thực tế dùng phương án dự phòng tịnh tiến do bộ lọc hình học bảo thủ ở V0, tái lập đồng nhất trên V1–V3)",
        [], fill=C_TINT, border=C_BORDER, title_color=C_MUTED, font_size=10.5,
    )


def slide_demo_repro(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. DEMO TRỰC TIẾP MÃ NGUỒN VÀ CHẠY THỰC TẾ TRÊN GOOGLE COLAB T4", num, total)
    add_picture_fit(s, ASSETS / "cli_demo_card.png", 0.55, 1.00, 8.20, 5.95)
    add_panel(
        s, 8.95, 1.04, 3.83, 5.88,
        "Lộ trình Live Demo (~7 phút 30 giây)",
        [
            ("1. Xem mã nguồn (VS Code, ~2p):", "CudaWorkspace (cuda_pipeline.cuh), Stage 3 ORB (block 128), Stage 5 V2 (__shfl_down_sync) và Stage 1 V3 (s_tile[20][20])."),
            ("2. Biên dịch & unit test (Colab):", "nvidia-smi, make cuda (0 warnings) và chạy ./test_cuda kiểm chứng khớp V0."),
            ("3. Chạy live 4K (V0 vs V2 vs V3):", "So sánh trực tiếp CPU >1.2 giây với GPU ~35 ms trên cặp ảnh site2_outdoor."),
            ("4. Xem ảnh & Notebook báo cáo:", "Hiển thị ảnh out_v3.png vừa tạo và đối chiếu bảng kết quả trên Group19_Final.ipynb."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=11.5, left_accent=True,
    )


def slide_conclusion(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN TIẾP THEO", num, total)
    add_panel(
        s, 0.55, 1.15, 6.0, 5.65,
        "Bài học cốt lõi về lập trình song song",
        [
            ("1. Profiling dẫn dắt quá trình tối ưu:", "Nhờ Nsight Systems phát hiện kernel <<<1,1>>> ở Stage 5, V2 tăng tốc Stage 5 tới 2.76×."),
            ("2. Quản lý bộ nhớ giúp phép đo chính xác:", "CudaWorkspace RAII loại bỏ nhiễu cấp phát động và ngăn rò rỉ VRAM."),
            ("3. Hiểu đặc thù phần cứng vi kiến trúc:", "Shared memory không luôn nhanh hơn L1/TEX cache nếu phát sinh xung đột bank 2-way và barrier."),
            ("4. Giới hạn của định luật Amdahl ở 4K:", "Chi phí truyền PCIe chiếm 77.5% tổng thời gian nên tối ưu riêng kernel bị khóa trần ở 1.28×."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=13.5, left_accent=True,
    )
    add_panel(
        s, 6.78, 1.15, 6.0, 5.65,
        "Hướng phát triển tiếp theo (V4+)",
        [
            ("1. Giảm nút thắt truyền tải PCIe (ưu tiên #1):", "Dùng Pinned Host Memory (cudaMallocHost) kết hợp CUDA Streams để chồng lấp sao chép và tính toán."),
            ("2. Khắc phục bank conflict ở Stage 1:", "Thêm cột đệm s_tile[20][48] (stride ≡ 16 mod 32) hoặc đổi block 32×8 để xóa xung đột 2-way, kết hợp bộ lọc tách 1D."),
            ("3. Cải thiện bộ lọc hình học Stage 5:", "Mở rộng ngưỡng diện tích hợp lệ cho ảnh góc rộng thực tế để giảm phụ thuộc vào fallback tịnh tiến."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=13.5, left_accent=True,
    )


def slide_thank_you(prs):
    s = blank_slide(prs)
    # Basic clean white Thank You slide containing ONLY Thank You
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.55), Inches(2.5), Inches(12.23), Inches(2.5))
    tf = tb.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Thank You"
    r.font.name = FONT_MAIN
    r.font.size = Pt(60)
    r.font.bold = True
    r.font.color.rgb = C_NAVY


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
    slide_v3_ncu(prs, 6, T, compact=True)    # S6
    slide_pcie_amdahl(prs, 7, T, compact=True) # S7
    slide_correctness_visual(prs, 8, T)      # S8
    slide_conclusion(prs, 9, T)              # S9
    slide_thank_you(prs)                     # S10
    out = PRES_DIR / "Group19_QA_10m.pptx"
    prs.save(out)
    return out


if __name__ == "__main__":
    p1 = build_deck_25m()
    print("Built:", p1, "| slides:", len(Presentation(p1).slides))
