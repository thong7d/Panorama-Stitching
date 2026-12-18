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
    fr.text = "CSC14120 — Nhóm 19 | NVIDIA Tesla T4 (CUDA 13.0)"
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
    r2.text = "Kiến trúc pipeline 6 giai đoạn và tối ưu hóa dựa trên phân tích hiệu năng (V0 → V3)"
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
            ["Phạm Minh Thông", "23120364", "Stage 1, Stage 5, quản lý bộ nhớ GPU (CudaWorkspace), tối ưu V2 và V3"],
            ["Nguyễn Lê Tấn Tiến", "23120369", "Stage 2, Stage 3, bộ dữ liệu ảnh, kiểm thử CUDA, phân tích bằng Nsight Compute"],
            ["Đào Quốc Tuấn", "23120392", "Stage 4, Stage 6, hệ thống đo hiệu năng V0–V3, Compute Sanitizer, Nsight Systems"],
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
    add_header(s, "1. BÀI TOÁN GHÉP ẢNH PANORAMA VÀ LÝ DO CẦN SONG SONG HÓA", num, total)
    add_picture_fit(s, ASSETS / "problem_stitch_visual.png", 0.55, 0.95, 12.23, 4.30)
    panels = [
        ("Vì sao cần song song hóa?", ["• Ảnh 4K có hơn 8,3 triệu điểm ảnh.", "• CPU tuần tự mất khoảng 1,27 giây cho một cặp ảnh."], C_RED),
        ("Bài toán song song được", ["• Các điểm ảnh được xử lý độc lập.", "• Hàng nghìn điểm đặc trưng và giả thuyết RANSAC kiểm tra độc lập."], C_NAVY),
        ("Mục tiêu của nhóm", ["• Giữ nguyên thuật toán giữa CPU và GPU.", "• Tăng tốc bằng CUDA, đo trên Tesla T4.", "• Kết quả GPU phải khớp CPU."], C_NAVY),
    ]
    for i, (t, b, tc) in enumerate(panels):
        add_panel(s, 0.55 + i * 4.15, 5.35, 3.93, 1.65, t, b, fill=C_TINT, border=C_BORDER, title_color=tc, font_size=13.5, left_accent=True)


def slide_architecture(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "2. KIẾN TRÚC PIPELINE 6 GIAI ĐOẠN", num, total)
    add_picture_fit(s, ASSETS / "arch_6stage_pipeline.png", 0.50, 0.95, 12.33, 5.30)
    add_panel(
        s, 0.55, 6.32, 12.23, 0.68,
        "Stage 1–3 xử lý riêng từng ảnh; Stage 4 ghép hai ảnh; Stage 5 tìm ma trận biến đổi; Stage 6 tạo Panorama.",
        [], fill=C_TINT, border=C_BORDER, title_color=C_INK, font_size=13.5, left_accent=True,
    )


def slide_scope_matrix(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "2. CÁC PHIÊN BẢN VÀ PHƯƠNG PHÁP THỰC NGHIỆM", num, total)
    add_table(
        s, 0.55, 1.05, 7.45, 3.9,
        ["Phiên bản", "Nội dung"],
        [
            ["V0", "CPU tuần tự (C++17), làm chuẩn để so sánh"],
            ["V1", "Đưa cả 6 giai đoạn lên GPU (CUDA cơ bản)"],
            ["V2", "Tối ưu Stage 5 (RANSAC)"],
            ["V3", "Tối ưu Stage 1 (làm mờ Gaussian) bằng shared memory"],
        ],
        col_widths=[1.4, 6.05], font_size=15,
    )
    add_panel(
        s, 8.2, 1.05, 4.58, 3.9,
        "Dữ liệu và cách đo",
        [
            ("• 3 kích thước:", "720p, 1080p, 4K."),
            ("• 5 bộ ảnh:", "trong nhà, ngoài trời, tự chọn, ảnh thử thách và ảnh giả lập có đáp án chuẩn."),
            ("• Tổng cộng:", "4 phiên bản × 5 bộ ảnh × 3 kích thước = 60 cấu hình."),
            ("• Cách đo:", "1 lần chạy khởi động + 5 lần đo, không tính thời gian đọc/ghi file."),
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=13, left_accent=True,
    )
    add_panel(
        s, 0.55, 5.15, 12.23, 1.85,
        "Nguyên tắc: kiểm tra kết quả đúng trước, so sánh tốc độ sau",
        [
            "• Kết quả GPU phải khớp kết quả CPU (V0) trên cả 15 cặp ảnh (5 bộ ảnh × 3 kích thước).",
            "• Kiểm tra lỗi truy cập bộ nhớ và xung đột đồng bộ trên GPU bằng Compute Sanitizer.",
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=14, left_accent=True,
    )


def slide_v1_mapping(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "3. PHIÊN BẢN V1: CHIA VIỆC CHO GPU Ở 6 GIAI ĐOẠN", num, total)
    add_table(
        s, 0.55, 1.05, 12.23, 4.6,
        ["Giai đoạn", "Nhiệm vụ", "Cách chia việc cho GPU"],
        [
            ["Stage 1", "Chuyển xám, làm mờ Gaussian 5×5", "Mỗi thread xử lý 1 pixel"],
            ["Stage 2", "Tìm điểm góc (FAST), giữ 2000 điểm mạnh nhất", "Mỗi thread 1 pixel; sắp xếp trên GPU"],
            ["Stage 3", "Mô tả mỗi điểm bằng 256 bit (ORB)", "Mỗi thread 1 điểm (block 128 thread)"],
            ["Stage 4", "So khớp điểm giữa hai ảnh", "Mỗi thread 1 điểm của ảnh A; đếm bit bằng __popc"],
            ["Stage 5", "RANSAC: tìm ma trận biến đổi 3×3", "2000 giả thuyết kiểm tra song song"],
            ["Stage 6", "Warp ảnh B vào ảnh A và hòa trộn", "Mỗi thread 1 pixel của ảnh kết quả"],
        ],
        col_widths=[1.4, 5.3, 5.53], font_size=14,
    )
    add_panel(
        s, 0.55, 5.85, 12.23, 1.12,
        "Lưu ý ở Stage 2",
        ["Khi nhiều điểm có cùng độ mạnh, nhóm ghép thêm vị trí điểm vào khóa sắp xếp để thứ tự trên GPU luôn giống CPU."],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=13.5, left_accent=True,
    )


def slide_workspace(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "3. QUẢN LÝ BỘ NHỚ GPU: CUDAWORKSPACE", num, total)
    add_picture_fit(s, ASSETS / "diag_cuda_workspace.png", 0.55, 0.95, 12.23, 6.05)


def slide_v1_bottleneck(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "3. ĐÁNH GIÁ V0 → V1: STAGE 5 (RANSAC) LÀ ĐIỂM NGHẼN", num, total)
    add_picture_fit(s, ASSETS / "fig_v0_vs_v1_breakdown.png", 0.55, 1.0, 7.6, 4.6)
    add_panel(
        s, 8.3, 1.02, 4.48, 5.95,
        "Vì sao Stage 5 chậm trên V1?",
        [
            f"• Stage 5 chiếm {stage_share('V1','medium','stage5_ransac'):.1f}% thời gian kernel ở 1080p và {stage_share('V1','large','stage5_ransac'):.1f}% ở 4K (gộp hai cỡ: {combined_share('V1','stage5_ransac'):.1f}%)".replace(".", ",") + ".",
            "• Bước tinh chỉnh ma trận chạy trên 1 thread, trong khi GPU có 2.560 nhân CUDA.",
            "• Bước này tính bằng FP64, chậm gấp 32 lần FP32 trên Tesla T4.",
            "• Hướng tối ưu: song song hóa Stage 5 (phiên bản V2).",
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_RED, font_size=14, left_accent=True,
    )
    add_panel(
        s, 0.55, 5.8, 7.6, 1.17,
        "Tổng thời gian trung bình 5 bộ ảnh, V0 → V1",
        ["• 720p: 217,4 → 8,06 ms (27,0×)   • 1080p: 381,0 → 13,70 ms (27,8×)   • 4K: 1268,3 → 37,49 ms (33,8×)"],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=12.5, left_accent=True,
    )


def slide_v2_design(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "4. TỐI ƯU V2 (STAGE 5): SONG SONG MỨC WARP", num, total)
    add_picture_fit(s, ASSETS / "diag_v2_warp_ransac.png", 0.55, 0.95, 12.23, 6.05)


def slide_v2_result(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "4. KẾT QUẢ V2 VÀ MỤC TIÊU TIẾP THEO", num, total)
    add_picture_fit(s, FIGS / "4_speedup_vs_parent.png", 0.55, 1.02, 7.70, 4.15)
    add_table(
        s, 0.55, 5.38, 7.70, 1.58,
        ["Tỷ trọng thời gian kernel của V2", "720p", "1080p", "4K"],
        [
            ["Stage 1 (xám + làm mờ)", *[f"{stage_share('V2', z, 'stage1_preprocess'):.1f}%".replace(".", ",") for z in ('small', 'medium', 'large')]],
            ["Stage 2 (tìm góc)", *[f"{stage_share('V2', z, 'stage2_fast_nms_topk'):.1f}%".replace(".", ",") for z in ('small', 'medium', 'large')]],
            ["Stage 5 (RANSAC)", *[f"{stage_share('V2', z, 'stage5_ransac'):.1f}%".replace(".", ",") for z in ('small', 'medium', 'large')]],
        ],
        col_widths=[3.5, 1.4, 1.4, 1.4], font_size=13,
    )
    add_panel(
        s, 8.42, 1.02, 4.36, 5.95,
        "Từ V2 sang V3",
        [
            "• Stage 5 nhanh hơn 2,04× (720p), 2,76× (1080p), 1,97× (4K).",
            "• Sau khi tối ưu, Stage 1 trở thành giai đoạn tốn nhiều thời gian nhất ở 4K.",
            "• Nguyên nhân: mỗi pixel đọc lại 25 giá trị từ Global Memory.",
            "• V3 thử dùng shared memory để giảm số lần đọc này.",
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=14, left_accent=True,
    )


def slide_v3_design(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "5. TỐI ƯU V3 (STAGE 1): SHARED MEMORY TILING", num, total)
    add_table(
        s, 0.55, 1.05, 7.65, 3.9,
        ["Nội dung", "V2", "V3"],
        [
            ["Số lần đọc Global Memory / pixel", "25 lần", "khoảng 1,56 lần"],
            ["Shared memory / block", "Không dùng", "1,6 KB (tile 20×20)"],
            ["Đồng bộ trong block", "Không cần", "1 lần sau khi nạp tile"],
            ["Kích thước block", "16×16 thread", "16×16 thread"],
        ],
        col_widths=[3.45, 2.0, 2.2], font_size=14,
    )
    add_panel(
        s, 8.4, 1.05, 4.38, 3.9,
        "Chỉ thay đổi một kỹ thuật",
        [
            "• V3 giữ nguyên các giai đoạn khác của V2.",
            "• Mỗi block nạp 1 lần vùng ảnh 20×20 (16×16 cộng viền 2 pixel) vào shared memory.",
            "• Chưa gộp thêm tối ưu khác để đo riêng tác động của tiling.",
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=13.5, left_accent=True,
    )
    add_panel(
        s, 0.55, 5.2, 12.23, 1.75,
        "Kỳ vọng trước khi đo",
        ["• Số lần đọc Global Memory giảm khoảng 16 lần, nên Stage 1 sẽ nhanh hơn rõ rệt."],
        fill=C_TINT, border=C_BORDER, title_color=C_INK, font_size=15, left_accent=True,
    )


def slide_v3_ncu(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "5. KẾT QUẢ V3 VÀ PHÂN TÍCH BẰNG NSIGHT COMPUTE", num, total)
    add_picture_fit(s, ASSETS / "diag_v3_shared_tiling.png", 0.50, 0.95, 12.33, 6.05)


def slide_overall_speedup(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. TỔNG HỢP HIỆU NĂNG V0 → V3 TRÊN TESLA T4", num, total)
    add_picture_fit(s, FIGS / "1_speedup_vs_v0.png", 0.55, 1.04, 6.20, 4.25)
    add_table(
        s, 6.95, 1.04, 5.83, 4.25,
        ["Kích thước", "Bản", "Tổng thời gian (ms)", "Nhanh hơn V0"],
        [
            ["720p", "V0", "217,4", "1,00×"],
            ["720p", "V3", "6,59", "33,0×"],
            ["1080p", "V0", "381,0", "1,00×"],
            ["1080p", "V3", "11,12", "34,3×"],
            ["4K", "V0", "1268,3", "1,00×"],
            ["4K", "V1", "37,49", "33,8×"],
            ["4K", "V2", "36,58", "34,7×"],
            ["4K", "V3", "35,97", "35,3×"],
        ],
        col_widths=[1.3, 0.8, 2.2, 1.53], font_size=14,
    )
    add_panel(
        s, 0.55, 5.5, 12.23, 1.48,
        "Nhận xét",
        [
            "• Chỉ tính thời gian GPU kernel ở 4K: từ 1265,9 ms xuống 7,86 ms (nhanh hơn 161×).",
            "• Tổng thời gian chỉ nhanh hơn khoảng 35× vì chép dữ liệu qua PCIe chiếm phần lớn (slide sau).",
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=14, left_accent=True,
    )


def slide_pcie_amdahl(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. NÚT THẮT Ở 4K: CHÉP DỮ LIỆU QUA PCIE (ĐỊNH LUẬT AMDAHL)", num, total)
    add_picture_fit(s, ASSETS / "diag_amdahl_4k.png", 0.55, 0.95, 12.23, 6.05)


def slide_correctness_visual(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. KIỂM CHỨNG KẾT QUẢ GPU SO VỚI CPU", num, total)
    add_picture_fit(s, AUDIT / "contact_sheet.jpg", 0.55, 1.00, 6.75, 4.75)
    add_picture_fit(s, AUDIT / "crops/synthetic-large_overlap.jpg", 7.48, 1.00, 2.55, 2.35)
    add_picture_fit(s, AUDIT / "crops/site3_custom-large_overlap.jpg", 10.20, 1.00, 2.55, 2.35)
    add_panel(s, 7.48, 3.40, 2.55, 0.95, "Ảnh giả lập (4K)", ["Vùng nối lệch 0,17 px"], fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=11.5)
    add_panel(s, 10.20, 3.40, 2.55, 0.95, "Cảnh lưới lặp (4K)", ["Ít điểm khớp, có bóng đôi"], fill=C_TINT, border=C_BORDER, title_color=C_RED, font_size=11.5)
    add_panel(
        s, 7.48, 4.5, 5.27, 2.47,
        "Kết quả kiểm chứng",
        [
            "• Khớp kết quả CPU trên 15/15 cặp ảnh.",
            "• Sai số hình học: 0,000 px.",
            "• Độ tương đồng ảnh (SSIM) ≥ 0,999959.",
            "• Compute Sanitizer: không có lỗi bộ nhớ, rò rỉ hay xung đột đồng bộ.",
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=13.5, left_accent=True,
    )
    add_panel(
        s, 0.55, 5.9, 6.75, 1.07,
        "Kết quả ghép 15 cặp ảnh (5 bộ × 3 kích thước)",
        ["12 cặp ảnh chụp thật dùng phương án dự phòng (chỉ tịnh tiến) khi ma trận 3×3 không hợp lệ, giống V0."],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=11.5, left_accent=True,
    )


def slide_demo_repro(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "6. DEMO TRỰC TIẾP", num, total)
    tb = s.shapes.add_textbox(Inches(0.55), Inches(2.3), Inches(12.23), Inches(2.6))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(14)
    r = p.add_run()
    r.text = "Demo chạy thực tế"
    r.font.name = FONT_MAIN
    r.font.size = Pt(44)
    r.font.bold = True
    r.font.color.rgb = C_NAVY
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = "Mã nguồn CUDA và chạy trên Google Colab (GPU Tesla T4)"
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(24)
    r2.font.color.rgb = C_MUTED


def slide_conclusion(prs, num, total):
    s = blank_slide(prs)
    add_header(s, "7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", num, total)
    add_panel(
        s, 0.55, 1.15, 6.0, 5.65,
        "Bài học rút ra",
        [
            "1. Đo trước khi tối ưu: profiling chỉ ra Stage 5 chạy trên 1 thread, V2 nhờ đó nhanh hơn 2,76× ở Stage 5.",
            "2. Cấp phát bộ nhớ GPU một lần giúp phép đo chính xác và không rò rỉ.",
            "3. Shared memory không phải lúc nào cũng nhanh hơn cache L1, nhất là khi có xung đột bank.",
            "4. Ở 4K, chép dữ liệu qua PCIe chiếm 77,5% thời gian nên chỉ có thể nhanh thêm tối đa 1,28×.",
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=15.5, left_accent=True,
    )
    add_panel(
        s, 6.78, 1.15, 6.0, 5.65,
        "Hướng phát triển",
        [
            "1. Giảm thời gian chép dữ liệu: dùng pinned memory và CUDA streams để vừa chép vừa tính.",
            "2. Tránh xung đột bank ở Stage 1: thêm cột đệm hoặc đổi dạng block, kết hợp bộ lọc tách 1D.",
            "3. Cải thiện bước kiểm tra hình học ở Stage 5 cho ảnh chụp góc rộng.",
        ],
        fill=C_TINT, border=C_BORDER, title_color=C_NAVY, font_size=15.5, left_accent=True,
    )


def slide_thank_you(prs):
    s = blank_slide(prs)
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
    slide_title(prs)
    slide_problem(prs, 2, T)
    slide_architecture(prs, 3, T)
    slide_scope_matrix(prs, 4, T)
    slide_v1_mapping(prs, 5, T)
    slide_workspace(prs, 6, T)
    slide_v1_bottleneck(prs, 7, T)
    slide_v2_design(prs, 8, T)
    slide_v2_result(prs, 9, T)
    slide_v3_design(prs, 10, T)
    slide_v3_ncu(prs, 11, T)
    slide_overall_speedup(prs, 12, T)
    slide_pcie_amdahl(prs, 13, T)
    slide_correctness_visual(prs, 14, T)
    slide_demo_repro(prs, 15, T)
    slide_conclusion(prs, 16, T)
    slide_thank_you(prs)
    out = PRES_DIR / "Group19_Presentation_25m.pptx"
    prs.save(out)
    return out


if __name__ == "__main__":
    p1 = build_deck_25m()
    print("Built:", p1, "| slides:", len(Presentation(p1).slides))
