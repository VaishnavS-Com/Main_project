"""
Generate the editable PowerPoint presentation:
    PROJECT PHASE 2 – FIRST REVIEW
    HRV-Based Atrial Fibrillation Detection & Context-Aware False Positive Analysis

Strictly preserves the exact visual style, layout, fonts, colours, tables,
block-diagram aesthetic, and Gantt chart format of the Phase 1 Second Review deck.
"""
from __future__ import annotations

import os
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIG_DIR = os.path.join(REPORTS_DIR, "figures")
LOGO_PATH = os.path.join(REPORTS_DIR, "assets", "simat_logo.jpg")
OUT_PPTX = os.path.join(REPORTS_DIR, "AFib_Phase2_First_Review.pptx")

# Exact Phase 1 Second Review typography & colour palette
FONT_SERIF = "Georgia"
FONT_SANS = "Calibri"

C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BLACK = RGBColor(0x1A, 0x1A, 0x1A)
C_FOOTER = RGBColor(0x6E, 0x6E, 0x6E)
C_HEADER_NAVY = RGBColor(0x2D, 0x3E, 0x55)   # Table header (#2D3E55)
C_ROW_ODD = RGBColor(0xE6, 0xEA, 0xF2)       # Alternating row 1
C_ROW_EVEN = RGBColor(0xF5, 0xF7, 0xFA)      # Alternating row 2
C_NOTE_BG = RGBColor(0xF8, 0xFA, 0xFC)       # Subtle callout box (Slide 31)
C_NOTE_BD = RGBColor(0xCB, 0xD5, 0xE1)

# Block diagram pastel fills matching Page 16 of second_review.pdf
C_BD_BLUE_BG = RGBColor(0xD8, 0xEB, 0xF8)
C_BD_BLUE_BD = RGBColor(0x2B, 0x7B, 0xB9)
C_BD_PURP_BG = RGBColor(0xEC, 0xE8, 0xFB)
C_BD_PURP_BD = RGBColor(0x6B, 0x5B, 0xBD)
C_BD_RED_BG = RGBColor(0xFB, 0xE5, 0xE2)
C_BD_RED_BD = RGBColor(0xC9, 0x4A, 0x38)
C_BD_GRAY_BG = RGBColor(0xEA, 0xEC, 0xE6)
C_BD_GRAY_BD = RGBColor(0x22, 0x22, 0x22)

# Gantt colours matching Page 39 of second_review.pdf
C_G_HEAD_GRAY = RGBColor(0xF1, 0xF3, 0xF5)
C_G_M1_BG = RGBColor(0xD6, 0xCC, 0xEE)   # Pastel purple
C_G_M2_BG = RGBColor(0xC8, 0xD7, 0xF4)   # Pastel blue
C_G_M3_BG = RGBColor(0xD4, 0xEE, 0xE0)   # Pastel green
C_G_M4_BG = RGBColor(0xE2, 0xEE, 0xF8)   # Pale sky blue
C_G_SEC_BG = RGBColor(0xF5, 0xF2, 0xEB)  # Warm beige phase header row

C_G_BAR_DONE = RGBColor(0x1B, 0x9E, 0x6B)   # Completed (green)
C_G_BAR_ONGO = RGBColor(0x3B, 0x82, 0xC4)   # Ongoing (blue)
C_G_BAR_UPCM = RGBColor(0x8B, 0x80, 0xD6)   # Upcoming (purple)

DATE_STR = "28/12/26"
DEPT_STR = "AD DEPARTMENT, SIMAT"


def _set_cell_border(cell, border_color="CBD5E1", border_width="6350"):
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for existing in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(existing)
        ln = parse_xml(
            f'<a:{edge} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'w="{border_width}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{border_color}"/></a:solidFill>'
            f'</a:{edge}>'
        )
        tcPr.append(ln)


def _set_cell_margins(cell, l=0.10, r=0.10, t=0.06, b=0.06):
    cell.margin_left = Inches(l)
    cell.margin_right = Inches(r)
    cell.margin_top = Inches(t)
    cell.margin_bottom = Inches(b)


def _new_slide(prs, slide_num: int, title: str | None = None, show_footer: bool = True):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = C_WHITE

    if os.path.isfile(LOGO_PATH):
        slide.shapes.add_picture(LOGO_PATH, Inches(12.08), Inches(0.14), width=Inches(1.04))

    if title:
        tb = slide.shapes.add_textbox(Inches(1.1), Inches(0.32), Inches(10.8), Inches(0.65))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = title
        r.font.name = FONT_SERIF
        r.font.size = Pt(27)
        r.font.bold = True
        r.font.underline = True
        r.font.color.rgb = C_BLACK

    if show_footer:
        y_foot = Inches(7.06)
        for x, w, txt, align in [
            (0.32, 2.0, DATE_STR, PP_ALIGN.LEFT),
            (4.4, 4.5, DEPT_STR, PP_ALIGN.CENTER),
            (11.8, 1.2, str(slide_num), PP_ALIGN.RIGHT),
        ]:
            fb = slide.shapes.add_textbox(Inches(x), y_foot, Inches(w), Inches(0.30))
            fp = fb.text_frame.paragraphs[0]
            fp.alignment = align
            fr = fp.add_run()
            fr.text = txt
            fr.font.name = FONT_SERIF
            fr.font.size = Pt(10.5)
            fr.font.color.rgb = C_FOOTER

    return slide


def _add_bullets(slide, left, top, width, height, items, font_size=19.5, space_after=14):
    """Plain clean Georgia black bullets matching Pages 3–8, 29–30, 42–43 of second_review.pdf."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.22
        if isinstance(item, tuple):
            lead, body = item
            r0 = p.add_run()
            r0.text = "\u2022  " + lead + " "
            r0.font.name = FONT_SERIF
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = C_BLACK
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT_SERIF
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = C_BLACK
        else:
            r0 = p.add_run()
            r0.text = "\u2022  " + item
            r0.font.name = FONT_SERIF
            r0.font.size = Pt(font_size)
            r0.font.color.rgb = C_BLACK
    return tb


def _add_note_box(slide, left, top, width, height, bold_line: str, body_line: str, font_size=14.5):
    """Subtle rectangular note box matching Page 31 of second_review.pdf."""
    rect = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    rect.fill.solid()
    rect.fill.fore_color.rgb = C_NOTE_BG
    rect.line.color.rgb = C_NOTE_BD
    rect.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.16), Inches(top + 0.10), Inches(width - 0.32), Inches(height - 0.18)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4)
    r0 = p0.add_run()
    r0.text = bold_line
    r0.font.name = FONT_SERIF
    r0.font.size = Pt(font_size)
    r0.font.bold = True
    r0.font.color.rgb = C_BLACK

    if body_line:
        p1 = tf.add_paragraph()
        p1.line_spacing = 1.18
        r1 = p1.add_run()
        r1.text = body_line
        r1.font.name = FONT_SERIF
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = C_BLACK


def _add_table(slide, left, top, width, height, headers, rows, col_widths,
               font_size=13.5, head_size=14.5, align_cols=None):
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)

    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_HEADER_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        _set_cell_margins(cell, 0.10, 0.10, 0.06, 0.06)
        _set_cell_border(cell, "FFFFFF", "6350")
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT_SERIF
        r.font.size = Pt(head_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for i, row in enumerate(rows, 1):
        bg = C_ROW_ODD if i % 2 == 1 else C_ROW_EVEN
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_margins(cell, 0.10, 0.10, 0.05, 0.05)
            _set_cell_border(cell, "FFFFFF", "6350")
            p = cell.text_frame.paragraphs[0]
            if align_cols and j < len(align_cols):
                p.alignment = align_cols[j]
            else:
                p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

            if isinstance(val, tuple):
                txt, is_bold, col = val
            else:
                txt, is_bold, col = str(val), (j == 0), C_BLACK
            r = p.add_run()
            r.text = txt
            r.font.name = FONT_SERIF
            r.font.size = Pt(font_size)
            r.font.bold = is_bold
            r.font.color.rgb = col
    return shape


def _add_picture_fit(slide, img_path, left, top, max_w, max_h):
    if not os.path.isfile(img_path):
        return None
    with PILImage.open(img_path) as im:
        pw, ph = im.size
    ratio = ph / pw
    w = max_w
    h = w * ratio
    if h > max_h:
        h = max_h
        w = h / ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    return slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_bd_box(slide, left, top, width, height, line1, line2, fill_c, border_c):
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.adjustments[0] = 0.07
    box.fill.solid()
    box.fill.fore_color.rgb = fill_c
    box.line.color.rgb = border_c
    box.line.width = Pt(1.4)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.space_after = Pt(2)
    r0 = p0.add_run()
    r0.text = line1
    r0.font.name = FONT_SANS
    r0.font.size = Pt(13)
    r0.font.color.rgb = C_BLACK
    if line2:
        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run()
        r1.text = line2
        r1.font.name = FONT_SANS
        r1.font.size = Pt(11.5)
        r1.font.color.rgb = C_BLACK
    return box


def _add_line_arrow(slide, x1, y1, x2, y2):
    """Thin black line connector with triangle arrowhead matching Page 16 of second_review.pdf."""
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = C_BLACK
    conn.line.width = Pt(1.25)
    ln = conn.line._get_or_add_ln()
    ln.append(parse_xml(
        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'
    ))
    return conn


def build_presentation(out_path: str = OUT_PPTX):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # =========================================================================
    # SLIDE 1: TITLE — PROJECT PHASE 2 – FIRST REVIEW (Exact Page 1 format)
    # =========================================================================
    s1 = _new_slide(prs, 1, title=None, show_footer=False)

    tb_top = s1.shapes.add_textbox(Inches(2.5), Inches(0.42), Inches(8.333), Inches(1.55))
    tf = tb_top.text_frame
    for idx, (txt, sz) in enumerate([
        ("PROJECT PHASE 2", 21),
        ("FIRST REVIEW", 21),
        ("8th Semester (B.Tech AI & Data Science)", 14),
    ]):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(6 if idx == 0 else 4)
        r = p.add_run()
        r.text = txt
        r.font.name = FONT_SERIF
        r.font.size = Pt(sz)
        r.font.bold = (idx < 2)
        r.font.color.rgb = C_BLACK

    tb_title = s1.shapes.add_textbox(Inches(0.9), Inches(2.55), Inches(11.533), Inches(1.55))
    tft = tb_title.text_frame; tft.word_wrap = True
    pt = tft.paragraphs[0]; pt.alignment = PP_ALIGN.CENTER; pt.line_spacing = 1.2
    rt = pt.add_run()
    rt.text = "HRV-Based Atrial Fibrillation Detection &\nContext-Aware False Positive Analysis"
    rt.font.name = FONT_SERIF; rt.font.size = Pt(34); rt.font.bold = True; rt.font.color.rgb = C_BLACK

    tb_g = s1.shapes.add_textbox(Inches(0.68), Inches(4.95), Inches(4.8), Inches(1.6))
    tfg = tb_g.text_frame; tfg.word_wrap = True
    for idx, (txt, bold) in enumerate([
        ("GUIDED BY :", True),
        ("Ms. SREEJA P", False),
        ("Associate Professor of AD Dept", False),
    ]):
        p = tfg.paragraphs[0] if idx == 0 else tfg.add_paragraph()
        p.space_after = Pt(3)
        r = p.add_run(); r.text = txt; r.font.name = FONT_SERIF; r.font.size = Pt(18)
        r.font.bold = bold; r.font.color.rgb = C_BLACK

    tb_m = s1.shapes.add_textbox(Inches(6.95), Inches(4.95), Inches(5.75), Inches(1.9))
    tfm = tb_m.text_frame; tfm.word_wrap = True
    for idx, (txt, bold) in enumerate([
        ("GROUP MEMBERS:", True),
        ("Ardhra Ashtamoorthy KM (SPT23AD016)", False),
        ("Gopikrishnan KV (SPT23AD029)", False),
        ("Vaishnav Sooryanarayanan (SPT23AD051)", False),
    ]):
        p = tfm.paragraphs[0] if idx == 0 else tfm.add_paragraph()
        p.space_after = Pt(3)
        r = p.add_run(); r.text = txt; r.font.name = FONT_SERIF; r.font.size = Pt(18)
        r.font.bold = bold; r.font.color.rgb = C_BLACK

    # =========================================================================
    # SLIDE 2: PROJECT INTRODUCTION AND BASIC IDEA (Exact Page 3 format)
    # =========================================================================
    s2 = _new_slide(prs, 2, "INTRODUCTION")
    _add_bullets(s2, 0.72, 1.35, 11.85, 5.4, [
        "Atrial Fibrillation (AF) is the most common sustained cardiac arrhythmia (>37 million people; 5\u00d7 higher stroke risk) and is often asymptomatic",
        "Wearable ECG devices monitor continuously in daily life, but motion artifacts break R-peak detection and trigger frequent false-positive AF alerts",
        "Heart Rate Variability (HRV) captures AF's hallmark irregular beat-to-beat RR intervals without relying on fragile P-wave morphology",
        "Using CACHET-CADB, this project pairs 10-second wearable ECG with physical context (activity, posture, steps, MAI) to explain false alarms",
        "Expected outcome: a complete, leakage-free, quality-gated AF detection pipeline validated across wearable and clinical ECG datasets",
    ], font_size=19.5, space_after=16)

    # =========================================================================
    # SLIDE 3: PROBLEM IDENTIFICATION AND MOTIVATION (Exact Pages 4–5 format)
    # =========================================================================
    s3 = _new_slide(prs, 3, "PROBLEM IDENTIFICATION & MOTIVATION")
    _add_bullets(s3, 0.72, 1.35, 11.85, 5.4, [
        "Apple Heart Study (Perez et al., NEJM 2019): only ~34% of smartwatch irregular-pulse alerts were confirmed AF \u2014 causing anxiety and alert fatigue",
        "Detectors benchmarked on clean hospital Holter data (MIT-BIH AFDB, ~96\u201399% accuracy) degrade sharply under free-living motion artifacts",
        "In noisy ECG traces, erratic detected RR intervals mimic AF in HRV feature space, leading standard classifiers to false-alarm repeatedly",
        "Most public ECG datasets lack synchronized movement, posture, and activity metadata needed to diagnose real-world false positives",
        "Continuation goal: move from Phase 1 detection & error discovery to Phase 2 signal-quality gating, calibration, and end-to-end integration",
    ], font_size=19.5, space_after=16)

    # =========================================================================
    # SLIDE 4: PROJECT OBJECTIVES (Exact Page 6 + structured progression)
    # =========================================================================
    s4 = _new_slide(prs, 4, "PROJECT OBJECTIVES")
    _add_table(s4, 0.68, 1.30, 11.95, 5.30,
               ["Semester", "Objective", "Key Deliverable / Target", "Status"],
               [
                   ["Phase 1 (7th Sem)", "ECG Ingestion, DSP & Peak Detection", "1024\u2192256 Hz filter chain, Pan-Tompkins R-peaks, ectopic filter OFF", "Completed"],
                   ["Phase 1 (7th Sem)", "HRV Extraction & mRMR Selection", "20 short-window HRV features reduced to 10 dispersion features", "Completed"],
                   ["Phase 1 (7th Sem)", "Subject-Wise ML & FP Analysis", "GroupKFold SVM & XGBoost, Noise 7\u201310\u00d7 FA study, Fold-1 P1 diagnosis", "Completed"],
                   ["Phase 1 (7th Sem)", "Initial Gate & MIT-BIH Validation", "Signal-quality gate sweep (\u03c4=0.49) & 79,919-window MIT-BIH test", "Completed"],
                   ["Phase 2 (8th Sem)", "Baseline Completion & Code Sync", "Run Logistic Regression baseline; unify MIT-BIH & 4 rate features", "In Progress"],
                   ["Phase 2 (8th Sem)", "Calibration & Raw SQI Enhancement", "Calibrate XGBoost threshold; test raw-waveform SQIs with gate", "Ongoing / Planned"],
                   ["Phase 2 (8th Sem)", "Unified Pipeline, Testing & Defense", "End-to-end gated inference CLI/demo, final thesis & viva", "Upcoming"],
               ],
               col_widths=[1.85, 3.25, 5.15, 1.70], font_size=13.0, head_size=14.0)

    # =========================================================================
    # SLIDE 5: BRIEF SYSTEM ARCHITECTURE / BLOCK DIAGRAM (Exact Page 16 format)
    # =========================================================================
    s5 = _new_slide(prs, 5, "SYSTEM ARCHITECTURE \u2013 PROJECT PIPELINE")

    # 3x3 clean snake layout matching Page 16 of second_review.pdf
    bw, bh = 3.65, 1.18
    x_cols = [0.58, 4.84, 9.10]
    y_rows = [1.30, 3.00, 4.70]

    # Row 1 (left -> right): Steps 1-2, 3-4-5, 6
    _add_bd_box(s5, x_cols[0], y_rows[0], bw, bh,
                "1. CACHET-CADB Indexing &", "2. ECG Preprocessing (0.5\u201340 Hz, 50 Hz)",
                C_BD_BLUE_BG, C_BD_BLUE_BD)
    _add_bd_box(s5, x_cols[1], y_rows[0], bw, bh,
                "3. 10s Windows, 4. R-Peaks &", "5. RR Intervals (Ectopic Filter OFF)",
                C_BD_BLUE_BG, C_BD_BLUE_BD)
    _add_bd_box(s5, x_cols[2], y_rows[0], bw, bh,
                "6. HRV Feature Extraction", "(20 cached; +4 rate feats coded)",
                C_BD_BLUE_BG, C_BD_BLUE_BD)

    # Row 2 (right -> left): Step 7, Step 8, Step 9
    _add_bd_box(s5, x_cols[2], y_rows[1], bw, bh,
                "7. mRMR Feature Selection", "(20 \u2192 10 dispersion features)",
                C_BD_PURP_BG, C_BD_PURP_BD)
    _add_bd_box(s5, x_cols[1], y_rows[1], bw, bh,
                "8. ML Classification (GroupKFold)", "SVM & XGBoost [Done] | LogReg [Pending]",
                C_BD_PURP_BG, C_BD_PURP_BD)
    _add_bd_box(s5, x_cols[0], y_rows[1], bw, bh,
                "9. Model Evaluation & Diagnostics", "ROC, PR, Confusion Matrix, Fold-1 P1",
                C_BD_PURP_BG, C_BD_PURP_BD)

    # Row 3 (left -> right): Step 10, External Val, Step 11 (Phase 2 integration)
    _add_bd_box(s5, x_cols[0], y_rows[2], bw, bh,
                "10. Signal-Quality Gate & Context FP", "NSR vs Noise (7\u201310\u00d7 FA) | \u03c4=0.49 [Done]",
                C_BD_RED_BG, C_BD_RED_BD)
    _add_bd_box(s5, x_cols[1], y_rows[2], bw, bh,
                "External Validation & Phase 2 Tuning", "MIT-BIH AFDB [Done] | Calibration [P2]",
                C_BD_RED_BG, C_BD_RED_BD)
    _add_bd_box(s5, x_cols[2], y_rows[2], bw, bh,
                "11. Integrated Final Output [Phase 2]", "AF / Non-AF / Poor-Signal-Rejected",
                C_BD_GRAY_BG, C_BD_GRAY_BD)

    # Thin black line arrows (matching Page 16)
    _add_line_arrow(s5, x_cols[0] + bw, y_rows[0] + bh / 2, x_cols[1], y_rows[0] + bh / 2)
    _add_line_arrow(s5, x_cols[1] + bw, y_rows[0] + bh / 2, x_cols[2], y_rows[0] + bh / 2)
    _add_line_arrow(s5, x_cols[2] + bw / 2, y_rows[0] + bh, x_cols[2] + bw / 2, y_rows[1])
    _add_line_arrow(s5, x_cols[2], y_rows[1] + bh / 2, x_cols[1] + bw, y_rows[1] + bh / 2)
    _add_line_arrow(s5, x_cols[1], y_rows[1] + bh / 2, x_cols[0] + bw, y_rows[1] + bh / 2)
    _add_line_arrow(s5, x_cols[0] + bw / 2, y_rows[1] + bh, x_cols[0] + bw / 2, y_rows[2])
    _add_line_arrow(s5, x_cols[0] + bw, y_rows[2] + bh / 2, x_cols[1], y_rows[2] + bh / 2)
    _add_line_arrow(s5, x_cols[1] + bw, y_rows[2] + bh / 2, x_cols[2], y_rows[2] + bh / 2)

    # Clean legend strip
    leg_tb = s5.shapes.add_textbox(Inches(0.58), Inches(6.22), Inches(12.17), Inches(0.45))
    lp = leg_tb.text_frame.paragraphs[0]; lp.alignment = PP_ALIGN.CENTER
    lr = lp.add_run()
    lr.text = "Blue / Purple: Completed in Phase 1 (LogReg & 4 rate feats pending sync)   |   Red: Completed FP/Gate/MIT-BIH + Phase 2 SQI/Calibration   |   Grey: Phase 2 Final Integrated Output"
    lr.font.name = FONT_SERIF; lr.font.size = Pt(12); lr.font.italic = True; lr.font.color.rgb = C_FOOTER

    # =========================================================================
    # SLIDE 6: PHASE 1 SUMMARY — 7TH SEMESTER
    # =========================================================================
    s6 = _new_slide(prs, 6, "PHASE 1 SUMMARY \u2013 7TH SEMESTER")
    _add_bullets(s6, 0.72, 1.30, 11.85, 5.4, [
        ("Literature & Gap Analysis:", "Reviewed 20 AFib/HRV studies; established the real-world false-alarm gap and selected CACHET-CADB for context pairing"),
        ("Dataset Engineering:", "Built Unisens XML+binary reader & segment_index.csv (1,602 10-s segments across 23 usable subjects; P16 unlabelled)"),
        ("Verified Invariants:", "Confirmed 1024 Hz native ECG rate, raw labels 1=AF / 2=NSR, 10 s windows (no LF/HF), and Ectopic Filter OFF via A/B test"),
        ("Signal Processing & HRV:", "Implemented 0.5\u201340 Hz Butterworth SOS + 50 Hz notch + 256 Hz downsampling, Pan-Tompkins R-peaks, 20 HRV features & mRMR-10"),
        ("ML & Research Findings:", "Trained 5-fold GroupKFold SVM & XGBoost, diagnosed Fold-1 P1 shift, found 7\u201310\u00d7 Noise FA risk, built Quality Gate & MIT-BIH check"),
    ], font_size=18.5, space_after=14)

    # =========================================================================
    # SLIDE 7: PHASE 1 COMPLETED WORK AND RESULTS (Exact Page 27 + 37 style)
    # =========================================================================
    s7 = _new_slide(prs, 7, "PHASE 1 COMPLETED WORK & RESULTS")
    _add_table(s7, 0.55, 1.25, 7.35, 3.85,
               ["Experiment", "Model", "Acc / F1", "AUC-ROC", "Key Outcome"],
               [
                   ["CACHET-CADB (5-fold CV)", "SVM (RBF)", "0.877 / 0.880", "0.932 \u00b1 0.072", "Pooled AUC 0.9375"],
                   ["CACHET-CADB (5-fold CV)", "XGBoost", "0.887 / 0.891", "0.923 \u00b1 0.086", "Pooled AUC 0.9279"],
                   ["Clean NSR Context (634)", "SVM / XGB", "8.4% / 10.9% FA", "\u2014", "Motion NS (p > 0.14)"],
                   ["Noise Segments (219)", "SVM / XGB", "83.6% / 78.1% FA", "\u2014", "7\u201310\u00d7 risk vs NSR"],
                   ["Quality Gate (\u03c4 = 0.49)", "Gate + XGB", "41.2% Noise Rej.", "\u2014", "80.3% AF Sen. kept"],
                   ["MIT-BIH AFDB (79,919)", "SVM (RBF)", "0.883 / 0.840", "0.936", "Sen 82.5% / Spe 91.8%"],
                   ["MIT-BIH AFDB (79,919)", "XGBoost", "0.803 / 0.681", "0.936", "Sen 56.6% @ 0.5 cutoff"],
               ],
               col_widths=[1.95, 1.05, 1.38, 1.30, 1.67], font_size=11.5, head_size=12.5)

    _add_picture_fit(s7, os.path.join(FIG_DIR, "roc_curves.png"), 8.05, 1.25, 4.75, 3.60)
    cap7 = s7.shapes.add_textbox(Inches(8.05), Inches(4.90), Inches(4.75), Inches(0.38))
    p7c = cap7.text_frame.paragraphs[0]; p7c.alignment = PP_ALIGN.CENTER
    r7c = p7c.add_run(); r7c.text = "ROC curves \u2014 SVM vs XGBoost (5-fold GroupKFold)"
    r7c.font.name = FONT_SERIF; r7c.font.size = Pt(11.5); r7c.font.italic = True; r7c.font.color.rgb = C_FOOTER

    _add_note_box(s7, 0.55, 5.40, 12.25, 1.32,
                  "Key Phase 1 Diagnostic Insights:",
                  "Fold 1 AUC dip (0.77\u20130.80) is caused by Patient P1 (184/185 Fold-1 AF segs, regular AF RMSSD 124.4 ms vs NSR 161.3 ms). "
                  "On Noise segments, corrupted R-peaks inflate CVNN (0.321) above AF (0.250), explaining the 7\u201310\u00d7 false-alarm rate.",
                  font_size=13.0)

    # =========================================================================
    # SLIDE 8: CURRENT PROJECT STATUS AT BEGINNING OF PHASE 2
    # =========================================================================
    s8 = _new_slide(prs, 8, "CURRENT PROJECT STATUS (START OF PHASE 2)")
    _add_table(s8, 0.65, 1.25, 12.0, 5.35,
               ["Status", "Project Component", "Actual Evidence in Codebase & Pending Gaps"],
               [
                   ["Completed", "Phases 1\u20138 Core Pipeline", "main.py, segment_index.csv (1,602), hrv_features.csv (20 feats), svm/xgb_final.joblib"],
                   ["Completed", "Fold-1, Noise FP, Gate & MIT-BIH", "fold1_analysis.py, noise_fp_analysis.py, quality_gate.py, mitbih_validation.py"],
                   ["Completed", "Technical Documentation", "6-volume project textbook (AFib_Project/docs/) + progress report PDF"],
                   ["Partially Done", "Logistic Regression Baseline", "src/models/train_logreg.py coded & documented, NOT yet executed"],
                   ["Partially Done", "4 Heart-Rate Features", "ECG_Rate_Mean/Max/Min/Baseline coded in hrv_features.py, not yet in CSV"],
                   ["Partially Done", "MIT-BIH Formula / Threshold Sync", "mitbih_validation.py uses gqrs/Q=30/IQRNN-MCVNN & uncalibrated 0.50 cutoff"],
                   ["Remaining (P2)", "Raw SQI, Integration & Final Viva", "Waveform SQI upgrade, unified gated CLI/demo, regression tests, final thesis"],
               ],
               col_widths=[1.85, 3.30, 6.85], font_size=12.5, head_size=13.5)

    # =========================================================================
    # SLIDE 9: PHASE 2 OBJECTIVES AND PLANNED DEVELOPMENT
    # =========================================================================
    s9 = _new_slide(prs, 9, "PHASE 2 OBJECTIVES & PLANNED DEVELOPMENT")
    _add_bullets(s9, 0.72, 1.32, 11.85, 5.4, [
        ("Stage 1 \u2014 Phase 1 Audit & Baseline Completion:", "Execute train_logreg.py for a 3-model comparison; harmonize MIT-BIH HRV formulas and sync dataset path configs"),
        ("Stage 2 \u2014 Signal Quality & Preprocessing Refinement:", "Evaluate raw-waveform Signal Quality Indices (baseline drift, kurtosis, skewness) before R-peak detection & test gate on MIT-BIH"),
        ("Stage 3 \u2014 Model Optimization & Threshold Calibration:", "Apply Platt scaling / isotonic calibration so XGBoost recovers MIT-BIH sensitivity (>80%) while preserving 0.936 AUC"),
        ("Stage 4 \u2014 Deep False-Positive & Context Investigation:", "Examine Patient P1 organized-AF cases, 'Other' arrhythmia segments (19), and stress/sleep/posture context variables"),
        ("Stage 5 \u2014 Pipeline Integration, Testing & Final Defense:", "Build unified end-to-end gated inference CLI/demo, run regression tests, and complete final B.Tech thesis & viva"),
    ], font_size=18.5, space_after=14)

    # =========================================================================
    # SLIDE 10: DETAILED PHASE 2 WORK PROGRESS (8TH SEMESTER)
    # =========================================================================
    s10 = _new_slide(prs, 10, "DETAILED PHASE 2 WORK PROGRESS")
    _add_table(s10, 0.55, 1.22, 12.2, 5.45,
               ["Phase 2 Stage", "Planned Work", "Current Evidence in Repository", "Status"],
               [
                   ["1. Phase 1 Verification", "Audit codebase, sync docs & code-vs-CSV state", "All scripts audited; 6-vol docs built", "Completed"],
                   ["2. Preprocessing & SQA", "Add raw-waveform SQIs; test gate on MIT-BIH", "Post-peak quality_gate.py done; raw SQI next", "Ongoing"],
                   ["3. Model Optimization", "Run train_logreg.py; calibrate XGBoost threshold", "train_logreg.py coded; calibration pending", "In Progress"],
                   ["4. FP Case Investigation", "Inspect P1 organized AF & false-alarm outliers", "Fold-1 & Noise 7\u201310\u00d7 done; case review ongoing", "Ongoing"],
                   ["5. Contextual Analysis", "Extend analysis to stress, sleep & posture cols", "Activity/MAI done; multi-context next", "In Progress"],
                   ["6. Comparative Evaluation", "Unify MIT-BIH formulas & 3-model table", "MIT-BIH AUC 0.936 done; formula sync pending", "In Progress"],
                   ["7. Pipeline Integration", "Single CLI inference (ECG \u2192 Gate \u2192 Result)", "Currently separate scripts in src/", "Upcoming"],
                   ["8. Final Testing", "End-to-end regression tests & runtime check", "test_config & ectopic test exist; suite next", "Upcoming"],
                   ["9. Report & Demo", "Final B.Tech thesis, IEEE paper & live demo", "Progress report ready; final thesis pending", "Upcoming"],
               ],
               col_widths=[2.45, 3.85, 4.35, 1.55], font_size=11.5, head_size=12.5)

    # =========================================================================
    # SLIDE 11: GANTT CHART — 8TH SEMESTER TIMELINE (Exact Page 39 format!)
    # =========================================================================
    s11 = _new_slide(prs, 11, "GANTT CHART \u2013 8TH SEMESTER TIMELINE")

    # 2 header rows + 4 phase subheaders + 10 tasks = 16 rows; 19 cols (Task, Dur/Dep/Status, W1..W16)
    g_tasks = [
        ("SECTION", "PHASE 1 \u2014 Verification & First Review"),
        ("T1. Phase 1 code audit & documentation", "2w | \u2014", "Completed", C_G_BAR_DONE, (1, 2)),
        ("T2. Phase 2 First Review preparation", "1w | T1", "Ongoing", C_G_BAR_ONGO, (3, 3)),
        ("T3. Run LogReg & sync HRV/MIT-BIH formulas", "2w | T1", "Ongoing", C_G_BAR_ONGO, (3, 4)),
        ("SECTION", "PHASE 2 \u2014 SQA & Model Optimization"),
        ("T4. XGBoost calibration & hyperparameter tuning", "2w | T3", "Upcoming", C_G_BAR_UPCM, (5, 6)),
        ("T5. Raw-waveform SQI & gate evaluation", "3w | T3", "Upcoming", C_G_BAR_UPCM, (5, 7)),
        ("T6. Deep FP & stress/sleep/posture context", "2w | T4", "Upcoming", C_G_BAR_UPCM, (7, 8)),
        ("SECTION", "PHASE 3 \u2014 Integration & Mid-Review"),
        ("T7. Phase 2 Second Review milestone", "1w | T5,T6", "Upcoming", C_G_BAR_UPCM, (9, 9)),
        ("T8. Unified gated inference pipeline", "3w | T5,T6", "Upcoming", C_G_BAR_UPCM, (10, 12)),
        ("T9. End-to-end testing & benchmarking", "2w | T8", "Upcoming", C_G_BAR_UPCM, (12, 13)),
        ("SECTION", "PHASE 4 \u2014 Final Report & Defense"),
        ("T10. Final thesis, paper draft & live demo", "3w | T9", "Upcoming", C_G_BAR_UPCM, (14, 16)),
    ]

    n_rows = 2 + len(g_tasks)
    n_cols = 3 + 16
    g_shape = s11.shapes.add_table(n_rows, n_cols, Inches(0.38), Inches(1.12), Inches(12.57), Inches(5.05))
    gtbl = g_shape.table
    col_ws = [3.72, 1.05, 1.00] + [0.425] * 16
    for j, cw in enumerate(col_ws):
        gtbl.columns[j].width = Inches(cw)

    # Row 0: Grouped 4-week blocks matching Page 39 pastel header bands
    gtbl.cell(0, 0).merge(gtbl.cell(1, 0))
    gtbl.cell(0, 1).merge(gtbl.cell(1, 1))
    gtbl.cell(0, 2).merge(gtbl.cell(1, 2))
    for j, lbl in [(0, "Task / Activity"), (1, "Dur | Dep"), (2, "Status")]:
        c = gtbl.cell(0, j)
        c.fill.solid(); c.fill.fore_color.rgb = C_G_HEAD_GRAY
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        _set_cell_margins(c, 0.05, 0.04, 0.02, 0.02)
        _set_cell_border(c, "CBD5E1", "4762")
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run(); r.text = lbl
        r.font.name = FONT_SANS; r.font.size = Pt(10.5); r.font.bold = True; r.font.color.rgb = C_BLACK

    blocks = [
        (3, 6, "January", C_G_M1_BG),
        (7, 10, "February", C_G_M2_BG),
        (11, 14, "March", C_G_M3_BG),
        (15, 18, "April", C_G_M4_BG),
    ]
    for c1, c2, blbl, bcol in blocks:
        gtbl.cell(0, c1).merge(gtbl.cell(0, c2))
        c = gtbl.cell(0, c1)
        c.fill.solid(); c.fill.fore_color.rgb = bcol
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        _set_cell_margins(c, 0.02, 0.02, 0.02, 0.02)
        _set_cell_border(c, "CBD5E1", "4762")
        p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = blbl
        r.font.name = FONT_SANS; r.font.size = Pt(10.5); r.font.bold = True; r.font.color.rgb = C_BLACK
        for w_offset, w_idx in enumerate(range(c1, c2 + 1), 1):
            wc = gtbl.cell(1, w_idx)
            wc.fill.solid(); wc.fill.fore_color.rgb = bcol
            wc.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_margins(wc, 0.01, 0.01, 0.01, 0.01)
            _set_cell_border(wc, "CBD5E1", "4762")
            wp = wc.text_frame.paragraphs[0]; wp.alignment = PP_ALIGN.CENTER
            wr = wp.add_run(); wr.text = f"W{w_offset}"
            wr.font.name = FONT_SANS; wr.font.size = Pt(9.2); wr.font.bold = True; wr.font.color.rgb = C_BLACK

    # Task & Section rows
    for r_offset, item in enumerate(g_tasks):
        r_idx = 2 + r_offset
        if item[0] == "SECTION":
            gtbl.cell(r_idx, 0).merge(gtbl.cell(r_idx, n_cols - 1))
            sc = gtbl.cell(r_idx, 0)
            sc.fill.solid(); sc.fill.fore_color.rgb = C_G_SEC_BG
            sc.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_margins(sc, 0.06, 0.04, 0.02, 0.02)
            _set_cell_border(sc, "CBD5E1", "4762")
            sp = sc.text_frame.paragraphs[0]; sp.alignment = PP_ALIGN.LEFT
            sr = sp.add_run(); sr.text = item[1]
            sr.font.name = FONT_SANS; sr.font.size = Pt(9.8); sr.font.bold = True; sr.font.italic = True; sr.font.color.rgb = C_BLACK
        else:
            tname, durdep, st_txt, bar_col, (ws, we) = item
            for j, val in enumerate([tname, durdep, st_txt]):
                c = gtbl.cell(r_idx, j)
                c.fill.solid(); c.fill.fore_color.rgb = C_WHITE
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                _set_cell_margins(c, 0.06, 0.04, 0.02, 0.02)
                _set_cell_border(c, "CBD5E1", "4762")
                p = c.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = p.add_run(); r.text = val
                r.font.name = FONT_SANS; r.font.size = Pt(9.8)
                r.font.bold = (j == 2); r.font.color.rgb = bar_col if j == 2 else C_BLACK
            for w in range(1, 17):
                c = gtbl.cell(r_idx, 2 + w)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                _set_cell_margins(c, 0.01, 0.01, 0.01, 0.01)
                _set_cell_border(c, "CBD5E1", "4762")
                c.fill.solid()
                c.fill.fore_color.rgb = bar_col if (ws <= w <= we) else C_WHITE

    # Subtle status & completion summary strip below Gantt
    gy_leg = 6.32
    for lx, col_c, txt in [
        (0.42, C_G_BAR_DONE, "Completed (Jan W1\u2013W2)"),
        (3.05, C_G_BAR_ONGO, "Ongoing (Jan W3\u2013W4)"),
        (5.55, C_G_BAR_UPCM, "Upcoming (Feb\u2013Apr)"),
    ]:
        sw = s11.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx), Inches(gy_leg + 0.05), Inches(0.28), Inches(0.20))
        sw.fill.solid(); sw.fill.fore_color.rgb = col_c; sw.line.fill.background()
        tb_l = s11.shapes.add_textbox(Inches(lx + 0.34), Inches(gy_leg), Inches(2.5), Inches(0.32))
        rl = tb_l.text_frame.paragraphs[0].add_run()
        rl.text = txt; rl.font.name = FONT_SERIF; rl.font.size = Pt(11); rl.font.color.rgb = C_BLACK

    tb_sum = s11.shapes.add_textbox(Inches(7.90), Inches(gy_leg), Inches(5.05), Inches(0.36))
    ps = tb_sum.text_frame.paragraphs[0]; ps.alignment = PP_ALIGN.RIGHT
    rs = ps.add_run()
    rs.text = "Overall Status: ~65% Done (Phase 1+Audit) | Tentative Jan\u2013Apr"
    rs.font.name = FONT_SERIF; rs.font.size = Pt(10.5); rs.font.italic = True; rs.font.color.rgb = C_FOOTER

    # =========================================================================
    # SLIDE 12: CHALLENGES AND PROPOSED SOLUTIONS
    # =========================================================================
    s12 = _new_slide(prs, 12, "CHALLENGES & PROPOSED SOLUTIONS")
    _add_table(s12, 0.55, 1.30, 12.2, 5.25,
               ["Challenge", "Root Cause / Observation", "Proposed Phase 2 Solution"],
               [
                   ["Motion noise triggers 78\u201384% false alarms", "Corrupted R-peaks inflate Noise CVNN (0.321) above AF (0.250)", "Combine tau=0.49 gate with raw-waveform SQIs before peak detection"],
                   ["XGBoost MIT-BIH sensitivity = 56.6%", "Probability calibration shift at 0.50 cutoff (AUC stays 0.9365)", "Unify MIT-BIH HRV formulas & apply Platt/isotonic calibration"],
                   ["Fold 1 AUC dip (0.77\u20130.80 vs >0.95)", "Patient P1 regular AF (124.4 ms) & high-RSA NSR (161.3 ms)", "Keep honest GroupKFold reporting; inspect P-wave/f-wave cues"],
                   ["Partial local CACHET copy & CSV drift", "14 signal-only subjects locally; 4 coded rate feats uncached", "Preserve cached 23-subject CSVs until full archive is mounted"],
                   ["Standalone evaluation scripts", "Quality gate, Noise FP & MIT-BIH are separate modules", "Integrate into one reproducible CLI inference & test workflow"],
               ],
               col_widths=[3.45, 4.15, 4.60], font_size=12.5, head_size=13.5)

    # =========================================================================
    # SLIDE 13: EXPECTED FINAL OUTCOME
    # =========================================================================
    s13 = _new_slide(prs, 13, "EXPECTED FINAL OUTCOME")
    _add_bullets(s13, 0.68, 1.32, 6.85, 5.3, [
        "Verified 3-model benchmark (SVM, XGBoost, Logistic Regression) on CACHET-CADB & MIT-BIH AFDB",
        "Calibrated cross-database thresholds preserving both high AUC (0.936) and balanced sensitivity",
        "Unified quality-gated pipeline classifying segments into AF, Non-AF, or Poor-Signal-Rejected",
        "Complete contextual & physiological false-positive analysis report",
        "Final B.Tech thesis, IEEE paper draft, and live end-to-end project demonstration",
    ], font_size=17.5, space_after=14)

    _add_picture_fit(s13, os.path.join(FIG_DIR, "quality_gate_curve.png"), 7.75, 1.35, 5.05, 4.10)
    cap13 = s13.shapes.add_textbox(Inches(7.75), Inches(5.55), Inches(5.05), Inches(0.55))
    p13 = cap13.text_frame.paragraphs[0]; p13.alignment = PP_ALIGN.CENTER
    r13 = p13.add_run(); r13.text = "Signal-Quality Gate operating curve (tau = 0.49)"
    r13.font.name = FONT_SERIF; r13.font.size = Pt(11.5); r13.font.italic = True; r13.font.color.rgb = C_FOOTER

    # =========================================================================
    # SLIDE 14: CONCLUSION AND NEXT STEPS (Exact Pages 42–43 format)
    # =========================================================================
    s14 = _new_slide(prs, 14, "CONCLUSION & NEXT STEPS")
    _add_bullets(s14, 0.72, 1.32, 11.85, 5.4, [
        ("Phase 1 Foundation Complete:", "Subject-independent 10-feature HRV pipeline reaches AUC 0.932 (SVM) and 0.923 (XGBoost) on CACHET-CADB and 0.936 on 79,919 MIT-BIH windows"),
        ("Core Research Finding:", "Noisy segments cause 7\u201310\u00d7 more false alarms than clean NSR; Signal-Quality Gate (\u03c4=0.49) rejects 41.2% of noise while retaining 80.3% AF sensitivity"),
        ("Immediate Next (W3\u2013W4):", "Execute train_logreg.py and harmonize MIT-BIH HRV definitions with hrv_features.py"),
        ("Phase 2 Core (W5\u2013W9):", "Calibrate XGBoost probabilities, evaluate raw-waveform SQIs, and integrate gated inference ahead of Phase 2 Second Review"),
        ("Final Delivery (W10\u2013W16):", "Complete end-to-end regression testing, final thesis compilation, and project defense"),
    ], font_size=18.0, space_after=14)

    # =========================================================================
    # SLIDE 15: THANK YOU (Exact Page 47 format)
    # =========================================================================
    s15 = _new_slide(prs, 15, title=None, show_footer=False)
    tb_ty = s15.shapes.add_textbox(Inches(1.5), Inches(3.0), Inches(10.333), Inches(1.2))
    pty = tb_ty.text_frame.paragraphs[0]; pty.alignment = PP_ALIGN.CENTER
    rty = pty.add_run(); rty.text = "THANK YOU"
    rty.font.name = FONT_SERIF; rty.font.size = Pt(42); rty.font.bold = True; rty.font.color.rgb = C_BLACK

    prs.save(out_path)
    print(f"[SUCCESS] Rebuilt Phase 2 First Review PPTX in exact Phase 1 style -> {out_path}")
    return out_path


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else OUT_PPTX
    build_presentation(out)
