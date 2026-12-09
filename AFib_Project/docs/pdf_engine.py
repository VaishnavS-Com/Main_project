"""Shared ReportLab textbook engine with automatic Table of Contents,
cover pages, running headers/footers, code blocks, equation boxes,
callouts, tables, and aspect-ratio-safe figure embedding.
"""
from __future__ import annotations

import os
import textwrap
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(DOCS_DIR)
FIG_DIR = os.path.join(PROJECT_DIR, "reports", "figures")
DIAG_DIR = os.path.join(DOCS_DIR, "diagrams")

# Palette
C_PRIMARY = colors.HexColor("#1E3A8A")
C_SECONDARY = colors.HexColor("#0284C7")
C_ACCENT = colors.HexColor("#0F766E")
C_DARK = colors.HexColor("#0F172A")
C_MUTED = colors.HexColor("#475569")
C_LIGHT_BG = colors.HexColor("#F8FAFC")
C_CARD_BG = colors.HexColor("#F1F5F9")
C_BORDER = colors.HexColor("#CBD5E1")
C_CODE_BG = colors.HexColor("#F1F5F9")
C_EQ_BG = colors.HexColor("#EFF6FF")

CALLOUT_STYLES = {
    "info": (colors.HexColor("#EFF6FF"), colors.HexColor("#0284C7"), "#0369A1"),
    "success": (colors.HexColor("#ECFDF5"), colors.HexColor("#10B981"), "#047857"),
    "warn": (colors.HexColor("#FFFBEB"), colors.HexColor("#F59E0B"), "#B45309"),
    "alert": (colors.HexColor("#FEF2F2"), colors.HexColor("#EF4444"), "#B91C1C"),
    "viva": (colors.HexColor("#F5F3FF"), colors.HexColor("#7C3AED"), "#5B21B6"),
}

PAGE_W, PAGE_H = letter
MARGIN = 52
CONTENT_W = PAGE_W - 2 * MARGIN


def build_styles():
    base = getSampleStyleSheet()
    s = {
        "CoverTag": ParagraphStyle(
            "CoverTag", fontName="Helvetica-Bold", fontSize=10, leading=14,
            textColor=colors.white, alignment=1,
        ),
        "CoverTitle": ParagraphStyle(
            "CoverTitle", fontName="Helvetica-Bold", fontSize=20, leading=25,
            textColor=C_PRIMARY, alignment=1, spaceAfter=8,
        ),
        "CoverVol": ParagraphStyle(
            "CoverVol", fontName="Helvetica-Bold", fontSize=14, leading=18,
            textColor=C_SECONDARY, alignment=1, spaceAfter=10,
        ),
        "CoverSub": ParagraphStyle(
            "CoverSub", fontName="Helvetica", fontSize=10.5, leading=15,
            textColor=C_MUTED, alignment=1, spaceAfter=16,
        ),
        "H1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold",
            fontSize=15, leading=19, textColor=C_PRIMARY,
            spaceBefore=12, spaceAfter=6, keepWithNext=True,
        ),
        "H2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=11.8, leading=15, textColor=C_SECONDARY,
            spaceBefore=10, spaceAfter=4, keepWithNext=True,
        ),
        "H3": ParagraphStyle(
            "H3", parent=base["Heading3"], fontName="Helvetica-Bold",
            fontSize=10.2, leading=13.5, textColor=C_DARK,
            spaceBefore=7, spaceAfter=3, keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.4, leading=13.5, textColor=C_DARK, spaceAfter=5,
        ),
        "Bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.2, leading=13.0, textColor=C_DARK,
            leftIndent=14, firstLineIndent=-9, spaceAfter=2.5,
        ),
        "CalloutTitle": ParagraphStyle(
            "CalloutTitle", fontName="Helvetica-Bold", fontSize=9.0, leading=12,
        ),
        "CalloutText": ParagraphStyle(
            "CalloutText", fontName="Helvetica", fontSize=8.8, leading=12.5,
            textColor=C_DARK,
        ),
        "Code": ParagraphStyle(
            "Code", fontName="Courier", fontSize=7.7, leading=10.2,
            textColor=C_DARK,
        ),
        "Eq": ParagraphStyle(
            "Eq", fontName="Courier-Bold", fontSize=9.2, leading=13,
            textColor=C_PRIMARY, alignment=1,
        ),
        "EqNote": ParagraphStyle(
            "EqNote", fontName="Helvetica", fontSize=8.4, leading=11.5,
            textColor=C_MUTED, alignment=1,
        ),
        "TableHead": ParagraphStyle(
            "TableHead", fontName="Helvetica-Bold", fontSize=8.3, leading=10.5,
            textColor=colors.white, alignment=0,
        ),
        "TableCell": ParagraphStyle(
            "TableCell", fontName="Helvetica", fontSize=8.0, leading=10.8,
            textColor=C_DARK,
        ),
        "Caption": ParagraphStyle(
            "Caption", fontName="Helvetica-Oblique", fontSize=8.2, leading=11,
            textColor=C_MUTED, alignment=1, spaceBefore=3, spaceAfter=8,
        ),
        "TOCHead": ParagraphStyle(
            "TOCHead", fontName="Helvetica-Bold", fontSize=14, leading=18,
            textColor=C_PRIMARY, spaceAfter=8,
        ),
        "TOC0": ParagraphStyle(
            "TOC0", fontName="Helvetica-Bold", fontSize=9.5, leading=13,
            textColor=C_PRIMARY, leftIndent=0, firstLineIndent=0, spaceBefore=4,
        ),
        "TOC1": ParagraphStyle(
            "TOC1", fontName="Helvetica", fontSize=8.6, leading=11.5,
            textColor=C_DARK, leftIndent=14, firstLineIndent=0, spaceBefore=1,
        ),
    }
    return s


class TextbookDoc(BaseDocTemplate):
    """DocTemplate that automatically feeds H1/H2 headings into TableOfContents."""

    def __init__(self, filename, vol_label="", vol_title="", **kw):
        super().__init__(filename, pagesize=letter,
                         leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=MARGIN + 8, bottomMargin=MARGIN + 4, **kw)
        self.vol_label = vol_label
        self.vol_title = vol_title
        self._bookmark_idx = 0

        frame = Frame(self.leftMargin, self.bottomMargin,
                      CONTENT_W, PAGE_H - self.topMargin - self.bottomMargin,
                      id="normal")
        self.addPageTemplates([
            PageTemplate(id="Cover", frames=[frame], onPage=self._on_cover),
            PageTemplate(id="Body", frames=[frame], onPage=self._on_body),
        ])

    def _on_cover(self, canvas, doc):
        canvas.saveState()
        canvas.setFillColor(C_PRIMARY)
        canvas.rect(0, PAGE_H - 18, PAGE_W, 18, fill=1, stroke=0)
        canvas.setFillColor(C_SECONDARY)
        canvas.rect(0, 0, PAGE_W, 12, fill=1, stroke=0)
        canvas.restoreState()

    def _on_body(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(C_MUTED)
        canvas.drawString(
            MARGIN, PAGE_H - 34,
            "Atrial Fibrillation Detection Using ECG Signals — Complete Technical Learning & Implementation Guide"
        )
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 34, self.vol_label)
        canvas.setStrokeColor(C_BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, PAGE_H - 40, PAGE_W - MARGIN, PAGE_H - 40)

        canvas.line(MARGIN, 42, PAGE_W - MARGIN, 42)
        canvas.drawString(MARGIN, 29, f"{self.vol_title}  |  B.Tech AI & DS Project Textbook")
        canvas.drawRightString(PAGE_W - MARGIN, 29, f"Page {doc.page}")
        canvas.restoreState()

    def handle_documentBegin(self):
        self._bookmark_idx = 0
        super().handle_documentBegin()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            sname = flowable.style.name
            text = escape(flowable.getPlainText())
            if sname == "H1":
                key = f"bk_{self._bookmark_idx}"
                self._bookmark_idx += 1
                self.canv.bookmarkPage(key)
                self.notify("TOCEntry", (0, text, self.page, key))
            elif sname == "H2":
                key = f"bk_{self._bookmark_idx}"
                self._bookmark_idx += 1
                self.canv.bookmarkPage(key)
                self.notify("TOCEntry", (1, text, self.page, key))


def add_cover(story, s, vol_num: int, vol_title: str, subtitle: str, scope_items: list[str]):
    from reportlab.platypus import NextPageTemplate
    story.append(Spacer(1, 0.7 * inch))

    banner = Table(
        [[Paragraph(f"VOLUME {vol_num} OF 6  |  COMPLETE PROJECT TEXTBOOK", s["CoverTag"])]],
        colWidths=[CONTENT_W],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_PRIMARY),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(banner)
    story.append(Spacer(1, 18))

    story.append(Paragraph(
        "ATRIAL FIBRILLATION DETECTION USING ECG SIGNALS –<br/>"
        "COMPLETE TECHNICAL LEARNING AND IMPLEMENTATION GUIDE",
        s["CoverTitle"],
    ))
    story.append(Paragraph(f"Volume {vol_num}: {vol_title}", s["CoverVol"]))
    story.append(Paragraph(subtitle, s["CoverSub"]))
    story.append(HRFlowable(width="100%", thickness=1, color=C_BORDER, spaceAfter=14))

    meta_rows = [
        [Paragraph("<b>Project Title</b>", s["TableCell"]),
         Paragraph("HRV Feature Extraction &amp; Context-Aware False Positive Analysis for AF Detection", s["TableCell"])],
        [Paragraph("<b>Program / Course</b>", s["TableCell"]),
         Paragraph("B.Tech Artificial Intelligence &amp; Data Science (ADD 415 Project)", s["TableCell"])],
        [Paragraph("<b>Project Team</b>", s["TableCell"]),
         Paragraph("Vaishnav Sooryanarayanan (SPT23AD051), Ardhra Ashtamoorthy KM (SPT23AD016), Gopikrishnan KV (SPT23AD029)", s["TableCell"])],
        [Paragraph("<b>Project Guide</b>", s["TableCell"]),
         Paragraph("Ms. Sreeja P, Associate Professor, Department of AI &amp; Data Science (SIMAT)", s["TableCell"])],
        [Paragraph("<b>Datasets</b>", s["TableCell"]),
         Paragraph("CACHET-CADB (Wearable, 1024->256 Hz, 23 usable subjects, 1,602 segments) &amp; MIT-BIH AFDB (23 records, 79,919 windows)", s["TableCell"])],
        [Paragraph("<b>Implemented Stack</b>", s["TableCell"]),
         Paragraph("Python 3.13.7 | NumPy, Pandas, SciPy, NeuroKit2, WFDB, scikit-learn (SVM/SMOTE/GroupKFold), XGBoost, mRMR", s["TableCell"])],
    ]
    mt = Table(meta_rows, colWidths=[1.55 * inch, CONTENT_W - 1.55 * inch])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), C_CARD_BG),
        ("BACKGROUND", (1, 0), (1, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.8, C_PRIMARY),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(mt)
    story.append(Spacer(1, 16))

    scope_html = "<br/>".join([f"&#8226; {escape(item)}" for item in scope_items])
    add_callout(story, s, f"WHAT YOU WILL MASTER IN VOLUME {vol_num}", scope_html, kind="info", raw_html=True)

    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())

    # Table of Contents page
    story.append(Paragraph("Table of Contents", s["TOCHead"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=C_PRIMARY, spaceAfter=8))
    toc = TableOfContents()
    toc.levelStyles = [s["TOC0"], s["TOC1"]]
    toc.dotsMinLevel = 0
    story.append(toc)
    story.append(PageBreak())


def add_chapter(story, s, num: int, title: str):
    story.append(Paragraph(f"Chapter {num}: {escape(title)}", s["H1"]))


def add_section(story, s, sec_num: str, title: str):
    story.append(Paragraph(f"{escape(sec_num)} {escape(title)}", s["H2"]))


def add_subsection(story, s, title: str):
    story.append(Paragraph(escape(title), s["H3"]))


def add_p(story, s, html_text: str):
    story.append(Paragraph(html_text, s["Body"]))


def add_b(story, s, html_text: str):
    story.append(Paragraph(f"&#8226; {html_text}", s["Bullet"]))


def add_callout(story, s, title: str, text: str, kind: str = "info", raw_html: bool = False):
    bg, bdr, tc = CALLOUT_STYLES.get(kind, CALLOUT_STYLES["info"])
    body = text if raw_html else escape(text)
    tp = Paragraph(f"<font color='{tc}'><b>{escape(title)}</b></font>", s["CalloutTitle"])
    cp = Paragraph(body, s["CalloutText"])
    t = Table([[tp], [cp]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 4, bdr),
        ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(KeepTogether([t, Spacer(1, 6)]))


def add_code(story, s, code: str, caption: str | None = None, wrap_cols: int = 86):
    wrapped_lines = []
    for line in code.rstrip().splitlines():
        if len(line) <= wrap_cols:
            wrapped_lines.append(line)
        else:
            wrapped = textwrap.wrap(
                line, width=wrap_cols, subsequent_indent="    ",
                break_long_words=True, break_on_hyphens=False,
            )
            wrapped_lines.extend(wrapped if wrapped else [""])
    # Split long code blocks into chunks of <=36 lines so ReportLab never hits LayoutError
    chunk_size = 36
    for i in range(0, len(wrapped_lines), chunk_size):
        chunk = wrapped_lines[i:i + chunk_size]
        html = "<br/>".join(escape(ln).replace(" ", "&nbsp;") if ln else "&nbsp;" for ln in chunk)
        tbl = Table([[Paragraph(html, s["Code"])]], colWidths=[CONTENT_W])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), C_CODE_BG),
            ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
            ("LINEBEFORE", (0, 0), (0, -1), 3, C_SECONDARY),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 2))
    if caption:
        story.append(Paragraph(escape(caption), s["Caption"]))
    else:
        story.append(Spacer(1, 4))


def add_equation(story, s, eq_text: str, note: str | None = None):
    rows = [[Paragraph(escape(eq_text), s["Eq"])]]
    if note:
        rows.append([Paragraph(escape(note), s["EqNote"])])
    tbl = Table(rows, colWidths=[CONTENT_W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_EQ_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, C_SECONDARY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(KeepTogether([tbl, Spacer(1, 6)]))


def add_table(story, s, headers: list[str], rows: list[list[str]],
              col_widths: list[float] | None = None, raw_html: bool = True):
    if col_widths is None:
        col_widths = [CONTENT_W / len(headers)] * len(headers)
    h_cells = [Paragraph(h if raw_html else escape(h), s["TableHead"]) for h in headers]
    body_rows = [
        [Paragraph(str(c) if raw_html else escape(str(c)), s["TableCell"]) for c in r]
        for r in rows
    ]
    tbl = Table([h_cells] + body_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_PRIMARY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.7, C_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 7))


def add_figure(story, s, path: str, caption: str, max_w: float = CONTENT_W, max_h: float = 3.8 * inch):
    if not os.path.isfile(path):
        add_callout(story, s, "Missing Figure", f"Figure not found at: {path}", kind="warn")
        return
    with PILImage.open(path) as im:
        pw, ph = im.size
    ratio = ph / pw
    w = min(max_w, CONTENT_W)
    h = w * ratio
    if h > max_h:
        h = max_h
        w = h / ratio
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    story.append(KeepTogether([img, Paragraph(escape(caption), s["Caption"])]))


def build_volume(pdf_name: str, vol_num: int, vol_title: str, subtitle: str,
                 scope_items: list[str], populate_fn):
    out_path = os.path.join(DOCS_DIR, pdf_name)
    s = build_styles()
    doc = TextbookDoc(
        out_path,
        vol_label=f"Volume {vol_num} of 6",
        vol_title=f"Vol {vol_num}: {vol_title}",
        title=f"AFib Detection Guide - Vol {vol_num}: {vol_title}",
        author="Vaishnav Sooryanarayanan et al.",
    )
    story = []
    add_cover(story, s, vol_num, vol_title, subtitle, scope_items)
    populate_fn(story, s)
    doc.multiBuild(story)
    print(f"[BUILT] {out_path}")
    return out_path
