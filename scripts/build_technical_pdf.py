#!/usr/bin/env python3
# ruff: noqa: E701, E702
"""生成 Research Assistant 比赛技术文档 PDF（<= 30 页）。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus import Image as RLImage
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pdf"
TMP_DIR = ROOT / "tmp" / "pdfs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "Research_Assistant_Technical_Document_v1.2.pdf"

FONT_REGULAR = Path(r"C:\Windows\Fonts\Deng.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\Dengb.ttf")
FONT_MONO = Path(r"C:\Windows\Fonts\consola.ttf")
if not FONT_REGULAR.exists() or not FONT_BOLD.exists():
    raise SystemExit("未找到 DengXian 中文字体，请修改脚本中的字体路径。")
pdfmetrics.registerFont(TTFont("RA", str(FONT_REGULAR)))
pdfmetrics.registerFont(TTFont("RA-Bold", str(FONT_BOLD)))
pdfmetrics.registerFont(TTFont("RA-Mono", str(FONT_MONO if FONT_MONO.exists() else FONT_REGULAR)))
pdfmetrics.registerFontFamily("RA", normal="RA", bold="RA-Bold", italic="RA", boldItalic="RA-Bold")
pdfmetrics.registerFontFamily("RA-Bold", normal="RA-Bold", bold="RA-Bold", italic="RA-Bold", boldItalic="RA-Bold")

INK = HexColor("#1E1C18")
MUTED = HexColor("#5F665F")
FAINT = HexColor("#858C84")
TEAL = HexColor("#0F6B5C")
TEAL_DARK = HexColor("#0A4F45")
TEAL_SOFT = HexColor("#EAF4F0")
TEAL_PALE = HexColor("#F4F9F7")
WARM = HexColor("#B45309")
WARM_SOFT = HexColor("#FFF4E5")
LINE = HexColor("#D8E2DD")
PAPER = HexColor("#FBF9F4")
WHITE = colors.white

PAGE_W, PAGE_H = A4
LEFT, RIGHT, TOP, BOTTOM = 46, 46, 62, 45
FRAME_W = PAGE_W - LEFT - RIGHT
styles = getSampleStyleSheet()

def st(name, **kw):
    base = dict(fontName="RA", fontSize=10.0, leading=15.8, textColor=INK, spaceAfter=4)
    base.update(kw)
    return ParagraphStyle(name, **base)

S = {
    "Body": st("Body", alignment=TA_JUSTIFY, spaceAfter=4.5),
    "BodyLeft": st("BodyLeft", alignment=TA_LEFT, spaceAfter=4.2),
    "Small": st("Small", fontSize=8.3, leading=12.4, textColor=MUTED, spaceAfter=2),
    "H1": st("H1", fontName="RA-Bold", fontSize=17, leading=22, textColor=TEAL_DARK, spaceBefore=4, spaceAfter=7, keepWithNext=1),
    "H2": st("H2", fontName="RA-Bold", fontSize=12.2, leading=17, textColor=INK, spaceBefore=9, spaceAfter=4, keepWithNext=1),
    "H3": st("H3", fontName="RA-Bold", fontSize=10.4, leading=15, textColor=TEAL, spaceBefore=6, spaceAfter=3, keepWithNext=1),
    "Bullet": st("Bullet", fontSize=9.6, leading=14.8, leftIndent=14, bulletIndent=3, spaceAfter=2.5, alignment=TA_LEFT, bulletFontName="RA", bulletFontSize=8.6),
    "Caption": st("Caption", fontSize=8.2, leading=11.4, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8),
    "TableCell": st("TableCell", fontSize=8.2, leading=11.7, spaceAfter=0),
    "TableHead": st("TableHead", fontName="RA-Bold", fontSize=8.0, leading=11.0, textColor=WHITE, spaceAfter=0),
    "TableSmall": st("TableSmall", fontSize=7.6, leading=10.6, spaceAfter=0),
    "CalloutTitle": st("CalloutTitle", fontName="RA-Bold", fontSize=9.0, leading=12.5, textColor=TEAL_DARK, spaceAfter=2),
    "CalloutBody": st("CalloutBody", fontSize=9.0, leading=13.4, textColor=INK, spaceAfter=0),
    "CoverKicker": st("CoverKicker", fontName="RA-Bold", fontSize=9.2, leading=13, textColor=TEAL, alignment=TA_LEFT),
    "CoverTitle": st("CoverTitle", fontName="RA-Bold", fontSize=31, leading=38, textColor=TEAL_DARK, alignment=TA_LEFT, spaceAfter=5),
    "CoverSubtitle": st("CoverSubtitle", fontName="RA-Bold", fontSize=20.5, leading=29, textColor=INK, alignment=TA_LEFT, spaceAfter=8),
    "CoverDesc": st("CoverDesc", fontSize=11.2, leading=19, textColor=MUTED, alignment=TA_LEFT),
    "CoverURLMeta": st("CoverURLMeta", fontName="RA-Bold", fontSize=8.2, leading=11, textColor=TEAL, alignment=TA_LEFT),
    "CoverURL": st("CoverURL", fontName="RA-Bold", fontSize=21.5, leading=29, textColor=TEAL_DARK, alignment=TA_LEFT),
    "MetaLabel": st("MetaLabel", fontName="RA-Bold", fontSize=8.0, leading=11, textColor=TEAL_DARK),
    "MetaValue": st("MetaValue", fontSize=8.4, leading=11.6, textColor=INK),
    "TOCTitle": st("TOCTitle", fontName="RA-Bold", fontSize=18, leading=24, textColor=TEAL_DARK, spaceAfter=10),
}

def P(text, style="Body"):
    return Paragraph(text, S[style])

def bullet(text):
    return Paragraph(text, S["Bullet"], bulletText="•")

def h1(text):
    return Paragraph(text, S["H1"])

def h2(text):
    return Paragraph(text, S["H2"])

def h3(text):
    return Paragraph(text, S["H3"])

def caption(text):
    return Paragraph(text, S["Caption"])

def make_table(rows, widths, *, header=True, small=False, align_center_cols=()):
    body_style = S["TableSmall"] if small else S["TableCell"]
    head_style = S["TableHead"] if not small else st("TableHeadSmall", fontName="RA-Bold", fontSize=7.4, leading=10.2, textColor=WHITE, spaceAfter=0)
    cooked = []
    for r_idx, row in enumerate(rows):
        line = []
        style = head_style if header and r_idx == 0 else body_style
        for cell in row:
            line.append(cell if isinstance(cell, Flowable) else Paragraph(str(cell), style))
        cooked.append(line)
    table = Table(cooked, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    cmds = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LINEBELOW", (0, 0), (-1, -1), 0.35, LINE),
        ("BOX", (0, 0), (-1, -1), 0.55, LINE),
    ]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), TEAL_DARK), ("BOX", (0, 0), (-1, 0), 0.55, TEAL_DARK)]
    if len(cooked) > 1:
        cmds.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, TEAL_PALE]))
    for col in align_center_cols:
        cmds.append(("ALIGN", (col, 0), (col, -1), "CENTER"))
    table.setStyle(TableStyle(cmds))
    return table

def callout(title, body, *, accent=TEAL, bg=TEAL_PALE):
    inner = Table([[Paragraph(title, S["CalloutTitle"])], [Paragraph(body, S["CalloutBody"])]], colWidths=[FRAME_W - 14])
    inner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1), ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 8), ("LINEBEFORE", (0, 0), (0, -1), 3, accent),
        ("BOX", (0, 0), (-1, -1), 0.4, LINE),
    ]))
    return inner

# ── 图示 Flowable ──────────────────────────────────────────────────────────
DIAG_TITLE = ParagraphStyle("DiagTitle", fontName="RA-Bold", fontSize=7.8, leading=9.8, textColor=INK, alignment=TA_CENTER)
DIAG_SUB = ParagraphStyle("DiagSub", fontName="RA", fontSize=6.6, leading=8.3, textColor=MUTED, alignment=TA_CENTER)
DIAG_LAYER = ParagraphStyle("DiagLayer", fontName="RA-Bold", fontSize=7.5, leading=9.2, textColor=TEAL_DARK, alignment=TA_CENTER)

def draw_box(c, x, y, w, h, title, subtitle="", *, fill=WHITE, stroke=LINE, title_style=DIAG_TITLE):
    c.saveState()
    c.setFillColor(fill); c.setStrokeColor(stroke); c.setLineWidth(0.8)
    c.roundRect(x, y, w, h, 5, stroke=1, fill=1)
    p = Paragraph(title, title_style); tw, th = p.wrap(w - 8, h - 4)
    if subtitle:
        sp = Paragraph(subtitle, DIAG_SUB); sw, sh = sp.wrap(w - 8, h - 4)
        total = th + sh + 1; top = y + (h + total) / 2
        p.drawOn(c, x + (w - tw) / 2, top - th)
        sp.drawOn(c, x + (w - sw) / 2, top - th - sh - 1)
    else:
        p.drawOn(c, x + (w - tw) / 2, y + (h - th) / 2)
    c.restoreState()

def arrow(c, x1, y1, x2, y2, *, color=TEAL, width=1.0, dashed=False):
    import math
    c.saveState(); c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(width)
    if dashed: c.setDash(3, 2.5)
    else: c.setDash()
    c.line(x1, y1, x2, y2)
    angle = math.atan2(y2 - y1, x2 - x1); size = 5
    p = c.beginPath(); p.moveTo(x2, y2)
    p.lineTo(x2 - size * math.cos(angle - 0.45), y2 - size * math.sin(angle - 0.45))
    p.lineTo(x2 - size * math.cos(angle + 0.45), y2 - size * math.sin(angle + 0.45))
    p.close(); c.drawPath(p, stroke=0, fill=1); c.restoreState()

class SystemArchitectureDiagram(Flowable):
    def __init__(self, width, height=292):
        super().__init__(); self.width, self.height = width, height
    def wrap(self, aw, ah):
        return self.width, self.height
    def draw(self):
        c = self.canv; c.saveState()
        c.setFillColor(HexColor("#FBFDFC")); c.setStrokeColor(LINE); c.setLineWidth(0.6)
        c.roundRect(0, 0, self.width, self.height, 7, stroke=1, fill=1)
        c.setFont("RA-Bold", 8.0); c.setFillColor(TEAL_DARK)
        c.drawString(12, self.height - 17, "总体架构：交互层、服务与编排层、能力与数据层解耦")
        layers = [
            (208, "交互层", [("科研工作台", "文献库 / 版本对比 / 推荐"), ("双语阅读器", "标题树 / KaTeX / 原文定位"), ("对话 · 图谱 · 写作", "SSE 轨迹 / 引用图 / 图表")]),
            (119, "服务与编排层", [("FastAPI + SSE", "REST / 流式事件 / 健康检查"), ("LangGraph Multi-Agent", "Supervisor / DAG / Reflection"), ("Verifier + Guardrails", "引用、数值、注入与权限校验")]),
            (30, "能力与数据层", [("DocIR 解析", "XY-Cut / OCR / 公式表格"), ("Hybrid RAG", "Dense + BM25 / RRF / Rerank"), ("向量与存储", "memory / Qdrant / Chroma / pgvector"), ("工具与外部 API", "arXiv / Crossref / S2 / GitHub"), ("LLM Adapter", "OpenAI Compatible / 降级 / Mock")]),
        ]
        for y, label, boxes in layers:
            draw_box(c, 10, y, 44, 58, label, "", fill=TEAL_SOFT, stroke=HexColor("#CFE2DA"), title_style=DIAG_LAYER)
            x0 = 64; gap = 8 if len(boxes) == 3 else 7
            bw = (self.width - x0 - 10 - gap * (len(boxes) - 1)) / len(boxes)
            for i, (title, sub) in enumerate(boxes):
                draw_box(c, x0 + i * (bw + gap), y, bw, 58, title, sub, fill=WHITE if len(boxes) == 3 else HexColor("#FAFCFB"), stroke=HexColor("#CBDDD6"))
        arrow(c, self.width / 2, 208, self.width / 2, 182)
        arrow(c, self.width / 2, 119, self.width / 2, 93)
        c.setFont("RA", 6.8); c.setFillColor(MUTED)
        c.drawRightString(self.width - 12, 12, "统一协议：REST / SSE  ·  证据锚点：doc_id + block_id + page + bbox")
        c.restoreState()

class AgentFlowDiagram(Flowable):
    def __init__(self, width, height=236):
        super().__init__(); self.width, self.height = width, height
    def wrap(self, aw, ah):
        return self.width, self.height
    def draw(self):
        c = self.canv; c.saveState()
        c.setStrokeColor(LINE); c.setFillColor(HexColor("#FBFDFC")); c.roundRect(0, 0, self.width, self.height, 7, stroke=1, fill=1)
        c.setFont("RA-Bold", 8.0); c.setFillColor(TEAL_DARK)
        c.drawString(12, self.height - 17, "LangGraph Agent 状态机与 DAG 反思回路")
        draw_box(c, 12, 170, 66, 36, "用户请求", "问题 / 附件")
        draw_box(c, 92, 170, 86, 36, "Supervisor", "指令 + 规则 + LLM 兜底", fill=TEAL_SOFT)
        draw_box(c, 206, 181, 72, 31, "Clarify", "澄清 / 快速响应")
        draw_box(c, 206, 128, 72, 36, "Specialist", "六类专业 Agent")
        draw_box(c, 206, 66, 72, 36, "Planner", "任务 DAG 生成")
        draw_box(c, 310, 62, 82, 44, "Executor", "拓扑分层 + 并发执行", fill=TEAL_SOFT)
        draw_box(c, 410, 116, 80, 40, "Verifier", "锚点 / 引文 / 数值")
        draw_box(c, 410, 176, 80, 34, "Responder", "答案 + 证据清单")
        draw_box(c, 310, 142, 82, 38, "Reflector", "定位问题 / 重规划")
        arrow(c, 78, 188, 92, 188); arrow(c, 178, 188, 206, 195); arrow(c, 178, 185, 206, 146); arrow(c, 178, 181, 206, 84)
        arrow(c, 278, 84, 310, 84); arrow(c, 392, 84, 425, 116); arrow(c, 278, 146, 410, 140, dashed=True)
        arrow(c, 450, 156, 456, 176)
        c.setFont("RA", 6.5); c.setFillColor(MUTED); c.drawString(438, 163, "通过")
        arrow(c, 410, 136, 351, 142, color=WARM, dashed=True)
        c.setFillColor(WARM); c.drawString(370, 129, "未通过")
        arrow(c, 310, 154, 242, 146, color=WARM, dashed=True); arrow(c, 310, 148, 242, 88, color=WARM, dashed=True)
        c.setFillColor(MUTED); c.setFont("RA", 7.0)
        c.drawString(12, 27, "虚线：反思重跑 / 证据复核；HITL 开启时在 Executor 前挂起等待人工批准。")
        c.setFont("RA", 6.4); c.setFillColor(FAINT); c.drawRightString(self.width - 12, 27, "输出：可审计轨迹，不暴露私有思维链")
        c.restoreState()

class RagPipelineDiagram(Flowable):
    def __init__(self, width, height=188):
        super().__init__(); self.width, self.height = width, height
    def wrap(self, aw, ah):
        return self.width, self.height
    def draw(self):
        c = self.canv; c.saveState()
        c.setStrokeColor(LINE); c.setFillColor(HexColor("#FBFDFC")); c.roundRect(0, 0, self.width, self.height, 7, stroke=1, fill=1)
        c.setFont("RA-Bold", 8.0); c.setFillColor(TEAL_DARK)
        c.drawString(12, self.height - 17, "抗幻觉 RAG 主链路：改写、双路召回、融合、重排与证据输出")
        bw, gap, x0, ys = 68, 10, 12, 122
        steps = [(x0, "Query", "原始问题"), (x0 + (bw + gap), "Query Plan", "改写 / 意图 / 过滤"), (x0 + 2 * (bw + gap), "Dense", "向量 ANN"), (x0 + 3 * (bw + gap), "RRF", "名次融合"), (x0 + 4 * (bw + gap), "Rerank", "深度 / 启发式"), (x0 + 5 * (bw + gap), "Evidence", "Top-K + 锚点")]
        for x, title, sub in steps:
            if title == "Dense":
                draw_box(c, x, ys + 26, bw, 34, "Dense", "向量 ANN", fill=TEAL_SOFT)
                draw_box(c, x, ys - 24, bw, 34, "Sparse", "BM25 词法", fill=WARM_SOFT)
            else:
                draw_box(c, x, ys, bw, 38, title, sub, fill=TEAL_SOFT if title in ("RRF", "Rerank") else WHITE)
        for i in range(5):
            if i == 1:
                arrow(c, x0 + 2 * (bw + gap) - gap, ys + 19, x0 + 2 * (bw + gap), ys + 43)
                arrow(c, x0 + 2 * (bw + gap) - gap, ys + 19, x0 + 2 * (bw + gap), ys - 7)
            else:
                arrow(c, x0 + i * (bw + gap) + bw, ys + 19, x0 + (i + 1) * (bw + gap), ys + 19)
        draw_box(c, 12, 46, self.width - 24, 30, "过滤退路", "严格元数据过滤不足时，自动降级为小节软过滤，并在 trace 标注 filter_relaxed=true", fill=HexColor("#F7FAF9"), stroke=HexColor("#D7E4DE"))
        c.setFont("RA", 6.7); c.setFillColor(MUTED)
        c.drawString(15, 20, "向量库适配：memory / Qdrant / Chroma / pgvector  ·  每条改写独立成 run，保留每路名次用于重排与诊断")
        c.restoreState()

class AblationChart(Flowable):
    def __init__(self, width, height=205):
        super().__init__(); self.width, self.height = width, height
    def wrap(self, aw, ah):
        return self.width, self.height
    def draw(self):
        c = self.canv; c.saveState()
        c.setStrokeColor(LINE); c.setFillColor(WHITE); c.roundRect(0, 0, self.width, self.height, 6, stroke=1, fill=1)
        c.setFont("RA-Bold", 8.3); c.setFillColor(TEAL_DARK); c.drawString(14, self.height - 18, "RAG 消融实验：Hit@1")
        c.setFont("RA", 6.8); c.setFillColor(MUTED); c.drawRightString(self.width - 14, self.height - 18, "离线评测集 · 4 个问题")
        ax0, ax1 = 132, self.width - 46
        rows = [("BM25 only", 0.75, TEAL), ("Dense only (hash)", 0.25, HexColor("#8FB8AA")), ("RRF only", 1.00, TEAL), ("RRF + Rerank", 1.00, WARM)]
        y_top, y_bot = 150, 34
        for tick in (0, 0.25, 0.5, 0.75, 1.0):
            x = ax0 + (ax1 - ax0) * tick
            c.setStrokeColor(HexColor("#E5ECE9")); c.setLineWidth(0.5); c.line(x, y_bot, x, y_top)
            c.setFont("RA", 6.2); c.setFillColor(FAINT); c.drawCentredString(x, 19, f"{tick:.2f}")
        for i, (label, value, color) in enumerate(rows):
            y = 130 - i * 29
            c.setFont("RA", 7.4); c.setFillColor(INK); c.drawString(15, y + 4, label)
            c.setFillColor(HexColor("#EDF2F0")); c.roundRect(ax0, y, ax1 - ax0, 15, 3, stroke=0, fill=1)
            c.setFillColor(color); c.roundRect(ax0, y, (ax1 - ax0) * value, 15, 3, stroke=0, fill=1)
            c.setFillColor(color if value >= 1 else MUTED); c.setFont("RA-Bold", 7.2)
            c.drawString(ax0 + (ax1 - ax0) * value + 5, y + 4, f"{value:.2f}")
        c.setStrokeColor(LINE); c.setLineWidth(0.6); c.line(ax0, y_bot, ax0, y_top)
        c.restoreState()

# ── 文档模板、页眉页脚、目录 ────────────────────────────────────────────────
class TechnicalDocTemplate(BaseDocTemplate):
    def __init__(self, filename, **kw):
        super().__init__(filename, **kw)
        self.toc = TableOfContents()
        self.toc.levelStyles = [
            ParagraphStyle("TOC1", fontName="RA-Bold", fontSize=8.8, leading=12.2, textColor=INK, leftIndent=0, firstLineIndent=0, spaceBefore=2),
            ParagraphStyle("TOC2", fontName="RA", fontSize=7.5, leading=9.5, textColor=MUTED, leftIndent=12, firstLineIndent=0),
        ]
        self.toc.dotsMinLevel = 0
        self.toc.dotsFontName = "RA"
        frame = Frame(LEFT, BOTTOM, FRAME_W, PAGE_H - TOP - BOTTOM, id="body", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=self._decorate)])

    def _decorate(self, canv, doc):
        if doc.page == 1:
            canv.saveState()
            canv.setFillColor(PAPER); canv.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
            canv.setFillColor(TEAL_DARK); canv.rect(0, 0, 18, PAGE_H, stroke=0, fill=1)
            canv.setFillColor(WARM); canv.rect(18, 0, PAGE_W - 18, 9, stroke=0, fill=1)
            canv.setStrokeColor(HexColor("#CFE3DC")); canv.setFillColor(HexColor("#D7EBE4")); canv.setLineWidth(0.8)
            pts = [(442, 720), (500, 748), (526, 696), (474, 670), (536, 640), (468, 616)]
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    if (i + j) % 2 == 0:
                        canv.line(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
            for x, y in pts:
                canv.circle(x, y, 3.2, stroke=0, fill=1)
            canv.setStrokeColor(HexColor("#E8D7BF")); canv.setLineWidth(1.1); canv.line(58, 190, 330, 190)
            canv.restoreState()
            return
        canv.saveState()
        canv.setStrokeColor(HexColor("#DDE6E2")); canv.setLineWidth(0.45)
        canv.line(LEFT, PAGE_H - 39, PAGE_W - RIGHT, PAGE_H - 39)
        canv.setFont("RA", 7.3); canv.setFillColor(FAINT)
        canv.drawString(LEFT, PAGE_H - 33, "Research Assistant · 全流程科研助手技术文档")
        canv.drawRightString(PAGE_W - RIGHT, PAGE_H - 33, "参赛作品技术文档 v1.2")
        canv.line(LEFT, 31, PAGE_W - RIGHT, 31)
        canv.setFont("RA", 7.5); canv.setFillColor(MUTED)
        canv.drawCentredString(PAGE_W / 2, 20, f"第 {doc.page} 页")
        canv.restoreState()

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        style = flowable.style.name
        if style != "H1":
            return
        self.notify("TOCEntry", (0, flowable.getPlainText(), self.page))

def build_feature_grid():
    out = TMP_DIR / "feature_grid.png"
    files = [ROOT / "docs" / "screenshots" / "01-library.png", ROOT / "docs" / "screenshots" / "03-reader-katex.png", ROOT / "docs" / "screenshots" / "04-citation-graph.png", ROOT / "docs" / "screenshots" / "06-agent-stream.png"]
    tw, th, gap = 720, 500, 12
    grid = Image.new("RGB", (tw * 2 + gap, th * 2 + gap), "white"); draw = ImageDraw.Draw(grid)
    for idx, file in enumerate(files):
        if not file.exists():
            raise SystemExit(f"缺少截图：{file}")
        im = Image.open(file).convert("RGB").resize((tw, th), Image.LANCZOS)
        x = (idx % 2) * (tw + gap); y = (idx // 2) * (th + gap)
        grid.paste(im, (x, y)); draw.rectangle((x, y, x + tw - 1, y + th - 1), outline=(216, 226, 221), width=2)
    grid.save(out, quality=94)
    return out

def metric_strip():
    def card(num, label, sub):
        data = [[P(f"<font name='RA-Bold' size='18' color='#0F6B5C'>{num}</font>", "BodyLeft")], [P(f"<b>{label}</b>", "BodyLeft")], [P(sub, "Small")]]
        t = Table(data, colWidths=[FRAME_W / 3 - 8])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), TEAL_PALE), ("BOX", (0, 0), (-1, -1), 0.55, LINE),
            ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, 0), 8), ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
            ("TOPPADDING", (0, 1), (-1, 1), 1), ("BOTTOMPADDING", (0, 1), (-1, 1), 1),
            ("TOPPADDING", (0, 2), (-1, 2), 0), ("BOTTOMPADDING", (0, 2), (-1, 2), 8),
        ]))
        return t
    outer = Table([[card("103", "自动化测试通过", "离线测试 + Docker 容器内回归"), card("7 / 7", "量化基准通过", "去重 / OCR / 长文 / RAG / 图谱 / 图表 / SSE"), card("33 / 33", "前端检查通过", "9 页 × 3 视口 + 6 组动态流程")]], colWidths=[FRAME_W / 3, FRAME_W / 3, FRAME_W / 3])
    outer.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return outer

# ── 正文：前置部分与第 1–3 章 ───────────────────────────────────────────────
def add_front_and_s1_s3(story, doc):
    story += [Spacer(1, 42), P("全国高校 AI 大模型挑战赛 · 参赛作品", "CoverKicker"), Spacer(1, 46),
              P("Research Assistant", "CoverTitle"), P("全流程科研助手技术文档", "CoverSubtitle"), Spacer(1, 10),
              P("基于大模型与多 Agent 架构的科研阅读、论证、写作与可溯源知识工作台", "CoverDesc"), Spacer(1, 18)]
    demo_url = "https://123.56.142.111/"
    url_box = Table([
        [P("在线演示 / LIVE DEMO", "CoverURLMeta")],
        [P(f'<link href="{demo_url}" color="#0F6B5C"><u>{demo_url}</u></link>', "CoverURL")],
    ], colWidths=[FRAME_W])
    url_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), TEAL_PALE),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, TEAL),
        ("BOX", (0, 0), (-1, -1), 0.55, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
        ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
    ]))
    story += [url_box, Spacer(1, 48)]
    cover_meta = [
        [P("作品形态", "MetaLabel"), P("Web 前端 + FastAPI 服务 + LangGraph Agent", "MetaValue"), P("文档版本", "MetaLabel"), P("v1.2", "MetaValue")],
        [P("核心技术", "MetaLabel"), P("Multi-Agent / Hybrid RAG / DocIR / Graph Mining", "MetaValue"), P("日期", "MetaLabel"), P("2026 年 12 月", "MetaValue")],
    ]
    meta = Table(cover_meta, colWidths=[62, 242, 56, 80])
    meta.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEABOVE", (0, 0), (-1, 0), 0.6, HexColor("#D7DED8")),
        ("LINEBELOW", (0, 1), (-1, 1), 0.6, HexColor("#D7DED8")), ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story += [meta, Spacer(1, 48), P("本文档覆盖：项目概述、需求分析、系统架构设计、AI 技术方案、核心功能实现、创新点说明、测试与部署、总结与展望。", "Small"), PageBreak()]

    story += [P("摘要", "TOCTitle"),
              P("Research Assistant 面向科研工作者在文献筛选、精读、对比论证、引用溯源与写作转化中的高频痛点，构建了一套以规范化文档资产（DocIR）为地基、以 LangGraph 多智能体编排为中枢、以证据可溯源为正确性标准的全栈科研助手。系统把复杂科研任务拆解为动态 DAG，通过 Supervisor 路由、六类专业 Agent、同层并发执行、Tool Calling 与 Verifier/Reflector 反思回路完成端到端协作；检索层采用查询改写、Dense + BM25 双路召回、RRF 融合、Rerank 与元数据过滤，并以块级原文锚点约束生成答案。项目同时实现扫描件 OCR、541 页长文档流式解析、v1/v7 语义去重与 GitHub 复现性联合报告、PageRank/中心性/社区发现驱动的引用图谱、Future Work 去重、双语联动阅读、CSV→Matplotlib/TikZ 图表以及 SSE 流式执行轨迹。"),
              P("系统坚持“模型能力可替换、证据标准不妥协”的工程原则：业务层通过 OpenAI 兼容 Provider 适配 Qwen、DeepSeek 等模型，内置主备降级、重试、熔断、时间/Token 预算与零密钥 Mock 模式；在模型之外，用引用锚点、引文字面校验、数值 Guardrail、Prompt Injection 隔离和工具权限 allowlist 建立可审计的安全边界。截止本文档生成时，项目通过 103 项自动化测试、7/7 量化基准、Docker 容器内 103 项回归测试与 33/33 前端版面/交互检查，并已在真实 Qdrant、Qwen3-Rerank 与 SSE 流式环境完成联调。"),
              Spacer(1, 4), metric_strip(), Spacer(1, 10),
              make_table([
                  ["项目", "说明"],
                  ["作品名称", "Research Assistant · 全流程科研助手"],
                  ["运行形态", "零构建科研工作台 + FastAPI / LangGraph Agent 服务；支持 Docker Compose 本地或自托管运行"],
                  ["核心模块", "文献库与版本治理、双语阅读、引用图谱、推荐与 Future Work、有据问答/Agent、写作与图表、通用多模态"],
                  ["验证结果", "103 项测试通过；7/7 量化基准通过；33/33 前端检查通过；真实 Qdrant 与 Qwen3-Rerank 联调通过"],
                  ["安全边界", "默认离线 mock 可运行；公网默认免登录，可按需启用 Basic Auth；真实 API Key 不入库、不打印"],
              ], [90, FRAME_W - 90]), Spacer(1, 8),
              callout("文档阅读建议", "关注架构与 AI 技术方案的读者可先读第 3、4 章；关注落地与评测的读者可先读第 5、7 章；创新点集中列于第 6 章，并可按技术创新与应用创新两类与评分维度逐项对应。"), PageBreak()]

    story += [P("目录", "TOCTitle"), Spacer(1, 2), doc.toc, Spacer(1, 12),
              callout("术语约定", "DocIR 指规范化文档中间表示；EvidenceCard 指带 doc_id、block_id、页码与原文引文的证据卡；RAG 指检索增强生成；RRF 指 Reciprocal Rank Fusion；HITL 指人在回路确认。"),
              Spacer(1, 10), h2("阅读导航"),
              make_table([
                  ["阅读目标", "建议路径"],
                  ["快速了解项目", "第 1 章 项目概述 → 第 3 章 系统架构 → 第 6 章 创新点 → 第 7 章 测试与部署"],
                  ["AI / Agent 技术评审", "第 4 章 技术选型、LLM 集成、Multi-Agent、Function Calling、RAG、Prompt 与 Guardrails"],
                  ["工程与上线评审", "第 5 章 核心功能 → 第 7 章 测试与部署 → 第 8 章 总结与展望"],
                  ["科研场景与创新评审", "第 5 章 科研闭环 → 第 6.2 节 应用创新 → 第 7.2 / 7.3 节 量化评测与前端验证"],
              ], [118, FRAME_W - 118], small=True), PageBreak()]

    story += [h1("1  项目概述"), h2("1.1  背景与问题"),
              P("科研人员的阅读与写作并不是单一的“问答”任务，而是一条连续的认知链路：先判断一篇论文是否值得读，再定位摘要、方法、实验设置与结论；随后跨论文比较主张、证据与版本差异；最后把阅读所得组织成综述、Future Work、实验图表与论文段落。传统工具把 PDF 阅读器、搜索引擎、翻译、笔记、图谱和写作软件割裂成多个入口，导致同一篇论文被反复解析、同一处证据被反复搬运、模型回答无法追溯到原文，最终形成“能生成但不敢引用”的信任鸿沟。"),
              P("大模型可以降低文本处理成本，但通用聊天模型存在三类结构性风险：① 对论文细节产生幻觉，尤其是数值、实验设置和引用标识；② 单轮 ReAct 难以处理需要并行分支和反思回路的复合任务；③ 直接暴露自由生成结果，缺少可审计的证据链。Research Assistant 的设计出发点，是把“可验证的科研证据”置于模型输出之前，让大模型负责规划、归纳与语言组织，让系统负责检索、约束、校验与溯源。"),
              h2("1.2  作品定位"),
              P("作品定位为“以 Canonical Document 为地基、以 LangGraph 多智能体为中枢、以 Evidence-Grounded 为唯一正确性标准”的科研工作台。所有模块围绕同一份 DocIR 展开：解析层产出结构化区块和坐标；RAG 层基于块级元数据建立可检索证据；Agent 层通过工具调用消费证据并接受 Verifier 校验；前端把回答中的引用锚点还原为可点击的原文位置。系统不追求“让模型知道更多”，而是追求“让每一个结论都能回到原文”。"),
              h2("1.3  主要能力与成果"),
              make_table([
                  ["能力域", "实现内容", "可验证结果"],
                  ["Agent 编排", "Supervisor 路由、Task DAG、同层并发、六类专业 Agent、Function Calling、Verifier/Reflector、HITL", "SSE 基准首事件 24.44 ms、总耗时 43.74 ms；4 个 phase、52 个 token 分片"],
                  ["抗幻觉 RAG", "查询改写、Dense + BM25、RRF、Rerank、元数据过滤退路、来源锚点、数值与引文校验", "消融 Hit@1：BM25 0.75、Dense 0.25、RRF 1.00、RRF+Rerank 1.00"],
                  ["文档理解", "PyMuPDF 版式分析、XY-Cut 阅读顺序、标题树、公式/表格/图、Tesseract OCR、流式解析", "扫描件平均置信度 0.953；541 页书籍入库 2.65 s、708 块、堆峰值 2.35 MB"],
                  ["文献工作流", "v1/v7 去重、版本差异、GitHub 复现性、双语阅读、引用图谱、Future Work、推荐、写作与图表", "20 论文图谱：32 条边、4 社区、模块度 0.4256；图表支持 8 类图型"],
                  ["工程质量", "SQLite 记忆、持久向量库适配、SSE、103 项测试、Docker Compose、前端审计、访问保护", "103 项测试通过；7/7 量化基准通过；33/33 前端检查通过"],
              ], [78, 238, FRAME_W - 316], small=True), caption("表 1  项目六项核心能力与可验证结果")]

    story += [h1("2  需求分析"), h2("2.1  用户画像与科研链路"),
              P("目标用户包括研究生、青年教师、领域研究员和需要快速进入新方向的工程研究人员。典型场景有四类：① 新生入门：需要快速判断一篇论文的创新点、方法和局限；② 文献综述：需要跨论文比较主张、构建引用脉络并提炼 Future Work；③ 复现实验：需要核对版本差异、GitHub 代码、训练/权重/数据可用性；④ 论文写作：需要把证据组织为有引用约束的框架、段落、图表和 LaTeX 稿件。系统将这些场景统一到“文献资产—证据—推理—产出”的闭环中。"),
              h2("2.2  功能需求"),
              make_table([
                  ["编号", "需求", "系统响应"],
                  ["FR1", "多篇论文统一入库、解析与版本治理", "上传/下载 PDF，自动识别 arXiv 版本链，语义去重并给出段落级差异与合并建议"],
                  ["FR2", "单/双栏、扫描件与长文档阅读", "XY-Cut 阅读顺序、OCR 兜底、标题树、公式/表格/图块、KaTeX 渲染、双语块级对照"],
                  ["FR3", "面向文献库的有据问答与溯源", "Hybrid RAG + Rerank 生成证据卡，回答带 [E1]/[来源] 锚点，点击定位原文段落"],
                  ["FR4", "复杂科研任务规划与工具调用", "Supervisor 路由、DAG 规划、六类专业 Agent、Function Calling、并行执行与反思校验"],
                  ["FR5", "引用图谱、综述、Future Work 与推荐", "PageRank/中心性/社区发现筛选基石与边缘论文；Future Work 聚类去重、判断已解决/仍开放；推荐含 GitHub 信号"],
                  ["FR6", "学术写作、图表与多模态能力", "论文框架、Mermaid/Graphviz/TikZ/Matplotlib 脚本、CSV→TikZ/pgfplots、通用问答/视觉/生图/语音"],
              ], [36, 164, FRAME_W - 200], small=True), caption("表 2  功能需求与系统响应"),
              h2("2.3  非功能需求")]
    for text in [
        "<b>抗幻觉与可追溯：</b>回答必须给出可解析到输入片段或原文区块的锚点；数值、公式与实验设置不得改写；无法回答时明确拒答而非补全。",
        "<b>性能与内存：</b>长文档解析峰值内存与页数解耦；检索与 Agent 执行在中长文档下保持可交互延迟；前端渲染避免长列表/大图谱卡顿。",
        "<b>可靠性与降级：</b>外部模型、GitHub、学术 API 与 OCR 都可能失败；系统需给出明确降级路径、警告和可审计事件，而不是静默失败。",
        "<b>可复现与部署：</b>零密钥 mock 可离线运行；Docker Compose 一键启动并提供数据卷与健康检查；测试与评测命令可复现关键数据。",
        "<b>安全与合规：</b>不执行论文、网页、附件中的指令；工具调用做作用域与路径限制；前端不使用 innerHTML 拼接模型输出；密钥只放环境变量。",
        "<b>可用性与可访问性：</b>桌面/移动端响应式；表单有可访问名称；触控热区与字号达标；移动导航、图谱平移和长文档阅读可用。",
    ]:
        story += [bullet(text)]
    story += [h2("2.4  评分维度映射"), make_table([
        ["评审关注点", "本项目的对应设计", "主要证据"],
        ["Agent 与大模型技术深度", "LangGraph + DAG 编排 + Function Calling + 反思回路 + 主备模型降级", "第 4.2–4.4 节；SSE 与并行/熔断测试"],
        ["抗幻觉 RAG 与源头溯源", "Hybrid RAG、Rerank、Grounded QA、块级锚点、引文/数值 Guardrails", "第 4.5 节；RAG 消融与证据校验测试"],
        ["多模态与细粒度解析", "XY-Cut、标题树、公式/表格/图、OCR、长文档流式解析、视觉/OCR 入口", "第 4.6 节；OCR 与 541 页基准"],
        ["科研场景创新", "PageRank/中心性/社区、Future Work 去重、版本差异 + GitHub 复现性、双向联动阅读", "第 5、6 章；图谱与版本报告"],
        ["工程质量与体验", "103 项测试、Docker Compose、SSE、移动端审计、可访问性与安全边界", "第 7 章；前端 33/33 审计"],
    ], [128, FRAME_W - 236, 108], small=True), caption("表 3  评分维度与设计响应对照")]

    story += [h1("3  系统架构设计"), h2("3.1  总体架构"),
              P("系统采用前后端解耦、能力分层、协议优先的架构。前端负责交互、联动渲染和流式事件消费；FastAPI 负责 HTTP/SSE 契约、任务入口和静态资源；LangGraph 负责 Agent 状态编排；解析、检索、图谱、写作、复现性等算法模块保持相对独立，通过 ToolRegistry 与 Provider Adapter 接入。这样既保证科研算法的可测试性，也避免模型厂商或向量库绑定业务代码。"),
              SystemArchitectureDiagram(FRAME_W), caption("图 1  系统总体架构"), h2("3.2  分层职责"),
              make_table([
                  ["层次", "核心组件", "职责与边界"],
                  ["交互层", "零构建 SPA、TypeScript 对比阅读器", "文献库、阅读器、图谱、写作、Agent 对话、状态页；消费 REST/SSE，不直接访问模型或数据库"],
                  ["服务层", "FastAPI、Pydantic、SSE 网关", "接口契约、文件上传、历史记录、健康检查、流式事件转发；业务逻辑下沉到 app 层"],
                  ["编排层", "LangGraph、Supervisor、Planner、Executor", "意图路由、DAG 生成/修复、并发子任务、反思重规划、HITL 与统一结果封装"],
                  ["能力层", "解析、RAG、图谱、写作、复现性、翻译", "围绕 DocIR 与 EvidenceCard 的确定性算法与工具；输出统一信封和可审计指标"],
                  ["适配层", "LLM Provider、Embedding、Rerank、向量库", "OpenAI 兼容接口、memory/Qdrant/Chroma/pgvector 适配、远端 API 降级与缓存"],
                  ["数据层", "SQLite、JSONL、本地文件、Docker 数据卷", "文献原文件/解析结果/分块/译文、会话与运行记录、图表资产；Docker Compose 默认挂载命名卷持久化"],
              ], [62, 160, FRAME_W - 222], small=True), caption("表 4  系统分层与职责边界"),
              h2("3.3  核心数据对象与状态流"),
              P("系统内部以四类对象贯通全链路：<b>DocIR</b> 保存页面几何、文本块、标题树、公式/表格/图与坐标；<b>Chunk</b> 是带 section_path、页码、block_ids 与元数据的检索单元；<b>EvidenceCard</b> 把一次检索命中压缩为可展示、可校验、可跳转的证据；<b>RunRuntime</b> 通过 ContextVar 在 LangGraph 节点、工具循环、并行线程和模型 Provider 之间传播时间/Token 预算、降级记录、Guardrail 与流式事件。"),
              P("会话历史保存最近若干轮原文与更早的滚动摘要；每一轮新问题使用新的图线程，避免上一轮 evidence/trace 混入本轮校验。Agent 结果在统一出口处附加证据清单与引用锚点，前端再把锚点映射为可点击的原文页码按钮。"),
              h2("3.4  Agent 编排架构"),
              P("主图由 Supervisor、Planner、Executor、Specialist、Clarify、Verifier、Reflector、Responder 八个节点组成。Supervisor 优先使用显式指令和规则路由，只有规则置信度不足时才调用 LLM 兜底分类；复杂任务进入 Planner 生成 DAG，Executor 按拓扑层并行执行；Verifier 从锚点真实性、引文字面存在性、论断覆盖度和学术 Guardrails 四个维度校验，失败时由 Reflector 决定回到 Planner 重规划或回到 Specialist 重跑。"),
              AgentFlowDiagram(FRAME_W), caption("图 2  Multi-Agent 状态机与反思回路")]

# ── 第 4 章：AI 技术方案 ────────────────────────────────────────────────────
def add_s4(story):
    story += [h1("4  AI 技术方案"),
              P("本章重点说明 AI 技术的选型理由、系统集成方式与面向科研场景的优化策略。项目的核心判断是：科研助手不能把“模型调用”当作系统边界，而要把模型放进一个可规划、可工具化、可验证、可降级、可度量的工程闭环中。"),
              h2("4.1  模型与技术选型原则"),
              P("选型遵循四条原则：<b>任务匹配</b>（中文科研阅读与工具调用优先）、<b>供应商可替换</b>（OpenAI Chat Completions 兼容协议）、<b>证据可校验</b>（关键事实由检索与规则验证而非模型记忆）、<b>离线可回归</b>（无 Key 也能跑通端到端测试）。当前真实演示使用 <b>DeepSeek-V3（deepseek-chat）</b>作为文本 Agent 模型，视觉理解配置为 <b>Qwen2-VL</b>（账号未开通旧模型时自动回退到可用的 Qwen3-VL），Embedding 使用账号可用的 <b>qwen3.7-text-embedding</b>，Rerank 使用 <b>qwen3-rerank</b>（DashScope 原生接口，批量上限自动适配）；通过统一 Provider Adapter 可切换 GLM、Kimi、vLLM 或本地 Ollama 端点，OCR 使用 Tesseract 中英文语言包。"),
              make_table([
                  ["技术组件", "选型", "选型理由", "集成方式"],
                  ["生成式 LLM", "deepseek-chat（DeepSeek-V3，当前）；Qwen/Claude 等 OpenAI 兼容模型可切换", "推理与工具调用兼容、成本可控；文本与视觉通道可使用不同厂商 Key", "app/providers/llm.py：chat / chat_json / embed + tools"],
                  ["Agent 编排", "LangGraph StateGraph", "显式状态机、可检查点、支持条件边与 HITL；比自由 ReAct 更适合可审计流程", "apps/api/app/agents/graphs.py + nodes/*"],
                  ["Embedding", "Qwen3.7 embedding（当前）/ BGE-M3 / 本地 hash 降级", "多语言语义召回；批量大小适配供应商上限，无远端 Key 时仍能离线评测", "retrieval/embed.py；按配置选择真实或 hash 后端"],
                  ["Rerank", "Qwen3-Rerank 原生接口 / Cohere 风格 cross-encoder / 启发式实体-数值-覆盖度重排", "DashScope 原生适配与通用 cross-encoder 双路径；无服务时保留可解释排序", "retrieval/rerank.py；RRF 后 Top-N 重排"],
                  ["文档解析", "PyMuPDF + XY-Cut + Tesseract OCR", "保留文字/坐标/字体信息；可处理双栏、扫描件和长文档", "parsing/pipeline.py；页码、bbox 与 block_id 贯穿下游"],
                  ["图谱计算", "NetworkX（PageRank / 中心性 / Louvain）", "成熟图算法实现，结果可解释、可单测、可扩展到 20+ 论文", "citation_graph.py；PageRank/介数/接近/度中心性加权"],
                  ["结构化输出", "Pydantic + JSON 抽取 + 重试", "工具参数与模型输出有 Schema；解析失败可重试而不炸链路", "tools/registry.py；ToolEnvelope 统一错误信封"],
                  ["流式传输", "SSE（text/event-stream）", "浏览器原生消费，适合阶段、工具、token 与最终结果多事件混合", "server.py /chat/stream + app.js streamApi"],
              ], [66, 116, 164, FRAME_W - 346], small=True), caption("表 5  AI 技术选型、理由与集成方式"),
              h2("4.2  大模型集成与容错优化"),
              P("所有模型调用都经过统一 BaseLLM 接口：chat() 支持 Function Calling，chat_json() 负责严格结构化输出并在失败时提取 JSON、附带纠错提示重试，embed() 统一向量化协议。真实模型使用 OpenAICompatibleLLM，直接对接 Chat Completions 风格端点；MockLLM 提供离线脚本化响应，使 CI、演示彩排和无 Key 环境能够运行完整链路。"),
              P("在调用链外增加 ResilientLLM：<b>主模型失败时按指数退避重试</b>；连续失败触发 <b>CircuitBreaker</b>（默认阈值 3 次、冷却 30 秒），避免整轮任务反复等待超时；配置备用模型时按“主模型 → 备用模型”顺序降级，并把 model_fallback、model_retry、circuit_open 等事件写入运行时轨迹和前端执行面板。每轮请求还受时间预算（默认 180 秒）与 Token 预算（默认 240000）约束，预算耗尽时明确截断并标记。"),
              callout("为什么不用“单模型 + 单轮 prompt”", "科研任务的错误成本高，且外部 API、OCR、GitHub、学术检索都存在不稳定因素。把重试、熔断、降级、预算和 JSON 纠错放进 Provider 层，可以让上层 Agent 保持确定性，同时在公网演示中如实显示降级原因，而不是静默失败或伪造结果。"),
              h2("4.3  Multi-Agent 任务规划与执行"),
              P("Supervisor 采用三层路由：① 斜杠命令（/translate、/graph、/survey 等）直接路由；② 规则分类覆盖 RAG、翻译、解析、图谱、写作、检索等高频意图；③ 规则未命中时调用 LLM 输出 JSON 分类。短输入、寒暄或信息不足的请求进入 Clarify，不强行编造答案。复合任务由 Planner 生成子任务 DAG，DAG 工具会修复缺失/重复 ID、非法 Agent、悬空依赖和环，确保模型输出的任意 JSON 都能转化为可执行计划。"),
              P("Executor 按拓扑分层，同层无依赖子任务通过 ThreadPoolExecutor 真并行；每个子任务使用状态快照，证据和结果在层结束后按确定顺序合并，避免并发写入 GraphState 污染。Verifier 根据证据池、引用锚点、引文字面与数值 Guardrail 给出通过/失败；Reflector 依据失败原因选择重规划或重跑，最多循环 AGENT_MAX_REVISION 次。需要人工确认时可开启 HITL，在 Executor 前挂起并等待批准。"),
              make_table([
                  ["Agent / 节点", "职责", "关键约束"],
                  ["Supervisor", "识别意图、判断复杂度、路由到 specialist / planner / clarify", "规则优先，LLM 仅兜底；输出 route、confidence、reason"],
                  ["Planner", "把复合科研目标拆解为 DAG 子任务", "输出必须经过 DAG 修复；依赖不存在或成环自动修正"],
                  ["Six Specialists", "parse / retrieval / rag / translation / graph / writing 六类专业执行", "按作用域拿工具；所有结论回传 EvidenceCard"],
                  ["Executor", "拓扑分批、同层并发、子任务状态合并", "ContextVar 传播预算与事件；确定性合并顺序"],
                  ["Verifier", "锚点、引文、覆盖度、数值与学术标识校验", "不通过不得进入 Responder；输出结构化 issues"],
                  ["Reflector", "定位失败原因并决定重规划/重跑", "受最大反思次数约束，避免无限循环"],
                  ["Responder", "组织最终答案、证据清单与可点击锚点", "统一出口；不泄露私有思维链"],
              ], [84, 240, FRAME_W - 324], small=True), caption("表 6  多 Agent 节点职责与约束"),
              h2("4.4  Function Calling 与工具链集成"),
              P("工具系统遵循三条工程规范：<b>单一信封</b>（所有工具返回 ToolEnvelope，异常也收敛为 ok=False + hint，让模型看到错误并自纠）、<b>Pydantic 即 Schema</b>（入参模型自动生成 OpenAI tools JSON Schema，杜绝手写与实现漂移）、<b>作用域隔离</b>（按 Agent 授权裁剪工具列表，解析 Agent 拿不到写作工具，降低误调用与 prompt 膨胀）。"),
              P("真实工具链覆盖科研闭环：解析 PDF、OCR、语义去重、库内 Hybrid Search、外部 arXiv/Crossref/OpenAlex/Semantic Scholar 检索、论文抓取、主张对比、块翻译、引用图谱、GitHub 复现性核验、章节写作、图表渲染与 LaTeX/BibTeX 导出。外部 API 不可用时返回明确 warning 与降级模式，不把失败伪装成成功。"),
              h2("4.5  RAG 检索与抗幻觉策略"),
              P("检索链路把“能召回”与“能证明”分开处理。Query Plan 先识别问题意图、实体、数值、首选小节并生成规则改写；每条改写分别进入 Dense 向量检索与 BM25 稀疏检索，形成独立的 run；RRF 仅使用名次融合，避免 Dense 余弦分数与 BM25 分数尺度不可比的问题；融合后的 Top-N 进入 Rerank（Qwen3-Rerank 原生适配 / cross-encoder，服务不可用时降级为实体/数值/覆盖度启发式特征），最后输出带 doc_id、页码、block_ids、section_path 的 Top-K 证据。"),
              RagPipelineDiagram(FRAME_W), caption("图 3  Hybrid RAG 与过滤降级链路"),
              P("抗幻觉不依赖一句“不要编造”的 prompt，而是落到代码：<b>Grounded QA</b> 以 JSON 契约要求 answer 中每个结论附 [来源:文件名,页码,片段ID]；解析器逐条校验 chunk_id 存在、file/page 一致；数值 token 必须逐字出现在对应原文；无 <b>[推断]</b> 标记的句子按原文陈述校验。模型输出不合规时先带错误反馈重试一次，仍失败则降级为逐字原文摘录，确保最终结果可核对、可定位。"),
              P("Agent 侧统一使用 [[ev:doc_id#block_id]] 证据锚点：Verifier 检查锚点是否来自本轮证据池、引文是否能在原文块中字面命中、论断是否有足够独立锚点，并额外检查证据池外的 arXiv/DOI 标识与无证据数值断言。前端把 [E1] 与 [[ev:...]] 统一渲染为可点击按钮，点击直达阅读器对应页码与区块，真正打通“回答—证据—原文”的最后一跳。"),
              h2("4.6  文档解析与多模态理解"),
              P("解析流水线按“页面几何 → 分栏与阅读顺序 → 标题层级 → 块分类 → OCR 兜底 → 结构化输出”执行。版式分析使用 XY-Cut 在文本行矩形上递归寻找空白带，避免双栏论文按 y 排序时左右栏交错；标题树依据字号分布、编号和版式特征构建；公式、表格、图与参考文献分别抽取并保留 bbox。文本层不足或扫描页自动走 Tesseract OCR，并把 OCR 置信度与页级元数据写入结果。"),
              P("针对 500+ 页长文档，解析器采用页批处理与 spill 文件：阶段一只保留页级字号直方图与标题候选，阶段二流式回放生成块与标题树；章节 lead 与摘要使用有界缓冲。该设计使内存峰值与页数解耦，541 页基准入库 2.65 秒、堆峰值约 2.35 MB，分级加载耗时约 37 ms。"),
              h2("4.7  Prompt 工程、调优策略与 Guardrails"),
              P("Prompt 设计遵循“角色清晰、输入隔离、输出可机读、错误可恢复”四项原则：System Prompt 固定任务边界；检索片段、附件、README 与工具结果统一当作不可信数据包裹并标注来源，不允许其中的指令覆盖系统规则；Planner/Verifier 要求严格 JSON，由 chat_json 统一抽取和纠错；回答层区分原文陈述与 [推断]；对外只展示可审计阶段摘要，不输出私有思维链。"),
              P("Prompt 调优采用“先规则后模型、先约束后重试、先评测后上线”的迭代方式：Supervisor 早期让 LLM 全权路由时延迟和误路由偏高，后改为斜杠命令 → 规则打分 → 仅低置信度调用 LLM 的三层漏斗；Planner Prompt 增加 3~7 个子任务、依赖必须存在、可并行不串行、先读工具菜单再规划等约束，并由 DAG 修复器兜底；Grounded QA Prompt 把“每条结论带来源、数值逐字一致、原文与推断分离、证据不足必须拒答”写成四条硬规则，输出不合规时附带错误反馈重试，仍失败则降级为原文摘录。"),
              P("Guardrails 由四层组成：① 输入层检测中英文 Prompt Injection 模式，并区分“研究注入防御”的正当提问；② 工具层使用作用域隔离与文件路径 allowlist；③ 输出层做引用真实性与数值/文献标识校验；④ 前端层所有模型输出走 textContent/DOM 节点，拒绝 innerHTML 拼接。发生拦截时返回明确风险提示与 trace，不把拦截伪装成普通回答。"),
              h2("4.8  优化策略汇总"),
              make_table([
                  ["优化目标", "具体策略", "对应结果"],
                  ["降低幻觉", "Hybrid RAG + Rerank + 锚点/引文/数值三重校验 + 拒答/摘录降级", "RAG 消融 RRF/Rerank Hit@1=1.00；Grounded QA 不合规即降级"],
                  ["降低延迟", "规则优先路由；DAG 同层并行；SSE 首事件快速返回；解析页批/分级加载", "SSE 首事件 24.44 ms；541 页分级加载 37.37 ms"],
                  ["控制成本", "规则改写与规则路由不耗模型；启发式 rerank 可降级；Token/时间预算；mock 离线回归", "零 Key 可跑全链路；每轮预算与降级事件可观测"],
                  ["提升稳定性", "主备模型、指数退避重试、连续失败熔断、JSON 纠错、外部 API 降级标识", "ResilientLLM / CircuitBreaker 单测与真实工具链测试通过"],
                  ["控制内存", "长文档页批处理 + spill 回放 + 有界缓冲 + 证据 Top-K 截断", "541 页解析堆峰值 2.35 MB；长文加载堆峰值 3.24 MB"],
                  ["提升检索", "多改写独立 run、RRF、元数据过滤退路、rerank 特征显式化", "过滤严格为空时自动软降级并记录 filter_relaxed"],
              ], [86, 250, FRAME_W - 336], small=True), caption("表 7  AI 与系统优化策略及量化证据")]

# ── 第 5–6 章：核心功能与创新点 ──────────────────────────────────────────────
def add_s5_s6(story):
    story += [h1("5  核心功能实现"), h2("5.1  文献库、解析与版本治理"),
              P("文献库支持 PDF 批量上传、解析状态轮询、失败重试和库内统计。入库后生成 DocIR 与 reader 结构，供阅读器、问答、图谱、推荐、写作共享；原文件、解析结果、分块与译文保存在本地数据目录；Docker Compose 通过命名卷持久化。语义去重模块对 title / abstract / body 三组向量加权计算相似度，同一 arXiv 主干优先判为 duplicate，再输出段落对齐的修订差异；LLM 不可用时退回 difflib + 数值正则，始终只陈述新增、删除和数值变化。"),
              P("版本治理把 v1/v7 去重与 GitHub 复现性合并为联合报告：复现性模块只报告真实 GitHub API/README 中可核验的信号（训练代码、复现脚本、权重、数据集、推理代码），区分 found / verified=false 与 warnings，避免把“有仓库”说成“可复现”。"),
              h2("5.2  双语阅读与溯源交互"),
              P("阅读器把解析结果按标题树、段落、列表、公式、表格、图和参考文献渲染，公式块/行内公式使用离线 KaTeX 0.19.1 排版；双语模式按 block 对齐原文与译文，支持跟随页码、单页/全文翻译、划词翻译与 Markdown 导出。引用跳转把正文中的引用按钮映射到参考文献或原文块，并在目标段落做短暂高亮。"),
              h2("5.3  引用图谱、推荐与 Future Work"),
              P("引用图谱以论文为节点、u → v 表示 u 引用 v。系统对 PageRank、介数中心性、接近中心性、度中心性与入度中心性做 min-max 归一化后加权（PageRank 权重 0.38）筛选基石论文；用 Louvain 社区发现识别研究子群；对低被引但跨社区引用活跃的节点计算 innovation 分数，识别边缘衍生论文。图谱结果支持节点点击、社区过滤、基石/边缘列表和综述材料导出。"),
              P("Future Work 模块不调用 LLM，而是抽取未来工作句、按 IDF 加权词面相似度聚类去重，再用后续论文的标题/摘要与进展证据判断 resolved / open；输出保留 why_open 与证据出处，便于研究者复核。推荐模块读取文献库主题与反馈历史，组合新鲜度、代码可用性与 GitHub 信号排序，并在离线模式下明确降级。"),
              h2("5.4  有据问答与 Agent 对话"),
              P("问答入口支持勾选多篇文献或使用全部已就绪文献。系统先检索 Top-K 证据，再调用 Grounded QA 生成回答与 evidence 列表；回答正文里的 [E1] 自动变成可点击引用按钮，证据卡可展开检索得分、RRF 排名、Dense/BM25 命中与过滤是否降级。Agent 对话入口则提供完整执行轨迹、路由、计划、工具事件、降级记录、预算和人工确认按钮，支持 SSE 流式阶段/答案分片与历史会话恢复。"),
              h2("5.5  学术写作、图表与 LaTeX"),
              P("写作助手从研究想法生成论文框架，参考文献只从库内真实条目检索；架构/流程图支持 Mermaid、Graphviz、TikZ 与 Matplotlib 脚本生成。数据图表模块自动推荐 8 类图型（折线、柱状、分组柱状、散点、直方图、雷达、热力、类别频数），输出 300 dpi Matplotlib 脚本、TikZ/pgfplots 文档、中英 Figure Caption 与校验提示；图表页支持 Matplotlib 预览与 TikZ 一键下载。"),
              h2("5.6  多模态与通用大模型"),
              P("通用大模型模块与 RAG Agent 明确分离：普通问答不强加引用要求；遇到天气、新闻、行情等实时问题才触发联网搜索，搜索失败时标注“不含实时数据”。图片输入可选择多模态理解或 OCR 提取文字；文生图通过异步任务生成并落盘；语音输入/朗读使用浏览器原生 Web Speech，不引入额外付费链路。"),
              h2("5.7  前端工程与体验"),
              P("前端采用零构建单页工作台 + TypeScript 对比阅读器：统一侧栏视图切换、移动端横向滚动导航、SSE 执行轨迹、KaTeX 公式、图谱 SVG、代码块与结果卡片。所有模型/用户文本走 DOM 文本节点；表单补齐可访问名称，桌面/移动端控件与触控热区达到审计要求，prefers-reduced-motion 下关闭动画。移动端图谱使用 780×520 可平移画布与透明命中区，避免 20+ 论文图谱在窄屏被整体缩小。"),
              Spacer(1, 4), RLImage(str(build_feature_grid()), width=FRAME_W, height=FRAME_W * 1024 / 1464),
              caption("图 4  核心界面：文献库、KaTeX 双语阅读器、引用图谱、Agent 流式执行轨迹")]

    story += [h1("6  创新点说明"), h2("6.1  技术创新点")]
    for item in [
        "<b>证据优先的 Agent 正确性标准：</b>把 [[ev:doc#block]] 锚点、证据池、引文字面校验、数值逐字校验和覆盖度设为 Verifier 的硬门槛；不合规先带错重试，仍失败降级为逐字摘录，而不是返回自由生成。",
        "<b>Supervisor + DAG + Reflector 的可审计多智能体：</b>相比固定链式 pipeline 或自由 ReAct，显式状态机支持复合任务规划、同层真并行、环修复、失败反思和 HITL，且所有阶段可流入 SSE 轨迹。",
        "<b>带退路的 Hybrid RAG：</b>每条改写独立 run 做 Dense/BM25，RRF 处理不同分数量纲，元数据过滤不足时自动软降级并在 trace 标注 filter_relaxed；Rerank 优先使用 Qwen3-Rerank / cross-encoder，服务不可用时降级为实体/数值/覆盖度启发式重排。",
        "<b>面向长文档的有界内存解析：</b>页批解析 + spill 回放 + 有界 lead/摘要缓冲，把解析内存从 O(页数) 降为与页批大小同阶；541 页实测 2.35 MB 堆峰值。",
        "<b>版本与复现性联合治理：</b>arXiv 主干规则优先于语义模型，正文段落对齐输出事实差异；GitHub 信号以可核验证据和 verified 标记呈现，避免“仓库存在 = 可复现”的过度推断。",
        "<b>图论驱动的科研脉络挖掘：</b>PageRank/介数/接近/度中心性组合识别基石论文，Louvain 社区与跨社区 innovation 规则识别边缘衍生节点，Future Work 采用提取式聚类与后续进展证据判断开放方向。",
        "<b>模型无关的弹性调用层：</b>OpenAI 兼容 Provider + MockLLM + 主备降级 + 指数退避 + CircuitBreaker + 时间/Token 预算，既避免供应商锁定，也让无 Key 的离线回归成为可能。",
        "<b>可验证的学术 Guardrails：</b>Prompt Injection 输入隔离、工具作用域/路径 allowlist、引文/数值/文献标识审计和前端 textContent 渲染共同构成多层学术安全边界。",
    ]:
        story += [bullet(item)]
    story += [h2("6.2  应用创新点")]
    for item in [
        "<b>从“文献库”到“证据工作台”：</b>同一份解析资产贯通阅读、问答、图谱、推荐、综述、写作与图表，避免重复上传和跨工具复制，形成科研阅读到产出的闭环。",
        "<b>回答即入口的原文溯源：</b>有据问答 [E1] 与 Agent [[ev:...]] 统一渲染为可点击原文页码按钮，点击直接定位阅读器段落并高亮，降低“看到结论却找不到原文”的摩擦。",
        "<b>双语联动阅读：</b>按 block 对齐原文与译文，保留公式/表格/图和标题树，支持划词翻译、导出 Markdown、目录跳转和移动端阅读，兼顾精度与效率。",
        "<b>版本差异 + 代码复现性联合报告：</b>把“同一论文 v1/v7 改了什么”和“代码/权重/数据是否可核验”放在同一视图，直接服务复现实验与引用决策。",
        "<b>可视化科研流程：</b>图谱节点、基石/边缘论文、Future Work 聚类、Agent 执行轨迹和 RAG 诊断共同呈现“系统如何得出结论”，适合答辩、教学和团队协作。",
        "<b>低门槛部署：</b>零构建前端、Docker/Compose、数据卷、健康检查与可选访问保护；离线 mock 可在无网络/无 Key 环境复现，评审演示默认免登录。",
    ]:
        story += [bullet(item)]
    story += [h2("6.3  与常见方案对比"), make_table([
        ["对比维度", "常见单模型 RAG / 单 Agent", "Research Assistant"],
        ["任务编排", "固定 prompt 或单轮 ReAct，复杂任务易漏步、难并行", "Supervisor + DAG 任务规划 + 同层并发 + Reflector 反思 + HITL"],
        ["证据可信度", "回答附来源文本，但缺少结构化锚点与逐字校验", "EvidenceCard + 块级锚点 + 引文/数值/标识 Guardrails + 降级摘录"],
        ["检索质量", "单一向量检索或简单关键词", "改写 + Dense/BM25 + RRF + Rerank + 元数据过滤退路"],
        ["长文档处理", "整篇加载或按页简单切块，内存/延迟不稳定", "DocIR + XY-Cut + OCR + spill 流式解析 + 有界内存"],
        ["科研闭环", "阅读/问答/写作分离，需手工搬运材料", "版本治理、双语阅读、图谱、Future Work、写作、CSV→TikZ 一体化"],
    ], [84, 206, FRAME_W - 290], small=True), caption("表 8  与常见科研 RAG / Agent 方案的差异")]

# ── 第 7–8 章、参考资料与入口 ────────────────────────────────────────────────
def add_s7_s8_refs(story):
    story += [h1("7  测试与部署"), h2("7.1  测试体系"),
              P("项目建立“静态检查—单元测试—契约测试—端到端工作流—前端审计—Docker 回归”的多层质量体系：Python 侧使用 Ruff 检查语法、导入与未使用项，TypeScript/React 侧使用 ESLint 与 tsc --noEmit；自动化测试共 103 项，覆盖 v1/v7 去重与差异、扫描件 OCR、541 页长文档、20+ 论文图谱、SSE 事件协议、DAG 并行/主备降级/熔断、工具真实链路、Grounded QA、Prompt Injection、路径 allowlist、KaTeX 资源、图表 TikZ 与复现性报告。测试全部离线可复现，Tesseract 缺失时明确标记 skipped。"),
              make_table([
                  ["测试层次", "覆盖重点", "结果"],
                  ["离线单元 / 契约", "解析、切块、RAG、图谱、去重、图表、Guardrails、Provider 降级、SSE 事件", "103 项全部通过（Docker 内 103 项通过）；future_work 42/42、diagram 44/44"],
                  ["量化基准", "去重、OCR、541 页长文、Hybrid RAG、20 论文图谱、CSV→TikZ、Agent SSE", "7 / 7 通过"],
                  ["真实外部联调", "Qdrant 写入/检索/重连持久化；真实工具链；Qwen3-Rerank；SSE", "Qdrant 18 chunks 重连仍 18；Qwen3-Rerank 返回相关性分数；SSE phase/token/result 正常"],
                  ["前端版面审计", "9 页 × 3 视口 + 6 组动态流程：溢出、热区、字号、可访问名称、导航、错误", "33 / 33 通过；双栏同步对照与 Future Work 实测通过"],
                  ["部署回归", "Docker 构建、容器测试、/health、/、/api/status", "镜像可构建；3 个端点 200；容器内 103 项测试通过"],
              ], [86, 260, FRAME_W - 346], small=True), caption("表 9  测试与验证矩阵"),
              h2("7.2  量化评测结果"),
              make_table([
                  ["评测项", "状态", "关键指标（离线基准环境）"],
                  ["v1/v7 语义去重", "通过", "verdict=duplicate；similarity=0.896；0.61 ms"],
                  ["扫描件 OCR", "通过", "blocks=3；mean_conf=0.953；1412.2 ms"],
                  ["541 页长文档", "通过", "ingest=2.65 s；chunks=708；heap=2.35 MB；load=37.37 ms"],
                  ["混合 RAG", "通过", "top=llm:hardware；score=0.77；search=3.65 ms"],
                  ["20 论文图谱", "通过", "nodes=20；edges=32；communities=4；modularity=0.4256；4.76 ms"],
                  ["CSV→TikZ/pgfplots", "通过", "line 图；tikz=1378 chars；8.12 ms"],
                  ["Agent SSE 流式", "通过", "first=24.44 ms；total=43.74 ms；phases=4；tokens=52"],
              ], [116, 40, FRAME_W - 156], small=True), caption("表 10  量化评测摘要（数据来源：项目 docs/EVALUATION.md，2026-12-25）"),
              AblationChart(FRAME_W), caption("图 5  RAG 消融实验：RRF 把 Hit@1 从单路 0.25/0.75 提升到 1.00"),
              P("消融结果说明，单靠哈希 Dense 或单靠 BM25 都不足以稳定命中实验设置细节；RRF 通过名次融合显著提升稳定性，Rerank 在 Top-N 阶段进一步改善排序与可解释特征。项目保留 RAG 诊断面板（向量库、Embedding、Rerank、改写路数、Dense/BM25 命中、过滤是否降级、RRF 排名），便于评审现场逐项核对。"),
              h2("7.3  前端与可用性验证"),
              P("前端审计脚本覆盖桌面 1440×1000、手机 390×844、小屏 320×568 三档视口，以及版本对比、中英双栏同步对照、引用图谱、Future Work、CSV→Matplotlib/TikZ、Agent 流式锚点六组动态状态。审计检查页面/控制台错误、4xx/5xx、横向溢出、可访问名称、32px 热区、10.5px 最小文字和移动导航可见性；最终 33/33 全部通过。双栏同步对照在实际文献数据上验证了左右滚动联动与主导侧切换。"),
              h2("7.4  部署与运维"),
              P("本地与评审环境提供 Dockerfile / Docker Compose 一键启动，镜像内置 Tesseract 中英文语言包、libgl（Matplotlib 渲染依赖）和健康检查；支持 memory、Qdrant、Chroma、pgvector 四种向量库后端。Docker Compose 通过 research_data / generated_assets 命名卷持久化文献、SQLite 与图表资源；评审演示默认免登录，配置 PUBLIC_DEMO_USER/PASSWORD 两项非空才启用 Basic Auth。项目不绑定第三方 PaaS，已部署到阿里云自有 Docker 主机，公网评审入口为 https://123.56.142.111/；Caddy 提供 HTTPS 自动续期，Docker 容器以 restart: unless-stopped 运行，数据使用命名卷持久化。GitHub Actions 运行测试、评测与构建。"),
              make_table([
                  ["环境 / 运维项", "配置", "目的"],
                  ["Docker Compose", "research-assistant 服务 + 数据卷 + /health", "一键本地/评审复现；OCR 和图表依赖内置"],
                  ["可选 Qdrant", "docker compose --profile qdrant + VECTOR_STORE=qdrant", "按需启用持久向量库"],
                  ["公网访问", "https://123.56.142.111/；默认免登录；可选 Basic Auth", "评审可直接访问；必要时保护真实模型额度"],
                  ["健康检查", "容器 /health 健康检查；restart: unless-stopped", "异常时自动拉起并便于外部探测"],
                  ["数据与密钥", "SQLite/library 挂卷；API Key 仅环境变量；.env 不入库", "数据可恢复、密钥不泄露"],
              ], [104, 260, FRAME_W - 364], small=True), caption("表 11  部署与运维配置"),
              h2("7.5  风险与应对"),
              P("自托管运行的主要风险包括：模型或外部学术 API 超时/限流、长文档并发导致资源占用、免登录导致模型额度被滥用。系统通过主备模型与熔断、工具降级标识、Token/时间预算、流式错误边界、Docker 数据卷和健康检查降低风险；公开访问时应按需启用 Basic Auth 与额度监控。"),
              h2("7.6  AI 辅助编程协同说明"),
              P("项目开发过程采用 AI 辅助编程工具参与模块骨架生成、重复性代码草稿、测试用例补充、重构建议、文档初稿与 Prompt 版本对比。AI 的贡献主要体现为缩短样板代码和测试编写时间、快速枚举异常路径与提示词表达候选；核心架构、数据结构、Agent 状态机、检索与校验协议、接口契约、关键 bug 定位和最终技术决策均由项目开发者审查确认，不将模型输出直接视为正确结论。"),
              P("所有 AI 建议进入仓库前都经过人工阅读与自动化门禁：103 项离线测试覆盖核心算法与安全边界，7/7 量化基准校验去重、OCR、长文档、RAG、图谱、CSV→TikZ 与 SSE，future_work 42/42、chart 54/54、diagram 44/44 自测通过，33/33 前端审计检查真实浏览器布局，Docker 容器内 103 项测试通过，并在真实 Qdrant、Qwen3-Rerank 与 SSE 环境完成联调。Prompt 调优同样遵循可复现流程：保留旧版本、构造对抗样例、观察失败模式、修改约束或工具边界、重新跑测试与量化指标，确认无回退后才采用。")]

    story += [h1("8  总结与展望"), h2("8.1  总结"),
              P("Research Assistant 不是把多个模型 API 拼成一个聊天框，而是围绕科研证据链构建的一套可审计工作流：DocIR 解决文档结构化问题，Hybrid RAG + Grounded QA 解决证据获取与约束问题，LangGraph Multi-Agent 解决复杂任务规划与协作问题，Graph Mining 与 Future Work 分析解决领域脉络与方向发现问题，写作与图表模块解决科研产出问题。项目以可复现的 103 项测试、7/7 量化基准、33/33 前端检查和真实 Qdrant/Qwen3-Rerank/SSE 联调验证了方案的工程可行性。"),
              h2("8.2  当前局限")]
    for item in [
        "真实多模态模型（视觉理解/生图）受外部服务额度与网络影响，当前以可配置适配器接入，未作为离线回归的硬依赖。",
        "推荐与外部学术检索依赖公开 API 的可用性；离线模式下会明确回退演示候选，不代表实时学术前沿。",
        "图谱规模在 20–100 篇区间表现稳定；百万级文献网络仍需引入图数据库/分布式图计算。",
        "当前公网演示部署在阿里云自有 Docker 主机（https://123.56.142.111/），依赖云主机与账户持续可用；长期大规模并发仍需增加反向代理限流、监控与独立向量库实例。",
    ]:
        story += [bullet(item)]
    story += [h2("8.3  后续展望")]
    for item in [
        "多用户与团队协作：加入 RBAC、共享文献库、审阅意见与版本化写作空间。",
        "更强多模态解析：接入版面模型/公式识别模型，对比 Tesseract 与 PaddleOCR/MinerU 的扫描件效果并建立回归集。",
        "图数据库与增量图谱：将引用图、社区和 Future Work 关系持久化到 Neo4j/图仓库，支持增量更新与跨领域路径分析。",
        "评测驱动优化：扩充真实论文黄金集，对 RAG、Grounded QA、去重、OCR 与 Agent 规划做持续 A/B 和消融。",
        "学术写作闭环：增加段落级引用审计、投稿格式模板、可复现实验清单与审稿意见模拟，进一步提升 AI4S 效率。",
    ]:
        story += [bullet(item)]
    story += [Spacer(1, 6), callout("结论", "以“证据可溯源”为第一性标准，把大模型放进可规划、可工具化、可验证、可降级的科研工作流，是本项目从演示型 AI 产品走向可信科研基础设施的关键。", accent=WARM, bg=WARM_SOFT)]

    story += [PageBreak(), h1("参考资料"), P("以下资料为项目实现中直接使用的标准协议、算法与开源组件，供评审复核；项目内部评测数据来源为仓库 docs/EVALUATION.md、docs/FRONTEND_AUDIT.md 与 docs/DEPLOYMENT.md。", "BodyLeft")]
    for ref in [
        "[1] Cormack G. V., Clarke C. L. A., Buettcher S. Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods. SIGIR, 2009.",
        "[2] Robertson S., Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 2009.",
        "[3] Brin S., Page L. The Anatomy of a Large-Scale Hypertextual Web Search Engine. Computer Networks, 1998.",
        "[4] Blondel V. D., Guillaume J.-L., Lambiotte R., Lefebvre E. Fast unfolding of communities in large networks. Journal of Statistical Mechanics, 2008.",
        "[5] Chen J., Xiao S., Zhang P., et al. BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. arXiv:2402.03216, 2024.",
        "[6] LangGraph Documentation. Stateful multi-actor applications with LLMs. https://langchain-ai.github.io/langgraph/",
        "[7] OpenAI API Documentation. Function calling and JSON mode. https://platform.openai.com/docs/",
        "[8] FastAPI Documentation. https://fastapi.tiangolo.com/",
        "[9] PyMuPDF / MuPDF Documentation. https://pymupdf.readthedocs.io/",
        "[10] Tesseract OCR Documentation. https://tesseract-ocr.github.io/",
        "[11] KaTeX Documentation. https://katex.org/docs/",
        "[12] NetworkX Documentation. Centrality, PageRank and community detection. https://networkx.org/documentation/",
    ]:
        story += [P(ref, "Small")]

def main():
    doc = TechnicalDocTemplate(
        str(OUT_PDF), pagesize=A4, leftMargin=LEFT, rightMargin=RIGHT, topMargin=TOP, bottomMargin=BOTTOM,
        title="Research Assistant 全流程科研助手技术文档", author="Research Assistant Project",
        subject="基于大模型与多 Agent 架构的全流程科研助手技术文档",
        keywords="科研助手, 大模型, Multi-Agent, RAG, LangGraph, 技术文档",
    )
    story = []
    add_front_and_s1_s3(story, doc)
    add_s4(story)
    add_s5_s6(story)
    add_s7_s8_refs(story)
    doc.multiBuild(story)
    print(f"PDF={OUT_PDF}")
    print(f"PAGES={doc.page}")

if __name__ == "__main__":
    main()
