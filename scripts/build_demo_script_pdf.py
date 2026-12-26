#!/usr/bin/env python3
"""生成 Research Assistant 演示视频演讲稿 PDF。"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pdf"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "Research_Assistant_Demo_Video_Script.pdf"

FONT_REGULAR = Path(r"C:\Windows\Fonts\Deng.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\Dengb.ttf")
if not FONT_REGULAR.exists() or not FONT_BOLD.exists():
    raise SystemExit("未找到 DengXian 字体，请修改脚本内字体路径。")
pdfmetrics.registerFont(TTFont("RA", str(FONT_REGULAR)))
pdfmetrics.registerFont(TTFont("RA-Bold", str(FONT_BOLD)))
pdfmetrics.registerFontFamily("RA", normal="RA", bold="RA-Bold", italic="RA", boldItalic="RA-Bold")
pdfmetrics.registerFontFamily("RA-Bold", normal="RA-Bold", bold="RA-Bold", italic="RA-Bold", boldItalic="RA-Bold")

INK = HexColor("#1E1C18")
MUTED = HexColor("#5F665F")
FAINT = HexColor("#858C84")
TEAL = HexColor("#0F6B5C")
TEAL_DARK = HexColor("#0A4F45")
TEAL_PALE = HexColor("#F5FAF8")
WARM = HexColor("#B45309")
WARM_SOFT = HexColor("#FFF5E8")
LINE = HexColor("#D8E2DD")
PAPER = HexColor("#FBF9F4")
WHITE = colors.white

PAGE_W, PAGE_H = A4
LEFT, RIGHT, TOP, BOTTOM = 46, 46, 62, 45
FRAME_W = PAGE_W - LEFT - RIGHT

def st(name, **kw):
    base = dict(fontName="RA", fontSize=10.2, leading=16.2, textColor=INK, spaceAfter=4)
    base.update(kw)
    return ParagraphStyle(name, **base)

S = {
    "Body": st("Body", fontSize=11.2, leading=18.8, spaceAfter=5),
    "Scene": st("Scene", fontSize=9.5, leading=14.8, textColor=MUTED, spaceAfter=0),
    "Closing": st("Closing", fontName="RA-Bold", fontSize=10.5, leading=16.5, textColor=TEAL_DARK, spaceAfter=0),
    "Small": st("Small", fontSize=8.5, leading=12.7, textColor=MUTED, spaceAfter=2),
    "CoverTitle": st("CoverTitle", fontName="RA-Bold", fontSize=28, leading=36, textColor=TEAL_DARK, spaceAfter=7),
    "CoverSub": st("CoverSub", fontName="RA-Bold", fontSize=14, leading=21, textColor=INK, spaceAfter=8),
    "CoverDesc": st("CoverDesc", fontSize=10.2, leading=17.5, textColor=MUTED, spaceAfter=4),
    "SectionTitle": st("SectionTitle", fontName="RA-Bold", fontSize=11.5, leading=16, textColor=INK, spaceAfter=0),
    "Time": st("Time", fontName="RA-Bold", fontSize=9.2, leading=12, textColor=WHITE, alignment=TA_CENTER, spaceAfter=0),
    "Cell": st("Cell", fontSize=8.7, leading=12, spaceAfter=0),
    "CellHead": st("CellHead", fontName="RA-Bold", fontSize=8.6, leading=11.5, textColor=WHITE, spaceAfter=0),
    "Checklist": st("Checklist", fontSize=10.2, leading=16.8, leftIndent=14, bulletIndent=3, spaceAfter=4, bulletFontName="RA", bulletFontSize=8.6),
}

def P(text, style="Body"):
    return Paragraph(text, S[style])

def section_header(time_range, title):
    t = Table([[Paragraph(time_range, S["Time"]), Paragraph(title, S["SectionTitle"])]],
              colWidths=[92, FRAME_W - 92], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), TEAL_DARK),
        ("BACKGROUND", (1, 0), (1, 0), TEAL_PALE),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LINEAFTER", (0, 0), (0, 0), 0.6, TEAL_DARK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t

def scene_box(text):
    t = Table([[Paragraph("<b>【画面】</b> " + text, S["Scene"])]], colWidths=[FRAME_W - 8])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARM_SOFT),
        ("LINEBEFORE", (0, 0), (0, -1), 2.5, WARM),
        ("BOX", (0, 0), (-1, -1), 0.4, HexColor("#F0DFC7")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t

def callout(title, body, *, accent=TEAL, bg=TEAL_PALE):
    inner = Table([[Paragraph(f"<b>{title}</b>", S["Closing"])], [Paragraph(body, S["Body"])]],
                  colWidths=[FRAME_W - 14])
    inner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3, accent),
        ("BOX", (0, 0), (-1, -1), 0.4, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 9),
    ]))
    return inner

def timeline_table(rows):
    cooked = [[Paragraph("时间", S["CellHead"]), Paragraph("内容", S["CellHead"])]]
    for time_range, title in rows:
        cooked.append([Paragraph(time_range, S["Cell"]), Paragraph(title, S["Cell"])])
    t = Table(cooked, colWidths=[94, FRAME_W - 94], repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL_DARK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, LINE),
        ("BOX", (0, 0), (-1, -1), 0.55, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, TEAL_PALE]),
    ]))
    return t

def checklist(items):
    return [Paragraph(item, S["Checklist"], bulletText="•") for item in items]

class ScriptDocTemplate(BaseDocTemplate):
    def __init__(self, filename, **kw):
        super().__init__(filename, **kw)
        frame = Frame(LEFT, BOTTOM, FRAME_W, PAGE_H - TOP - BOTTOM, id="body",
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=self._decorate)])

    def _decorate(self, canv, doc):
        if doc.page == 1:
            canv.saveState()
            canv.setFillColor(PAPER)
            canv.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
            canv.setFillColor(TEAL_DARK)
            canv.rect(0, 0, 16, PAGE_H, stroke=0, fill=1)
            canv.setFillColor(WARM)
            canv.rect(16, 0, PAGE_W - 16, 8, stroke=0, fill=1)
            canv.setStrokeColor(HexColor("#D6E5DF"))
            canv.setLineWidth(0.8)
            pts = [(448, 708), (502, 734), (530, 686), (478, 660), (542, 632), (472, 608)]
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    if (i + j) % 2 == 0:
                        canv.line(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
            canv.setFillColor(HexColor("#D6E5DF"))
            for x, y in pts:
                canv.circle(x, y, 3, stroke=0, fill=1)
            canv.restoreState()
            return
        canv.saveState()
        canv.setStrokeColor(HexColor("#DDE6E2"))
        canv.setLineWidth(0.45)
        canv.line(LEFT, PAGE_H - 39, PAGE_W - RIGHT, PAGE_H - 39)
        canv.setFont("RA", 7.3)
        canv.setFillColor(FAINT)
        canv.drawString(LEFT, PAGE_H - 33, "Research Assistant · 演示视频演讲稿")
        canv.drawRightString(PAGE_W - RIGHT, PAGE_H - 33, "约 7 分钟 · 1080p · 普通话")
        canv.line(LEFT, 31, PAGE_W - RIGHT, 31)
        canv.setFont("RA", 7.5)
        canv.setFillColor(MUTED)
        canv.drawCentredString(PAGE_W / 2, 20, f"第 {doc.page} 页")
        canv.restoreState()

SECTIONS = [
    (
        "00:00–00:40", "开场与项目介绍",
        "打开演示首页，依次展示顶部标题、左侧导航和文献库首屏。",
        "大家好，今天演示的是 Research Assistant——一套面向科研阅读、论证与写作的全流程 AI Agent 工作台。科研人员真正的工作并不只是“问一个问题”，还需要筛选论文、对比版本、定位原文、构建引用脉络、提炼 Future Work，最后把证据组织成综述、图表和论文段落。Research Assistant 要解决的核心问题是：让大模型的每一个结论，都能回到可核验的原文。它不是简单的聊天框，而是把文档解析、混合检索、多智能体编排、来源溯源和学术写作串成一个闭环。",
    ),
    (
        "00:40–01:35", "文献库、解析与版本治理",
        "进入“文献库”，展示已解析论文；点击“版本对比”，展开 v1/v7 差异、段落修订和 GitHub 复现性报告。",
        "首先看文献库。系统支持 PDF 批量上传，后台自动完成版式解析、标题树构建、公式表格识别和 OCR 兜底。这里展示的是 Transformer 论文的 v1 和 v7 两个版本。系统会优先识别同一 arXiv 主干，再结合标题、摘要和正文向量判断版本关系，最后给出逐段的新增、删除和数值修订，而不是简单覆盖旧版本。右边同时生成 GitHub 复现性报告：训练代码、复现脚本、模型权重、数据集和推理代码，每一条都来自真实仓库证据，并明确标注是否已核验。去重不是把版本丢掉，而是保留版本链和可追溯的修订事实。",
    ),
    (
        "01:35–02:25", "双语阅读与原文溯源",
        "打开“阅读器”，展示标题树、KaTeX 公式和双语对照；点击正文引用跳转到目标段落，再演示划词翻译和导出。",
        "接下来进入阅读器。系统按解析后的标题树组织全文，公式使用离线 KaTeX 渲染，双语模式按段落对齐原文和译文，并支持中英双栏同步对照，拖动任意一栏另一栏会跟随联动；还可以跟随页码、单页翻译、全文翻译，也可以对选中文本进行即时翻译。更关键的是溯源。正文里的引用按钮不是装饰，点击后会直接定位到原文的对应段落。这解决了科研阅读里最常见的问题：看到了结论，却找不到证据到底在哪一页、哪一段。",
    ),
    (
        "02:25–03:20", "引用图谱与 Future Work",
        "进入“引用图谱”，点击“建图”；展示节点、社区、基石论文和边缘衍生论文；再点击“Future Work”。",
        "第三个核心模块是引用图谱。系统把论文作为节点、引用关系作为有向边，用 PageRank、介数中心性、接近中心性和度中心性综合筛选基石论文，再用 Louvain 社区发现识别不同研究子群。同时，低被引但跨社区引用活跃的论文，会被标记为边缘衍生论文，帮助研究者发现可能的交叉创新点。在 Future Work 模块，系统抽取多篇论文的未来工作，做词面聚类去重，再根据后续论文判断哪些方向已经解决、哪些仍然开放。整个过程不调用 LLM 凭空推断，每一条输出都保留原文依据。",
    ),
    (
        "03:20–04:25", "Agent 对话、任务规划与流式执行",
        "进入“对话 / 任务”，发送一条复合任务；展示执行轨迹、SSE 阶段事件、Function Calling 工具调用和最终证据清单。",
        "现在演示 Agent 对话。这里输入一个复合任务，比如“对比两篇论文的方法差异，并生成一段综述”。系统不会直接让模型自由发挥，而是先经过 Supervisor 路由，再由 Planner 把目标拆成可执行的 DAG。没有依赖的子任务并行执行，存在依赖的子任务按拓扑顺序执行。执行过程中，前端通过 SSE 实时展示阶段轨迹：检索、工具调用、模型重试、降级、证据校验，用户可以看到系统正在做什么，但不会暴露私有思维链。模型调用走统一的 Function Calling 工具链，包含文献检索、PDF 解析、语义去重、外部学术搜索、引用图谱、复现性核验、写作和图表导出。每个工具都使用统一信封返回，异常会被模型看到并自纠，而不是直接把整条链路炸掉。",
    ),
    (
        "04:25–05:10", "抗幻觉 RAG 与学术 Guardrails",
        "返回“文献问答”提交问题；展示回答中的 [E1] 可点击锚点、证据卡、Dense/BM25、RRF、Rerank 和检索诊断；再展示系统状态中的模型与检索配置。",
        "这一部分是项目的核心 AI 技术亮点：抗幻觉 RAG。检索链路先做查询改写和意图过滤，再同时进行 Dense 向量检索和 BM25 稀疏检索，通过 RRF 按名次融合，最后进入 Qwen3-Rerank 重排。它解决的是单一路检索不稳定、不同分数尺度不可比的问题。生成阶段不是简单提示模型“不要编造”，而是把四类约束写进代码：引用必须能解析到输入片段；数值必须与原文逐字一致；没有证据的句子不能冒充原文事实；证据不足时必须拒答或降级为原文摘录。回答里的 [E1] 可以直接点击到证据卡和原文段落，真正形成“回答—证据—原文”的溯源链。再加上 Prompt Injection 隔离、工具权限 allowlist、引用校验和数值 Guardrails，模型的能力被放进了一个可审计的边界里。",
    ),
    (
        "05:10–05:55", "学术写作与 CSV 图表导出",
        "进入“写作助手”，上传 CSV，选择“Matplotlib + TikZ”，点击生成图表，展示预览、Matplotlib 脚本和 TikZ/pgfplots 下载。",
        "科研工作的最后一公里是产出。写作助手可以基于研究想法生成论文框架，参考文献只从库内真实条目检索，避免凭空生成引用。在图表模块，我们上传一份 CSV，系统会自动推荐图型，生成 300 dpi Matplotlib 脚本，并同步导出 TikZ/pgfplots 文档和中英文 Figure Caption。支持折线、柱状、分组柱状、散点、直方图、雷达、热力图和类别频数图。这意味着从数据到论文图表，不需要再手工复制粘贴和重写格式。",
    ),
    (
        "05:55–06:40", "AI 技术亮点与工程闭环",
        "打开“系统状态”，展示 DeepSeek、视觉模型、Embedding 和检索状态；再切回首页或 README 的评测摘要。",
        "最后总结一下项目的 AI 技术亮点。文本 Agent 当前接入 DeepSeek-V3，视觉理解接入 Qwen-VL 系列；视觉模型不可用时会自动回退，Embedding 与 Qwen3-Rerank 使用真实语义模型，并保留本地 hash 与启发式降级路径。主备模型、重试、熔断、Token 和时间预算都在 Provider 层统一处理。工程层面，项目通过 103 项自动化测试、7/7 量化基准、33/33 前端版面审计，并在 Docker、真实 Qdrant 和公网 SSE 环境中完成联调。RAG 消融实验里，单路检索的 Hit@1 只有 0.25 到 0.75，RRF 融合后提升到 1.00。这说明我们不是只做了一个“能回答”的 Demo，而是把规划、检索、校验、降级、部署和评测做成了一个可复现的工程闭环。",
    ),
    (
        "06:40–07:10", "总结与展望",
        "回到工作台首页，展示完整导航，最后停留在项目标题和演示入口。",
        "Research Assistant 的核心价值，是把科研人员从反复找原文、反复复制证据、反复组织材料的重复劳动中解放出来，同时让 AI 的输出保持可验证、可追溯、可复现。未来我们会继续扩展更强多模态解析、图数据库、团队协作和章节级引用审计，让这套系统真正成为可信的 AI4S 科研基础设施。感谢观看。",
    ),
]

TIMELINE = [
    ("00:00–00:40", "开场与项目介绍"),
    ("00:40–01:35", "文献库、解析与版本治理"),
    ("01:35–02:25", "双语阅读与原文溯源"),
    ("02:25–03:20", "引用图谱与 Future Work"),
    ("03:20–04:25", "Agent 对话、任务规划与流式执行"),
    ("04:25–05:10", "抗幻觉 RAG 与学术 Guardrails"),
    ("05:10–05:55", "学术写作与 CSV 图表导出"),
    ("05:55–06:40", "AI 技术亮点与工程闭环"),
    ("06:40–07:10", "总结与展望"),
]

def build_story():
    story = []
    story += [Spacer(1, 34), P("演示视频 · 录制演讲稿", "Small"),
              Spacer(1, 34), P("Research Assistant", "CoverTitle"),
              P("全流程科研助手演示视频演讲稿", "CoverSub"), Spacer(1, 6),
              P("项目介绍 · 核心功能演示 · AI 技术亮点展示", "CoverDesc"),
              Spacer(1, 24)]
    meta = Table([
        [P("建议时长", "Small"), P("约 7 分钟", "Body"), P("语言", "Small"), P("普通话讲解，可配字幕", "Body")],
        [P("视频格式", "Small"), P("MP4，1920×1080，30fps", "Body"), P("语速", "Small"), P("约 230–250 字/分钟", "Body")],
    ], colWidths=[58, 190, 58, 170])
    meta.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.6, LINE),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story += [meta, Spacer(1, 18),
              callout("使用方式", "正文按时间轴分段；每段先给出【画面】操作提示，再给出可直接朗读的旁白。录制时按照画面提示切换页面，旁白按正常语速朗读即可。"),
              Spacer(1, 12),
              timeline_table(TIMELINE), PageBreak()]

    for time_range, title, scene, narration in SECTIONS:
        story.append(KeepTogether([
            section_header(time_range, title),
            Spacer(1, 5),
            scene_box(scene),
            Spacer(1, 8),
            P(narration),
            Spacer(1, 12),
        ]))

    story += [PageBreak(), section_header("录制前", "录制前检查清单"), Spacer(1, 10)]
    story += checklist([
        "使用 1920×1080 浏览器窗口，浏览器缩放保持 100%；",
        "提前启动服务，确认文献库中已有 v1/v7、扫描件和长文档演示数据；",
        "关闭 API Key、.env 和任何密钥配置页面，避免录进视频；",
        "演示顺序固定为：文献库 → 版本对比 → 阅读器 → 引用图谱 → Agent 对话 → 有据问答 → 写作/图表 → 系统状态；",
        "旁白若超时，优先压缩“文献库”和“图表”两段，保留 Agent、RAG、溯源和创新点；",
        "录制完成后检查：普通话清晰、画面无密钥、分辨率不低于 1080p、最终输出为 MP4。",
    ])
    story += [Spacer(1, 12),
              callout("字幕建议", "字幕优先保留每段首句和关键数字，例如 DeepSeek-V3、Qwen-VL、Hybrid RAG、Function Calling、103 项测试、7/7 量化基准、33/33 前端审计；技术名词首次出现时保留英文，便于评审识别。")]
    return story

def main():
    doc = ScriptDocTemplate(
        str(OUT_PDF), pagesize=A4, leftMargin=LEFT, rightMargin=RIGHT,
        topMargin=TOP, bottomMargin=BOTTOM,
        title="Research Assistant 演示视频演讲稿",
        author="Research Assistant Project",
        subject="5–8 分钟普通话演示视频演讲稿",
        keywords="Research Assistant, 演示视频, 演讲稿, AI Agent, RAG",
    )
    doc.build(build_story())
    print(f"PDF={OUT_PDF}")
    print(f"PAGES={doc.page}")

if __name__ == "__main__":
    main()
