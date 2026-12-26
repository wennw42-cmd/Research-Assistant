# 科研助手 Research Assistant

![CI](https://github.com/wennw42-cmd/Research-Assistant/actions/workflows/ci.yml/badge.svg)

[MIT License](LICENSE) · [贡献指南](CONTRIBUTING.md)

面向科研阅读、论证与写作的全栈 AI Agent 工作台。


**在线演示：<https://123.56.142.111/>**（评审期间保持运行，免登录，HTTPS 自动续期）。

后端使用 FastAPI + LangGraph，前端包含零构建科研工作台（内置中英双栏同步对照）与 TypeScript 同步滚动内核；默认 `mock` 模式可离线运行，配置任意 OpenAI 兼容接口即可切换真实模型。

## 技术架构

系统采用“前端工作台 + FastAPI 服务 + LangGraph Multi-Agent + 文档/RAG/图谱能力层”的分层架构：

| 层次 | 主要实现 |
|---|---|
| 前端交互层 | 零构建科研工作台、内置中英双栏同步对照、TypeScript/Vite 同步滚动内核、KaTeX、SVG 引用图谱、SSE Agent 轨迹 |
| 服务与编排层 | FastAPI、REST、SSE `/chat/stream`、Supervisor 路由、DAG Planner、并发 Executor、Verifier/Reflector、HITL |
| 文档与检索层 | PyMuPDF、XY-Cut 版式分析、Tesseract OCR、DocIR、Dense + BM25、RRF、Rerank（Qwen3-Rerank 原生适配 + 启发式降级）、memory/Qdrant/Chroma/pgvector |
| 模型与工具层 | DeepSeek 文本模型、Qwen-VL 视觉通道、Qwen Embedding、Function Calling 工具链、arXiv/Crossref/OpenAlex/S2/GitHub |
| 图谱与写作层 | NetworkX PageRank/中心性/Louvain、Future Work 聚类去重、综述框架、CSV→Matplotlib/TikZ、BibTeX/LaTeX |
| 运维与安全层 | Docker/Compose、SQLite/本地存储、健康检查、Prompt Injection 隔离、引用/数值 Guardrails、可选 Basic Auth |

更完整的设计说明见 [`ARCHITECTURE.md`](ARCHITECTURE.md)，最终技术文档见 [`output/pdf/Research_Assistant_Technical_Document_v1.2.pdf`](output/pdf/Research_Assistant_Technical_Document_v1.2.pdf)。

## 一键启动

### Docker Compose（推荐给评审 / 部署环境）

```bash
docker compose up --build
```

打开 <http://localhost:8000/>，API 文档在 <http://localhost:8000/docs>，健康检查为 `/health`。

默认使用离线 `mock` 模式。如需真实模型，可在仓库根目录创建 `.env`（参见 `apps/api/.env.example`），或执行：

```bash
docker compose --env-file apps/api/.env up --build
```

### 本地运行

```bash
cd apps/api
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m app.server
```

打开 <http://localhost:8000/>。密钥只放入环境变量或本地 `apps/api/.env`，不要提交真实 key。

## 环境配置

- 环境变量模板：[`apps/api/.env.example`](apps/api/.env.example)。复制为 `apps/api/.env` 后按需填写；默认 `mock` 模式无需任何 Key 即可离线运行。
- Python 运行依赖：[`apps/api/requirements.txt`](apps/api/requirements.txt)；开发/静态检查依赖：[`apps/api/requirements-dev.txt`](apps/api/requirements-dev.txt)（含 Ruff）。
- 前端依赖与锁文件：[`apps/web/compare/package.json`](apps/web/compare/package.json)、[`apps/web/compare/package-lock.json`](apps/web/compare/package-lock.json)。
- 容器环境：[`Dockerfile`](Dockerfile)、[`docker-compose.yml`](docker-compose.yml)；运行说明：[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)。

```bash
cp apps/api/.env.example apps/api/.env
# 离线演示不需要改 Key；使用真实模型时再填写 LLM/VISION/EMBEDDING Key
```

真实 Key 只放在本地 `.env` 或运行环境变量中，`.env` 已被 `.gitignore` 忽略，不会提交到 Git。

## 容器化部署

当前仓库不绑定任何第三方在线托管平台，使用内置 Dockerfile 与 Docker Compose 即可在本地或自有 Docker 主机运行：

- 当前公网演示运行于阿里云 Docker 主机：<https://123.56.142.111/>；`docker compose --env-file apps/api/.env up --build` 可加载真实模型配置；离线演示可直接运行 `docker compose up --build`；
- 文献、SQLite、图表等数据保存在 Docker 命名卷中，容器重启后仍可保留；
- 评审演示默认免登录；设置 `PUBLIC_DEMO_USER` / `PUBLIC_DEMO_PASSWORD` 后自动启用 Basic Auth；
- 健康检查地址为 `/health`，详细运行步骤、环境变量与验收命令见 [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)。

## 官方 PDF 测试用例

将赛事提供的 `pdf/` 目录放在仓库根目录（或子目录），服务启动后执行：

```bash
python scripts/import_official_pdfs.py \
  --pdf-dir pdf \
  --base-url http://127.0.0.1:8000
```

脚本会递归扫描 PDF、分批上传、跳过逐字节重复文件、轮询解析状态，并在解析失败时返回非零退出码。可先用 `--dry-run` 检查待导入清单。大体积 PDF 已通过 `.gitignore` 忽略，目录说明见 [`pdf/README.md`](pdf/README.md)。

## 核心能力

| 模块 | 能力 |
|---|---|
| Agent 工作流 | Supervisor 路由、任务 DAG 规划与同层真并行、六专业子 Agent、主备模型降级/重试/熔断、时间/Token 预算、真实 Function Calling、证据校验/反思、HITL |
| 流式体验 | `/chat/stream` SSE 实时推送节点、并行子任务、工具调用、模型降级事件与答案分片，前端展示可审计执行轨迹 |
| 抗幻觉 RAG | 持久向量库（memory/Qdrant/Chroma/pgvector）、Dense + BM25 → RRF → Rerank（Qwen3-Rerank / 启发式降级）、检索诊断与消融、块级锚点/页码/bbox 溯源 |
| 文档解析 | 单/双栏 PDF、标题树、公式/表格/图片区块、扫描件 OCR、541 页长文档流式解析 |
| 文献工作流 | 文献库、语义去重与 v1/v7 版本差异 + GitHub 复现性联合报告、KaTeX 公式排版双语阅读器、中英双栏同步对照、引用图谱、综述与 Future Work、推荐、写作与 CSV→Matplotlib/TikZ 图表 |
| 模型能力 | 学术翻译、通用问答、图片理解、文生图、语音交互（浏览器 Web Speech API） |
| 可复现性 | 103 项离线测试、Ruff + ESLint 静态检查、Docker 镜像（内置 Tesseract 中英文语言包）、Docker Compose 本地/自托管运行 |

## 赛题硬性用例

```bash
cd apps/api
python -m pytest -q
```

测试覆盖：

- `1706.03762v1` 与 `v7` 的版本去重、主版本选择、差异与合并建议；
- 无文本层扫描 PDF 的 OCR、阅读顺序、表格转 Markdown、真实置信度；
- 541 页长篇文档的流式解析、分层切块、分级加载、内存上限与 IO 控制；
- 20+ 论文引用图谱与图驱动综述黄金集；
- Agent 流式事件协议（phase → token → result）与 SSE 端点契约；
- Agent 工具真实链路：库检索优先、真实原文校验、外部检索降级标识、图谱/翻译/引用导出与有据问答；
- CSV 图表分析、Matplotlib 渲染与 TikZ/pgfplots 导出（8 类图型）；
- KaTeX 0.19.1 离线公式块与行内公式渲染、非法公式回退和 LaTeX 一键复制；
- DAG 同层并行（Barrier 并发验证）、主备模型降级、熔断、Token 预算与细粒度工具事件；
- Prompt Injection 数据隔离、工具路径 allowlist、学术引用与数值 Guardrails；
- GitHub 仓库核验、commit/release、训练/权重/数据信号评分，以及 v1/v7 复现性差异（Agent 工具与 API 均已接入）；
- RAG 可解释诊断：向量库/Embedding/Rerank 实际后端、降级警告、改写、过滤、RRF 排名与消融指标。

## 目录

```text
apps/api/       FastAPI 服务、LangGraph Agent、解析/RAG/图谱模块与内置工作台
apps/web/       TypeScript 对比阅读器与独立前端资源
ARCHITECTURE.md 系统架构、关键决策与风险预案
```

更完整的算法参数、接口清单与实测数据见 [`apps/api/README.md`](apps/api/README.md)。

## 团队信息

| 项目 | 信息 |
|---|---|
| 团队名称 | Research Assistant 项目组 |
| GitHub 维护者 | `wennw42-cmd` |
| 参赛单位 / 学校 | 合肥大学 |
| 项目负责人 | 魏尊喜 |
| Agent / RAG 算法 | 魏尊喜 |
| 后端 / 文档解析 | 魏尊喜 |
| 前端 / 可视化与测试 | 魏尊喜 |

> 本项目由合肥大学魏尊喜完成，覆盖架构设计、Agent/RAG 算法、后端解析、前端交互与测试。

## 界面预览

| 文献库 | 版本对比 + GitHub 复现性 | KaTeX 阅读器 |
|---|---|---|
| ![文献库](docs/screenshots/01-library.png) | ![版本与复现性](docs/screenshots/02-version-reproducibility.png) | ![阅读器](docs/screenshots/03-reader-katex.png) |

| 引用图谱 | CSV → TikZ | Agent 流式轨迹 |
|---|---|---|
| ![引用图谱](docs/screenshots/04-citation-graph.png) | ![CSV TikZ](docs/screenshots/05-csv-tikz.png) | ![Agent 流式](docs/screenshots/06-agent-stream.png) |

| 中英双栏同步对照 | 系统状态 |
|---|---|
| ![中英双栏同步对照](docs/screenshots/12-bilingual-compare.png) | ![系统状态](docs/screenshots/07-system-status.png) |

| 移动端文献库 | 移动端阅读器 | 移动端图谱 | 移动端图表 |
|---|---|---|---|
| ![移动端文献库](docs/screenshots/08-mobile-library.png) | ![移动端阅读器](docs/screenshots/09-mobile-reader.png) | ![移动端图谱](docs/screenshots/10-mobile-graph.png) | ![移动端图表](docs/screenshots/11-mobile-writing-chart.png) |

桌面 8 张 + 移动端 4 张截图可用 `node scripts/capture_screenshots.mjs --base-url http://127.0.0.1:8011` 自动重建。

## 验证与评测

- 全量自动化测试：`cd apps/api && python -m pytest -q`（103 项）；
- 公网验收：<https://123.56.142.111/> 免登录可达，3/3 篇测试文献解析就绪；`你好` 流式响应 1.69 秒，“对比 Transformer 与 BERT 并生成综述”73.23 秒完成并返回 5228 字、45 个来源锚点，校验通过且无错误事件；
- 量化性能报告：[`docs/EVALUATION.md`](docs/EVALUATION.md)，前端审计见 [`docs/FRONTEND_AUDIT.md`](docs/FRONTEND_AUDIT.md)；
- 代码质量：`cd apps/api && ruff check app tests ../../scripts`；`cd apps/web/compare && npm run lint && npm run build`；
- GitHub Actions CI：`.github/workflows/ci.yml`，自动执行 Ruff、ESLint、测试、评测、TypeScript 构建、Docker 构建与容器健康检查；
- Docker 实际验证：镜像可构建，容器启动后 `/health`、`/`、`/api/status` 均返回 200，容器内 103 项测试通过；
- 可选 Qdrant：`docker compose --profile qdrant up --build`（配合 `VECTOR_STORE=qdrant`）；
- 真实 Qdrant 联调：`python -m app.integration_check --qdrant-url http://127.0.0.1:6333`（真实写入/检索/重连持久化验证结果见 `docs/integration_report.json`）；
- 前端版面审计：`node scripts/audit_frontend.mjs --base-url http://127.0.0.1:8011`（9 页 × 3 视口 + 6 组动态流程，含双栏同步对照与 Future Work）；
- 答辩演示脚本：`python scripts/demo_walkthrough.py --base-url http://127.0.0.1:8011`。
