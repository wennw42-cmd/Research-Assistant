# 部署与运行说明

> **当前评审演示地址：<https://123.56.142.111/>**（免登录）。
> 运行环境：阿里云北京轻量应用服务器，Docker Compose 单实例，2 vCPU / 2 GiB / 4 GiB Swap，Caddy HTTPS 入口，容器 `restart: unless-stopped`。健康检查、首页与 `/api/status` 均已公网验证为 200。

> 当前项目**不绑定任何第三方在线托管平台**，也不包含平台专用部署配置。推荐使用仓库内置的 Dockerfile 与 Docker Compose，在本地电脑或自有 Docker 主机上运行。

## 目标

- 一条命令启动完整前后端与 Agent 服务；
- 默认 `mock` 模式无需 Key 即可离线运行；
- 通过 `.env` 或环境变量接入 DeepSeek、Qwen-VL、Embedding 与 Rerank；
- 文献、SQLite 与生成资源使用 Docker 命名卷持久化；
- 默认免登录；需要限制访问时可选 Basic Auth；
- `/health` 可用于容器健康检查和外部探测。

## 当前公网验收记录

- 地址：<https://123.56.142.111/>，HTTP 自动 308 跳转 HTTPS；
- 首页、`/health`、`/api/status` 均为 `200`；
- 公网 `POST /chat/stream`：普通对话 1.69 秒完成；复合综述 73.23 秒完成，返回 5228 字与 45 个来源锚点，最终 `status=ok`、`verify.passed=true`、无 `error` 事件；
- 文献库导入 3 篇测试文献，全部 `ready`；
- 公网前端审计 33/33 通过（27 组页面/视口 + 6 组动态流程）；
- 容器内存占用约 127 MiB，Docker `restart: unless-stopped`，Caddy 负责 HTTPS 与合法 IP 证书自动续期。

## Docker Compose 快速启动

```bash
# 1. 准备环境变量（离线演示也可以不创建，默认使用 mock 模式）
cp apps/api/.env.example apps/api/.env

# 2. 启动
docker compose up --build
```

使用真实模型配置启动：

```bash
docker compose --env-file apps/api/.env up --build
```

启动后访问：

- 首页：<http://localhost:8000/>
- API 文档：<http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/health>

停止服务：

```bash
docker compose down
```

> `docker compose down -v` 会删除命名卷及其中文献、SQLite 和生成资源，请确认后再执行。

## 中国大陆主机构建加速（可选）

`Dockerfile` 与 Compose 支持通过构建参数切换 apt / pip 镜像，默认仍使用官方源，不影响其他地区部署：

```env
APT_MIRROR=mirrors.aliyun.com
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
```

若 Docker Hub 访问较慢，可在主机 `/etc/docker/daemon.json` 配置可用的 `registry-mirrors` 后重启 Docker。该配置属于部署主机环境，不写入仓库或镜像。

## 数据持久化

`docker-compose.yml` 默认创建以下命名卷：

- `research_data`：挂载到 `/app/data`，保存 PDF 原文件、解析结果、SQLite、向量数据与译文；
- `generated_assets`：挂载到 `/app/app/static/generated`，保存图表等生成资源；
- `qdrant_data`：启用 Qdrant profile 时保存向量库数据。

容器重启或重新创建后，命名卷中的数据会保留。迁移或备份时可直接备份这些 Docker 卷。

## 可选 Qdrant

默认使用内存向量库；如需持久向量库，可启用 Qdrant profile：

```bash
docker compose --profile qdrant up --build
```

并在 `apps/api/.env` 中设置：

```env
VECTOR_STORE=qdrant
QDRANT_URL=http://qdrant:6333
```

## 关键环境变量

完整模板见 [`apps/api/.env.example`](../apps/api/.env.example)。

```env
LLM_PROVIDER=openai_compatible
LLM_API_KEY=***
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat

VISION_MODEL=qwen2-vl-plus
VISION_FALLBACK_MODEL=qwen3-vl-plus
VISION_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
VISION_API_KEY=***

EMBEDDING_MODEL=qwen3.7-text-embedding
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_API_KEY=***

RERANK_MODEL=qwen3-rerank
RERANK_BACKEND=auto

VECTOR_STORE=memory
OCR_LANG=chi_sim+eng
AGENT_HITL=false
AGENT_MAX_WALL_SECONDS=180
AGENT_MAX_TOKENS=240000

# 可选：两项均非空时启用 Basic Auth；留空为免登录
PUBLIC_DEMO_USER=
PUBLIC_DEMO_PASSWORD=
```

不要把真实 `.env`、API Key 或访问密码提交到 Git。

## 验证

```bash
curl -i http://127.0.0.1:8000/health        # 期望 200
curl -i http://127.0.0.1:8000/               # 免登录模式期望 200
curl -i http://127.0.0.1:8000/api/status     # 免登录模式期望 200
```

建议检查：

- `/#library` 能打开文献库；
- 阅读器、图谱、CSV→TikZ 页面可正常打开；
- `/chat/stream` 的 SSE 能持续输出 `phase → token → result`；
- 上传并解析一份 PDF 后执行 `docker compose restart`，容器恢复后文献仍在；
- 运行 `python -m pytest -q`、`python -m app.evaluate` 与前端审计脚本。

## 官方 PDF 测试用例导入

将赛事提供的 `pdf/` 目录放在仓库根目录后执行：

```bash
python scripts/import_official_pdfs.py \
  --pdf-dir pdf \
  --base-url http://127.0.0.1:8000
```

脚本会递归扫描 PDF、分批上传、跳过重复文件并轮询 `/api/papers` 直到解析完成；正式评审前应覆盖 v1/v7、扫描件与 500+ 页长文三类用例。

## 可选访问保护

设置以下两项非空后，服务自动启用 Basic Auth：

```env
PUBLIC_DEMO_USER=reviewer
PUBLIC_DEMO_PASSWORD=change-me
```

公开部署时建议同时限制入站端口、保持 API Key 仅通过环境变量注入，并为访问地址配置 HTTPS。项目本身不提供任何固定的在线演示地址。
