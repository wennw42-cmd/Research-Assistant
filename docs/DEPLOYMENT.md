# 公网部署与评审期可用性

> 当前状态：本文档是上线操作指南，**不代表项目已经在 Render 上线**。仓库中的 `render.yaml` 只是可复用的部署模板；目前还没有创建 Render 实例，临时演示地址来自本机 Cloudflare Quick Tunnel。

## 目标

- 公网 HTTPS 稳定地址；
- 评审期间进程不休眠、单实例常驻；
- 文献库与历史数据使用持久化卷；
- 评审演示默认免登录；如需限制真实模型额度，可选用 Basic Auth；
- `/health` 可被外部监控和平台健康检查访问。

## 推荐方案：Render Web Service（Docker + 持久磁盘）

仓库已提供 [`render.yaml`](../render.yaml) 作为可选部署蓝图；连接 GitHub 仓库后可按 Blueprint 创建：

1. Render 控制台选择 **New → Blueprint**，连接仓库；
2. 确认服务区域（默认 `singapore`）、Dockerfile 和 `/health` 健康检查；
3. 在环境变量中填写：
   - 文本通道：`LLM_API_KEY`（DeepSeek Secret）、`LLM_BASE_URL=https://api.deepseek.com/v1`、`LLM_MODEL=deepseek-chat`
   - 视觉通道：`VISION_API_KEY`（百炼 Secret）、`VISION_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`、`VISION_MODEL=qwen2-vl-plus`、`VISION_FALLBACK_MODEL=qwen3-vl-plus`
   - Embedding：`EMBEDDING_API_KEY`（百炼 Secret）、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL=qwen3.7-text-embedding`
   - `PUBLIC_DEMO_USER`、`PUBLIC_DEMO_PASSWORD` 默认可留空（免登录）；仅在需要防止额度滥用时设置
4. 确认挂载 5 GB 持久磁盘到 `/app/data`；
5. 部署后打开 Render 提供的 `https://*.onrender.com` 地址，先访问 `/health`，再检查首页；仅当启用了 Basic Auth 时使用测试账号登录。

> 免费实例会休眠，不满足“评审期间保持可用”；生产演示应选择常驻实例并保持 `min instances = 1`。

### 费用参考（以 Render 当前公开价格为准）

- 常驻计算：`0.5c-512mb` 约 `$7/月`；`1c-2g` 约 `$25/月`。
- 持久磁盘：`$0.25/GB/月`，5GB 约 `$1.25/月`。
- 轻量演示可选 `0.5c-512mb`，总计约 `$8.25/月`；如果评审会跑 500+ 页长文、OCR 和并发请求，建议选 `1c-2g`，总计约 `$26.25/月`，避免 512MB 内存吃紧。
- 新账号可能获得平台赠送额度，实际抵扣和税费以 Render 结算页为准。

## 关键环境变量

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

SQLITE_PATH=/app/data/research_assistant.db
LIBRARY_PATH=/app/data/library
VECTOR_STORE=memory
OCR_LANG=chi_sim+eng
# 可选：两项均留空表示免登录
PUBLIC_DEMO_USER=
PUBLIC_DEMO_PASSWORD=
AGENT_HITL=false
```

不要把真实 `.env`、API Key 或演示密码提交到 Git。

## 上线前验收

```bash
curl -i https://<你的域名>/health          # 期望 200
curl -i https://<你的域名>/                 # 免登录模式期望 200
curl -i https://<你的域名>/api/status       # 免登录模式期望 200
```

随后运行公开地址前端审计：

```bash
node scripts/audit_frontend.mjs \
  --base-url https://<你的域名>
```

并验证：

- `/#library` 能加载已解析文献；
- 阅读器、图谱、CSV→TikZ 可直接打开；
- `/chat/stream` 的 SSE 能持续输出 `phase → token → result`；
- 上传/解析一份 PDF 后重启服务，文献仍在；
- `/health` 监控连续 24 小时无失败。

## 官方测试用例导入

将赛事官方 `pdf/` 目录放到本地后，对已部署服务执行批量导入：

```bash
python scripts/import_official_pdfs.py \
  --pdf-dir pdf \
  --base-url https://<你的域名>
```

脚本会递归扫描 PDF、分批上传、跳过重复文件并轮询 `/api/papers` 直到解析完成；正式评审前应覆盖 v1/v7、扫描件与 500+ 页长文三类用例。

## 可用性监控

仓库提供 `.github/workflows/uptime.yml`。在 GitHub 仓库的 **Settings → Secrets and variables → Actions → Variables** 添加：

```text
PUBLIC_DEMO_URL=https://<你的域名>
```

工作流会每 10 分钟请求 `/health`，失败时会留下 Actions 失败记录。平台侧同时开启自动重启和健康检查。

## 临时预览方案

赛前可以使用 Cloudflare Quick Tunnel 从本机临时映射到公网，但它的地址会随隧道重建而变化，且要求本机持续开机联网，**不能替代正式评审部署**。临时地址与运行状态只保存在本机 `.public-demo/state.json`（已 gitignore）。
