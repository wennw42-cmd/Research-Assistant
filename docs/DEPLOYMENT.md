# 公网部署与评审期可用性

> 当前状态：本文档是上线操作指南，**不代表项目已经在 Render 上线**。仓库中的 `render.yaml` 已调整为 **Render Free 免费单实例优先**；目前还没有创建 Render 实例，临时演示地址来自本机 Cloudflare Quick Tunnel。

## 目标

- 免费优先：不购买实例、不挂载付费磁盘即可获得固定公网 HTTPS 地址；
- 评审演示默认免登录，打开地址即可体验；
- `/health` 可被平台健康检查和外部监控访问；
- 免费实例通过定时健康检查尽量保持唤醒；
- 明确免费模式的临时存储限制，需要持久化时再升级付费方案。

## 推荐方案：Render Free Web Service（免费优先）

仓库已提供 [`render.yaml`](../render.yaml) 作为免费优先部署蓝图；连接 GitHub 仓库后可按 Blueprint 创建：

1. Render 控制台选择 **New → Blueprint**，连接仓库；
2. 确认服务区域为 `singapore`、运行时为 Docker、健康检查为 `/health`；
3. 确认实例计划为 `free`，**不要添加持久磁盘（Disk）**。免费实例不支持持久磁盘，当前蓝图也已移除磁盘配置；
4. 在环境变量中填写：
   - 文本通道：`LLM_API_KEY`（DeepSeek Secret）、`LLM_BASE_URL=https://api.deepseek.com/v1`、`LLM_MODEL=deepseek-chat`
   - 视觉通道：`VISION_API_KEY`（百炼 Secret）、`VISION_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`、`VISION_MODEL=qwen2-vl-plus`、`VISION_FALLBACK_MODEL=qwen3-vl-plus`
   - Embedding：`EMBEDDING_API_KEY`（百炼 Secret）、`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL=qwen3.7-text-embedding`
   - `PUBLIC_DEMO_USER`、`PUBLIC_DEMO_PASSWORD` 默认可留空（免登录）；仅在需要防止额度滥用时设置
5. 部署完成后打开 Render 提供的固定 `https://*.onrender.com` 地址，先访问 `/health`，再检查首页；
6. 在 GitHub 仓库 **Settings → Secrets and variables → Actions → Variables** 添加 `PUBLIC_DEMO_URL=https://<你的域名>`，使 `.github/workflows/uptime.yml` 每 5 分钟访问 `/health`，尽量保持免费实例唤醒；
7. 正式评审前运行官方测试用例导入脚本，并把成功解析的文献保留在当前运行实例中。

> 如果 Blueprint 仍提示绑定银行卡，请先检查是否误选了付费 plan 或添加了磁盘；也可以改用 **New → Web Service** 手动创建，选择 Free 计划、Docker 运行时并保持无磁盘配置。平台政策和额度以 Render 控制台为准。

### 免费模式限制

- **算力**：`0.1 CPU / 512 MB RAM`，适合功能演示和短文档；500+ 页长文、扫描件 OCR 与并发解析会明显变慢，建议逐份上传；
- **休眠**：免费实例闲置约 15 分钟后会休眠，下一次访问需要冷启动；GitHub Actions 每 5 分钟的健康检查用于尽量保持唤醒，但调度延迟时仍可能休眠；
- **临时存储**：免费实例不能挂载持久磁盘，`/app/data` 会在重新部署、重启或休眠重建后清空，已上传文献与索引不会跨实例保留；
- **内存优化**：`render.yaml` 已限制 `AGENT_MAX_PARALLEL=2`，并设置 `MALLOC_ARENA_MAX=2`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`，减少小内存环境下的并发与线程开销；
- **使用额度**：免费实例时长与带宽额度以 Render 当前账户政策为准。

## 可选升级：付费常驻实例 + 持久磁盘

如果评审要求“零休眠 + 重启不丢文献”或需要稳定运行 500+ 页 OCR，建议在 Render 控制台升级：

- 常驻计算：`0.5c-512mb` 约 `$7/月`；`1c-2g` 约 `$25/月`；
- 持久磁盘：`$0.25/GB/月`，5 GB 约 `$1.25/月`，挂载到 `/app/data`；
- 轻量常驻演示可选 `0.5c-512mb` + 5 GB 磁盘，总计约 `$8.25/月`；
- 长文档、OCR 和并发请求较多时建议 `1c-2g` + 5 GB 磁盘，总计约 `$26.25/月`；
- 实际抵扣、税费和可用套餐以 Render 结算页为准。

从免费切换到付费时，在 Render 服务设置中调整实例计划并添加 `/app/data` 持久磁盘即可，无需修改应用代码。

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
AGENT_HITL=false
# 可选：两项均留空表示免登录
PUBLIC_DEMO_USER=
PUBLIC_DEMO_PASSWORD=
```

不要把真实 `.env`、API Key 或演示密码提交到 Git；Render 中标记为 `sync: false` 的变量需要在控制台手动填写。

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
- 上传/解析一份 PDF 后，在实例未重启期间可以继续访问；
- **免费模式**：确认已知晓重新部署或休眠重建后数据会清空；重启后数据保留属于付费持久磁盘验收项；
- `/health` 监控连续 24 小时无失败。

## 官方测试用例导入

将赛事官方 `pdf/` 目录放到本地后，对已部署服务执行批量导入：

```bash
python scripts/import_official_pdfs.py \
  --pdf-dir pdf \
  --base-url https://<你的域名>
```

脚本会递归扫描 PDF、分批上传、跳过重复文件并轮询 `/api/papers` 直到解析完成；正式评审前应覆盖 v1/v7、扫描件与 500+ 页长文三类用例。免费模式每次重新部署后需要重新导入。

## 可用性监控

仓库提供 `.github/workflows/uptime.yml`，每 5 分钟请求一次 `/health`，失败时会留下 Actions 失败记录并自动重试，以便在健康检查失败时触发免费实例的冷启动。使用步骤：

1. 在 GitHub 仓库 **Settings → Secrets and variables → Actions → Variables** 添加：

```text
PUBLIC_DEMO_URL=https://<你的域名>
```

2. 在 **Actions → Public Demo Uptime → Run workflow** 手动运行一次，确认能访问成功；
3. 保持工作流启用，并定期检查 Actions 记录。

> 定时任务不能替代付费常驻实例；如果 GitHub Actions 调度延迟或 Render 主动维护，免费实例仍可能休眠或短暂不可用。

## 临时预览方案

赛前可以使用 Cloudflare Quick Tunnel 从本机临时映射到公网，但它的地址会随隧道重建而变化，且要求本机持续开机联网，**不能替代正式评审部署**。临时地址与运行状态只保存在本机 `.public-demo/state.json`（已 gitignore）。
