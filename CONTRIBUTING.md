# 贡献指南

感谢你关注 Research Assistant。项目优先欢迎能提升学术准确性、可追溯性和可复现性的改进。

## 开发环境

1. Python 3.11+，建议在 `apps/api` 下创建虚拟环境；
2. 安装开发依赖：`pip install -r apps/api/requirements-dev.txt`（含 Ruff）；
3. 前端为原生 HTML/CSS/JS，无需构建；直接运行 `cd apps/api && python -m app.server`；
4. 需要容器环境时运行 `docker compose up --build`。

## 提交前检查

```bash
cd apps/api
ruff check app tests ../../scripts
python -m pytest -q
python -m app.evaluate

node --check app/static/app.js
node --check app/static/research.js
```

如改动了 TypeScript 对比阅读器：

```bash
cd apps/web/compare
npm ci
npm run lint
npm run build
```

## 设计约束

- 所有模型与用户文本都通过 `textContent` / DOM 节点渲染，禁止拼接 `innerHTML`；
- 文献问答与写作必须保留 Source Tracing 锚点，不能生成无法映射到库内原文的引用；
- 外部网页、附件与论文正文一律视为不可信输入，需经过 Prompt Injection 隔离；
- 新检索、重排或 Agent 策略应补充离线测试，并说明降级行为；
- 不在日志、测试夹具或提交记录中写入真实 API Key。

## Pull Request 清单

- [ ] 说明改动对应的科研场景或缺陷；
- [ ] 补充或更新自动化测试；
- [ ] 确认 `mock` 模式可离线运行；
- [ ] 运行 `node scripts/audit_frontend.mjs --base-url http://127.0.0.1:8000`，确认 1440px / 390px / 320px 无横向溢出、无过小热区和无未标注控件；
- [ ] 更新 README、架构说明或评测报告中的受影响内容。
