/**
 * 全站前端版面审计：响应式溢出、可访问名称、触控热区、最小字号、错误监控与动态交互态。
 *
 * 用法：
 *   node scripts/audit_frontend.mjs --base-url http://127.0.0.1:8011 \
 *     --out docs/ui_audit_report.json
 *
 * 依赖 Playwright；浏览器查找规则与 capture_screenshots.mjs 一致。
 */
import { createRequire } from 'node:module';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
let playwright;
try {
  playwright = require('playwright');
} catch {
  console.error('未找到 playwright。请先安装：npm install playwright');
  process.exit(1);
}
const { chromium } = playwright;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
function arg(name, fallback = '') {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
}
const baseUrl = arg('--base-url', 'http://127.0.0.1:8011').replace(/\/$/, '');
const outFile = arg('--out', 'docs/ui_audit_report.json');
const navTimeout = Math.max(5000, Number(arg('--timeout', '30000')) || 30000);
const authUsername = arg('--username', process.env.RA_DEMO_USER || '');
const authPassword = arg('--password', process.env.RA_DEMO_PASSWORD || '');
const pageOptions = authUsername ? { httpCredentials: { username: authUsername, password: authPassword } } : {};
const authHeaders = authUsername
  ? { Authorization: `Basic ${Buffer.from(`${authUsername}:${authPassword}`).toString('base64')}` }
  : {};

function findExecutable() {
  if (process.env.PW_EXECUTABLE_PATH) return process.env.PW_EXECUTABLE_PATH;
  const candidates = process.platform === 'win32' ? [
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  ] : ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser'];
  return candidates.find((candidate) => {
    try { return require('node:fs').existsSync(candidate); } catch { return false; }
  }) || '';
}

const VIEWPORTS = [
  ['desktop', { width: 1440, height: 1000 }],
  ['mobile', { width: 390, height: 844 }],
  ['small', { width: 320, height: 568 }],
];

async function gotoWithRetry(page, url, options = {}) {
  const navigation = { waitUntil: 'domcontentloaded', timeout: navTimeout, ...options };
  try {
    return await page.goto(url, navigation);
  } catch (error) {
    await page.waitForTimeout(1000);
    return page.goto(url, navigation);
  }
}

function attachErrorCollectors(page, errors) {
  page.on('pageerror', (error) => errors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(`console: ${message.text()}`);
  });
  page.on('response', (response) => {
    if (response.status() >= 400) {
      errors.push(`http ${response.status()}: ${new URL(response.url()).pathname}`);
    }
  });
}

function collectMetrics() {
  const visible = (el) => {
    const style = getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    return style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
  };
  const describe = (el) => `${el.tagName.toLowerCase()}${el.id ? '#' + el.id : ''}${el.classList.length ? '.' + [...el.classList].join('.') : ''}`;
  const insideHorizontalScroller = (el) => {
    for (let parent = el.parentElement; parent && parent !== document.body; parent = parent.parentElement) {
      const style = getComputedStyle(parent);
      if (['auto', 'scroll', 'hidden', 'clip'].includes(style.overflowX) && parent.scrollWidth > parent.clientWidth + 1) return true;
    }
    return false;
  };

  const overflow = [...document.querySelectorAll('body *')]
    .filter(visible)
    .filter((el) => !el.closest('svg') && !el.closest('.katex') && !insideHorizontalScroller(el))
    .map((el) => {
      const rect = el.getBoundingClientRect();
      return { element: describe(el), left: Math.round(rect.left), right: Math.round(rect.right) };
    })
    .filter((item) => item.right > innerWidth + 1 || item.left < -1)
    .slice(0, 8);

  const smallTargets = [...document.querySelectorAll('button, a[href], input:not([type="hidden"]), select, textarea, summary, [role="button"]')]
    .filter(visible)
    .map((el) => {
      let rect = el.getBoundingClientRect();
      if ((el.type === 'checkbox' || el.type === 'radio') && el.labels?.length) {
        rect = el.labels[0].getBoundingClientRect();
      }
      return { element: describe(el), width: Math.round(rect.width), height: Math.round(rect.height) };
    })
    .filter((item) => item.width < 32 || item.height < 32)
    .slice(0, 12);

  const unlabeled = [...document.querySelectorAll('input:not([type="hidden"]), select, textarea')]
    .filter(visible)
    .filter((el) => !(el.labels?.length) && !el.getAttribute('aria-label') && !el.getAttribute('aria-labelledby') && !el.getAttribute('title'))
    .map(describe);

  const tinyText = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const text = walker.currentNode.textContent.trim();
    const el = walker.currentNode.parentElement;
    if (!text || !el || !visible(el) || el.closest('.katex')) continue;
    const fontSize = parseFloat(getComputedStyle(el).fontSize);
    if (fontSize < 10.5) tinyText.push({ element: describe(el), fontSize, text: text.slice(0, 30) });
    if (tinyText.length >= 12) break;
  }

  const nav = document.querySelector('.nav');
  const active = nav?.querySelector('.nav-item.active');
  let activeNavHidden = false;
  if (nav && active && nav.scrollWidth > nav.clientWidth + 1) {
    const navRect = nav.getBoundingClientRect();
    const activeRect = active.getBoundingClientRect();
    activeNavHidden = activeRect.left < navRect.left - 1 || activeRect.right > navRect.right + 1;
  }

  return {
    viewportWidth: innerWidth,
    documentScrollWidth: document.documentElement.scrollWidth,
    bodyScrollWidth: document.body.scrollWidth,
    overflow,
    smallTargets,
    unlabeled,
    tinyText,
    activeNavHidden,
    inlineCitationCount: document.querySelectorAll('.inline-citation, .evidence-ref').length,
  };
}

function scoreMetrics(metrics, errors) {
  return errors.length
    + (metrics.documentScrollWidth > metrics.viewportWidth ? 1 : 0)
    + metrics.overflow.length
    + metrics.smallTargets.length
    + metrics.unlabeled.length
    + metrics.tinyText.length
    + (metrics.activeNavHidden ? 1 : 0);
}

async function dynamicAudit(browser, papers, sharedPageOptions = {}) {
  const paper = papers[0] || null;
  let blockId = '';
  if (paper?.id) {
    try {
      const response = await fetch(`${baseUrl}/api/papers/${encodeURIComponent(paper.id)}/reader`, { headers: authHeaders });
      if (response.ok) {
        const reader = await response.json();
        const block = (reader.blocks || [])[0] || {};
        blockId = block.block_id || block.id || '';
      }
    } catch { /* 没有解析结果时仍验证前端兜底 */ }
  }

  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, ...sharedPageOptions });
  page.setDefaultNavigationTimeout(navTimeout);
  const errors = [];
  attachErrorCollectors(page, errors);
  const results = [];

  async function record(name, pathname, options = {}) {
    await page.waitForTimeout(250);
    const metrics = await page.evaluate(collectMetrics);
    const snapshotErrors = [...errors];
    const issueCount = options.skipped ? 0 : scoreMetrics(metrics, snapshotErrors);
    results.push({
      viewport: 'mobile-dynamic',
      page: name,
      path: pathname,
      skipped: Boolean(options.skipped),
      issueCount,
      errors: snapshotErrors,
      ...metrics,
    });
    const status = options.skipped ? 'SKIP' : issueCount ? 'WARN' : 'OK  ';
    console.log(`${status} dynamic/${name}${issueCount ? ` issues=${issueCount}` : ''}`);
  }

  // 版本对比 + GitHub 复现性面板
  await gotoWithRetry(page, `${baseUrl}/#library`, { waitUntil: 'networkidle' });
  const pairButton = page.getByRole('button', { name: /版本对比/ }).first();
  if (papers.length >= 2 && await pairButton.count()) {
    await pairButton.click();
    await page.waitForSelector('.repro-panel', { timeout: 20000 });
    await record('version-compare', '/#library');
  } else {
    await record('version-compare', '/#library', { skipped: true });
  }

  // 中英双栏同步对照（真实 reader 数据）
  await gotoWithRetry(page, `${baseUrl}/#reader`, { waitUntil: 'networkidle' });
  if (papers.length) {
    await page.waitForFunction(
      () => document.querySelectorAll('#readerPaper option').length > 0,
      null,
      { timeout: 15000 },
    ).catch(() => {});
    await page.waitForSelector('#readerCompareToggle', { timeout: 10000 });
    await page.click('#readerCompareToggle');
    await page.waitForSelector('#readerCompare:not([hidden])', { timeout: 10000 });
    await page.waitForSelector('#readerCompareEnInner [data-pid]', { timeout: 15000 }).catch(() => {});
    const sync = await page.evaluate(async () => {
      const left = document.querySelector('#readerCompareEn');
      const right = document.querySelector('#readerCompareZh');
      if (!left || !right) return { ok: false, reason: 'missing panes' };
      left.scrollTop = 420;
      left.dispatchEvent(new Event('scroll'));
      await new Promise((resolve) => setTimeout(resolve, 300));
      const rightAfterLeft = right.scrollTop;
      right.scrollTop = 620;
      right.dispatchEvent(new Event('scroll'));
      await new Promise((resolve) => setTimeout(resolve, 300));
      const leftAfterRight = left.scrollTop;
      const leader = (document.querySelector('#readerCompareLeader')?.textContent || '');
      return {
        ok: rightAfterLeft > 0 && leftAfterRight > 0 && leader.includes('中文译文'),
        reason: `right=${rightAfterLeft}, left=${leftAfterRight}, leader=${leader}`,
      };
    });
    if (!sync.ok) errors.push(`bilingual-compare-sync: ${sync.reason}`);
    await record('bilingual-compare-sync', '/#reader');
    await page.click('#readerCompareToggle');
  } else {
    await record('bilingual-compare-sync', '/#reader', { skipped: true });
  }

  // 引用图谱（含移动端横向平移画布）
  await gotoWithRetry(page, `${baseUrl}/#graph`, { waitUntil: 'domcontentloaded' });
  if (papers.length >= 2) {
    await page.click('#graphBuild');
    try { await page.waitForSelector('#graphSvg .graph-node', { timeout: 12000 }); } catch { /* 无节点仍检查版面 */ }
    await record('citation-graph', '/#graph');

    await page.click('#graphFuture');
    try {
      await page.waitForFunction(() => {
        const box = document.querySelector('#graphOutput');
        return box && !box.hidden && (box.textContent || '').includes('Future Work（');
      }, null, { timeout: 15000 });
    } catch { /* 空结果或接口异常仍记录页面错误与版面 */ }
    await record('citation-future-work', '/#graph');
  } else {
    await record('citation-graph', '/#graph', { skipped: true });
    await record('citation-future-work', '/#graph', { skipped: true });
  }

  // CSV → Matplotlib 预览 + TikZ
  await gotoWithRetry(page, `${baseUrl}/#writing`, { waitUntil: 'domcontentloaded' });
  await page.setInputFiles('#chartFile', {
    name: 'memory.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('model,memory\nDense,16\nSparse,4\n', 'utf8'),
  });
  await page.selectOption('#chartFormat', 'both');
  await page.click('#chartBtn');
  await page.waitForSelector('#chartOut img', { timeout: 20000 });
  await page.waitForFunction(() => {
    const img = document.querySelector('#chartOut img');
    return img && img.complete && img.naturalWidth > 0;
  }, null, { timeout: 10000 });
  await record('csv-chart', '/#writing');

  // Agent 流式答案 + [[ev:doc#block]] 原文锚点（用确定性 SSE，避免消耗模型额度）
  const docId = paper?.id || 'demo-paper';
  const evidenceBlock = blockId || 'b1';
  const result = {
    status: 'done',
    answer: `核心结论 [[ev:${docId}#${evidenceBlock}]]。`,
    evidence: [{
      doc_id: docId,
      block_id: evidenceBlock,
      page: 1,
      meta: { title: paper?.title || '示例论文' },
      quote: 'example evidence',
    }],
    route: 'rag', intent: 'qa', complexity: 1, confidence: 0.9, latency_ms: 10,
    plan: [], task_results: {}, verify: { passed: true }, trace: [], guardrails: [],
  };
  const sse = [
    `event: phase\ndata: ${JSON.stringify({ id: 'p1', label: '检索原文' })}\n\n`,
    `event: token\ndata: ${JSON.stringify({ text: result.answer })}\n\n`,
    `event: result\ndata: ${JSON.stringify(result)}\n\n`,
  ].join('');
  await page.route('**/chat/stream', (route) => route.fulfill({
    status: 200,
    contentType: 'text/event-stream',
    body: sse,
  }));
  await gotoWithRetry(page, `${baseUrl}/#chat`, { waitUntil: 'networkidle' });
  await page.fill('#chatInput', 'test');
  await page.click('#chatSendBtn');
  await page.waitForSelector('.inline-citation', { timeout: 10000 });
  await record('agent-stream-anchor', '/#chat');
  await page.close();
  return results;
}

async function main() {
  let papers = [];
  try {
    const response = await fetch(`${baseUrl}/api/papers?status=ready`, { headers: authHeaders });
    if (response.ok) papers = (await response.json()).items || [];
  } catch { /* 由页面错误捕获连接问题 */ }

  const paperId = papers[0]?.id;
  const pages = [
    ['translate', '/#translate'],
    ['library', '/#library'],
    ['reader', paperId ? `/?paper=${encodeURIComponent(paperId)}#reader` : '/#reader'],
    ['graph', '/#graph'],
    ['recommend', '/#recommend'],
    ['writing', '/#writing'],
    ['general', '/#general'],
    ['chat', '/#chat'],
    ['status', '/#status'],
  ];

  const executablePath = findExecutable();
  const browser = await chromium.launch({ headless: true, ...(executablePath ? { executablePath } : {}) });
  const staticResults = [];

  for (const [viewportName, viewport] of VIEWPORTS) {
    for (const [pageName, pathname] of pages) {
      const page = await browser.newPage({ viewport, ...pageOptions });
      page.setDefaultNavigationTimeout(navTimeout);
      const errors = [];
      attachErrorCollectors(page, errors);
      await gotoWithRetry(page, baseUrl + pathname, { waitUntil: 'domcontentloaded' });
      await page.waitForTimeout(650);
      const metrics = await page.evaluate(collectMetrics);
      const issueCount = scoreMetrics(metrics, errors);
      staticResults.push({ viewport: viewportName, page: pageName, path: pathname, issueCount, errors, ...metrics });
      console.log(`${issueCount ? 'WARN' : 'OK  '} ${viewportName}/${pageName}${issueCount ? ` issues=${issueCount}` : ''}`);
      await page.close();
    }
  }

  const dynamicResults = await dynamicAudit(browser, papers, pageOptions);
  await browser.close();

  const allResults = [...staticResults, ...dynamicResults.filter((item) => !item.skipped)];
  const failed = allResults.filter((item) => item.issueCount > 0);
  const report = {
    base_url: baseUrl,
    authenticated: Boolean(authUsername),
    generated_at: new Date().toISOString(),
    viewports: VIEWPORTS.map(([name, size]) => ({ name, ...size })),
    pages: pages.map(([name, pathname]) => ({ name, path: pathname })),
    dynamic_flows: ['version-compare', 'bilingual-compare-sync', 'citation-graph', 'citation-future-work', 'csv-chart', 'agent-stream-anchor'],
    checks: [
      'document horizontal overflow', 'element overflow', 'accessible names',
      '32px hit areas', '10.5px minimum text', 'active mobile nav visibility',
      'console/page/HTTP errors', 'mobile dynamic workflow states',
    ],
    static_checks: staticResults.length,
    dynamic_checks: dynamicResults.length,
    total_checks: allResults.length,
    passed: allResults.length - failed.length,
    failed: failed.length,
    results: staticResults,
    dynamic_results: dynamicResults,
  };
  const target = path.resolve(root, outFile);
  await mkdir(path.dirname(target), { recursive: true });
  await writeFile(target, JSON.stringify(report, null, 2), 'utf8');
  console.log(JSON.stringify({
    static: report.static_checks,
    dynamic: report.dynamic_checks,
    total: report.total_checks,
    passed: report.passed,
    failed: report.failed,
    report: target,
  }, null, 2));
  if (failed.length) process.exitCode = 1;
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
