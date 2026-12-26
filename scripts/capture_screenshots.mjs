/**
 * 自动截取答辩/评审截图包。
 *
 * 依赖：Node.js 20+、Playwright（npm i -D playwright 或使用已安装的 playwright）
 * 浏览器：优先 PW_EXECUTABLE_PATH，其次 Windows Edge/Chrome 默认路径；Linux 上使用 Playwright Chromium。
 *
 * 用法：
 *   node scripts/capture_screenshots.mjs --base-url http://127.0.0.1:8011
 */
import { createRequire } from 'node:module';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
let playwright;
try {
  playwright = require('playwright');
} catch (error) {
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
const outDir = path.resolve(root, arg('--out-dir', 'docs/screenshots'));

function findExecutable() {
  if (process.env.PW_EXECUTABLE_PATH) return process.env.PW_EXECUTABLE_PATH;
  const candidates = process.platform === 'win32' ? [
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  ] : [
    '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  ];
  return candidates.find((p) => {
    try { return require('node:fs').existsSync(p); } catch { return false; }
  }) || '';
}

async function api(pathname) {
  const res = await fetch(baseUrl + pathname);
  if (!res.ok) throw new Error(`${pathname} HTTP ${res.status}`);
  return res.json();
}

async function main() {
  await mkdir(outDir, { recursive: true });
  const papers = (await api('/api/papers?status=ready')).items || [];
  if (!papers.length) throw new Error('文献库为空，无法截图；请先上传 PDF');
  let pair = null;
  for (const a of papers) {
    for (const b of papers) {
      if (a.id !== b.id && a.base_id && a.base_id === b.base_id) { pair = [a, b]; break; }
    }
    if (pair) break;
  }

  const executablePath = findExecutable();
  const browser = await chromium.launch({ headless: true, ...(executablePath ? { executablePath } : {}) });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  page.on('console', (msg) => { if (msg.type() === 'error') errors.push('console: ' + msg.text()); });
  const shots = [];

  async function snap(name) {
    const file = path.join(outDir, name);
    await page.screenshot({ path: file, fullPage: false });
    shots.push(file);
  }

  // 01 文献库
  await page.goto(`${baseUrl}/#library`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(900);
  await snap('01-library.png');

  // 02 v1/v7 版本 + 复现性联合对比
  if (pair) {
    const btn = page.getByRole('button', { name: /版本对比/ }).first();
    if (await btn.count()) {
      await btn.click();
      await page.waitForSelector('.repro-panel', { timeout: 20000 });
      await page.locator('.repro-panel').scrollIntoViewIfNeeded();
      await page.waitForTimeout(400);
      await snap('02-version-reproducibility.png');
    }
  }

  // 03 阅读器（KaTeX）
  await page.goto(`${baseUrl}/?paper=${encodeURIComponent(papers[0].id)}#reader`, { waitUntil: 'networkidle' });
  await page.waitForSelector('#readerBlocks .reader-paragraph, #readerBlocks .reader-formula', { timeout: 20000 });
  await page.waitForTimeout(700);
  await snap('03-reader-katex.png');

  // 04 引用图谱
  await page.goto(`${baseUrl}/#graph`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(500);
  const buildBtn = page.locator('#graphBuild');
  if (await buildBtn.count()) {
    await buildBtn.click();
    try { await page.waitForSelector('#graphSvg .graph-node', { timeout: 12000 }); } catch { /* 图谱无节点时仍截图 */ }
  }
  await page.waitForTimeout(600);
  await snap('04-citation-graph.png');

  // 05 CSV → TikZ
  await page.goto(`${baseUrl}/#writing`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(400);
  await page.setInputFiles('#chartFile', {
    name: 'memory.csv', mimeType: 'text/csv',
    buffer: Buffer.from('model,memory\nDense,16\nSparse,4\n', 'utf8'),
  });
  await page.selectOption('#chartFormat', 'tikz');
  await page.click('#chartBtn');
  await page.waitForSelector('#chartOut pre.code-out', { timeout: 20000 });
  await page.locator('#chartOut').scrollIntoViewIfNeeded();
  await page.waitForTimeout(400);
  await snap('05-csv-tikz.png');

  // 06 Agent 流式执行轨迹
  await page.goto(`${baseUrl}/#chat`, { waitUntil: 'networkidle' });
  await page.fill('#chatInput', 'hello');
  await page.click('#chatSendBtn');
  await page.waitForFunction(() => {
    return document.querySelectorAll('.agent-step').length >= 3 && !document.querySelector('#chatSendBtn').disabled;
  }, null, { timeout: 20000 });
  await page.waitForTimeout(500);
  await snap('06-agent-stream.png');

  // 07 系统状态
  await page.goto(`${baseUrl}/#status`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(600);
  await snap('07-system-status.png');

  // 08–11 移动端核心页面（390 × 844）
  const mobile = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1 });
  mobile.on('pageerror', (e) => errors.push('mobile pageerror: ' + e.message));
  mobile.on('console', (msg) => { if (msg.type() === 'error') errors.push('mobile console: ' + msg.text()); });
  async function mobileSnap(name) {
    const file = path.join(outDir, name);
    await mobile.screenshot({ path: file, fullPage: false });
    shots.push(file);
  }

  await mobile.goto(`${baseUrl}/#library`, { waitUntil: 'networkidle' });
  await mobile.waitForTimeout(700);
  await mobileSnap('08-mobile-library.png');

  await mobile.goto(`${baseUrl}/?paper=${encodeURIComponent(papers[0].id)}#reader`, { waitUntil: 'networkidle' });
  await mobile.waitForSelector('#readerBlocks .reader-paragraph, #readerBlocks .reader-formula', { timeout: 20000 });
  await mobile.locator('.reader-grid').scrollIntoViewIfNeeded();
  await mobile.waitForTimeout(500);
  await mobileSnap('09-mobile-reader.png');

  await mobile.goto(`${baseUrl}/#graph`, { waitUntil: 'networkidle' });
  const mobileBuild = mobile.locator('#graphBuild');
  if (await mobileBuild.count()) {
    await mobileBuild.click();
    try { await mobile.waitForSelector('#graphSvg .graph-node', { timeout: 12000 }); } catch { /* 无节点时仍截图 */ }
  }
  await mobile.locator('#graphSvg').scrollIntoViewIfNeeded();
  await mobile.waitForTimeout(500);
  await mobileSnap('10-mobile-graph.png');

  await mobile.goto(`${baseUrl}/#writing`, { waitUntil: 'networkidle' });
  await mobile.setInputFiles('#chartFile', {
    name: 'memory.csv', mimeType: 'text/csv',
    buffer: Buffer.from('model,memory\nDense,16\nSparse,4\n', 'utf8'),
  });
  await mobile.selectOption('#chartFormat', 'both');
  await mobile.click('#chartBtn');
  await mobile.waitForSelector('#chartOut img', { timeout: 20000 });
  await mobile.waitForFunction(() => {
    const img = document.querySelector('#chartOut img');
    return img && img.complete && img.naturalWidth > 0;
  }, null, { timeout: 10000 });
  await mobile.locator('#chartOut').scrollIntoViewIfNeeded();
  await mobile.waitForTimeout(400);
  await mobileSnap('11-mobile-writing-chart.png');
  await mobile.close();

  // 12 中英双栏同步对照（真实 reader 数据）
  const compare = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
  compare.on('pageerror', (e) => errors.push('compare pageerror: ' + e.message));
  compare.on('console', (msg) => { if (msg.type() === 'error') errors.push('compare console: ' + msg.text()); });
  await compare.goto(`${baseUrl}/?paper=${encodeURIComponent(papers[0].id)}#reader`, { waitUntil: 'domcontentloaded' });
  await compare.waitForSelector('#readerBlocks .reader-paragraph, #readerBlocks .reader-formula', { timeout: 20000 });
  await compare.click('#readerCompareToggle');
  await compare.waitForSelector('#readerCompare:not([hidden]) .compare-block', { timeout: 20000 });
  await compare.waitForTimeout(600);
  const compareFile = path.join(outDir, '12-bilingual-compare.png');
  await compare.screenshot({ path: compareFile, fullPage: false });
  shots.push(compareFile);
  await compare.close();

  await browser.close();
  const report = { base_url: baseUrl, generated_at: new Date().toISOString(), screenshots: shots, errors };
  await writeFile(path.join(outDir, 'report.json'), JSON.stringify(report, null, 2), 'utf8');
  console.log(JSON.stringify(report, null, 2));
  if (errors.length) process.exitCode = 1;
}

main().catch((error) => { console.error(error); process.exit(1); });
