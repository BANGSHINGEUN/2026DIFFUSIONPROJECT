// Headless browser smoke test for the static site.
// Run: node tests/browser_smoke.mjs [--shots DIR] [--dsf 1]
// Tries puppeteer first, then Playwright (whichever is resolvable). Serves the repo root itself.
import http from 'node:http';
import { readFile, mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const args = process.argv.slice(2);
const opt = (name, dflt) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : dflt; };
const SHOTS = path.resolve(opt('--shots', path.join(ROOT, 'validation', 'figures')));
const DSF = Number(opt('--dsf', '1'));

// ------------------------------------------------------------------ static server
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.f32': 'application/octet-stream', '.woff2': 'font/woff2',
  '.woff': 'font/woff', '.ttf': 'font/ttf', '.png': 'image/png', '.md': 'text/markdown', '.svg': 'image/svg+xml' };
const server = http.createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p.endsWith('/')) p += 'index.html';
    const file = path.join(ROOT, path.normalize(p));
    if (!file.startsWith(ROOT)) throw new Error('outside root');
    const body = await readFile(file);
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404); res.end('not found');
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}/`;

// ------------------------------------------------------------------ browser (puppeteer, then playwright)
const require = createRequire(import.meta.url);
let driver = null, browser = null;
try {
  const puppeteer = require('puppeteer');
  browser = await puppeteer.launch({ headless: true, args: ['--no-sandbox'] });
  driver = 'puppeteer';
} catch (e1) {
  try {
    const { chromium } = require('playwright');
    browser = await chromium.launch();
    driver = 'playwright';
  } catch (e2) {
    console.log(`SKIP: no headless browser available (puppeteer: ${e1.message.split('\n')[0]}; playwright: ${e2.message.split('\n')[0]})`);
    server.close();
    process.exit(2);
  }
}

async function newPage(width, height) {
  if (driver === 'puppeteer') {
    const page = await browser.newPage();
    await page.setViewport({ width, height, deviceScaleFactor: DSF });
    return page;
  }
  return browser.newPage({ viewport: { width, height }, deviceScaleFactor: DSF });
}
const waitFor = (page, fn, arg, timeout = 15000) => (driver === 'puppeteer'
  ? page.waitForFunction(fn, { timeout }, arg) : page.waitForFunction(fn, arg, { timeout }));

// ------------------------------------------------------------------ checks
const results = [];
const check = (name, ok, detail = '') => { results.push({ name, ok, detail }); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`); };
const problems = [];

const page = await newPage(1280, 1500);
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') problems.push(`console.${m.type()}: ${m.text()}`); });
page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
page.on('response', (r) => { if (r.status() >= 400) problems.push(`HTTP ${r.status()} ${r.url()}`); });

const t0 = Date.now();
await page.goto(BASE, { waitUntil: 'load' });
const ready = () => document.querySelector('#s1')?.dataset.ready === 'true' && !!window.__cfgDebug;
await waitFor(page, ready);
check('page loads and section 1 data become ready', true, `${Date.now() - t0} ms`);
check('KaTeX typeset', await page.evaluate(() => document.querySelectorAll('.katex').length > 10),
  `${await page.evaluate(() => document.querySelectorAll('.katex').length)} formulas`);

const S = (fn, arg) => page.evaluate(fn, arg);
const setState = (patch) => S((p) => window.__cfgDebug.store.set(p), patch);
const settle = async () => { await waitFor(page, ready); await S(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))); };
const clickSel = async (sel) => { await page.click(sel); await settle(); };
const canvasURL = (panel, layer) => S(([p, l]) => window.__cfgDebug.section1.canvases(p)[l].toDataURL(), [panel, layer]);

// 1. w = 1: right panel identical to left (all three layers)
await clickSel('.s1-wbtn[data-w="1"]');
for (const k of [0, 64, 128]) {
  await setState({ s1Frame: k }); await settle();
  const same = [];
  for (const layer of ['bg', 'pts', 'ov']) same.push((await canvasURL('left', layer)) === (await canvasURL('right', layer)));
  const posSame = await S((kk) => JSON.stringify(window.__cfgDebug.section1.positions('left', kk)) === JSON.stringify(window.__cfgDebug.section1.positions('right', kk)), k);
  check(`w=1: right panel identical to left at state ${k}`, same.every(Boolean) && posSame, `layers bg/pts/ov equal: ${same.join('/')}, positions equal: ${posSame}`);
}

// 2. overlay toggles never move particles
await clickSel('.s1-wbtn[data-w="4"]');
await setState({ s1Frame: 64 }); await settle();
const before = [await canvasURL('left', 'pts'), await canvasURL('right', 'pts')];
const posBefore = await S(() => JSON.stringify(window.__cfgDebug.section1.positions('right')));
const ovBefore = await canvasURL('right', 'ov');
for (const ov of ['cond', 'uncond', 'guid', 'cfg']) await clickSel(`.s1-ovbtn[data-ov="${ov}"]`);
const after = [await canvasURL('left', 'pts'), await canvasURL('right', 'pts')];
const posAfter = await S(() => JSON.stringify(window.__cfgDebug.section1.positions('right')));
const ovAfter = await canvasURL('right', 'ov');
check('overlay toggles leave particle layers and positions unchanged', before[0] === after[0] && before[1] === after[1] && posBefore === posAfter);
check('overlay toggles do change the arrow layer', ovBefore !== ovAfter);
const kappaA = await S(() => window.__cfgDebug.section1.info().kappa);
for (const ov of ['cond', 'uncond', 'guid', 'cfg']) await clickSel(`.s1-ovbtn[data-ov="${ov}"]`);  // restore

// 3. kappa does not depend on w or toggles
await clickSel('.s1-wbtn[data-w="8"]');
const kappaB = await S(() => window.__cfgDebug.section1.info().kappa);
check('arrow scale kappa independent of w and toggles', kappaA === kappaB, `kappa=${kappaA}`);

// 4. preset switch keeps the state index and swaps arrays; state 0 common to all presets
const info8 = await S(() => window.__cfgDebug.section1.info());
const p0w8 = await S(() => JSON.stringify(window.__cfgDebug.section1.positions('right', 0)));
await clickSel('.s1-wbtn[data-w="2"]');
const info2 = await S(() => window.__cfgDebug.section1.info());
const p0w2 = await S(() => JSON.stringify(window.__cfgDebug.section1.positions('right', 0)));
const p64w2 = await S(() => JSON.stringify(window.__cfgDebug.section1.positions('right', 64)));
await clickSel('.s1-wbtn[data-w="8"]');
const p64w8 = await S(() => JSON.stringify(window.__cfgDebug.section1.positions('right', 64)));
check('preset switch keeps the state index', info8.frame === 64 && info2.frame === 64 && info2.w === 2);
check('presets share state 0 but have their own trajectories', p0w8 === p0w2 && p64w2 !== p64w8);

// 5. inspector: click a particle, identity residual, persistence while scrubbing
await clickSel('.s1-wbtn[data-w="4"]');
await S(() => window.__cfgDebug.section1.canvases('right').ov.scrollIntoView({ block: 'center' }));
await settle();
const target = await S(() => {
  const d = window.__cfgDebug.section1;
  const pos = d.positions('right');
  const c = d.canvases('right').ov.getBoundingClientRect();
  const R = 1.7 + 3 * d.info().sigma, k = c.width / (2 * R);
  for (let i = 0; i < pos.length / 2; i++) {
    const px = (pos[2 * i] + R) * k, py = (R - pos[2 * i + 1]) * k;
    const X = c.left + px, Y = c.top + py;   // must be inside the canvas AND the viewport
    if (px > 20 && py > 20 && px < c.width - 20 && py < c.height - 20 && Y > 0 && Y < window.innerHeight) return { id: i, x: X, y: Y };
  }
  return null;
});
await page.mouse.click(target.x, target.y); await settle();
const sel = await S(() => window.__cfgDebug.store.get().s1Selection);
const insp = await S(() => window.__cfgDebug.section1.inspector());
check('click selects a particle', sel && sel.type === 'particle', JSON.stringify(sel));
if (insp) {
  const maxRel = Math.max(insp.left.relResidual, insp.right.relResidual);
  check('identity residual |s_u + w(s_c - s_u) - (s_c + (w-1)G)| ~ 1e-16 relative', maxRel < 1e-14,
    `left ${insp.left.residual.toExponential(2)} (rel ${insp.left.relResidual.toExponential(2)}), right ${insp.right.residual.toExponential(2)} (rel ${insp.right.relResidual.toExponential(2)})`);
  check('inspector panels use their own w', insp.left.w === 1 && insp.right.w === 4);
} else {
  check('inspector shows the selection', false, 'no inspector values');
}
await setState({ s1Frame: 100 }); await settle();
const sel2 = await S(() => window.__cfgDebug.store.get().s1Selection);
check('selection persists while scrubbing', JSON.stringify(sel) === JSON.stringify(sel2));
await shot('section1_A_w4_k100_selected');
await clickSel('.s1-clear');

// 5b. clicking an empty point selects the same coordinate in both panels
await setState({ s1Frame: 128 }); await settle();
const corner = await S(() => { const c = window.__cfgDebug.section1.canvases('left').ov.getBoundingClientRect(); return { x: c.left + 12, y: c.top + 12 }; });
await page.mouse.click(corner.x, corner.y); await settle();
const selP = await S(() => window.__cfgDebug.store.get().s1Selection);
const inspP = await S(() => window.__cfgDebug.section1.inspector());
check('clicking empty space selects one coordinate shared by both panels',
  selP && selP.type === 'point' && inspP && inspP.left.x === inspP.right.x && inspP.left.y === inspP.right.y,
  selP ? `(${selP.x.toFixed(4)}, ${selP.y.toFixed(4)})` : 'no selection');
await clickSel('.s1-clear');

// 5c. zoom toggle changes only the view (state 0: auto radius 16.7 vs fixed 1.7) and is reversible
await setState({ s1Frame: 0 }); await settle();
const zAuto = await canvasURL('right', 'pts');
await clickSel('.s1-zoom');
const zFixed = await canvasURL('right', 'pts');
const zoomState = await S(() => window.__cfgDebug.store.get().s1Zoom);
await clickSel('.s1-zoom');
const zBack = await canvasURL('right', 'pts');
check('zoom toggle switches auto/fixed view and back', zoomState === 'fixed' && zAuto !== zFixed && zAuto === zBack);

// 6. playback advances through stored states
await setState({ s1Frame: 0 }); await settle();
await clickSel('.s1-play');
await new Promise((r) => setTimeout(r, 700));
const playing = await S(() => window.__cfgDebug.store.get());
await clickSel('.s1-play');
check('Play advances the state index', playing.s1Frame > 0, `state ${playing.s1Frame} after 0.7 s`);
await clickSel('.s1-final');
check('Final jumps to sigma = 0', (await S(() => window.__cfgDebug.section1.info())).sigma === 0);

// 7. screenshots of the panels: both classes, w = 1 and 4, high sigma (state 0), low sigma (90), final (128)
for (const c of ['A', 'B']) {
  await clickSel(`.s1-cbtn[data-c="${c}"]`);
  for (const w of [1, 4]) {
    await clickSel(`.s1-wbtn[data-w="${w}"]`);
    for (const k of [0, 90, 128]) {
      await setState({ s1Frame: k }); await settle();
      await shot(`section1_${c}_w${w}_k${k}`, '.s1-panels');
    }
  }
}
const infoB = await S(() => window.__cfgDebug.section1.info());
check('class B loads its own data', infoB.c === 'B');
await page.evaluate(() => window.scrollTo(0, 0));
await shot('page_top', 'viewport');

// 8. narrow viewport: no horizontal overflow
const narrow = await newPage(390, 900);
narrow.on('pageerror', (e) => problems.push(`narrow pageerror: ${e.message}`));
await narrow.goto(BASE, { waitUntil: 'load' });
await waitFor(narrow, ready);
const overflow = await narrow.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
check('narrow viewport (390 px): no horizontal overflow', overflow <= 0, `overflow ${overflow}px`);

check('no console errors/warnings, page errors or failed requests', problems.length === 0, problems.slice(0, 5).join(' | '));

async function shot(name, what = '#s1') {
  await mkdir(SHOTS, { recursive: true });
  const file = path.join(SHOTS, `${name}.png`);
  if (what === 'viewport') await page.screenshot({ path: file });
  else await (await page.$(what)).screenshot({ path: file });
}

await browser.close();
server.close();
const failed = results.filter((r) => !r.ok).length;
console.log(`\n${driver}: ${results.length - failed}/${results.length} checks passed; screenshots in ${path.relative(ROOT, SHOTS) || '.'}`);
process.exit(failed ? 1 : 0);
