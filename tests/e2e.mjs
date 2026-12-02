/**
 * End-to-end browser test: serves the production build, loads the real model in
 * headless Chromium, runs the model-card example and checks the probabilities
 * against the values the Node/ONNX Runtime pipeline produces for the same input.
 *
 * The weights are served from a local mirror (the Node download cache filled by
 * `npm run test:parity`) through the app's `?model_host=` option, so the headless
 * browser never has to talk to the Hugging Face Hub.
 *
 *   npm run test:parity && npm run build && npm run test:e2e
 *   node tests/e2e.mjs --device=webgpu --shots      # force WebGPU, save screenshots
 *   node tests/e2e.mjs --gpu                         # automatic selection with WebGPU exposed (skips software adapters)
 */
import { chromium } from 'playwright';
import { createServer as createViteServer, preview } from 'vite';
import { createReadStream, existsSync, mkdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { join, normalize } from 'node:path';

const arg = (k, d) => (process.argv.find((a) => a.startsWith(`--${k}=`)) ?? `=${d}`).split('=')[1];
const device = arg('device', 'auto');
// --gpu: expose WebGPU to the browser (implied by --device=webgpu). On a GPU-less host this is a software adapter,
// which automatic selection must skip in favour of the CPU.
const gpuFlags = device === 'webgpu' || process.argv.includes('--gpu');
const shots = process.argv.includes('--shots');
const shotDir = arg('out', 'tests/screenshots');
if (shots) mkdirSync(shotDir, { recursive: true });

const mirrorDir = arg('mirror', new URL('../.cache/models/', import.meta.url).pathname);
if (!existsSync(join(mirrorDir, 'onnx-community/Decision-2.0-Kai-0.6B-ONNX/onnx/model_quantized.onnx_data'))) {
  console.error(`No local model mirror in ${mirrorDir}. Run \`npm run test:parity\` first (downloads the weights via Node).`);
  process.exit(2);
}
// minimal static file server with CORS + HTTP Range support
const mirror = createServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', 'range');
  res.setHeader('Access-Control-Expose-Headers', 'Content-Length, Content-Range, Accept-Ranges');
  if (req.method === 'OPTIONS') return res.writeHead(204).end();
  const file = join(mirrorDir, normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^([/\\.])+/, ''));
  if (!file.startsWith(mirrorDir) || !existsSync(file) || !statSync(file).isFile()) return res.writeHead(404).end();
  const size = statSync(file).size;
  const m = /bytes=(\d*)-(\d*)/.exec(req.headers.range ?? '');
  res.setHeader('Accept-Ranges', 'bytes');
  if (m) {
    const start = m[1] ? Number(m[1]) : size - Number(m[2]);
    const end = m[1] && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
    res.writeHead(206, { 'Content-Range': `bytes ${start}-${end}/${size}`, 'Content-Length': end - start + 1 });
    return createReadStream(file, { start, end }).pipe(res);
  }
  res.writeHead(200, { 'Content-Length': size });
  createReadStream(file).pipe(res);
}).listen(4318);

// --isolated: serve with COOP/COEP (what public/coi-serviceworker.js emulates on GitHub Pages)
const isolatedHeaders = process.argv.includes('--isolated') ? { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } : undefined;
// --subpath: serve dist/ like GitHub Pages does (https://<user>.github.io/<repo>/, plain static files, no custom headers)
const subpath = process.argv.includes('--subpath') ? '/decision-model-explorer/' : '/';
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png' };
const distDir = new URL('../dist/', import.meta.url).pathname;
// --dev: run against the Vite dev server instead of the production build
const devServer = process.argv.includes('--dev') ? await (await createViteServer({ server: { port: 4317, strictPort: true } })).listen() : null;
const server = devServer
  ? { httpServer: { close: () => devServer.close() } }
  : subpath === '/'
  ? await preview({ preview: { port: 4317, strictPort: true, headers: isolatedHeaders } })
  : {
      httpServer: createServer((req, res) => {
        const p = new URL(req.url, 'http://x').pathname;
        if (!p.startsWith(subpath)) return res.writeHead(404).end();
        let file = join(distDir, normalize(p.slice(subpath.length)).replace(/^([/\\.])+/, ''));
        if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'index.html');
        if (!file.startsWith(distDir) || !existsSync(file)) return res.writeHead(404).end();
        res.writeHead(200, { 'Content-Type': MIME[file.slice(file.lastIndexOf('.'))] ?? 'application/octet-stream', 'Content-Length': statSync(file).size });
        createReadStream(file).pipe(res);
      }).listen(4317),
    };
const url = `http://localhost:4317${subpath}?model_host=http://localhost:4318/${device !== 'auto' ? `&device=${device}` : ''}${process.env.VERBOSE ? '&debug=1' : ''}`;
const browser = await chromium.launch({
  channel: gpuFlags ? 'chromium' : undefined, // full Chromium build (new headless) for WebGPU
  args: gpuFlags
    ? ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', ...(process.argv.includes('--swiftshader') ? ['--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'] : ['--enable-features=Vulkan', '--use-vulkan', '--use-angle=vulkan'])]
    : [],
});
const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
page.on('console', (m) => { if (process.env.VERBOSE || m.type() === 'error' || m.type() === 'warning') console.log(`[browser:${m.type()}]`, m.text().slice(0, 300)); });
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
page.on('request', (r) => { if (r.url().includes('huggingface.co')) console.log('[unexpected HF request]', r.url()); });

let ok = true;
try {
  await page.goto(url);
  // the COI service worker reloads the page once after installing; wait for isolation
  await page.waitForFunction(() => window.crossOriginIsolated, null, { timeout: 15000 }).catch(() => {});
  await page.waitForLoadState('load');
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  console.log('crossOriginIsolated:', await page.evaluate(() => window.crossOriginIsolated));
  // A model already in Cache Storage loads by itself; otherwise there is a button to press.
  const loadBtn = page.getByRole('button', { name: /(Download & run|Load) model/ });
  const ready = page.locator('.model-panel[data-device]'); // set once the model is loaded (nothing is shown)
  await Promise.race([loadBtn.waitFor({ timeout: 30000 }), ready.waitFor({ timeout: 30000 })]);

  // Phone-sized screens: the cards stack and the page scrolls. No card may cut off its content
  // (a desktop height cap once hid the question/options and pushed "Run model" out of its card),
  // and no button may be covered by another element (the arrows once swallowed taps).
  for (const viewport of [{ width: 375, height: 812 }, { width: 320, height: 568 }]) {
    await page.setViewportSize(viewport);
    const bad = await page.evaluate(() => {
      const out = [];
      // the header keeps the page's side margin (it once lost it and the logo touched the screen edge)
      const brand = document.querySelector('.brand-mark').getBoundingClientRect();
      const card = document.querySelector('.ex-col.card').getBoundingClientRect();
      if (Math.abs(brand.left - card.left) > 1) out.push(`logo at x=${brand.left}, cards at x=${card.left}`);
      document.querySelectorAll('.ex-col.card').forEach((c, i) => { if (c.scrollHeight - c.clientHeight > 1) out.push(`card ${i + 1} cut off by ${c.scrollHeight - c.clientHeight}px`); });
      document.querySelectorAll('.ex-col button').forEach((b) => {
        b.scrollIntoView({ block: 'center' });
        const r = b.getBoundingClientRect();
        const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        if (r.width && !b.contains(hit)) out.push(`"${b.textContent.trim()}" covered by ${hit?.className || hit?.tagName}`);
        const card = b.closest('.ex-col').getBoundingClientRect();
        if (r.bottom > card.bottom + 0.5) out.push(`"${b.textContent.trim()}" sticks out of its card`);
      });
      return out;
    });
    console.log(`mobile layout ${viewport.width}×${viewport.height}:`, bad.length ? bad.join('; ') : 'ok');
    if (bad.length) ok = false;
  }
  await page.setViewportSize({ width: 1360, height: 900 });
  await page.evaluate(() => window.scrollTo(0, 0));
  const autoLoaded = !(await loadBtn.isVisible());
  console.log('auto-loaded from cache:', autoLoaded);
  if (shots) await page.screenshot({ path: `${shotDir}/01-home.png`, fullPage: false });

  const t0 = Date.now();
  if (!autoLoaded) await loadBtn.click();
  await page.waitForTimeout(1500);
  if (shots) await page.screenshot({ path: `${shotDir}/02-loading.png` });
  await ready.waitFor({ timeout: 15 * 60 * 1000 });
  const chip = await page.locator('.model-panel').getAttribute('data-device'); // backend actually used (not shown in the UI)
  console.log(`model ready in ${((Date.now() - t0) / 1000).toFixed(1)}s on: ${chip}`);

  // Explorer (one screen): before running, the output shows the options as empty, greyed rows
  const pendingRows = await page.locator('.ex-res.pending .bar-row').count();
  console.log('greyed rows before running:', pendingRows);
  if (pendingRows !== 3) ok = false;
  await page.getByRole('button', { name: 'Run model' }).click();
  await page.locator('.ex-res:not(.pending)').first().waitFor({ timeout: 5 * 60 * 1000 });
  const cards = await page.locator('.ex-res:not(.pending)').evaluateAll((els) => els.map((e) => e.innerText.replace(/\s+/g, ' ').slice(0, 220)));
  cards.forEach((c) => console.log(' ·', c));
  console.log('shown time:', await page.locator('.ex-time').innerText());

  // Expected (Node, onnxruntime-node q8): route returns 96.2%. The page starts with the model card's first
  // question only; Yes/No and Score are covered by test:parity.
  const text = cards.join(' ');
  const want = [/returns.*96\.\d%/];
  for (const re of want) if (!re.test(text)) { ok = false; console.log('MISSING expected pattern', re); }
  // (The 5-level Score / score-bias path is covered by test:parity, which shares lib/decision.ts.)
  const overflow = await page.evaluate(() => document.documentElement.scrollHeight - window.innerHeight);
  console.log(`explorer fits one screen: ${overflow <= 0 ? 'yes' : `no (+${overflow}px)`}`);
  if (shots) { await page.waitForTimeout(500); await page.screenshot({ path: `${shotDir}/03-explorer.png` }); }

  // Example is read-only; Custom starts blank and is edited freely
  const exampleLocked = await page.getByRole('textbox', { name: 'Context' }).evaluate((t) => t.readOnly);
  console.log('example is read-only:', exampleLocked, '| Add option hidden:', !(await page.getByRole('button', { name: 'Add option' }).isVisible()));
  if (!exampleLocked) ok = false;
  await page.getByRole('radio', { name: 'Custom' }).click();
  const box = (n) => page.getByRole('textbox', { name: `Option ${n}`, exact: true });
  if ((await page.getByRole('textbox', { name: 'Context' }).inputValue()) !== '' || (await page.locator('.opt-box').count()) !== 2) { ok = false; console.log('custom did not start blank'); }
  if (await page.locator('.ex-col .hint[style*="warn"]').count()) { ok = false; console.log('blank custom input should not show a warning'); }
  if (!(await page.getByRole('button', { name: 'Reset' }).isDisabled())) { ok = false; console.log('Reset should be disabled while Custom is blank'); }
  await page.getByRole('textbox', { name: 'Context' }).fill('Help! My payouts have been failing for 3 days!');
  await page.getByRole('textbox', { name: 'Question' }).fill('Which team should handle this?');
  await box(1).fill('billing: Payments, payouts and invoices');
  await box(2).fill('sales: Buying a new plan');
  await page.getByRole('button', { name: 'Add option' }).click();
  await page.keyboard.type('retail: In-store purchases'); // the new box has focus
  if ((await box(3).inputValue()) !== 'retail: In-store purchases') { ok = false; console.log('new option box did not get focus'); }
  await page.getByRole('button', { name: 'Run model' }).click();
  await page.waitForFunction(() => document.querySelector('.ex-res:not(.pending)')?.textContent?.includes('retail'), null, { timeout: 120000 });
  console.log('custom run:', (await page.locator('.ex-res:not(.pending)').first().innerText()).replace(/\s+/g, ' '));
  await box(2).fill('');
  await page.getByRole('textbox', { name: 'Question' }).click(); // leave the box: it disappears
  const afterClear = await page.locator('.opt-box').count();
  console.log(`clear one of 3 boxes → ${afterClear} (want 2); output greyed after the edit: ${(await page.locator('.ex-res.pending').count()) === 1}`);
  if (afterClear !== 2) ok = false;
  await box(1).fill(': no key');
  console.log('invalid input message:', await page.locator('.ex-col .hint[style*="warn"]').first().innerText());
  await page.getByRole('button', { name: 'Reset' }).click();
  const blank = (await page.getByRole('textbox', { name: 'Context' }).inputValue()) === '' && (await page.getByRole('textbox', { name: 'Question' }).inputValue()) === ''
    && (await page.locator('.opt-box').count()) === 2 && (await box(1).inputValue()) === '' && !(await page.locator('.ex-col .hint[style*="warn"]').count());
  console.log('Reset clears Custom:', blank);
  if (!blank) ok = false;
  // Example is untouched by all of this
  await page.getByRole('radio', { name: 'Example' }).click();
  if (!(await box(1).inputValue()).startsWith('returns: ')) { ok = false; console.log('example changed'); }
  if (await page.getByRole('button', { name: 'Reset' }).count()) { ok = false; console.log('Reset should be hidden in Example'); }

  // A load that never finished (the tab crashed and the browser reloaded it, as phones do when out of memory)
  // must not start again by itself, which would crash in a loop: the page waits for a click and says why.
  await page.evaluate(() => sessionStorage.setItem('dme-loading', 'session'));
  await page.reload();
  await loadBtn.waitFor({ timeout: 30000 });
  await page.waitForTimeout(1000);
  const guarded = (await page.getByText('The last load did not finish.').isVisible()) && !(await page.locator('.model-panel[data-stage]').count());
  console.log('interrupted load is not restarted by itself:', guarded);
  if (!guarded) ok = false;
} catch (e) {
  ok = false;
  console.log('E2E ERROR', e);
  if (shots) await page.screenshot({ path: `${shotDir}/error.png`, fullPage: true }).catch(() => {});
} finally {
  await browser.close();
  server.httpServer.close();
  mirror.close();
}
console.log(ok ? 'E2E OK' : 'E2E FAILED');
process.exit(ok ? 0 : 1);
