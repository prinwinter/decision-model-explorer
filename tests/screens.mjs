/**
 * Captures full-page screenshots (light/dark, desktop/mobile) for review and the README.
 *   npm run build && node tests/screens.mjs [outDir]
 */
import { chromium } from 'playwright';
import { preview } from 'vite';
import { mkdirSync } from 'node:fs';

const out = process.argv[2] ?? 'docs/screenshots';
mkdirSync(out, { recursive: true });
const server = await preview({ preview: { port: 4321, strictPort: true } });
const browser = await chromium.launch();
for (const [name, viewport, scheme] of [['desktop', { width: 1360, height: 900 }, 'light'], ['dark', { width: 1360, height: 900 }, 'dark'], ['mobile', { width: 390, height: 844 }, 'light']]) {
  const page = await browser.newPage({ viewport, colorScheme: scheme, deviceScaleFactor: name === 'mobile' ? 2 : 1 });
  page.on('pageerror', (e) => console.log('[pageerror]', e.message));
  await page.goto('http://localhost:4321/?nosw');
  await page.waitForTimeout(900);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  if (overflow > 0) console.log(`⚠ horizontal overflow ${overflow}px on ${name}`);
  await page.screenshot({ path: `${out}/explorer-${name}.png`, fullPage: true });
  await page.close();
}
await browser.close();
server.httpServer.close();
console.log('saved to', out);
