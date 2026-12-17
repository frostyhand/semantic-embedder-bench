// Launch a separate Chrome with a throwaway profile and probe SemanticEmbedder.
import puppeteer from 'puppeteer-core';

const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const profile = new URL('./.chrome-profile', import.meta.url).pathname;

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: process.env.HEADFUL ? false : true,
  ignoreDefaultArgs: true,
  userDataDir: profile,
  args: [
    '--enable-features=AIEmbeddingsAPI,AIEmbeddingsAPIForWorkers',
    '--enable-experimental-web-platform-features',
    '--remote-debugging-pipe',
    '--no-first-run',
    '--no-default-browser-check',
  ],
});
const page = await browser.newPage();
await page.goto('https://example.com');
const res = await page.evaluate(async () => {
  const out = { has: 'SemanticEmbedder' in self };
  if (!out.has) return out;
  try { out.params = await SemanticEmbedder.params(); } catch (e) { out.paramsErr = String(e); }
  try { out.avail = await SemanticEmbedder.availability({ embeddingSpace: 'embeddinggemma-300m' }); } catch (e) { out.availErr = String(e); }
  try { out.availBad = await SemanticEmbedder.availability({ embeddingSpace: 'nope' }); } catch (e) { out.availBadErr = String(e); }
  return out;
});
console.log(JSON.stringify(res, null, 2));
if (process.argv.includes('--create')) {
  const r = await page.evaluate(async () => {
    const t0 = performance.now();
    const log = [];
    try {
      const e = await SemanticEmbedder.create({
        embeddingSpace: 'embeddinggemma-300m',
        monitor(m) { m.addEventListener('downloadprogress', (ev) => log.push(ev.loaded)); },
      });
      const out = await e.embed('hello world');
      const v = out.embeddings[0].values;
      return { ms: performance.now() - t0, dims: v.length, space: out.embeddings[0].embeddingSpace,
        maxInputTokens: e.maxInputTokens, norm: Math.hypot(...v), head: Array.from(v.slice(0, 4)), log: log.slice(-3) };
    } catch (err) { return { err: String(err), log: log.slice(-3) }; }
  });
  console.log(JSON.stringify(r, null, 2));
}
await browser.close();
