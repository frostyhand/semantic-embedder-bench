// Find where the browser stops reading input: the shortest word prefix of a
// long text whose embedding equals the embedding of the full text.
// Writes results/window.json with the prefix; count its tokens in Python.
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';

const docs = fs.readFileSync('data/scifact/docs.jsonl', 'utf8').trim().split('\n').map((l) => JSON.parse(l).text);
const words = docs.slice(0, 40).join(' ').split(/\s+/).slice(0, 5000);

const browser = await puppeteer.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
  ignoreDefaultArgs: true,
  userDataDir: new URL('./.chrome-profile', import.meta.url).pathname,
  args: ['--enable-features=AIEmbeddingsAPI,AIEmbeddingsAPIForWorkers', '--enable-experimental-web-platform-features',
    '--remote-debugging-pipe', '--no-first-run', '--no-default-browser-check'],
});
const page = await browser.newPage();
await page.goto('https://example.com');
await page.evaluate(async () => { window.__emb = await SemanticEmbedder.create({ embeddingSpace: 'embeddinggemma-300m' }); });

const result = {};
for (const task of ['none', 'retrieval-document']) {
  const cosFull = (k) => page.evaluate(async (all, k, task) => {
    const opts = task === 'none' ? {} : { taskType: task };
    const [a, b] = (await window.__emb.embed([all.slice(0, k).join(' '), all.join(' ')], opts)).embeddings.map((e) => e.values);
    let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }, words, k, task);
  let lo = 1, hi = words.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((await cosFull(mid)) > 0.999999) hi = mid; else lo = mid + 1;
  }
  result[task] = { words: lo, prefix: words.slice(0, lo).join(' '), prefixMinus1: words.slice(0, lo - 1).join(' ') };
  console.log(task, 'window ends at word', lo);
}
fs.mkdirSync('results', { recursive: true });
fs.writeFileSync('results/window.json', JSON.stringify(result));
await browser.close();
