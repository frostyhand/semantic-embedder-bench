// Embed benchmark texts with Chrome's built-in SemanticEmbedder.
// Usage: node bench_browser.mjs <dataset-dir>
// Reads <dir>/queries.jsonl and <dir>/docs.jsonl ({id, text}), writes
// <dir>/browser/<kind>__<taskType>.f32 (row-major float32) and .ids.json.
// Env: OUT (output subdir, default "browser"), EXTRA_FEATURES (appended to
// --enable-features), QUERY_TASKS / DOC_TASKS (comma lists), DOC_LIMIT.
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
import path from 'node:path';

const dir = process.argv[2];
if (!dir) throw new Error('dataset dir required');
const outDir = path.join(dir, process.env.OUT || 'browser');
fs.mkdirSync(outDir, { recursive: true });

const readJsonl = (f) => fs.readFileSync(f, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
const queries = readJsonl(path.join(dir, 'queries.jsonl'));
const docs = readJsonl(path.join(dir, 'docs.jsonl')).slice(0, Number(process.env.DOC_LIMIT) || undefined);

// Which task types to run for each side. "none" means no taskType option.
const QUERY_TASKS = (process.env.QUERY_TASKS || 'none,retrieval-query,retrieval-document,semantic-similarity,classification,clustering').split(',');
const DOC_TASKS = (process.env.DOC_TASKS || 'retrieval-document').split(',');
const BATCH = 32;

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: process.env.HEADFUL ? false : true,
  ignoreDefaultArgs: true,
  userDataDir: new URL('./.chrome-profile', import.meta.url).pathname,
  protocolTimeout: 600000,
  dumpio: !!process.env.DUMPIO,
  args: [
    '--enable-features=AIEmbeddingsAPI,AIEmbeddingsAPIForWorkers' + (process.env.EXTRA_FEATURES ? ',' + process.env.EXTRA_FEATURES : ''),
    '--enable-experimental-web-platform-features',
    '--remote-debugging-pipe',
    '--no-first-run',
    '--no-default-browser-check',
  ],
});
const page = await browser.newPage();
page.on('error', (e) => console.error('PAGE ERROR', e.message));
browser.on('disconnected', () => console.error('BROWSER DISCONNECTED'));
await page.goto('https://example.com');

const info = await page.evaluate(async () => {
  window.__emb = await SemanticEmbedder.create({ embeddingSpace: 'embeddinggemma-300m' });
  // Returns base64 of concatenated float32 vectors, plus the reported spaces.
  window.__embed = async (texts, taskType) => {
    const opts = taskType === 'none' ? {} : { taskType };
    const r = await window.__emb.embed(texts, opts);
    const dim = r.embeddings[0].values.length;
    const buf = new Float32Array(texts.length * dim);
    r.embeddings.forEach((e, i) => buf.set(e.values, i * dim));
    const bytes = new Uint8Array(buf.buffer);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return { dim, b64: btoa(bin), spaces: [...new Set(r.embeddings.map((e) => e.embeddingSpace))] };
  };
  return {
    ua: navigator.userAgent,
    params: await SemanticEmbedder.params(),
    embeddingSpace: window.__emb.embeddingSpace,
    maxInputTokens: window.__emb.maxInputTokens ?? null,
  };
});
const meta = { ...info, chromeVersion: await browser.version(), runs: {} };
console.log(JSON.stringify(info));

async function run(kind, items, task) {
  const file = path.join(outDir, `${kind}__${task}`);
  if (fs.existsSync(file + '.f32')) { console.log('skip', file); return; }
  // Checkpoint: append each batch to .part so a crash resumes mid-run.
  const part = file + '.part';
  const DIM = 768;
  let start = fs.existsSync(part) ? Math.floor(fs.statSync(part).size / (DIM * 4)) : 0;
  start -= start % BATCH;
  if (fs.existsSync(part)) fs.truncateSync(part, start * DIM * 4);
  let dim = DIM;
  const spaces = new Set();
  const t0 = Date.now();
  for (let i = start; i < items.length; i += BATCH) {
    const texts = items.slice(i, i + BATCH).map((x) => x.text);
    const r = await page.evaluate((t, k) => window.__embed(t, k), texts, task);
    if (r.dim !== DIM) throw new Error(`unexpected dim ${r.dim}`);
    dim = r.dim;
    r.spaces.forEach((s) => spaces.add(s));
    fs.appendFileSync(part, Buffer.from(r.b64, 'base64'));
    if ((i / BATCH) % 20 === 0) process.stdout.write(`\r${kind} ${task} ${i + texts.length}/${items.length}`);
  }
  const ms = Date.now() - t0;
  fs.renameSync(part, file + '.f32');
  fs.writeFileSync(file + '.ids.json', JSON.stringify(items.map((x) => x.id)));
  meta.runs[`${kind}__${task}`] = { n: items.length, dim, ms, spaces: [...spaces] };
  console.log(`\n${kind} ${task}: ${items.length} in ${(ms / 1000).toFixed(1)}s`);
}

for (const t of QUERY_TASKS) await run('queries', queries, t);
for (const t of DOC_TASKS) await run('docs', docs, t);

const metaFile = path.join(outDir, 'meta.json');
const saveMeta = () => {
  const prev = fs.existsSync(metaFile) ? JSON.parse(fs.readFileSync(metaFile, 'utf8')) : { runs: {} };
  fs.writeFileSync(metaFile, JSON.stringify({ ...prev, ...meta, runs: { ...prev.runs, ...meta.runs } }, null, 2));
};
saveMeta();
// Determinism: same text alone vs inside a batch of others, and repeated.
try {
meta.determinism = await page.evaluate(async (sample) => {
  const cos = (a, b) => { let s = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return s / Math.sqrt(na * nb); };
  const out = [];
  for (const t of sample.slice(0, 20)) {
    const alone = (await window.__emb.embed(t)).embeddings[0].values;
    const again = (await window.__emb.embed(t)).embeddings[0].values;
    const batch = (await window.__emb.embed([...sample.slice(20, 35), t])).embeddings.at(-1).values;
    out.push({ repeat: cos(alone, again), inBatch: cos(alone, batch) });
  }
  const min = (k) => Math.min(...out.map((o) => o[k]));
  return { n: out.length, minRepeatCos: min('repeat'), minInBatchCos: min('inBatch') };
}, docs.slice(0, 40).map((d) => d.text));
console.log(JSON.stringify(meta.determinism));
} catch (e) { console.error('determinism check failed:', e.message); }
saveMeta();
await browser.close();
