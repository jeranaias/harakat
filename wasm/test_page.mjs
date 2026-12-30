// The demo page's worker (docs/worker.js): both models, the switch between them, and browsers without WebAssembly SIMD.
//   node wasm/test_page.mjs [LINES]      LINES: only so many lines of the 2026 test
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const docsDir = `${root}/docs`;
const MODELS = { 'harakat-mini': 'harakat-mini.bin', harakat: 'harakat.bin' };
const FILES = new Set([...Object.values(MODELS), 'quran-simple.txt', 'harakat.wasm']);

function readLines(path) {
  const lines = readFileSync(path, 'utf8').split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  return lines.map((l) => l.replace(/\r$/, ''));
}

function decodeEntities(s) {
  return s
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
}

function extractAllDocsSamples(htmlPath) {
  const html = readFileSync(htmlPath, 'utf8');
  const out = [];
  const seen = new Set();
  const add = (text) => {
    const clean = text.trim();
    if (!clean || seen.has(clean)) return;
    seen.add(clean);
    out.push(clean);
  };

  for (const m of html.matchAll(/data-text="([^"]+)"/g)) {
    add(decodeEntities(m[1]));
  }
  for (const m of html.matchAll(/<textarea\b[^>]*>([\s\S]*?)<\/textarea>/g)) {
    const body = decodeEntities(m[1]).trim();
    if (body) for (const line of body.split('\n')) add(line);
  }
  const mainInit = /\$\('main-input'\)\.value\s*=\s*'([^']+)'/.exec(html);
  if (mainInit) {
    for (const line of mainInit[1].split('\\n')) add(line);
  }
  return out;
}

// A stand-in for the page: serves docs/ to the worker and keeps what the worker says.
function page({ missing = [] } = {}) {
  const said = [], fetched = [], waiting = [];
  const gone = new Set(missing);
  const post = (m) => {
    said.push(m);
    for (const w of [...waiting]) if (w.test(m)) { waiting.splice(waiting.indexOf(w), 1); w.done(m); }
  };
  const until = (test) => new Promise((done) => waiting.push({ test, done }));
  const fetch = async (url) => {
    const name = String(url); fetched.push(name);
    if (gone.has(name) || !FILES.has(name)) return new Response('not found', { status: 404 });
    return new Response(readFileSync(`${docsDir}/${name}`));
  };
  return { said, fetched, gone, post, until, fetch };
}

// Everything the box shows after these lines were sent to it
async function mark(p, answer, lines, id) {
  const from = p.said.length, end = p.until((m) => m.type === 'done' && m.id === id);
  answer({ type: 'mark', key: 'main', id, text: lines.join('\n') });
  await end;
  const got = p.said.slice(from).filter((m) => m.type === 'line' && m.id === id).map(({ text, quran }) => ({ text, quran }));
  if (got.length !== lines.length) throw new Error(`expected ${lines.length} lines, got ${got.length}`);
  return got;
}

const real = { fetch: globalThis.fetch, validate: WebAssembly.validate };
const ready = (p, model) => p.until((m) => (m.type === 'ready' && m.model === model) || m.type === 'error');

// docs/worker.js as a worker: it reads its address, and speaks through postMessage and onmessage
async function worker(query, lines, { missing, validate } = {}) {
  const p = page({ missing }), model = new URLSearchParams(query).get('model') ?? 'harakat-mini';
  Object.assign(globalThis, { fetch: p.fetch, postMessage: p.post, onmessage: undefined });
  if (validate) WebAssembly.validate = validate;
  try {
    const started = ready(p, model);
    await import(`../docs/worker.js?${query}&run=${++runs}`);
    const r = await started;
    if (r.type === 'error') throw new Error(r.message);
    return { ...p, ready: r, marked: await mark(p, (data) => globalThis.onmessage({ data }), lines, 1) };
  } finally {
    Object.assign(globalThis, { fetch: real.fetch, postMessage: undefined, onmessage: undefined }); WebAssembly.validate = real.validate;
  }
}
let runs = 0;

let good = true;
const check = (what, holds) => { console.log(holds ? 'ok   ' : 'ERROR', what); good &&= holds; };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const samples = extractAllDocsSamples(`${docsDir}/index.html`);
const lines = [...samples, ...readLines(`${root}/bench/fresh-2026/exam/fresh-2026.txt`).slice(0, +process.argv[2] || undefined)];
console.log(`${samples.length} texts of the page and ${lines.length - samples.length} lines of the 2026 test`);

const js = {};
for (const [model, file] of Object.entries(MODELS)) {
  const wasm = await worker(`model=${model}`, lines);
  check(`${model}: the page runs the WebAssembly network with ${file}`, wasm.ready.engine === 'wasm' && same([...wasm.fetched].sort(), [file, 'harakat.wasm', 'quran-simple.txt'].sort()));
  js[model] = await worker(`model=${model}&engine=js`, lines);
  check(`${model}: ?engine=js runs the JavaScript network and does not fetch the other one`, js[model].ready.engine === 'js' && !js[model].fetched.includes('harakat.wasm'));
  check(`${model}: both networks write the same marks and find the same quotations`, same(wasm.marked, js[model].marked));
  const old = await worker(`model=${model}`, samples, { validate: () => false });
  check(`${model}: a browser without WebAssembly SIMD gets the same marks from JavaScript`, old.ready.engine === 'js' && same(old.marked, js[model].marked.slice(0, samples.length)));
  const lost = await worker(`model=${model}`, samples, { missing: ['harakat.wasm'] });
  check(`${model}: and so does one where harakat.wasm does not come`, lost.ready.engine === 'js' && same(lost.marked, js[model].marked.slice(0, samples.length)));
}
check('the two models do not write the same marks everywhere (else the switch would change nothing)', !same(js.harakat.marked, js['harakat-mini'].marked));
check('an address without a model, or with an unknown one, gives Harakat mini', (await worker('x=1', samples)).ready.model === 'harakat-mini' && (await worker('model=harakat-mini&y=1', samples)).ready.model === 'harakat-mini');

// The switch, in a page that runs the engine itself: serve() is what the worker runs, too
globalThis.document = {};                          // so that the module does not take itself for a worker
const { serve } = await import('../docs/worker.js?serve');
delete globalThis.document;
const p = page({ missing: ['harakat.bin'] });
globalThis.fetch = p.fetch;
let r = ready(p, 'harakat-mini'); const answer = serve(p.post, 'harakat-mini', false); r = await r;
const text = lines.slice(0, 60), want = (model) => js[model].marked.slice(0, 60);
check('it starts with Harakat mini', r.type === 'ready' && same(await mark(p, answer, text, 1), want('harakat-mini')));
r = ready(p, 'harakat'); answer({ type: 'model', model: 'harakat' }); r = await r;
check('a model that does not come is reported, and the one before goes on', r.type === 'error' && r.model === 'harakat' && same(await mark(p, answer, text, 2), want('harakat-mini')));
p.gone.clear(); const from = p.said.length;
r = ready(p, 'harakat'); answer({ type: 'model', model: 'harakat' });
const during = mark(p, answer, text, 3); r = await r; await during;
const steps = p.said.slice(from).filter((m) => m.type === 'progress');
check('asked for again, it comes; only its own bytes are counted', r.type === 'ready' && steps.length > 0 && steps.every((m) => m.model === 'harakat' && !m.rest) && steps.at(-1).got === r.bytes);
check('then Harakat marks', same(await mark(p, answer, text, 4), want('harakat')));
r = ready(p, 'harakat-mini'); answer({ type: 'model', model: 'harakat-mini' }); r = await r;
check('and back: Harakat mini marks again', r.type === 'ready' && same(await mark(p, answer, text, 5), want('harakat-mini')));
answer({ type: 'model', model: 'harakat' }); r = ready(p, 'harakat-mini'); answer({ type: 'model', model: 'harakat-mini' }); await r;
check('two quick clicks: the last one counts', same(await mark(p, answer, text, 6), want('harakat-mini')));
check('no file is fetched twice', p.fetched.filter((f) => f !== 'harakat.bin').length === 3 && p.fetched.filter((f) => f === 'harakat.bin').length === 2);
globalThis.fetch = real.fetch;

console.log(`page test: ${good ? 'PASS' : 'FAIL'}`);
if (!good) process.exit(1);
