import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const docsDir = `${root}/docs`;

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

function splitBaseAndMarks(text) {
  const items = [];
  for (const ch of text) {
    if (/\p{Mn}/u.test(ch)) {
      if (items.length) items[items.length - 1].marks += ch;
    } else {
      items.push({ ch, marks: '' });
    }
  }
  return items;
}

async function runWorker(tag, lines, { query = '', validateOverride = null, missingWasm = false } = {}) {
  const origFetch = globalThis.fetch;
  const origPost = globalThis.postMessage;
  const origOnMessage = globalThis.onmessage;
  const origValidate = WebAssembly.validate;

  const fetched = [];
  const received = new Map();
  let readyMsg = null;
  let errorMsg = null;
  let resolveReady;
  let rejectReady;
  const readyP = new Promise((res, rej) => {
    resolveReady = res;
    rejectReady = rej;
  });
  let resolveDone;
  const doneP = new Promise((res) => {
    resolveDone = res;
  });

  globalThis.fetch = async (url) => {
    const name = String(url);
    fetched.push(name);
    if (missingWasm && name === 'harakat.wasm') {
      return new Response('missing', { status: 404 });
    }
    const allowed = new Set(['harakat.bin', 'quran-simple.txt', 'harakat.wasm']);
    if (!allowed.has(name)) {
      return new Response('not found', { status: 404 });
    }
    const bytes = readFileSync(`${docsDir}/${name}`);
    return new Response(bytes, {
      status: 200,
      headers: { 'content-length': String(bytes.length) },
    });
  };

  globalThis.onmessage = undefined;
  globalThis.postMessage = (msg) => {
    if (msg.type === 'ready') {
      readyMsg = msg;
      resolveReady(msg);
    } else if (msg.type === 'error') {
      errorMsg = msg;
      rejectReady(new Error(msg.message));
    } else if (msg.type === 'line') {
      received.set(msg.k, { text: msg.text, quran: msg.quran });
    } else if (msg.type === 'done') {
      resolveDone(msg);
    }
  };

  if (validateOverride) {
    WebAssembly.validate = validateOverride;
  }

  try {
    const suffix = query ? `${query}&run=${tag}` : `run=${tag}`;
    await import(`../docs/worker.js?${suffix}`);
    await readyP;
    if (typeof globalThis.onmessage !== 'function') {
      throw new Error('docs/worker.js did not register onmessage');
    }
    globalThis.onmessage({ data: { type: 'mark', key: 'main', id: 1, text: lines.join('\n') } });
    await doneP;
    if (errorMsg) throw new Error(`worker error: ${errorMsg.message}`);
    if (received.size !== lines.length) {
      throw new Error(`expected ${lines.length} lines, got ${received.size}`);
    }
    const results = [];
    for (let k = 0; k < lines.length; k++) results.push(received.get(k));
    return { ready: readyMsg, fetched, results };
  } finally {
    globalThis.fetch = origFetch;
    globalThis.postMessage = origPost;
    globalThis.onmessage = origOnMessage;
    WebAssembly.validate = origValidate;
  }
}

function compareOutputs(label, refResults, testResults) {
  let totalChars = 0;
  let diffChars = 0;
  let quranMetaDiffs = 0;
  const details = [];
  for (let i = 0; i < refResults.length; i++) {
    const a = splitBaseAndMarks(refResults[i].text);
    const b = splitBaseAndMarks(testResults[i].text);
    if (a.length !== b.length || a.some((x, j) => x.ch !== b[j].ch)) {
      throw new Error(`${label}: base characters diverged on line ${i + 1}`);
    }
    if (JSON.stringify(refResults[i].quran) !== JSON.stringify(testResults[i].quran)) {
      quranMetaDiffs++;
    }
    totalChars += a.length;
    for (let j = 0; j < a.length; j++) {
      if (a[j].marks !== b[j].marks) {
        diffChars++;
        if (details.length < 20) details.push(`line ${i + 1} char ${j}`);
      }
    }
  }
  console.log(`${label}: lines=${refResults.length} chars=${totalChars} diffs=${diffChars} quranMetaDiffs=${quranMetaDiffs}`);
  for (const d of details) console.log(`  diff at ${d}`);
  return diffChars === 0 && quranMetaDiffs === 0;
}

const docsSamples = extractAllDocsSamples(`${docsDir}/index.html`);
const freshLines = readLines(`${root}/bench/fresh-2026/exam/fresh-2026.txt`);
const allLines = [...docsSamples, ...freshLines];
console.log(`inputs: ${docsSamples.length} docs samples (Quran sample included) + ${freshLines.length} fresh-2026 lines = ${allLines.length} lines`);

const wasmRun = await runWorker('wasm', allLines);
console.log(`worker (default): engine=${wasmRun.ready.engine} fetched=${wasmRun.fetched.join(',')}`);

const jsRun = await runWorker('js', allLines, { query: 'engine=js' });
console.log(`worker (?engine=js): engine=${jsRun.ready.engine} fetched=${jsRun.fetched.join(',')}`);

const fallbackRun = await runWorker('no-wasm', allLines, { validateOverride: () => false });
console.log(`worker (validate=false): engine=${fallbackRun.ready.engine} fetched=${fallbackRun.fetched.join(',')}`);

const missingRun = await runWorker('missing-wasm', docsSamples, { missingWasm: true });
console.log(`worker (harakat.wasm 404): engine=${missingRun.ready.engine} fetched=${missingRun.fetched.join(',')}`);

const okEngines =
  wasmRun.ready.engine === 'wasm' &&
  jsRun.ready.engine === 'js' &&
  !jsRun.fetched.includes('harakat.wasm') &&
  fallbackRun.ready.engine === 'js' &&
  missingRun.ready.engine === 'js';

const okWasmVsJs = compareOutputs('wasm vs ?engine=js', jsRun.results, wasmRun.results);
const okFallbackVsJs = compareOutputs('validate=false vs ?engine=js', jsRun.results, fallbackRun.results);
const okMissingVsJs = compareOutputs('harakat.wasm 404 vs ?engine=js (docs samples)', jsRun.results.slice(0, docsSamples.length), missingRun.results);

const passed = okEngines && okWasmVsJs && okFallbackVsJs && okMissingVsJs;
console.log(`page test: ${passed ? 'PASS' : 'FAIL'}`);
if (!passed) process.exit(1);
