import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Harakat } from '../engine/harakat.js';
import { loadWasmNet } from './harakat-wasm.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const quranText = readFileSync(`${root}/engine/quran-simple.txt`, 'utf8');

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

function extractDocsSamples(htmlPath) {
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
  for (const m of html.matchAll(/<textarea\b([^>]*)>([\s\S]*?)<\/textarea>/g)) {
    if (/\bid="religious-input"/.test(m[1])) continue; // site Quran sample
    const body = decodeEntities(m[2]).trim();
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

function topTwoGap(probs, t) {
  const vals = [];
  for (let j = 0; j < 15; j++) {
    if (j === 1) continue;
    vals.push(j === 0 ? probs[t * 15] + probs[t * 15 + 1] : probs[t * 15 + j]);
  }
  vals.sort((a, b) => b - a);
  return vals[0] - vals[1];
}

function collectSources() {
  const freshV10 = readLines(`${root}/bench/fresh-2026/exam/fresh-2026.txt`);
  const freshV11 = readLines(`${root}/bench/fresh-2026/exam-v1.1/fresh-2026.txt`);
  const strip = (s) => s.normalize('NFC').replace(/\p{Mn}/gu, '');
  if (freshV10.length !== freshV11.length || !freshV10.every((l, i) => strip(l) === strip(freshV11[i]))) {
    throw new Error('fresh-2026 v1.0 and v1.1 stripped inputs differ');
  }
  const docsSamples = extractDocsSamples(`${root}/docs/index.html`);
  return [
    { name: 'bench/fresh-2026/exam/fresh-2026.txt', lines: freshV10 },
    { name: 'docs/index.html (non-Quran samples)', lines: docsSamples },
  ];
}

const sources = collectSources();

// one model file: the same marks from both engines?
async function same(file) {
  console.log(`engine/${file}`);
  const modelBytes = readFileSync(`${root}/engine/${file}`);

  const hJs = Harakat.from(modelBytes).useQuran(quranText);
  const wasmNet = await loadWasmNet(modelBytes);
  if (!wasmNet.simd) {
    throw new Error('harakat.wasm was not built with simd128');
  }
  const hWasm = Object.assign(Object.create(Harakat.prototype), {
    net: wasmNet,
    cfg: wasmNet.cfg,
    quran: hJs.quran,
  });

  let totalLines = 0;
  let skippedQuranLines = 0;
  let totalChars = 0;
  let diffChars = 0;
  let maxProbDiff = 0;
  const diffs = [];

  const origJsProbs = hJs.probs.bind(hJs);
  const origWasmProbs = hWasm.probs.bind(hWasm);
  let lastJsProbs = null;
  let lastWasmProbs = null;
  hJs.probs = (text) => (lastJsProbs = origJsProbs(text));
  hWasm.probs = (text) => (lastWasmProbs = origWasmProbs(text));

  for (const src of sources) {
    let srcLines = 0;
    let srcSkipped = 0;
    for (let idx = 0; idx < src.lines.length; idx++) {
      const line = src.lines[idx];
      const rJs = hJs.mark(line, { rules: true, guard: true, details: true });
      if (rJs.quran.length > 0) {
        skippedQuranLines++;
        srcSkipped++;
        continue;
      }
      const rWasm = hWasm.mark(line, { rules: true, guard: true, details: true });
      const pJs = lastJsProbs;
      const pWasm = lastWasmProbs;
      for (let i = 0; i < pJs.P.length; i++) {
        const d = Math.abs(pJs.P[i] - pWasm.P[i]);
        if (d > maxProbDiff) maxProbDiff = d;
      }

      const a = splitBaseAndMarks(rJs.text);
      const b = splitBaseAndMarks(rWasm.text);
      if (a.length !== b.length || a.some((x, i) => x.ch !== b[i].ch)) {
        throw new Error(`base characters diverged at ${src.name}:${idx + 1}`);
      }

      const posToToken = new Map();
      pJs.at.forEach((charIdx, tokIdx) => {
        if (charIdx >= 0) posToToken.set(charIdx, tokIdx);
      });

      totalLines++;
      srcLines++;
      totalChars += a.length;
      for (let i = 0; i < a.length; i++) {
        if (a[i].marks !== b[i].marks) {
          diffChars++;
          const tok = posToToken.get(i);
          const gapJs = tok !== undefined ? topTwoGap(pJs.P, tok) : NaN;
          const gapWasm = tok !== undefined ? topTwoGap(pWasm.P, tok) : NaN;
          diffs.push({
            where: `${src.name}:${idx + 1}`,
            charPos: i,
            gapJs,
            gapWasm,
            markJs: a[i].marks,
            markWasm: b[i].marks,
          });
        }
      }
    }
    console.log(`source ${src.name}: ${srcLines} compared, ${srcSkipped} skipped (Quran quotation)`);
  }

  console.log(`lines: ${totalLines} (skipped Quran lines: ${skippedQuranLines})`);
  console.log(`characters: ${totalChars}`);
  console.log(`differing characters: ${diffChars}`);
  console.log(`diff rate: ${((diffChars / Math.max(1, totalChars)) * 10000).toFixed(4)} per 10,000`);
  console.log(`max probability delta: ${maxProbDiff.toExponential(3)}`);

  for (const d of diffs) {
    const hex = (s) => (s ? [...s].map((c) => `U+${c.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')}`).join('+') : 'none');
    console.log(
      `  diff ${d.where} char ${d.charPos}: js=${hex(d.markJs)} wasm=${hex(d.markWasm)} gap_js=${d.gapJs.toExponential(3)} gap_wasm=${d.gapWasm.toExponential(3)}`
    );
  }

  const okRate = diffChars * 10000 <= totalChars;
  const okGaps = diffs.every((d) => Number.isFinite(d.gapJs) && d.gapJs < 0.001);
  console.log(`parity pass: ${okRate && okGaps ? 'PASS' : 'FAIL'}`);
  wasmNet.dispose();
  return okRate && okGaps;
}

const files = process.argv[2] ? [process.argv[2]] : ['harakat.bin', 'harakat-mini.bin'];
let all = true;
for (const file of files) all = (await same(file)) && all;
if (!all) process.exit(1);
