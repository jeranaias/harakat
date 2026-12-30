import { readFileSync, statSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { Harakat, letters, windows } from '../engine/harakat.js';
import { createWasmNet, loadWasmNet } from './harakat-wasm.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const model = process.argv[2] ?? 'harakat-mini.bin';   // node wasm/bench.mjs harakat.bin: the larger model
const modelPath = `${root}/engine/${model}`;
const wasmPath = `${root}/wasm/harakat.wasm`;
const quranPath = `${root}/engine/quran-simple.txt`;

const wasmSize = statSync(wasmPath).size;
const modelBytes = readFileSync(modelPath);
const wasmBytes = readFileSync(wasmPath);
const quranText = readFileSync(quranPath, 'utf8');

// Load times (unpack + init from in-memory bytes, plus end-to-end async loadWasmNet).
const tJsLoad0 = performance.now();
const hJs = Harakat.from(modelBytes);
const jsLoadMs = performance.now() - tJsLoad0;

const tWasmSync0 = performance.now();
const wasmNetSync = createWasmNet(modelBytes, wasmBytes);
const wasmSyncLoadMs = performance.now() - tWasmSync0;
wasmNetSync.dispose();

const tWasmAsync0 = performance.now();
const wasmNet = await loadWasmNet(modelBytes);
const wasmAsyncLoadMs = performance.now() - tWasmAsync0;

// Select non-Quran lines from bench/fresh-2026/exam/fresh-2026.txt for benchmarking.
const hFilter = Object.assign(Object.create(Harakat.prototype), {
  net: wasmNet,
  cfg: wasmNet.cfg,
  quran: null,
}).useQuran(quranText);

const rawLines = readFileSync(`${root}/bench/fresh-2026/exam/fresh-2026.txt`, 'utf8')
  .split('\n')
  .filter(Boolean)
  .map((l) => l.replace(/\r$/, '').normalize('NFC').replace(/\p{Mn}/gu, ''));

const corpus = [];
let corpusChars = 0;
const TARGET_CORPUS_CHARS = 10000;
for (const line of rawLines) {
  if (hFilter.mark(line, { details: true }).quran.length > 0) continue;
  corpus.push(line);
  corpusChars += line.length;
  if (corpusChars >= TARGET_CORPUS_CHARS) break;
}

// Build an exact 148-character sentence from a non-Quran line on a word boundary.
let sentence148 = '';
for (const line of corpus) {
  if (line.length === 148) {
    sentence148 = line;
    break;
  }
}
if (!sentence148) {
  const joined = corpus.join(' ');
  sentence148 = joined.slice(0, 148);
}

// Pre-tokenize once so network timing isolates the forward pass.
const corpusInputs = corpus.map((line) => {
  const { X } = letters(line);
  return windows(X.length).map(([a, b]) => [...X.slice(a, b), 0]);
});
const sentenceInputs = (() => {
  const { X } = letters(sentence148);
  return windows(X.length).map(([a, b]) => [...X.slice(a, b), 0]);
})();

function runBatch(net, batch) {
  let sink = 0;
  for (const seqs of batch) {
    for (const ids of seqs) {
      const y = net.probs(ids);
      sink += y[0];
    }
  }
  return sink;
}

function measureLatency(net, seqs, runs) {
  const times = [];
  let sink = 0;
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    for (const ids of seqs) {
      const y = net.probs(ids);
      sink += y[0];
    }
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const pct = (p) => times[Math.min(times.length - 1, Math.ceil((p / 100) * times.length) - 1)];
  return { median: pct(50), p90: pct(90), min: times[0], sink };
}

// Warm-up both implementations.
for (let i = 0; i < 3; i++) {
  runBatch(hJs.net, corpusInputs.slice(0, 5));
  runBatch(wasmNet, corpusInputs.slice(0, 5));
}

// Throughput benchmark on the same corpus lines.
const tJs0 = performance.now();
const jsSink = runBatch(hJs.net, corpusInputs);
const jsMs = performance.now() - tJs0;

const tWasm0 = performance.now();
const wasmSink = runBatch(wasmNet, corpusInputs);
const wasmMs = performance.now() - tWasm0;

// Per-sentence latency on the 148-character sentence.
const jsLat = measureLatency(hJs.net, sentenceInputs, 30);
const wasmLat = measureLatency(wasmNet, sentenceInputs, 100);

const jsCps = corpusChars / (jsMs / 1000);
const wasmCps = corpusChars / (wasmMs / 1000);
const speedup = wasmCps / jsCps;

console.log(`model: ${model}, ${modelBytes.length} bytes`);
console.log(`wasm size: ${wasmSize} bytes (${(wasmSize / 1024).toFixed(1)} KB), simd128: ${wasmNet.simd}`);
console.log(`load time (from bytes): JS ${jsLoadMs.toFixed(1)} ms | WASM sync ${wasmSyncLoadMs.toFixed(1)} ms | WASM async ${wasmAsyncLoadMs.toFixed(1)} ms`);
console.log(`corpus: ${corpus.length} non-Quran lines, ${corpusChars} chars`);
console.log(`throughput: JS ${jsCps.toFixed(1)} chars/s (${jsMs.toFixed(1)} ms) | WASM ${wasmCps.toFixed(1)} chars/s (${wasmMs.toFixed(1)} ms)`);
console.log(`speedup: ${speedup.toFixed(2)}x`);
console.log(`148-char sentence (30 JS / 100 WASM runs, chars=${sentence148.length}):`);
console.log(`  JS:   median ${jsLat.median.toFixed(2)} ms | p90 ${jsLat.p90.toFixed(2)} ms | min ${jsLat.min.toFixed(2)} ms`);
console.log(`  WASM: median ${wasmLat.median.toFixed(2)} ms | p90 ${wasmLat.p90.toFixed(2)} ms | min ${wasmLat.min.toFixed(2)} ms`);
console.log(`  latency speedup (median): ${(jsLat.median / wasmLat.median).toFixed(2)}x`);
console.log(`checksum delta: ${Math.abs(jsSink - wasmSink).toExponential(2)} (batch), ${Math.abs(jsLat.sink / 30 - wasmLat.sink / 100).toExponential(2)} (sent)`);
console.log(`size pass (< 150 KB): ${wasmSize < 150 * 1024 ? 'PASS' : 'FAIL'}`);
console.log(`speed pass (>= 3.0x): ${speedup >= 3.0 ? 'PASS' : 'FAIL'}`);

wasmNet.dispose();
if (wasmSize >= 150 * 1024 || speedup < 3.0) process.exit(1);
