const KIND = { f16: 0, i8: 1, q4: 2, q7g: 3, q4g: 4 };
const GLOBAL_SLOT = {
  'x.weight': 0,
  'g.weight': 1,
  'n.weight': 2,
  'y.weight': 3,
  'y.bias': 4,
};
const LAYER_SLOT = {
  'n0.weight': 10,
  'n1.weight': 11,
  'n2.weight': 12,
  'conv.weight': 13,
  'qkv.weight': 14,
  'out.weight': 15,
  'nq.weight': 16,
  'nk.weight': 17,
  'up.weight': 18,
  'down.weight': 19,
};

function parseHeader(modelBytes) {
  const b = modelBytes instanceof Uint8Array ? modelBytes : new Uint8Array(modelBytes);
  if (b.length < 8 || String.fromCharCode(b[0], b[1], b[2], b[3]) !== 'HRKT') {
    throw new Error('not a Harakat model file');
  }
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const headerLen = dv.getUint32(4, true);
  if (8 + headerLen > b.length) throw new Error('model header is truncated');
  const header = JSON.parse(new TextDecoder().decode(b.subarray(8, 8 + headerLen)));
  const cfg = header.cfg;
  if (cfg.kind && cfg.kind !== 'flat') {
    throw new Error(`this engine reads the small model, not kind=${cfg.kind}`);
  }
  return { b, header, dataStart: 8 + headerLen };
}

function tensorSpec(t) {
  if (!Array.isArray(t.shape) || t.shape.length === 0) {
    throw new Error(`invalid tensor shape for ${t.n}`);
  }
  const size = t.shape.reduce((a, c) => a * c, 1);
  const rows = t.shape[0];
  const per = size / rows;
  if (!Number.isInteger(rows) || rows <= 0 || !Number.isInteger(per) || per <= 0) {
    throw new Error(`invalid tensor shape for ${t.n}`);
  }
  if (!(t.k in KIND)) throw new Error(`unknown tensor format ${t.k} for ${t.n}`);
  const kind = KIND[t.k];
  const ng = (kind === KIND.q7g || kind === KIND.q4g) ? (t.ng || 1) : 1;
  if (!Number.isInteger(ng) || ng <= 0 || per % ng !== 0) {
    throw new Error(`invalid group count ${ng} for ${t.n}`);
  }
  const byteLen =
    kind === KIND.f16 ? size * 2 :
    kind === KIND.q4 ? rows * 2 + ((size + 1) >> 1) :
    kind === KIND.q7g ? rows * ng * 2 + (((size + 13) / 14) | 0) * 5 :
    kind === KIND.q4g ? rows * ng * 2 + ((size + 1) >> 1) :
    rows * 2 + size;
  const levels =
    kind === KIND.q4 ? t.levels :
    kind === KIND.q7g ? ng :
    kind === KIND.q4g ? ((ng << 8) | t.levels) : 0;
  if ((kind === KIND.q4 || kind === KIND.q4g) && (!Number.isInteger(t.levels) || t.levels <= 0)) {
    throw new Error(`missing levels for ${t.n}`);
  }
  if (t.n in GLOBAL_SLOT) return { slot: GLOBAL_SLOT[t.n], layer: 0, kind, rows, per, levels, byteLen };
  const m = /^b\.(\d+)\.(.+)$/.exec(t.n);
  if (m && m[2] in LAYER_SLOT) {
    return { slot: LAYER_SLOT[m[2]], layer: Number(m[1]), kind, rows, per, levels, byteLen };
  }
  throw new Error(`unexpected tensor ${t.n}`);
}

class WasmNet {
  constructor(exports, handle, cfg, classes) {
    this._ex = exports;
    this._handle = handle;
    this.cfg = cfg;
    this.d = cfg.d;
    this.H = cfg.heads;
    this.ff = cfg.ff;
    this.k = cfg.k;
    this.layers = cfg.layers;
    this.loops = cfg.loops || 1;
    this.classes = classes;
    this.simd = exports.has_simd() === 1;
  }

  probs(X) {
    const n = X.length;
    if (n === 0) return new Float32Array(0);
    if (!this._handle) throw new Error('WasmNet has been disposed');
    const ex = this._ex;
    const idsPtr = ex.model_ids_buf(this._handle, n);
    if (!idsPtr) throw new Error('failed to allocate input buffer in wasm');
    new Uint32Array(ex.memory.buffer, idsPtr, n).set(X);
    const outPtr = ex.model_run(this._handle, n);
    if (!outPtr) throw new Error('wasm forward pass failed');
    return new Float32Array(ex.memory.buffer, outPtr, n * this.classes).slice();
  }

  dispose() {
    if (this._handle) {
      this._ex.model_free(this._handle);
      this._handle = 0;
    }
  }
}

function buildNet(instance, modelBytes) {
  const { b, header, dataStart } = parseHeader(modelBytes);
  const cfg = header.cfg;
  const ex = instance.exports;

  const specs = [];
  const byName = new Map();
  let p = dataStart;
  let vocab = 0;
  let classes = 0;
  let maxBuf = 0;
  for (const t of header.t) {
    if (t.k === 'ref') {
      const ref = byName.get(t.of);
      if (!ref) throw new Error(`missing referenced tensor ${t.of} for ${t.n}`);
      const m = /^b\.(\d+)\.(.+)$/.exec(t.n);
      if (!m || !(m[2] in LAYER_SLOT)) throw new Error(`unexpected ref tensor ${t.n}`);
      specs.push({ ...ref, name: t.n, slot: LAYER_SLOT[m[2]], layer: Number(m[1]) });
      continue;
    }
    const s = tensorSpec(t);
    if (p + s.byteLen > b.length) throw new Error(`model file is truncated at ${t.n}`);
    const entry = { name: t.n, offset: p, ...s };
    specs.push(entry);
    byName.set(t.n, entry);
    if (t.n === 'x.weight') vocab = s.rows;
    if (t.n === 'y.weight') classes = s.rows;
    if (s.byteLen > maxBuf) maxBuf = s.byteLen;
    p += s.byteLen;
  }
  if (p !== b.length) throw new Error('model file has the wrong length');

  const handle = ex.model_new(cfg.d, cfg.layers, cfg.heads, cfg.ff, cfg.k, cfg.loops || 1, vocab, classes);
  if (!handle) throw new Error('invalid model configuration');

  const stagingPtr = ex.alloc_bytes(maxBuf);
  if (!stagingPtr) {
    ex.model_free(handle);
    throw new Error('failed to allocate staging buffer in wasm');
  }
  try {
    for (const s of specs) {
      new Uint8Array(ex.memory.buffer, stagingPtr, s.byteLen).set(b.subarray(s.offset, s.offset + s.byteLen));
      const rc = ex.model_set_tensor(handle, s.slot, s.layer, s.kind, s.rows, s.per, s.levels, stagingPtr, s.byteLen);
      if (rc !== 0) throw new Error(`failed to load tensor ${s.name} (code ${rc})`);
    }
    const rc = ex.model_finalize(handle);
    if (rc !== 0) throw new Error(`incomplete model file (code ${rc})`);
  } catch (err) {
    ex.free_bytes(stagingPtr, maxBuf);
    ex.model_free(handle);
    throw err;
  }
  ex.free_bytes(stagingPtr, maxBuf);

  return new WasmNet(ex, handle, cfg, classes);
}

function instantiateSync(wasmSource) {
  if (wasmSource instanceof WebAssembly.Module) {
    return new WebAssembly.Instance(wasmSource, {});
  }
  const mod = new WebAssembly.Module(wasmSource);
  return new WebAssembly.Instance(mod, {});
}

export function createWasmNet(modelBytes, wasmSource) {
  return buildNet(instantiateSync(wasmSource), modelBytes);
}

async function fetchWasmInstance(url) {
  if (url instanceof URL && url.protocol === 'file:') {
    const { readFile } = await import('node:fs/promises');
    const { fileURLToPath } = await import('node:url');
    const bytes = await readFile(fileURLToPath(url));
    return (await WebAssembly.instantiate(bytes, {})).instance;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not load ${url}`);
  if (typeof WebAssembly.instantiateStreaming === 'function') {
    try {
      return (await WebAssembly.instantiateStreaming(res.clone(), {})).instance;
    } catch {
      // Fallback when the server omits application/wasm.
    }
  }
  const bytes = await res.arrayBuffer();
  return (await WebAssembly.instantiate(bytes, {})).instance;
}

export async function loadWasmNet(modelBytes, wasmSource = new URL('./harakat.wasm', import.meta.url)) {
  if (wasmSource instanceof ArrayBuffer || ArrayBuffer.isView(wasmSource) || wasmSource instanceof WebAssembly.Module) {
    return buildNet(instantiateSync(wasmSource), modelBytes);
  }
  const instance = await fetchWasmInstance(wasmSource);
  return buildNet(instance, modelBytes);
}
