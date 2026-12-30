// بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
// In the name of Allah, the Most Gracious, the Most Merciful.
//
// الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
// Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

// Runs Harakat beside the page, so typing never waits for the network. Loads a model and the verified Quran text once, then
// marks text line by line and sends each line back as soon as it is done. Each part of the page has its own channel (key); a
// newer text on a channel stops the older one between lines. A model asked for later is loaded while the first goes on marking.
//   in:  { type: 'mark', key, id, text } | { type: 'model', model }          model: harakat-mini or harakat
//   out: { type: 'progress', model, got, rest } | { type: 'ready', model, bytes, engine } | { type: 'error', model, message }
//        | { type: 'line', key, id, k, text, quran } | { type: 'done', key, id, ms, letters }
//   got: the bytes that have come, of the model and, where rest is true, of the files that both models need
const FILES = { 'harakat-mini': 'harakat-mini.bin', harakat: 'harakat.bin' };
const pause = () => new Promise((r) => setTimeout(r, 0));

async function load(url, came) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
  const reader = r.body.getReader(), parts = []; let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); size += value.length; came(value.length);
  }
  const out = new Uint8Array(size); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

// Starts to load a model at once and gives back what answers the messages above; post(message) sends one back.
export function serve(post, model, forceJs) {
  const hasWasm = !forceJs && typeof WebAssembly === 'object' && typeof WebAssembly.validate === 'function';
  const models = new Map(), latest = new Map();
  let wanted = null, now = null, rest = null, restGot = 0, begin;     // now: the model that marks
  const begun = new Promise((r) => { begin = r; });

  const tell = () => {
    const m = models.get(wanted);
    if (m && m !== now) post({ type: 'progress', model: wanted, got: m.got + (now ? 0 : restGot), rest: !now });
  };
  const more = (n) => { restGot += n; tell(); };
  const both = () => (rest ??= Promise.all([                          // what both models need
    import('./harakat.js'),
    load('quran-simple.txt', more),
    hasWasm ? load('harakat.wasm', more).catch(() => null) : null,
    hasWasm ? import('./harakat-wasm.js').catch(() => null) : null,
  ]).catch((e) => { rest = null; restGot = 0; throw e; }));

  async function build(m) {                                           // all at once: the code does not hold up the model
    const [[{ Harakat }, quran, wasmBytes, wasmMod], bin] = await Promise.all([both(), load(FILES[m.name], (n) => { m.got += n; tell(); })]);
    m.engine = 'js'; m.bytes = bin.length;
    if (wasmBytes && wasmMod) {
      try {
        if (WebAssembly.validate(wasmBytes)) {
          const net = wasmMod.createWasmNet(bin, wasmBytes);
          if (net.simd) { m.h = Harakat.fromNet(net); m.engine = 'wasm'; } else net.dispose();
        }
      } catch {}
    }
    m.h ??= Harakat.from(bin);
    if (now) m.h.quran = now.h.quran; else m.h.useQuran(new TextDecoder().decode(quran));
  }

  async function use(name) {
    wanted = name in FILES ? name : 'harakat-mini';
    let m = models.get(wanted);
    if (!m) { m = { name: wanted, got: 0, cache: new Map() }; models.set(wanted, m); m.built = build(m); }   // cache: line -> result, so retyping marks only the lines that changed
    try {
      await m.built;
      if (wanted !== m.name) return;                                  // another choice came meanwhile
      now = m; begin(); post({ type: 'ready', model: m.name, bytes: m.bytes, engine: m.engine });
    } catch (e) {
      models.delete(m.name);                                          // asked for again, it is loaded again
      if (wanted !== m.name) return;
      wanted = now && now.name; post({ type: 'error', model: m.name, message: String((e && e.message) || e) });
    }
  }

  async function mark({ id, key = 'main', text }) {
    latest.set(key, id);
    await begun;
    const { h, cache } = now, lines = text.split('\n'), t0 = performance.now(); let letters = 0;
    for (let k = 0; k < lines.length; k++) {
      if (latest.get(key) !== id) return;
      const line = lines[k];
      let r = cache.get(line);
      if (!r) {
        r = line.trim() ? h.mark(line, { details: true }) : { text: line, quran: [] };
        letters += line.length;
        if (cache.size > 400) cache.delete(cache.keys().next().value);
        cache.set(line, r);
      }
      post({ type: 'line', key, id, k, text: r.text, quran: r.quran.map(({ from, words, at }) => ({ from, words, at })) });
      await pause();
    }
    if (latest.get(key) === id) post({ type: 'done', key, id, ms: performance.now() - t0, letters });
  }

  use(model);
  return (m) => { if (m.type === 'mark') mark(m); else if (m.type === 'model') use(m.model); };
}

if (typeof document === 'undefined') {                                 // a worker. A page that cannot start one calls serve() itself
  const asked = new URL(import.meta.url).searchParams;
  const answer = serve((m) => postMessage(m), asked.get('model'), asked.get('engine') === 'js');
  onmessage = ({ data }) => answer(data);
}

// سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
// Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
