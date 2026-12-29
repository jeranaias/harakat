// بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
// In the name of Allah, the Most Gracious, the Most Merciful.
//
// الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
// Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

// Runs Harakat beside the page, so typing never waits for the network. Loads the model and the verified Quran text once,
// then marks text line by line and sends each line back as soon as it is done. Each part of the page has its own channel
// (key); a newer text on a channel stops the older one between lines.
//   in:  { type: 'mark', key, id, text }
//   out: { type: 'progress', got, total } | { type: 'ready', bytes } | { type: 'error', message }
//        | { type: 'line', key, id, k, text, quran } | { type: 'done', key, id, ms, letters }
import { Harakat } from './harakat.js';

const FILES = ['harakat.bin', 'quran-simple.txt'];
const got = new Map(), total = new Map();
const report = () => postMessage({ type: 'progress', got: [...got.values()].reduce((a, b) => a + b, 0), total: [...total.values()].reduce((a, b) => a + b, 0) });

async function load(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
  total.set(url, +r.headers.get('content-length') || 0); got.set(url, 0);
  const reader = r.body.getReader(), parts = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got.set(url, got.get(url) + value.length); report();
  }
  const out = new Uint8Array(got.get(url)); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

let h = null;
const latest = new Map(), cache = new Map();                    // cache: line -> result, so retyping marks only the lines that changed
const ready = Promise.all(FILES.map(load)).then(([bin, quran]) => {
  h = Harakat.from(bin).useQuran(new TextDecoder().decode(quran));
  postMessage({ type: 'ready', bytes: bin.length });
}).catch((e) => postMessage({ type: 'error', message: String((e && e.message) || e) }));

const pause = () => new Promise((r) => setTimeout(r, 0));

onmessage = async ({ data }) => {
  if (data.type !== 'mark') return;
  const { id, key = 'main' } = data; latest.set(key, id);
  await ready;
  if (!h) return;
  const lines = data.text.split('\n'), t0 = performance.now(); let letters = 0;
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
    postMessage({ type: 'line', key, id, k, text: r.text, quran: r.quran.map(({ from, words, at }) => ({ from, words, at })) });
    await pause();
  }
  if (latest.get(key) === id) postMessage({ type: 'done', key, id, ms: performance.now() - t0, letters });
};

// سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
// Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
