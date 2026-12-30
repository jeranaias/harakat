// بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
// In the name of Allah, the Most Gracious, the Most Merciful.
//
// الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
// Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

// The Quran lookup of the engine on its own: node engine/test_quran.mjs <Tanzil file>
// Pass mark: nothing wrong. "Wrong" = what comes back is not, word for word, a writing that stands in the Quran with those letters.
// 1. every verse without marks: back exactly, or (counted) as the same letters stand in another verse
// 2. every run of 4, 5, 6 and 8 words from every place, without marks: the same test
// 3. the first verse of a sura without the basmala that Tanzil's file writes before it: the same test, also typed without hamzas
// 4. the runs of 2. typed without hamzas (أ إ آ -> ا, ى -> ي, ة -> ه, ئ ؤ -> ي و): back as a verbatim piece of the Quran
import { readFileSync } from 'node:fs';
import { Quran, key } from './quran.js';

const text = readFileSync(process.argv[2], 'utf8'), q = new Quran(text);
const strip = (s) => s.normalize('NFC').replace(/[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed\u0640]/g, '');
const spans = (m) => { const S = new Map(); for (let p = 0; p + m <= q.W.length; p++) { const b = q.W.slice(p, p + m).map(strip).join(' '), w = q.W.slice(p, p + m).join(' '); if (!S.has(b)) S.set(b, new Set()); S.get(b).add(w); } return S; };
function check(want, input, S) {                                  // 'exact' | 'elsewhere' | 'wrong'
  const got = q.apply(input).text;
  if (got === want) return 'exact';
  return (S.get(strip(got)) || new Set()).has(got) ? 'elsewhere' : 'wrong';
}
let fails = 0;
const verses = text.split('\n').filter((l) => l.trim() && !l.startsWith('#')).map((l) => l.split('|')[2].normalize('NFC').trim().split(/\s+/).join(' '));
{
  const n = { exact: 0, elsewhere: 0, wrong: 0 }, odd = [], S = new Map();
  for (const v of verses) { const b = strip(v); if (!S.has(b)) S.set(b, new Set()); S.get(b).add(v); }
  for (const v of verses) { const r = check(v, strip(v), S); n[r]++; if (r !== 'exact' && odd.length < 6) odd.push(r + ': ' + v.slice(0, 100)); }
  console.log(`${verses.length} verses: ${n.exact} exactly, ${n.elsewhere} as the same letters stand in another verse, ${n.wrong} wrong`); odd.forEach((x) => console.log('   ', x)); fails += n.wrong;
}
const fold = (s) => [...strip(s)].map((c) => ({ 'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا', 'ى': 'ي', 'ئ': 'ي', 'ؤ': 'و', 'ة': 'ه' }[c] || c)).join('');
{
  const n = { exact: 0, elsewhere: 0, wrong: 0 }, S = new Map(), basmala = strip(verses[0]) + ' ';
  const first = verses.filter((v) => strip(v).startsWith(basmala)).map((v) => v.split(' ').slice(4).join(' '));
  for (const v of [...first, ...verses]) { const b = strip(v); if (!S.has(b)) S.set(b, new Set()); S.get(b).add(v); }
  let short = 0, nohamzaBad = 0; const bad = [];
  for (const v of first) {
    const r = check(v, strip(v), S); n[r]++; if (v.split(' ').length < 4) short++;
    if (r === 'wrong') bad.push(v);
    if (q.apply(fold(v)).text !== v) { nohamzaBad++; bad.push('no hamzas: ' + v); }
  }
  console.log(`${first.length} first verses without their basmala, ${short} of them shorter than four words: ${n.exact} exactly, ${n.elsewhere} as the same letters stand in another verse, ${n.wrong} wrong; typed without hamzas: ${nohamzaBad} not exactly`);
  bad.forEach((x) => console.log('   ', x)); fails += n.wrong + nohamzaBad + (first.length === 112 ? 0 : 1);
}
for (const m of [4, 5, 6, 8]) {
  const S = spans(m), F = new Map();
  for (let p = 0; p + m <= q.W.length; p++) { const k = q.K.slice(p, p + m).join(' '); if (!F.has(k)) F.set(k, new Set()); F.get(k).add(q.W.slice(p, p + m).join(' ')); }
  const n = { exact: 0, elsewhere: 0, wrong: 0 }; let nohamza = 0, nohamzaBad = 0; const bad = [];
  for (let i = 0; i + m <= q.W.length; i++) {
    const want = q.W.slice(i, i + m).join(' '), r = check(want, strip(want), S); n[r]++;
    if (r === 'wrong' && bad.length < 4) bad.push(want);
    if (i % 7 === 0) { nohamza++; const got = q.apply(fold(want)).text; if (!(F.get(q.K.slice(i, i + m).join(' ')) || new Set()).has(got)) { nohamzaBad++; if (bad.length < 8) bad.push('no hamzas: ' + want + ' -> ' + got); } }
  }
  console.log(`${m} words in a row from ${n.exact + n.elsewhere + n.wrong} places: ${n.exact} exactly, ${n.elsewhere} as the same letters stand elsewhere, ${n.wrong} wrong; typed without hamzas: ${nohamza} tried, ${nohamzaBad} not a verbatim piece`);
  bad.forEach((x) => console.log('   ', x)); fails += n.wrong + nohamzaBad;
}
console.log(fails ? `FAILED: ${fails}` : 'PASSED: nothing wrong');
process.exitCode = fails ? 1 : 0;

// سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
// Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
