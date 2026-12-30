// بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
// In the name of Allah, the Most Gracious, the Most Merciful.
//
// الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
// Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

// The Quran is never guessed. Four or more words in a row that stand in the Quran in the same order are a quotation, and they
// are written with the marks of the verified text exactly as they stand there; the network has no part in them. A whole short
// verse on its own is recognised too. Port of code/quran.py.
//
// Text: Tanzil Project (tanzil.net), Quran Text Simple 1.1, Creative Commons Attribution 3.0. The file is used verbatim, its
// notice included, and never changed.

const MARKS = /[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed\u0640\u200c-\u200f\ufeff]/;
const MARKS_G = new RegExp(MARKS.source, 'g');
const FOLD = { 'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا', 'ى': 'ي', 'ئ': 'ي', 'ؤ': 'و', 'ة': 'ه', 'ی': 'ي', 'ک': 'ك' };
const LEAD = /^[^\u0621-\u064a\u0671-\u06d3]+/, TRAIL = /[^\u0621-\u064a\u0671-\u06d3\u064b-\u0652\u0670]+$/;
export const LEAST = 4;                                          // so many words in a row make a quotation
const BASMALA = 'بسم الله الرحمن الرحيم';

const bare = (w) => w.replace(MARKS_G, '');
export const key = (w) => [...bare(w)].map((c) => FOLD[c] || c).join('');

// letters and their marks: [[letter, marks], ...]
function parts(w) {
  const L = [];
  for (const c of w) { if (MARKS.test(c) && L.length) L[L.length - 1][1] += c; else L.push([c, '']); }
  return L;
}

// how many letters of two writings carry the same marks (the network's reading against one place of the Quran)
function agree(a, b) {
  const A = parts(a), B = parts(b); let n = 0;
  for (let j = 0; j < Math.min(A.length, B.length); j++) n += A[j][1] === B[j][1];
  return n;
}

export class Quran {
  // text: Tanzil's file as it comes, lines "sura|verse|text", its notice in lines that begin with #
  constructor(text, least = LEAST) {
    this.least = least; this.W = []; this.K = []; this.R = []; this.V = [];       // marked words, their keys, sura:verse of each, first word of each verse
    for (const line of text.split('\n')) {
      if (!line.trim() || line.startsWith('#')) continue;
      const [sura, verse, words] = line.split('|');
      this.V.push(this.W.length);
      for (const w of words.normalize('NFC').trim().split(/\s+/)) { const k = key(w); if (k) { this.W.push(w); this.K.push(k); this.R.push(`${sura}:${verse}`); } }
    }
    this.starts = new Set(this.V); this.ends = new Set([...this.V.slice(1).map((v) => v - 1), this.W.length - 1]);
    this.at = new Map(); this.verse = new Map();
    const put = (m, g, i) => { const a = m.get(g); if (a) a.push(i); else m.set(g, [i]); };
    for (let i = 0; i + least <= this.K.length; i++) put(this.at, this.K.slice(i, i + least).join(' '), i);
    this.V.forEach((v, j) => {                                          // Tanzil's file writes the basmala before the first verse of a sura; people quote that verse without it
      const b = j + 1 < this.V.length ? this.V[j + 1] : this.W.length, a = b - v > 4 && this.K.slice(v, v + 4).join(' ') === BASMALA ? v + 4 : v;
      if (b - a < least) put(this.verse, this.K.slice(a, b).join(' '), a);
    });
  }

  // keys of the words of a text ('' for no word) -> [[first word, number of words, places in the Quran]], longest runs first come, never overlapping
  find(K) {
    const out = [], n = K.length;
    if (n > 0 && n < this.least && this.verse.has(K.join(' '))) return [[0, n, this.verse.get(K.join(' '))]];
    for (let i = 0; i <= n - this.least;) {
      let P = this.at.get(K.slice(i, i + this.least).join(' '));
      if (!P) { i++; continue; }
      let m = this.least;
      for (; i + m < n; m++) { const Q = P.filter((p) => p + m < this.K.length && this.K[p + m] === K[i + m]); if (!Q.length) break; P = Q; }
      out.push([i, m, P]); i += m;
    }
    return out;
  }

  // a marked text (or plain) -> the same text with every quotation written exactly as one place of the Quran writes it, and where.
  // Places whose letters are the writer's own letters come first (أَنَّ and إِنَّ fold to the same key but are not the same word);
  // if the writer's letters differ from every place (no hamzas typed, say), the Quran's own letters are written. Where the same
  // letters stand in several places with other marks, the place the network's reading of the sentence agrees with most is taken,
  // always one place for the whole quotation, so every quotation is a verbatim piece of the verified text; on a tie, a place where
  // the quotation begins and ends a verse, then one whose first letter carries no shadda (that shadda belongs to the word before).
  apply(text) {
    const tok = text.split(/(\s+)/), at = [], words = [], mine = [];
    for (let j = 0; j < tok.length; j += 2) {
      const t = tok[j], a = (t.match(LEAD) || [''])[0], z = t.length > a.length ? (t.slice(a.length).match(TRAIL) || [''])[0] : '';
      at.push([j, a, z]); mine.push(t.slice(a.length, t.length - z.length)); words.push(bare(mine[mine.length - 1]));
    }
    const found = [];
    for (const [i, m, P] of this.find(words.map(key))) {
      const exact = P.filter((p) => { for (let k = 0; k < m; k++) if (bare(this.W[p + k]) !== words[i + k]) return false; return true; });
      let best = -1, place = null; const seen = new Set();
      for (const p of exact.length ? exact : P) {
        const span = this.W.slice(p, p + m).join(' ');
        if (seen.has(span)) continue;
        seen.add(span);
        let s = 0;                                                      // the network's reading first, then a place where the quotation is a whole verse
        for (let k = 0; k < m; k++) s += 8 * agree(this.W[p + k], mine[i + k]);
        s += (this.starts.has(p) ? 4 : 0) + (this.ends.has(p + m - 1) ? 2 : 0) + (parts(this.W[p])[0][1].includes('\u0651') ? 0 : 1);
        if (s > best) { best = s; place = p; }
      }
      for (let k = 0; k < m; k++) { const [j, a, z] = at[i + k]; tok[j] = a + this.W[place + k] + z; }
      const r0 = this.R[place], r1 = this.R[place + m - 1];
      found.push({ from: i, words: m, at: r0 === r1 ? r0 : `${r0}-${r1.split(':')[0] === r0.split(':')[0] ? r1.split(':')[1] : r1}`, writings: seen.size, own: exact.length > 0 });
    }
    return { text: tok.join(''), found };
  }
}

// سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
// Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
