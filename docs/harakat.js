// بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
// In the name of Allah, the Most Gracious, the Most Merciful.
//
// الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
// Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

// Harakat: the short-vowel marks for plain Arabic text, in a web page or in Node. One file, no dependencies.
//
//   import { Harakat } from './harakat.js'
//   const h = Harakat.from(bytesOfTheModel)          // ArrayBuffer or Uint8Array of harakat.bin or harakat-mini.bin
//   h.mark('ذهب الولد إلى المدرسة')                  // -> 'ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ'
//
// The network reads letters and gives each one of 15 mark classes; a few rules after it mend the places where words meet.
// The model file: b'HRKT', header length (4 bytes, little endian), a JSON header, then the arrays in header order. How an
// array is stored: f16, a 16-bit number per value. i8, a 16-bit scale per row, then a byte per value. q4, a 16-bit scale per
// row, then two values of 15 levels to a byte; q4g, the same with ng scales per row, each for an equal part of it. q7g, ng
// scales per row, then 14 values of seven levels in 5 bytes. ref, nothing: it is the array of another layer once more.

import { Quran } from './quran.js';

const LET = 'ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىيپچژڤگ';
const SYM = ['<pad>', ' ', '.', '،', '؛', ':', '؟', '!', '"', '(', ')', '-', '/', '0', 'a', '?', ...LET];
const ID = new Map(SYM.map((c, i) => [c, i]));
const LETS = new Set(LET);
const MAP = { 'ٱ': 'ا', 'ک': 'ك', 'ی': 'ي', 'ے': 'ي', 'ہ': 'ه', 'ۀ': 'ه', 'ۃ': 'ة', ',': '،', ';': '؛', '«': '"', '»': '"', '“': '"', '”': '"', "'": '"', '[': '(', ']': ')', '{': '(', '}': ')', '﴿': '(', '﴾': ')', '–': '-', '—': '-', '…': '.', '\u200f': '', '\u200e': '', '\u0640': '', '\u200c': '', '\u200d': '', '\ufeff': '' };
const map = (c) => (c in MAP ? MAP[c] : c);
const SUK = '\u0652', SHA = '\u0651', FAT = '\u064e', DAM = '\u064f', KAS = '\u0650';
const MARK = ['', SUK, FAT, DAM, KAS, '\u064b', '\u064c', '\u064d'];
MARK.push(SHA, ...MARK.slice(2).map((m) => SHA + m));
const MN = /\p{Mn}/u, DIGIT = /\p{Nd}/u, ALPHA = /\p{L}/u, SPACE = /\s/;
const AMARKS = /(?=\p{Mn})[\u0600-\u06ff\u0870-\u08ff]/gu;     // the marks of the Arabic blocks; other scripts keep theirs

function f16(h) {
  const e = (h >> 10) & 31, f = h & 1023;
  const v = e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15);
  return h & 0x8000 ? -v : v;
}

function unpack(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (String.fromCharCode(b[0], b[1], b[2], b[3]) !== 'HRKT') throw new Error('not a Harakat model file');
  const n = dv.getUint32(4, true), H = JSON.parse(new TextDecoder().decode(b.subarray(8, 8 + n)));
  let p = 8 + n; const W = {};
  for (const t of H.t) {
    if (t.k === 'ref') { if (!(t.of in W)) throw new Error(`missing ref ${t.of}`); W[t.n] = W[t.of]; continue; }
    const size = t.shape.reduce((a, c) => a * c, 1), rows = t.shape[0], per = size / rows, out = new Float32Array(size);
    if (t.k === 'f16') { for (let i = 0; i < size; i++, p += 2) out[i] = f16(dv.getUint16(p, true)); W[t.n] = out; continue; }
    const ng = t.ng || 1, gsz = per / ng, ns = rows * ng, s = new Float32Array(ns);
    for (let r = 0; r < ns; r++, p += 2) s[r] = f16(dv.getUint16(p, true));
    if (t.k === 'q7g') {
      const blocks = ((size + 13) / 14) | 0;
      let i = 0;
      for (let blk = 0; blk < blocks; blk++, p += 5) {
        let u0 = b[p] | (b[p + 1] << 8) | ((b[p + 2] & 15) << 16);
        let u1 = (b[p + 2] >> 4) | (b[p + 3] << 4) | (b[p + 4] << 12);
        for (let k = 0; k < 7 && i < size; k++, i++) { const q = u0 % 7; u0 = (u0 / 7) | 0; out[i] = (q - 3) * s[(i / gsz) | 0]; }
        for (let k = 0; k < 7 && i < size; k++, i++) { const q = u1 % 7; u1 = (u1 / 7) | 0; out[i] = (q - 3) * s[(i / gsz) | 0]; }
      }
    } else if (t.k === 'q4' || t.k === 'q4g') {
      const h = t.levels >> 1;
      for (let i = 0; i < size; i++) { const x = b[p + (i >> 1)]; out[i] = ((i & 1 ? x >> 4 : x & 15) - h) * s[(i / gsz) | 0]; }
      p += (size + 1) >> 1;
    } else {
      for (let i = 0; i < size; i++) out[i] = ((b[p + i] << 24) >> 24) * s[(i / per) | 0];
      p += size;
    }
    W[t.n] = out;
  }
  if (p !== b.length) throw new Error('model file has the wrong length');
  return { cfg: H.cfg, W };
}

// ---- the network ------------------------------------------------------------------------------------------------------

function rms(x, n, d, w, out) {
  for (let t = 0, o = 0; t < n; t++, o += d) {
    let s = 0;
    for (let i = 0; i < d; i++) s += x[o + i] * x[o + i];
    const r = 1 / Math.sqrt(s / d + 1e-6);
    for (let i = 0; i < d; i++) out[o + i] = x[o + i] * r * w[i];
  }
}

function linear(x, n, din, W, dout, out, add) {               // out[t] (+)= W x[t], W stored [dout][din]
  let t = 0;
  for (; t + 3 < n; t += 4) {                                   // four letters at a time: every weight is read once for four
    const x0 = t * din, x1 = x0 + din, x2 = x1 + din, x3 = x2 + din, o0 = t * dout, o1 = o0 + dout, o2 = o1 + dout, o3 = o2 + dout;
    for (let j = 0; j < dout; j++) {
      const wo = j * din; let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (let i = 0; i < din; i++) { const w = W[wo + i]; a0 += x[x0 + i] * w; a1 += x[x1 + i] * w; a2 += x[x2 + i] * w; a3 += x[x3 + i] * w; }
      if (add) { out[o0 + j] += a0; out[o1 + j] += a1; out[o2 + j] += a2; out[o3 + j] += a3; } else { out[o0 + j] = a0; out[o1 + j] = a1; out[o2 + j] = a2; out[o3 + j] = a3; }
    }
  }
  for (; t < n; t++) {
    const xo = t * din, oo = t * dout;
    for (let j = 0; j < dout; j++) {
      const wo = j * din; let s = 0;
      for (let i = 0; i < din; i++) s += x[xo + i] * W[wo + i];
      if (add) out[oo + j] += s; else out[oo + j] = s;
    }
  }
}

class Net {
  constructor({ cfg, W }) {
    if (cfg.kind && cfg.kind !== 'flat') throw new Error(`this engine reads the small model, not kind=${cfg.kind}`);
    Object.assign(this, { W, d: cfg.d, H: cfg.heads, ff: cfg.ff, k: cfg.k, layers: cfg.layers, loops: cfg.loops || 1 });
    const dh = this.d / this.H; this.freq = Float64Array.from({ length: dh / 2 }, (_, e) => 1 / 10000 ** ((2 * e) / dh));
  }

  // ids (letters, then one empty sign) -> class probabilities, n x 15
  probs(X) {
    const { W, d, H, ff, k } = this, n = X.length, dh = d / H, half = dh / 2, kh = k >> 1;
    const h = new Float32Array(n * d), a = new Float32Array(n * d), qkv = new Float32Array(n * 3 * d), att = new Float32Array(n * d);
    const Q = new Float32Array(n * d), K = new Float32Array(n * d), V = new Float32Array(n * d), up = new Float32Array(n * 2 * ff), z = new Float32Array(n * ff);
    const sc = new Float64Array(n), cos = new Float64Array(n * half), sin = new Float64Array(n * half);
    for (let t = 0; t < n; t++) for (let e = 0; e < half; e++) { const ang = t * this.freq[e]; cos[t * half + e] = Math.cos(ang); sin[t * half + e] = Math.sin(ang); }
    const xw = W['x.weight'], g0 = W['g.weight'];                 // no typed marks: hint 0 on every letter
    for (let t = 0; t < n; t++) for (let i = 0; i < d; i++) h[t * d + i] = xw[X[t] * d + i] + g0[i];
    for (let loop = 0; loop < this.loops; loop++) for (let l = 0; l < this.layers; l++) {
      const P = (s) => W[`b.${l}.${s}`];
      rms(h, n, d, P('n0.weight'), a); const cw = P('conv.weight');                         // letters next to letters
      for (let t = 0; t < n; t++) for (let c = 0; c < d; c++) {
        let s = 0;
        for (let j = 0; j < k; j++) { const u = t + j - kh; if (u >= 0 && u < n) s += cw[c * k + j] * a[u * d + c]; }
        h[t * d + c] += s;
      }
      rms(h, n, d, P('n1.weight'), a); linear(a, n, d, P('qkv.weight'), 3 * d, qkv);        // attention over the whole window
      const nq = P('nq.weight'), nk = P('nk.weight');
      for (let t = 0; t < n; t++) for (let hh = 0; hh < H; hh++) {
        const qo = t * 3 * d + hh * dh, ko = qo + d, vo = qo + 2 * d, dst = (hh * n + t) * dh; let sq = 0, sk = 0;
        for (let e = 0; e < dh; e++) { sq += qkv[qo + e] ** 2; sk += qkv[ko + e] ** 2; }
        const rq = 1 / Math.sqrt(sq / dh + 1e-6), rk = 1 / Math.sqrt(sk / dh + 1e-6);
        for (let e = 0; e < half; e++) {
          const c = cos[t * half + e], s = sin[t * half + e];
          const q1 = qkv[qo + e] * rq * nq[e], q2 = qkv[qo + e + half] * rq * nq[e + half], k1 = qkv[ko + e] * rk * nk[e], k2 = qkv[ko + e + half] * rk * nk[e + half];
          Q[dst + e] = q1 * c - q2 * s; Q[dst + e + half] = q2 * c + q1 * s; K[dst + e] = k1 * c - k2 * s; K[dst + e + half] = k2 * c + k1 * s;
        }
        for (let e = 0; e < dh; e++) V[dst + e] = qkv[vo + e];
      }
      const scale = 1 / Math.sqrt(dh);
      for (let hh = 0; hh < H; hh++) for (let t = 0; t < n; t++) {
        const qo = (hh * n + t) * dh; let mx = -Infinity;
        for (let u = 0; u < n; u++) {
          if (X[u] === 0) { sc[u] = -Infinity; continue; }                              // the empty sign is never looked at
          const ko = (hh * n + u) * dh; let s = 0;
          for (let e = 0; e < dh; e++) s += Q[qo + e] * K[ko + e];
          sc[u] = s * scale; if (sc[u] > mx) mx = sc[u];
        }
        let sum = 0;
        for (let u = 0; u < n; u++) { sc[u] = sc[u] === -Infinity ? 0 : Math.exp(sc[u] - mx); sum += sc[u]; }
        const oo = t * d + hh * dh;
        for (let e = 0; e < dh; e++) att[oo + e] = 0;
        for (let u = 0; u < n; u++) { if (!sc[u]) continue; const p = sc[u] / sum, vo = (hh * n + u) * dh; for (let e = 0; e < dh; e++) att[oo + e] += p * V[vo + e]; }
      }
      linear(att, n, d, P('out.weight'), d, h, true);
      rms(h, n, d, P('n2.weight'), a); linear(a, n, d, P('up.weight'), 2 * ff, up);           // the gated feed-forward part
      for (let t = 0; t < n; t++) for (let e = 0; e < ff; e++) { const x = up[t * 2 * ff + e], y = up[t * 2 * ff + ff + e]; z[t * ff + e] = (x / (1 + Math.exp(-x))) * y; }
      linear(z, n, ff, P('down.weight'), d, h, true);
    }
    rms(h, n, d, W['n.weight'], a);
    const C = 15, y = new Float32Array(n * C); linear(a, n, d, W['y.weight'], C, y); const yb = W['y.bias'];
    for (let t = 0; t < n; t++) {
      let mx = -Infinity;
      for (let j = 0; j < C; j++) { y[t * C + j] += yb[j]; mx = Math.max(mx, y[t * C + j]); }
      let s = 0;
      for (let j = 0; j < C; j++) { y[t * C + j] = Math.exp(y[t * C + j] - mx); s += y[t * C + j]; }
      for (let j = 0; j < C; j++) y[t * C + j] /= s;
    }
    return y;
  }
}

// ---- text in, text out (code/mark.py: letters, windows, write) -----------------------------------------------------------

function letters(text) {
  const X = [], at = [];
  for (let i = 0; i < text.length; i++) {
    const c = text[i], m = map(c);
    if (!m || MN.test(c)) continue;
    if (LETS.has(m)) { X.push(ID.get(m)); at.push(i); }
    else if (SPACE.test(m)) { if (X.length && X[X.length - 1] !== 1) { X.push(1); at.push(-1); } }
    else { X.push(DIGIT.test(m) ? ID.get('0') : ID.get(m) || (ALPHA.test(m) ? ID.get('a') : ID.get('?'))); at.push(-1); }
  }
  return { X, at };
}

function windows(n, most = 400, over = 80) {
  if (n <= most) return [[0, n, 0, n]];
  const out = [];
  for (let a = 0; ; a = Math.min(n, a + most) - over) {
    const b = Math.min(n, a + most), ka = a === 0 ? 0 : a + over / 2, kb = b === n ? n : b - over / 2;
    out.push([a, b, ka, kb]);
    if (b === n) return out;
  }
}

function write(text, at, codes) {
  const cls = new Map(), I = [];
  at.forEach((i, j) => { if (i >= 0) { cls.set(i, codes[j]); I.push(i); } });
  const nxt = new Map(), prev = new Map();
  for (let j = 0; j + 1 < I.length; j++) { nxt.set(I[j], I[j + 1]); prev.set(I[j + 1], I[j]); }
  let out = '';
  for (let i = 0; i < text.length; i++) {
    const c = text[i]; out += c;
    if (!cls.has(i)) continue;
    const k = cls.get(i);
    if (k) { out += MARK[k]; continue; }
    const m = map(c); let q = prev.has(i) ? prev.get(i) : null, r = nxt.has(i) ? nxt.get(i) : null;
    if (q !== null) for (let z = q; z < i; z++) if (!LETS.has(map(text[z]))) { q = null; break; }
    if (r !== null && r !== i + 1) r = null;
    if ('اىآ'.includes(m) || (q === null && m === 'ا')) continue;
    if (q !== null && ((m === 'و' && [3, 10].includes(cls.get(q))) || (m === 'ي' && [4, 11].includes(cls.get(q))))) continue;
    if (m === 'ل' && r !== null && (cls.get(r) || 0) >= 8 && q !== null && 'ال'.includes(map(text[q]))) continue;
    out += SUK;
  }
  return out;
}

// ---- the rules after the network: where words meet ----------------------------------------------------------------

const VOW = new Set(['\u064e', '\u064f', '\u0650', '\u064b', '\u064c', '\u064d']);
const NOUNS = new Set(['ابن', 'ابنة', 'ابنه', 'ابنها', 'ابني', 'ابنك', 'ابنتي', 'ابنته', 'ابنتها', 'ابنان', 'ابنين', 'ابنتان', 'ابنتين',
  'اسم', 'اسمه', 'اسمها', 'اسمي', 'اسمك', 'اسمان', 'اسمين', 'اثنان', 'اثنين', 'اثنتان', 'اثنتين', 'اثنا', 'اثني', 'اثنتا', 'اثنتي',
  'امرأة', 'امرأته', 'امرؤ', 'امرئ', 'امرأ']);
const NISBA = new Set(['حالي', 'مالي', 'ذاتي', 'عامي', 'ماسي', 'عاجي']);
const isMark = (c) => (c >= '\u064b' && c <= '\u0652') || c === '\u0670';
const isLet = (c) => (c >= '\u0621' && c <= '\u064a') || c === '\u0671';
const vowels = (m) => [...m].some((c) => VOW.has(c));
const vowelsBut = (m, keep) => [...m].some((c) => VOW.has(c) && c !== keep);
const lettersOf = (B, from = 0) => B.slice(from).map(([c]) => c).join('');

function split(tok) {
  let i = 0;
  while (i < tok.length && !isLet(tok[i])) i++;
  const B = []; let j = i;
  while (j < tok.length && (isLet(tok[j]) || (isMark(tok[j]) && B.length))) { if (isLet(tok[j])) B.push([tok[j], '']); else B[B.length - 1][1] += tok[j]; j++; }
  return [tok.slice(0, i), B, tok.slice(j)];
}

function wasl(B, k) {
  const L = lettersOf(B, k), M = B.slice(k).map(([, m]) => m);
  if (L.length < 3 || L[0] !== 'ا' || vowelsBut(M[0], KAS)) return false;
  if (NOUNS.has(L)) return true;
  if (!M[1].includes(SUK) && !M[1].includes(SHA)) return false;
  if (L.length >= 6 && L.startsWith('است')) return true;
  if (L.length >= 6 && L[4] === 'ا' && M[1].includes(SUK) && (L[2] === 'ت' || (L[2] === 'ط' && 'صضظ'.includes(L[1])) || (L[2] === 'د' && L[1] === 'ز'))) return true;
  if (L.length >= 6 && L[1] === 'ن' && L[4] === 'ا' && M[1].includes(SUK)) return true;
  return L.length >= 5 && L[3] === 'ا' && M[1].includes(SHA) && 'تطد'.includes(L[1]);
}

function articleLam(B) {
  const L = lettersOf(B);
  for (const pre of ['', 'و', 'ف', 'ب', 'ك', 'وب', 'فب', 'وك']) if (L.startsWith(pre + 'ال') && L.length >= pre.length + 4) return pre.length + 1;
  for (const pre of ['ل', 'ول', 'فل']) if (L.startsWith(pre + 'ل') && L.length >= pre.length + 3 && !L.startsWith(pre + 'له')) return pre.length;
  return null;
}

function inside(B) {                                            // rule 2
  const k = articleLam(B);
  if (k === null || !wasl(B, k + 1) || vowelsBut(B[k][1], KAS)) return false;
  const old = B[k][1] + '|' + B[k + 1][1];
  B[k][1] = KAS; B[k + 1][1] = B[k + 1][1].split(KAS).join('');
  return B[k][1] + '|' + B[k + 1][1] !== old;
}

function article(B) {
  if (B.length < 4 || !'اٱ'.includes(B[0][0]) || vowels(B[0][1]) || B[1][0] !== 'ل') return false;
  const lam = new Set(B[1][1]); lam.delete(SUK);
  return !vowels(B[1][1]) || (lam.size === 1 && lam.has(KAS) && wasl(B, 2));
}

function joining(B) {
  if (!B.length || !'اٱ'.includes(B[0][0]) || vowels(B[0][1])) return false;
  return article(B) || NOUNS.has(lettersOf(B));
}

function helping(A, B) {                                        // rule 1
  if (A.length < 2 || A[A.length - 1][1] !== SUK || 'اىة'.includes(A[A.length - 1][0])) return null;
  const c = A[A.length - 1][0], p = A[A.length - 2];
  if ((c === 'ي' && p[1].includes(KAS)) || (c === 'و' && p[1].includes(DAM))) return null;
  if (lettersOf(A) === 'من') return article(B) ? FAT : KAS;
  if (c === 'م' && 'هكت'.includes(p[0]) && (p[1].includes(DAM) || (p[1].includes(KAS) && p[0] === 'ه'))) return DAM;
  return KAS;
}

function agree(A, B) {                                          // rule 3
  const L = lettersOf(B);
  if (L.length !== 6 || !L.startsWith('ال') || L[3] !== 'ا' || L[5] !== 'ي' || B[5][1] || (B[4][1] !== '' && B[4][1] !== KAS)) return false;
  const Wd = A ? lettersOf(A) : '', v = A ? A[A.length - 1][1] : '';
  const def = ['ال', 'وال', 'فال', 'بال', 'كال', 'لل'].some((x) => Wd.startsWith(x)) && Wd.length > 3;
  const kase = def ? [FAT, DAM, KAS].find((x) => v.includes(x)) || null : null;
  if (NISBA.has(L.slice(2))) { B[4][1] = KAS; B[5][1] = SHA + (kase || KAS); return true; }
  if (kase === FAT) { B[4][1] = KAS; B[5][1] = FAT; return true; }
  return false;
}

function fixed(B) {                                             // rule 4
  const L = lettersOf(B), k = L.length - 3;
  if (['امس', 'أمس'].includes(L.slice(k)) && (k === 0 || (k === 1 && 'وف'.includes(L[0]))) && !vowels(B[k + 1][1]) && !B[k + 2][1].includes(SHA) && B[k + 2][1] !== KAS) { B[k + 2][1] = KAS; return true; }
  return false;
}

function joins(line) {
  const T = line.normalize('NFC').split(' ').map(split);
  for (const [, B] of T) if (B.length) { inside(B); fixed(B); }
  for (let i = 0; i + 1 < T.length; i++) {
    const [, A, ra] = T[i], [lb, B] = T[i + 1];
    if (B.length) agree(A.length && !ra && !lb ? A : null, B);
    if (!A.length || ra || lb || !joining(B)) continue;
    const v = helping(A, B);
    if (v) A[A.length - 1][1] = v;
  }
  return T.map(([lead, B, rest]) => lead + B.map(([c, m]) => c + m).join('') + rest).join(' ');
}

// ---- marks Arabic never writes ---------------------------------------------------------------------------------------------
// A word of two letters or more never starts on a silent, doubled or tanwin letter (وْفِي is وَفِي), and tanwin stands only on a
// word's last letter, on the one before a final alif or alif maqsura (كِتَابًا، هُدًى), or before the silent waw of عمرو. For a
// letter where the network's choice breaks one of these, the network's most likely class that breaks neither is written.
// The alif and alif madda that begin a word are left as they are: write() gives them no mark. So is بن, ibn written without
// its alif between two names (مُحَمَّدُ بْنُ عَبْدِ اللَّهِ ﷺ): it does start on a silent letter, and answer keys write it so.
const FIRST = SYM.length - LET.length, ALIF = ID.get('ا'), MADDA = ID.get('آ'), MAQSURA = ID.get('ى'), WAW = ID.get('و');
const AIN = ID.get('ع'), MIM = ID.get('م'), BA = ID.get('ب'), NUN = ID.get('ن');
const isL = (X, t) => t >= 0 && t < X.length && X[t] >= FIRST;
const ibn = (X, t) => X[t] === BA && X[t + 1] === NUN && !isL(X, t + 2);

function allowed(X, t) {
  if (!isL(X, t)) return null;
  const last = !isL(X, t + 1), start = !isL(X, t - 1) && !last && X[t] !== ALIF && X[t] !== MADDA && !ibn(X, t);
  const end = last || (!isL(X, t + 2) && (X[t + 1] === ALIF || X[t + 1] === MAQSURA || (X[t + 1] === WAW && X[t - 1] === MIM && X[t - 2] === AIN)));
  if (!start && end) return null;
  return (j) => !(start && (j === 0 || j >= 5)) && !(!end && ((j >= 5 && j <= 7) || j >= 12));
}

// ---- the whole thing --------------------------------------------------------------------------------------------------------

export class Harakat {
  constructor(model) { this.net = model.net || new Net(model); this.cfg = model.cfg; this.quran = null; }

  // the verified Quran text (Tanzil's file, verbatim): every quotation of four or more words is then written with its marks
  useQuran(tanzilText) { this.quran = new Quran(tanzilText); return this; }
  static from(bytes) { return new Harakat(unpack(bytes)); }
  // use another network with the same probs(X) contract, such as the WebAssembly one (wasm/harakat-wasm.js)
  static fromNet(net) { return new Harakat({ cfg: net.cfg, net }); }
  static async load(url) { const r = await fetch(url); if (!r.ok) throw new Error(`could not load ${url}`); return Harakat.from(await r.arrayBuffer()); }

  // the 15 class probabilities of every letter position of a text without marks
  probs(text) {
    const { X, at } = letters(text), P = new Float32Array(X.length * 15);
    for (const [a, b, ka, kb] of windows(X.length)) {
      const s = a === 0 ? 1 : 0;                                  // a line's start: one empty sign before it, as between pieces in training
      const y = this.net.probs([...(s ? [0] : []), ...X.slice(a, b), 0]);
      P.set(y.subarray((ka - a + s) * 15, (kb - a + s) * 15), ka * 15);
    }
    return { X, at, P };
  }

  // marks for a text; Arabic marks already in it are dropped first. rules: false gives the network alone.
  // guard: false lets the network write marks Arabic never writes (see allowed()).
  // details: true gives { text, quran: [{ from, words, at, places }] }, where each quotation stands (word number, sura:verse)
  mark(text, { rules = true, guard = true, details = false } = {}) {
    const plain = text.normalize('NFC').replace(AMARKS, ''), { X, at, P } = this.probs(plain);
    if (!X.length) return details ? { text: plain, quran: [] } : plain;
    const codes = new Array(X.length), p = (t, j) => (j ? P[t * 15 + j] : P[t * 15] + P[t * 15 + 1]);
    for (let t = 0; t < X.length; t++) {                         // nothing and sukun are one class here; write() decides the sukun
      const ok = guard ? allowed(X, t) : null;
      let best = -1, bv = -1;
      for (let j = 0; j < 15; j++) if (j !== 1 && (!ok || ok(j)) && p(t, j) > bv) { bv = p(t, j); best = j; }
      codes[t] = best;
    }
    let out = write(plain, at, codes), quran = [];
    if (rules) out = joins(out);
    if (this.quran) ({ text: out, found: quran } = this.quran.apply(out));
    return details ? { text: out, quran } : out;
  }
}

export { unpack, letters, windows, write, joins, Quran };

// سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
// Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
