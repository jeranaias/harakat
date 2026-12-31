// بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
// In the name of Allah, the Most Gracious, the Most Merciful.
//
// الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
// Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

// Marks Arabic text in Node, one line at a time; one marked line comes out for every line that goes in.
//   node engine/mark.mjs [options] [file]          without a file it reads standard input
// options
//   --no-rules     the network alone, without the rules where words meet
//   --no-guard     let the network write marks Arabic never writes (see allowed() in harakat.js)
//   --no-quran     no Quran lookup; quotations are marked by the network like any other text
//   --quotes       list every Quran quotation found on standard error: line, words, sura:verse
//   --mini         Harakat Mini (harakat-mini.bin) instead of Harakat (harakat.bin)
//   --model=FILE   any other model file
// Marks already in the text are taken off first. The scores in RESULTS.md were made with --no-quran (rules and guard on).
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Harakat } from './harakat.js';

const args = process.argv.slice(2), has = (f) => args.includes(f);
const value = (k, d) => { const a = args.find((x) => x.startsWith(`--${k}=`)); return a ? a.slice(k.length + 3) : d; };
const beside = (f) => fileURLToPath(new URL(f, import.meta.url));
const [file] = args.filter((a) => !a.startsWith('--'));

const h = Harakat.from(readFileSync(value('model', beside(has('--mini') ? './harakat-mini.bin' : './harakat.bin'))));
if (!has('--no-quran')) h.useQuran(readFileSync(beside('./quran-simple.txt'), 'utf8'));
const lines = readFileSync(file ?? 0, 'utf8').split('\n');
if (lines[lines.length - 1] === '') lines.pop();

const out = lines.map((line, k) => {
  const r = h.mark(line.replace(/\r$/, ''), { rules: !has('--no-rules'), guard: !has('--no-guard'), details: true });
  if (has('--quotes')) for (const q of r.quran) process.stderr.write(`line ${k + 1}: words ${q.from + 1}-${q.from + q.words}, ${q.at}\n`);
  return r.text;
});
process.stdout.write(out.join('\n') + '\n');

// سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
// Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
