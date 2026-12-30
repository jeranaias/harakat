// بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
// In the name of Allah, the Most Gracious, the Most Merciful.
//
// الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
// Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

// Is every marked example on our pages what the models write? The README and the code on the demo page: both models. The
// animation at the top of the README: Harakat mini, whose name it bears.
//   node bench/check_examples.mjs
import { readFileSync } from 'node:fs';
import { Harakat } from '../engine/harakat.js';

const file = (f, how) => readFileSync(new URL(`../${f}`, import.meta.url), how);
const quran = file('engine/quran-simple.txt', 'utf8');
const model = (f) => Harakat.from(file(`engine/${f}`)).useQuran(quran);
const mini = { 'Harakat mini': model('harakat-mini.bin') }, both = { Harakat: model('harakat.bin'), ...mini };
const plain = (html) => html.replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const AR = '[\\u0600-\\u06ff]';

const readme = file('README.md', 'utf8').replace(/\r/g, ''), page = plain(file('docs/index.html', 'utf8').replace(/\r/g, ''));
const animation = (theme) => file(`docs/readme/demo-${theme}.svg`, 'utf8').match(/<desc>([^<]+)<\/desc>/)[1].split(' | ').map((s) => [s, ...s.split(' → ')]);
const places = [
  ['the table in README.md', readme.matchAll(new RegExp(`^\\| (${AR}[^|]*) \\| (${AR}[^|]*) \\|$`, 'gm')), both],
  ['the code in README.md', readme.matchAll(/\.mark\('([^']+)'\);\s+\/\/ '([^']+)'/g), both],
  ['the code on the demo page', page.matchAll(new RegExp(`\\.mark\\('([^']+)'(?:, {[^}]*})?\\);\\s+(?:r\\.text;\\s+)?\\/\\/ (${AR}.*)`, 'g')), both],
  ['the animation, light', animation('light'), mini],
  ['the animation, dark', animation('dark'), mini],
];

let bad = 0;
for (const [where, found, models] of places) {
  const examples = [...found];
  if (!examples.length) { bad++; console.log(`ERROR ${where}: no example found`); }
  for (const [, text, marked] of examples) for (const [name, h] of Object.entries(models)) {
    const got = h.mark(text), right = got === marked.trim();
    console.log(`${right ? 'ok   ' : 'ERROR'} ${where}, ${name}: ${right ? got : `it shows ${marked}, and the model writes ${got}`}`);
    bad += !right;
  }
}
const [, text, from, words, at] = page.match(/\.mark\('([^']+)', { details: true }\);[\s\S]*?r\.quran;\s+\/\/ \[{ from: (\d+), words: (\d+), at: '([\d:]+)'/);
for (const [name, h] of Object.entries(both)) {
  const q = h.mark(text, { details: true }).quran, right = q.length === 1 && q[0].from === +from && q[0].words === +words && q[0].at === at;
  console.log(`${right ? 'ok   ' : 'ERROR'} the quotation in the code on the demo page, ${name}: ${JSON.stringify(q.map((x) => [x.from, x.words, x.at]))}`);
  bad += !right;
}
console.log(bad ? 'FAILED' : 'Every example is what the models write.');
process.exit(bad ? 1 : 0);

// سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
// Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
