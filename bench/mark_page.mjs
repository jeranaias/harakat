// بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
// In the name of Allah, the Most Gracious, the Most Merciful.
//
// الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
// Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

// Marks standard input like `node engine/mark.mjs --no-quran`, but with the files that the demo page loads: docs/harakat.js
// with the WebAssembly network docs/harakat.wasm. It is about ten times as fast. For `python bench/check.py --wasm`.
//   node bench/mark_page.mjs [harakat.bin or harakat-mini.bin]
import { readFileSync } from 'node:fs';
import { Harakat } from '../docs/harakat.js';
import { createWasmNet } from '../docs/harakat-wasm.js';

const read = (f) => readFileSync(new URL(`../docs/${f}`, import.meta.url));
const net = createWasmNet(read(process.argv[2] ?? 'harakat.bin'), read('harakat.wasm'));
if (!net.simd) throw new Error('this Node has no WebAssembly SIMD');
const h = Harakat.fromNet(net), lines = readFileSync(0, 'utf8').split('\n');
if (lines[lines.length - 1] === '') lines.pop();
process.stdout.write(lines.map((line) => h.mark(line.replace(/\r$/, ''), { details: true }).text).join('\n') + '\n');

// سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
// Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
