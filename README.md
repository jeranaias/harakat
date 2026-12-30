<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/title-dark.svg">
    <img alt="حَرَكَاتْ Harakat" src="docs/readme/title-light.svg" width="460">
  </picture>
</h1>

<p align="center"><b>Harakat</b> writes the short-vowel marks on Arabic text, in a web page or in Node, with a 2.5&nbsp;MB model.</p>

<p align="center">
  <a href="https://github.com/jeranaias/harakat/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/jeranaias/harakat/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-0ea5e9"></a>
  <a href="#in-node"><img alt="Tested with Node 22" src="https://img.shields.io/badge/tested%20with-Node%2022-10b981"></a>
  <a href="engine/"><img alt="Model: 2.5 MB" src="https://img.shields.io/badge/model-2.5%20MB-38bdf8"></a>
  <a href="#quran-quotations-and-the-tanzil-text"><img alt="Quran text: Tanzil" src="https://img.shields.io/badge/Quran%20text-Tanzil-fbbf24"></a>
</p>

<p align="center">
  <b><a href="https://jeranaias.github.io/harakat/">Live demo</a></b> ·
  <b><a href="RESULTS.md">Results</a></b> ·
  <b><a href="#using-the-engine">How to use it</a></b>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/demo-dark.svg">
    <img alt="Animation: three Arabic sentences, each shown without vowel marks and then as Harakat marks it, with the marks it adds in green" src="docs/readme/demo-light.svg" width="880">
  </picture>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#using-the-engine">Using the engine</a> ·
  <a href="#how-the-tests-were-run">How the tests were run</a> ·
  <a href="#reproducing-the-results">Reproducing the results</a> ·
  <a href="#licences-and-training-text">Licences and training text</a> ·
  <a href="#earlier-versions">Earlier versions</a> ·
  <a href="#quran-quotations-and-the-tanzil-text">Quran quotations and the Tanzil text</a>
</p>

Harakat writes the short-vowel marks (ḥarakāt) on plain Arabic text, case endings included:

| Input | Output |
|--:|--:|
| ذهب الولد إلى المدرسة | ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ |

A small network does the work. It runs on the processor, in a web page or in Node, from one JavaScript file with no dependencies and one model file. A few rules after the network write the vowels where words meet. Quotations from the Quran are never left to the network: they are written from the Tanzil Project's verified text, as the last section explains.

Harakat is a prototype. The numbers below come from the result files in [bench/results/](bench/results/). How every test was made, run and checked is in [RESULTS.md](RESULTS.md).

**Demo:** <https://jeranaias.github.io/harakat/> runs this engine in the browser.

## Results

The table gives the share of words with at least one wrong mark, the ending included. Lower is better. Where a key accepts two writings of a word, "every writing" counts either one as right, and "first writing" counts only the key's first.

- **Harakat**: `engine/harakat.js` with `engine/harakat.bin` and the default options (rules and guard on, see below), with the Quran lookup off. The logs call this run `js-c7nbq-lead+j`.
- **rawi-ensemble**: `rawi_ensemble.int8.onnx` from [text2tashkeel](https://github.com/TigreGotico/text2tashkeel), run as its authors publish it, without our rules.

| Test | Text | Harakat | rawi-ensemble | Result file (bench/results/) |
|---|---|--:|--:|---|
| 2026 test, key v1.0, every writing | news, official statements and encyclopedia articles published in 2026 | 4.3 | 9.0 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| 2026 test, key v1.0, first writing | same | 6.8 | 10.7 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| 2026 test, key v1.1, every writing | same | 3.9 | 8.5 | [exam-fresh-2026v11-c7nbq.txt](bench/results/exam-fresh-2026v11-c7nbq.txt) |
| 2026 test, key v1.1, first writing | same | 6.8 | 10.7 | [exam-fresh-2026v11-c7nbq.txt](bench/results/exam-fresh-2026v11-c7nbq.txt) |
| Wild2MaxDiacs | chatbot text, children's books, news, novels, poetry, UN documents | 11.0 | 24.3 | [wild2max-score-c7nbq.txt](bench/results/wild2max-score-c7nbq.txt) |
| Wild2MaxDiacs, without the 316 sentences that share a run of 8 words with our training text | same | 11.3 | 24.6 | [wild2max-leak-c7nbq.json](bench/results/wild2max-leak-c7nbq.json) |
| WikiNewsMax, every writing | news | 6.2 | 14.3 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| WikiNews 2014, every writing | news | 6.3 | 14.8 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| WikiNews 2024, every writing | news | 5.6 | 12.4 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| WikiNews 2024, first writing | news | 7.9 | 14.7 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| PADT | news | 6.4 | 9.0 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| CATT | news, 2023 | 8.7 | 15.8 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| SadeedDiac-25, modern | web articles | 6.3 | 13.7 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| SadeedDiac-25, classical, the lines that share no run of 8 words with Tashkeela | classical prose | 5.2 | 8.7 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| Everyday web text, every writing | 25 kinds of web page | 3.0 | 7.8 | [varied-c7nbq.txt](bench/results/varied-c7nbq.txt) |
| Arabic Speech Corpus news (its key is not reliable) | one speaker reading the news | 11.4 | 16.7 | [exam-c7nbq.txt](bench/results/exam-c7nbq.txt) |
| Model file, bytes | | 2,494,460 | 4,943,114 | `engine/harakat.bin`; `rawi_ensemble.int8.onnx` |

The model before this one (`js-b9h+j`, 2,494,439 bytes) got 5.1% of the words of the 2026 test wrong (key v1.0, every writing) and 4.5% with key v1.1; RESULTS.md compares the two on every test. On classical text, other systems still do better, and part of this model's gain there may come from classical books that its training text shares with that test; RESULTS.md gives the figures. One public test is left out: ClArTTS, because the book it reads is in the training text.

## Using the engine

Everything the engine needs is in [engine/](engine/):

| File | What it is |
|---|---|
| [`harakat.js`](engine/harakat.js) | the engine, an ES module with no dependencies |
| [`harakat.bin`](engine/harakat.bin) | the model |
| [`quran.js`](engine/quran.js), [`quran-simple.txt`](engine/quran-simple.txt) | the Quran lookup and the Tanzil text it uses (last section) |
| [`mark.mjs`](engine/mark.mjs) | a command line for Node |
| [`test_quran.mjs`](engine/test_quran.mjs) | the test of the Quran lookup |
| [`package.json`](engine/package.json) | tells Node that the folder holds ES modules |
| [`wasm/`](wasm/) | optional WebAssembly (SIMD128) forward pass, copied to `docs/` for the live page (falls back to JavaScript; `?engine=js` forces JavaScript) |

### In Node

Tested with Node 22:

```js
import { readFileSync } from 'node:fs';
import { Harakat } from './engine/harakat.js';

const h = Harakat.from(readFileSync('engine/harakat.bin'))
  .useQuran(readFileSync('engine/quran-simple.txt', 'utf8'));

h.mark('ذهب الولد إلى المدرسة');   // 'ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ'
```

### In a web page

The files must be served over HTTP; a page opened from disk cannot fetch the model:

```html
<script type="module">
  import { Harakat } from './engine/harakat.js';
  const h = await Harakat.load('./engine/harakat.bin');
  h.useQuran(await (await fetch('./engine/quran-simple.txt')).text());
  console.log(h.mark('ذهب الولد إلى المدرسة'));
</script>
```

Marking a long text keeps the page busy for a while, so a page can run the engine in a Web Worker instead.

### Functions and options

`mark(text, options)` returns the text with its marks. Arabic marks already in the text are taken off first, and anything that is not Arabic passes through unchanged. The options:

- `rules` (default `true`): the rules where words meet, such as the helping vowel before a joining alef. `false` gives the network alone.
- `guard` (default `true`): no mark that Arabic never writes. A word of two letters or more does not start with a sukun, a shadda or tanwin, and tanwin stands only at the end of a word (or before a final alif or alif maqsura, or the silent waw of عمرو). The exception is بن, ibn written without its alif between two names, which does start on a silent letter. Where the network's first choice breaks one of these, its most likely allowed choice is written.
- `details` (default `false`): return `{ text, quran }` instead of the text. `quran` lists the quotations written from the Quran text, each as `{ from, words, at, writings, own }`: the number of its first word (counted from 0), how many words it has, where it stands (`sura:verse`, or a range), how many different writings the matching places have, and whether the text's own letters were kept.

`probs(text)` returns the network's probabilities for its 15 mark classes at every position it reads, for anyone who wants to look under the rules.

### From the command line

One marked line comes out for every line that goes in:

```sh
node engine/mark.mjs input.txt > marked.txt
echo 'ذهب الولد إلى المدرسة' | node engine/mark.mjs
```

The options are `--no-rules`, `--no-guard`, `--no-quran`, `--quotes` (list the quotations found, on standard error) and `--model=FILE`.

## How the tests were run

In short; the details are in [RESULTS.md](RESULTS.md).

- Each system got every test line with its marks taken off, and wrote them back.
- A word counts as wrong if any of its marks is wrong, the ending included. Where a key allows two writings, either counts.
- Letters a key leaves bare are not judged. Where the public keys disagree with one another (the sukun or the connecting vowel before a joining alef, and where the article's helping kasra is written), both writings count, for every system.
- The 2026 test was made for this project from text published in 2026. Its key was marked by an AI and locked with SHA-256 before any system ran. A person checked a random sample of 100 of its words: the author, who taught Arabic at the Defense Language Institute (DLI), found 99 right. Key v1.1 came later, from a blind review of every word where the systems and the key disagreed. Both keys are reported.
- The public tests were reviewed before use, Wild2MaxDiacs and WikiNewsMax only for availability and licence. RESULTS.md gives every verdict and the reason ClArTTS is left out.
- libtashkeel, which RESULTS.md compares on some tests, is never compared on WikiNews 2014 or WikiNewsMax: it was trained on that text.

## Reproducing the results

1. Get a test. The 2026 test is in [bench/fresh-2026/](bench/fresh-2026/). The public tests come from their publishers (RESULTS.md); most of their licences do not allow copying them here.
2. Mark it. The key itself can be the input, since the marks are taken off first:

   ```sh
   node engine/mark.mjs --no-quran bench/fresh-2026/exam/fresh-2026.txt > pred.txt
   ```

3. Score it (Python 3 with numpy):

   ```sh
   python bench/score.py bench/fresh-2026/exam/fresh-2026.txt pred.txt
   python bench/score.py bench/fresh-2026/exam/fresh-2026-any.txt pred.txt
   ```

   The first line scores the first writing, the second every writing. They give the `js-c7nbq-lead+j` rows for the 2026 test in `bench/results/exam-c7nbq.txt`.
4. The rival: text2tashkeel at commit bf263a3 (version 6.1.0a3), `Diacritizer('rawi-ensemble').diacritize(line)` on every line with its marks taken off, scored the same way.

The training itself cannot be repeated from this repository: the training code and the lists of training text are not part of it.

## Licences and training text

- **Code**: MIT, see [LICENSE](LICENSE).
- **Model** (`engine/harakat.bin`): released under the same MIT licence.
- **Training text**: Arabic web text from FineWeb-2 (ODC-By 1.0), fully marked lines from Arabic Wikipedia and Wiktionary (CC BY-SA 4.0), and lines from Arabic Wikisource (CC BY-SA 4.0; text by the Arabic Wikisource contributors). The model learned from those lines and from marks that larger teacher models, built on CAMeLBERT-Mix (Apache-2.0), wrote on the web text and on the Wikisource lines that were not fully marked. No Tashkeela, which is GPL, was used, either in the model or in its teachers, and no text under a non-commercial or research-only licence. Tashkeela collects public-domain classical books that many websites and Wikisource also carry, so some of these lines share runs of words with it; RESULTS.md gives the shares.
- **Tests**: test sets under CC BY-SA, non-commercial or research-only licences are used only to measure, never to train. The text added for this model was checked against every test before training: none of it shares a run of 8 words with a test line. The earlier training text shares such a run with 4 lines of the 2026 test, 207 sentences of Wild2MaxDiacs and 8 lines of two other tests; RESULTS.md gives every count, and the scores of the 2026 test and Wild2MaxDiacs without those lines.
- **The 2026 test**: CC BY-SA 4.0, with the source of every line; see [bench/fresh-2026/README.md](bench/fresh-2026/README.md).
- **Quran text**: the Tanzil Project, CC BY 3.0; see the last section.

## Earlier versions

Up to version 3.5.1 (git tag `v3.5.1`) this repository held a different model: a Python package trained on Tashkeela. Its README reported a 2.29% character error rate, measured on a test drawn from the same collection as its training text. On the 2026 test (key v1.0, every writing) that model gets 45.2% of words wrong (`bench/results/exam-fresh-2026.txt`, row `old-harakat`), and on Wild2MaxDiacs 42.0% (`bench/results/exam-wild2max.txt`).

Its files are in [legacy/](legacy/): `harakat.py`, `harakat_v1.py`, `harakat_lzma.bin`, `harakat_v2/`, `harakat_v3/`, `quran/`, `space/`, `benchmarks/`, `experiments/`, `tests/`, the Python packaging files and the Dockerfile. Two parts stay where they were, because pages outside this repository link to them: its examples in [examples/](examples/), which now load the package from `legacy/`, and the image `docs/demo.gif` of its site. Tag `v3.5.1` has every file in its original place. Nothing described above uses them.

## Quran quotations and the Tanzil text

<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

The network is never trusted with the Quran. After it has marked a text, `engine/quran.js` looks for four or more words in a row that stand in the Quran in the same order, and for a text that is a whole short verse on its own. Those words are then written exactly as they stand in the Tanzil Project's verified text, letters and marks; the network has no part in them. Where the same words stand in several places with different marks, the place whose marks agree most with the network's reading of the sentence is used, always one place for the whole quotation. On a tie, a place where the quotation begins and ends a verse comes first, then one whose first letter carries no shadda. Where the writer's letters differ from every place (hamzas not typed, for example), the Quran's own letters are written.

Quotations of three words or fewer, and the words of a quotation that fall outside such a run, are marked by the network like any other text, and its marks can be wrong there.

`node engine/test_quran.mjs engine/quran-simple.txt` puts every verse, and every run of 4, 5, 6 and 8 words, through the lookup, also typed without hamzas, and checks that what comes out is a verbatim piece of the Tanzil text. Its output is in [bench/results/quran-test.txt](bench/results/quran-test.txt): nothing wrong.

The Quran is not used as a test of the network. The lookup writes it verbatim, so a score on it would measure the lookup.

`engine/quran-simple.txt` is the Tanzil Quran Text (Simple, version 1.1), Copyright (C) 2007-2026 Tanzil Project, under the Creative Commons Attribution 3.0 licence, from the Tanzil Project at <https://tanzil.net>. It is Tanzil's file, unchanged, with its notice at the end. The licence allows verbatim copies only, so the file must not be edited; updates are listed at <http://tanzil.net/updates/>.

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
