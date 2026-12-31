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

<p align="center">Harakat writes the short-vowel marks on Arabic text, in a web page or in Node. It comes in two sizes.<br>
<b>Harakat</b>, 2.52&nbsp;MB, makes fewer mistakes on text from 2026 than all 24 other systems on our <a href="SCOREBOARD.md">scoreboard</a>, which go up to 1.6&nbsp;GB.<br>
<b>Harakat Mini</b>, 1.15&nbsp;MB, does so too, and is smaller than every one of them.</p>

<p align="center">
  <a href="https://github.com/jeranaias/harakat/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/jeranaias/harakat/actions/workflows/ci.yml/badge.svg"></a>
  <a href="CLAIMS.md"><img alt="Check our claims" src="https://github.com/jeranaias/harakat/actions/workflows/claims.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="Licence: Apache 2.0" src="https://img.shields.io/badge/licence-Apache%202.0-0ea5e9"></a>
  <a href="#in-node"><img alt="Tested with Node 22" src="https://img.shields.io/badge/tested%20with-Node%2022-10b981"></a>
  <a href="engine/"><img alt="Models: 2.52 MB and 1.15 MB" src="https://img.shields.io/badge/models-2.52%20MB%20%2F%201.15%20MB-38bdf8"></a>
  <a href="#quran-quotations-and-the-tanzil-text"><img alt="Quran text: Tanzil" src="https://img.shields.io/badge/Quran%20text-Tanzil-fbbf24"></a>
</p>

<p align="center">
  <b><a href="https://jeranaias.github.io/harakat/">Live demo</a></b> ·
  <b><a href="SCOREBOARD.md">Scoreboard</a></b> ·
  <b><a href="CLAIMS.md">Check our claims</a></b> ·
  <b><a href="#using-the-engine">How to use it</a></b>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/demo-dark.svg">
    <img alt="Animation: three Arabic sentences, each shown without vowel marks and then as Harakat Mini marks it, with the marks it adds in green" src="docs/readme/demo-light.svg" width="880">
  </picture>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#using-the-engine">Using the engine</a> ·
  <a href="#how-the-tests-were-run">How the tests were run</a> ·
  <a href="#check-it-yourself">Check it yourself</a> ·
  <a href="#licences-and-training-text">Licences and training text</a> ·
  <a href="#earlier-versions">Earlier versions</a> ·
  <a href="#quran-quotations-and-the-tanzil-text">Quran quotations and the Tanzil text</a>
</p>

Harakat writes the short-vowel marks (ḥarakāt) on plain Arabic text, case endings included:

| Input | Output |
|--:|--:|
| ذهب الولد إلى المدرسة | ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ |

A small network does the work. It runs on the processor, in a web page or in Node, from one JavaScript file with no dependencies and one model file, Harakat or Harakat Mini. A few rules after the network write the vowels where words meet. Quotations from the Quran are never left to the network: they are written from the Tanzil Project's verified text, as the last section explains.

Harakat is a prototype. Every number in the tables is worked out from the counts in [bench/scores/](bench/scores/), and you can [make them again yourself](#check-it-yourself).

**Demo:** <https://jeranaias.github.io/harakat/> runs this engine in the browser.

## Results

The share of words with at least one wrong mark, the ending included. Lower is better. **▲** ahead of Harakat, **≈** level with it (the difference may be chance), no sign: behind it. The signs hold for Harakat Mini too, unless the cell says otherwise.

<!-- table: chart -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/size-dark.svg">
    <img alt="Chart: size against mistakes on the 2026 test, for Harakat, Harakat Mini, HarakatLab and 24 other systems. Harakat makes the fewest mistakes, 3.8% of the words; Harakat Mini, 4.1%, is the smallest of all. HarakatLab, the lab's large model, 975 MB and not released, gets 3.8% wrong. The numbers are in SCOREBOARD.md." src="docs/readme/size-light.svg" width="880">
  </picture>
</p>
<!-- end -->

<!-- table: stand -->
| Test | Harakat (2.52&nbsp;MB) | Harakat Mini (1.15&nbsp;MB) | HarakatLab (975&nbsp;MB, not&nbsp;released) | Best other under 10&nbsp;MB | Best other of any size | Kind of text |
| --- | --: | --: | --: | --- | --- | --- |
| **2026 test** | **3.8** | **4.1** | 3.8 | BARQ&nbsp;6.0 | HAT-803M 5.6 | news, official statements and encyclopedia articles published in 2026 |
| **WikiNews 2024** | **5.0** | **5.0** | 4.6 | BARQ&nbsp;6.2 | Nutq&nbsp;5.5&nbsp;≈ | news |
| **WikiNews 2014** | **5.7** | **6.0** | 5.7 | BARQ&nbsp;8.0 | Nutq&nbsp;5.6&nbsp;≈ | news |
| **WikiNewsMax** | **5.7** | **6.0** | 5.7 | BARQ&nbsp;7.5 | Nutq&nbsp;6.2 (Harakat Mini: ≈) | the news of WikiNews 2014 with a newer key |
| **Wild2MaxDiacs** | **10.3** | **11.0** | 9.9 | BARQ&nbsp;16.9 | HAT-803M 13.3 | chatbot text, children's books, news, novels, poetry, UN documents |
| **PADT** | **6.0** | **6.0** | 5.7 | BARQ&nbsp;6.3 | BARQ&nbsp;6.3 | news |
| **CATT** | **8.4** | **8.6** | 8.2 | BARQ&nbsp;9.1 | BARQ&nbsp;9.1 | news |
| **SadeedDiac-25, modern part** | **5.8** | **6.1** | 5.4 | BARQ&nbsp;9.2 | HAT-803M 7.1 | web articles |
| **SadeedDiac-25, classical part** | **4.7** | **5.1** | 3.8 | BARQ&nbsp;4.4&nbsp;▲ | Tashkeel-v3 2.7&nbsp;▲ | old books |
| **Fadel's test** | **5.1** | **5.5** | 4.0 | BARQ&nbsp;4.7&nbsp;▲ | Tashkeel-v3 3.0&nbsp;▲ | old books |
<!-- end -->

<!-- table: short -->
- We ran 24 other systems, every open one that we found and could run, on the same tests, and counted them with the same program.
- **Size:** Harakat Mini is smaller than all of them. The next is Abdelsattar BiGRU, small, 1.17 MB, with 14.2% of the words of the 2026 test wrong against 4.1%. Six of the 24 are smaller than Harakat; not one of them is as accurate on any of the ten tests.
- **Under 10 MB:** 14 systems. Both sizes are ahead of all of them on all eight tests that are not old books.
- **Of any size,** on the same eight tests: none is ahead of either. Nutq (23.0 MB) has a lower figure on WikiNews 2014, 5.6% against 5.7% of Harakat and 6.0% of Harakat Mini, but that may be chance.
- **Old books:** here others do better than Harakat, four of them on the classical part of SadeedDiac-25 and five of them on Fadel's test; better than Harakat Mini, five and six.
- **The two sizes:** Harakat makes fewer mistakes than Harakat Mini on every test. On three of the ten the difference is more than chance: the 2026 test, the classical part of SadeedDiac-25 and Fadel's test.
- **HarakatLab**, 975 MB, is the lab's large model; both sizes learned from it. On the 2026 test Harakat matches it, 3.8% each. On old books HarakatLab makes fewer mistakes: 3.8% against 4.7% on the classical part of SadeedDiac-25 and 4.0% against 5.1% on Fadel's test. It is not released, so nobody can check its figures from outside.
<!-- end -->

- **[SCOREBOARD.md](SCOREBOARD.md)**: every system on every test, who beats Harakat, where, by how much and why, with the figures that others published.
- **[CLAIMS.md](CLAIMS.md)**: what we claim, how to check each claim, and what we do not claim.
- **[RESULTS.md](RESULTS.md)**: how each test was made and reviewed, the lab's other measurements, and what the training text shares with the tests.

Both sizes ran with the default options (rules and guard on, see below) and the Quran lookup off, and HarakatLab with the same rules and guard; the others as their makers publish them, without our rules. Two public tests are left out: ClArTTS, because the book it reads is in the training text, and the news of the Arabic Speech Corpus, because about 5 words in 100 of its key are wrong (RESULTS.md has the numbers). RESULTS.md also compares the two sizes with each other, and with the previous Harakat.

## Using the engine

Everything the engine needs is in [engine/](engine/):

| File | What it is |
|---|---|
| [`harakat.js`](engine/harakat.js) | the engine, an ES module with no dependencies |
| [`harakat.bin`](engine/harakat.bin) | the model Harakat, 2.52 MB |
| [`harakat-mini.bin`](engine/harakat-mini.bin) | the model Harakat Mini, 1.15 MB |
| [`quran.js`](engine/quran.js), [`quran-simple.txt`](engine/quran-simple.txt) | the Quran lookup and the Tanzil text it uses (last section) |
| [`mark.mjs`](engine/mark.mjs) | a command line for Node |
| [`test_quran.mjs`](engine/test_quran.mjs) | the test of the Quran lookup |
| [`package.json`](engine/package.json) | tells Node that the folder holds ES modules |

**Which size?** In Node, or wherever 1.4 MB more do not matter, take Harakat: it makes fewer mistakes, and it is no slower. For a web page that should start at once, take Harakat Mini. Both are used in the same way; only the file is another one. The live page starts with Harakat Mini and has a switch.

An optional WebAssembly (SIMD128) forward pass is in [wasm/](wasm/), beside engine/. The live page uses it, copied to `docs/`, and falls back to JavaScript; `?engine=js` forces JavaScript, and `?model=harakat` starts with Harakat.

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
  const h = await Harakat.load('./engine/harakat-mini.bin');   // or './engine/harakat.bin'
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

It uses Harakat; `--mini` takes Harakat Mini. The other options are `--no-rules`, `--no-guard`, `--no-quran`, `--quotes` (list the quotations found, on standard error) and `--model=FILE`.

## How the tests were run

In short; the details are in [RESULTS.md](RESULTS.md).

- Each system got every test line with its marks taken off, and wrote them back.
- A word counts as wrong if any of its marks is wrong, the ending included. Where a key allows two writings, either counts.
- Letters a key leaves bare are not judged. Where the public keys disagree with one another (the sukun or the connecting vowel before a joining alef, and where the article's helping kasra is written), both writings count, for every system.
- The 2026 test was made for this project from text published in 2026. Its key was marked by an AI and locked with SHA-256 before any system ran. A person checked a random sample of 100 of its words: the author, who taught Arabic at the Defense Language Institute (DLI), found 99 right. Key v1.1 came later, from a blind review of every word where the systems and the key disagreed. Both keys are reported.
- The public tests were reviewed before use, Wild2MaxDiacs and WikiNewsMax only for availability and licence. RESULTS.md gives every verdict and the reason ClArTTS is left out. The lab knew how its earlier models did on all of these tests when it planned these two ([CLAIMS.md](CLAIMS.md#what-a-sceptic-should-ask) says more).
- A system that has seen the text of a test has no place on it: libtashkeel on WikiNews 2014, for example. SCOREBOARD.md names them all.
- Where others published figures for a test, every system is also counted with the program that made them. That is every test made by others but PADT. Our copies of those programs are compared with the originals on every change.

## Check it yourself

With Python 3.10 and numpy, and Node 18 or later:

```sh
python bench/check.py                # marks the 2026 test and WikiNews 2024 and counts them, a few minutes
python bench/check.py --all --wasm   # every public test with the demo page's WebAssembly copy, a few minutes
python bench/check.py --all          # every public test with engine/harakat.js, an hour or more
python bench/scoreboard.py --check   # the tables on these pages, from the counts, a few seconds
```

`check.py` fetches the public tests from their publishers (most of their licences do not allow copying them here), refuses a file that has changed, and ends with an error if one count differs from the published one by a single word. It does so for both sizes; `--model harakat-mini` takes only one. The workflow [Check our claims](https://github.com/jeranaias/harakat/actions/workflows/claims.yml) does all of this on GitHub's machines on every change and every Friday, and "Run the other systems" does it for the others. In a fork, anyone can start them.

To score a text of your own against a key: `python bench/score.py KEY PRED`; see [bench/README.md](bench/README.md).

The training itself cannot be repeated from this repository: the training code and the lists of training text are not part of it.

## Licences and training text

- **Code**: the Apache License 2.0, see [LICENSE](LICENSE). Whoever passes Harakat on, changed or not, passes on the credit in [NOTICE](NOTICE) with it.
- **Models** (`engine/harakat.bin` and `engine/harakat-mini.bin`): under the same Apache 2.0 licence.
- **The earlier Python package** (version 3.5.1 and before, in [legacy/](legacy/) and [examples/](examples/)): MIT, see [legacy/LICENSE](legacy/LICENSE). Until 30 December 2026 the whole repository was under MIT.
- **Training text**: Arabic web text from FineWeb-2 (ODC-By 1.0); lines from Arabic Wikipedia, Wiktionary and Wikisource (CC BY-SA 4.0; text by the contributors of each); and the grammar of Sibawayh, in the edition of the [Kitab project](https://github.com/sibawayhi/kitab) (CC0). Both sizes learned from marks that HarakatLab and earlier large models of the lab, all built on CAMeLBERT-Mix (Apache-2.0), wrote on them, and in earlier stages also from the marks that fully marked lines carry themselves. No Tashkeela, which is GPL, was used, either in the two models or in their teachers, and no text under a non-commercial or research-only licence. Tashkeela collects public-domain classical books that many websites and Wikisource also carry, so some of these lines share runs of words with it; RESULTS.md gives the shares.
- **Tests**: test sets under CC BY-SA, non-commercial or research-only licences are used only to measure, never to train. [RESULTS.md](RESULTS.md#training-text-and-the-tests) counts, test by test, the lines that stand in the training text of the two models and of those that they grew from.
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

The network is never trusted with the Quran. After it has marked a text, `engine/quran.js` looks for four or more words in a row that stand in the Quran in the same order, and for a text that is a whole short verse on its own (the first verse of a sura also without the basmala that Tanzil's file writes before it). Those words are then written exactly as they stand in the Tanzil Project's verified text, letters and marks; the network has no part in them. Where the same words stand in several places with different marks, the place whose marks agree most with the network's reading of the sentence is used, always one place for the whole quotation. On a tie, a place where the quotation begins and ends a verse comes first, then one whose first letter carries no shadda. Where the writer's letters differ from every place (hamzas not typed, for example), the Quran's own letters are written.

Quotations of three words or fewer, and the words of a quotation that fall outside such a run, are marked by the network like any other text, and its marks can be wrong there.

`node engine/test_quran.mjs engine/quran-simple.txt` puts every verse, every first verse without its basmala, and every run of 4, 5, 6 and 8 words through the lookup, also typed without hamzas, and checks that what comes out is a verbatim piece of the Tanzil text. Its output is in [bench/results/quran-test.txt](bench/results/quran-test.txt): nothing wrong.

The Quran is not used as a test of the network. The lookup writes it verbatim, so a score on it would measure the lookup.

`engine/quran-simple.txt` is the Tanzil Quran Text (Simple, version 1.1), Copyright (C) 2007-2026 Tanzil Project, under the Creative Commons Attribution 3.0 licence, from the Tanzil Project at <https://tanzil.net>. It is Tanzil's file, unchanged, with its notice at the end. The licence allows verbatim copies only, so the file must not be edited; updates are listed at <http://tanzil.net/updates/>.

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
