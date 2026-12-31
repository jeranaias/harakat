بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ

In the name of Allah, the Most Gracious, the Most Merciful.

الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ

Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

# Results and method

Harakat is a prototype, in two sizes: Harakat (2.52 MB) and Harakat Mini (1.15 MB). How they stand against every other system is in [SCOREBOARD.md](SCOREBOARD.md), and how to check that is in [CLAIMS.md](CLAIMS.md). This file holds the lab's own measurements: for every test, what kind of text it is, its licence and whether it may be republished, what the lab's review of it found, and the numbers. Every number comes from a file in [bench/results/](bench/results/) or [bench/scores/](bench/scores/), named beside it. The two models were measured on 30 December 2026; the logs of the earlier models are a day older.

Anyone can mark and count the public tests again: [bench/check.py](bench/check.py) does it for Harakat and Harakat Mini, [bench/rivals.py](bench/rivals.py) for the others. `python bench/scoreboard.py --check` compares the tables on this page with those counts.

## What was measured

**The two models.** Harakat is `engine/harakat.bin` (2,516,161 bytes, SHA-256 `e3a298943a7c8300d9f8c27adbc535155c47f31323dc48df426f7c10268d843f`; the lab's run `v11_champ_q4g`). Harakat Mini is `engine/harakat-mini.bin` (1,146,933 bytes, SHA-256 `50943062b2d823571bf14176a66d18e16b12a177dbe7e0d767acf16cbb9ac508`; the lab's run `v11_micro_q7`). `engine/harakat.js` (and `wasm/harakat.wasm`) ran both with the default options: the rules where words meet and the guard against marks Arabic never writes. The Quran lookup was off; no test here measures it (last section). The JavaScript engine and the WebAssembly one were both run on every public test and give the same counts (`python bench/check.py --all`, and the same with `--wasm`).

**The networks.** Both read a line letter by letter, 256 numbers wide, with four attention heads in each layer and a small table that looks at 7 neighbouring letters.

- **Harakat** has six layers and 4.86 million stored values. Each is one of 15 levels and takes half a byte.
- **Harakat Mini** has eight layers, but the large tables of the first four are used a second time by the last four; only small tables are a layer's own. That makes 2.86 million stored values. Each is one of seven levels, and 14 of them fit in 5 bytes.

**How they were trained.** They learned to write what HarakatLab writes, the lab's large model, which is not released. HarakatLab is two networks of 487 MB each, built on CAMeLBERT-Mix (Apache-2.0), that answer together. It marked 13.3 million pieces of text, 312 million words (*Training text and the tests*, below). Both models read this same text. Training started from the full-precision weights behind the previous Harakat and read 1.6 billion letters in that network's shape. From there Harakat read another 0.7 billion letters with its values held to the 15 levels. For Harakat Mini the network was cut down to the smaller shape, read 3 billion letters, and then 1.1 billion with its values held to the seven levels. The lab also made a line begin in training as it does in the engine. The first word of a line gained most: on the 2026 test the previous Harakat got 9.7% of the first words wrong, Harakat gets 5.8% and Harakat Mini 3.3%; on WikiNews 2024 the three get 9.7%, 5.2% and 4.0% (every writing).

**The empty sign before a line.** (Measured on the previous Harakat, `c7nbq`.) In training, a line's first word mostly comes after the empty sign that separates one piece of text from the next. The engine now puts that sign in front of every line it marks, and drops it from the output. The change was chosen on the development tests alone, by a rule written before any of its results were seen: fewer words wrong over all of them, with the 95% range of the difference below zero; no test worse by more than 0.1 point; better first words on PADT, CATT, SadeedDiac-25 modern and WikiNews 2024; and the engine with the change writing what the lab's Python code writes with the same change. All four held (`first-word-c7nbq.txt`). Over the development tests, 6.694% of words were wrong without the sign and 6.612% with it: a difference of −0.081 points, 95% range −0.115 to −0.049. (The rule also counted ClArTTS; with it, −0.082 and −0.115 to −0.048.) First words went from 9.6% wrong to 8.8% on PADT, from 8.9% to 8.1% on CATT, from 12.8% to 11.7% on SadeedDiac-25 modern and from 13.8% to 11.5% on WikiNews 2024. On 600 random lines, the engine and the Python code differed in 0 words. The 2026 test was then run once with the change. The same model without it is `js-c7nbq+j` in the logs.

**The previous Harakat.** `c7nbq` (2,494,460 bytes) was `engine/harakat.bin` until 30 December 2026; `git show d7c6510:engine/harakat.bin` still gives it. Its counts are in [harakat-c7nbq.json](bench/results/harakat-c7nbq.json), and the logs whose names end in `c7nbq` call it `js-c7nbq-lead+j`. Before it came `b9nbq` (2,494,439 bytes), `js-b9h+j` in the logs, with that model in other forms: `js-b9h` is the network with the guard but without the rules, `js-b9g+j` an earlier form of the guard without the exception for بن, and `b9nbq-packed+j` the model with the rules but without any guard, run by the lab's Python code.

**The rival.** rawi-ensemble: `rawi_ensemble.int8.onnx`, 4,943,114 bytes (4,946,448 with its vocabulary file, the size in bench/scores), SHA-256 `bceeed6a1a4e897ee5bec37502ea327b20927595a9d92e82ff1f885c50e282d0`, from text2tashkeel by TigreGotico (Apache-2.0; <https://github.com/TigreGotico/text2tashkeel>, commit bf263a3, version 6.1.0a3; the model from <https://huggingface.co/TigreGotico/rawi>). It was run as its authors publish it: `Diacritizer('rawi-ensemble').diacritize(line)` on every line with the marks taken off. Its output was scored as it came, without our rules.

Other systems appear in some logs; see *Names in the logs* at the end.

## How a word is counted

- Each system gets every test line with its marks taken off, and writes them back.
- A word counts as wrong if any of its marks is wrong, the ending included.
- Where a key allows two writings, either counts. "Every writing" in the tables means this count; "first writing" means only the key's first writing counts.
- Letters the key leaves bare are not judged. A sukun and no mark count the same. A bare letter before the long vowel that already spells its sound, and a bare plain alef, are not counted wrong.
- Where the public keys disagree with one another, both writings count, for every system: the sukun of a word read alone or the connecting vowel before a joining alef (قَرَّرَتْ / قَرَّرَتِ الشَّرِكَةُ), and the article's helping kasra on the lam or on the alef (الِاسْتِقْلَالُ / الْاِسْتِقْلَالُ).
- "Letters wrong" is the share of judged letters with a wrong mark. "No endings" leaves out the last letter of every word. The 95% ranges in the logs come from 400 resamples of the lines.
- The scorer is [bench/score.py](bench/score.py), the lab's scorer with its own command line. On the 2026 test it gives the numbers of the lab's logs exactly, for both keys and both systems.
- The logs also have a "strict" column: text2tashkeel's own scorer (its `benchmarks/suite.py`, Apache-2.0), which judges every letter, including those the key leaves bare. It is not used in the tables here; SCOREBOARD.md has tables with it.

## All numbers

Harakat, Harakat Mini and rawi-ensemble, % wrong. "No endings" is the share of words wrong when the last letter of every word is left out. The table is made from [lab.json](bench/results/lab.json), and what bench/scores/ also holds is checked against it. The last four rows and the numbers without endings are the lab's own counts; rawi's are from the logs `exam-c7nbq.txt`, `exam-fresh-2026v11-c7nbq.txt` and `varied-c7nbq.txt`.

<!-- table: numbers -->
| Test | Words, Harakat | Words, Harakat Mini | Words, Rawi ensemble | No endings, Harakat | No endings, Harakat Mini | No endings, Rawi ensemble | Letters, Harakat | Letters, Harakat Mini | Letters, Rawi ensemble |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 2026 test, key v1.0, every writing | 3.8 | 4.1 | 9.0 | 2.6 | 2.7 | 5.0 | 1.21 | 1.31 | 2.82 |
| 2026 test, key v1.0, first writing | 6.1 | 6.4 | 10.7 | 3.2 | 3.2 | 5.8 | 1.92 | 2.00 | 3.37 |
| 2026 test, key v1.1, every writing | 3.3 | 3.7 | 8.5 | 2.2 | 2.4 | 4.5 | 1.04 | 1.16 | 2.68 |
| 2026 test, key v1.1, first writing | 6.1 | 6.4 | 10.7 | 3.2 | 3.2 | 5.7 | 1.91 | 1.99 | 3.36 |
| Wild2MaxDiacs | 10.3 | 11.0 | 24.3 | 7.9 | 8.5 | 19.1 | 4.00 | 4.28 | 10.22 |
| WikiNewsMax, every writing | 5.7 | 6.0 | 14.3 | 3.3 | 3.3 | 7.6 | 1.83 | 1.93 | 4.92 |
| WikiNewsMax, first writing | 6.1 | 6.4 | 15.0 | 3.7 | 3.7 | 8.5 | 1.98 | 2.07 | 5.16 |
| WikiNews 2014, every writing | 5.7 | 6.0 | 14.8 | 3.4 | 3.4 | 8.3 | 1.86 | 1.95 | 5.07 |
| WikiNews 2024, every writing | 5.0 | 5.0 | 12.4 | 3.2 | 3.3 | 7.3 | 1.46 | 1.47 | 3.69 |
| WikiNews 2024, first writing | 7.3 | 7.3 | 14.7 | 3.8 | 3.8 | 7.9 | 2.13 | 2.10 | 4.47 |
| PADT | 6.0 | 6.0 | 9.0 | 3.8 | 3.8 | 4.7 | 2.06 | 2.08 | 3.22 |
| CATT | 8.4 | 8.6 | 15.8 | 5.0 | 5.0 | 9.2 | 2.83 | 2.89 | 5.36 |
| SadeedDiac-25, modern | 5.8 | 6.1 | 13.7 | 3.1 | 3.4 | 7.4 | 1.97 | 2.07 | 4.74 |
| SadeedDiac-25, classical, lines that share no 8 words with Tashkeela | 5.2 | 5.7 | 8.7 | 3.0 | 3.5 | 5.8 | 1.99 | 2.30 | 3.33 |
| Everyday web text, every writing | 2.1 | 2.3 | 7.8 | 1.4 | 1.5 | 4.4 | 0.71 | 0.75 | 2.78 |
| Everyday web text, first writing | 3.0 | 3.2 | 9.2 | 1.9 | 2.2 | 5.5 | 1.01 | 1.04 | 3.25 |
| Arabic Speech Corpus news (not relied on) | 11.1 | 11.4 | 16.7 | 7.2 | 7.5 | 10.6 | 3.66 | 3.76 | 5.38 |
<!-- end -->

Leaving out the endings narrows the gap to rawi-ensemble on every test, but closes it on none.

## Harakat against Harakat Mini

What the 1.4 MB between them buy. Every accepted writing counts. The ranges come from drawing the lines of a test 2,000 times with replacement; "level" means that the difference may be chance.

<!-- table: sizes -->
| Test | Harakat Mini (1.15 MB) | Harakat (2.52 MB) | Difference (95% range) |  |
| --- | --: | --: | --: | --- |
| 2026 test | 4.13 | 3.76 | −0.38 (−0.67 to −0.08) | better |
| 2026 test, key v1.1 | 3.72 | 3.32 | −0.40 (−0.70 to −0.11) | better |
| WikiNews 2024 | 5.03 | 5.00 | −0.03 (−0.37 to +0.31) | level |
| WikiNews 2014 | 5.98 | 5.74 | −0.24 (−0.53 to +0.04) | level |
| WikiNewsMax | 5.98 | 5.72 | −0.26 (−0.54 to +0.01) | level |
| Wild2MaxDiacs | 11.00 | 10.30 | −0.70 (−1.47 to +0.03) | level |
| PADT | 5.99 | 5.96 | −0.03 (−0.17 to +0.10) | level |
| CATT | 8.59 | 8.35 | −0.24 (−0.58 to +0.09) | level |
| SadeedDiac-25, modern part | 6.05 | 5.84 | −0.21 (−0.46 to +0.06) | level |
| SadeedDiac-25, classical part | 5.13 | 4.72 | −0.41 (−0.62 to −0.17) | better |
| Fadel's test | 5.54 | 5.10 | −0.44 (−0.55 to −0.33) | better |
<!-- end -->

## Against the previous Harakat

The same comparison with `c7nbq`, the 2.49 MB model that stood here until 30 December 2026.

<!-- table: before -->
| Test | Previous Harakat (2.49 MB) | Harakat (2.52 MB) | Difference (95% range) |  | Harakat Mini (1.15 MB) | Difference (95% range) |  |
| --- | --: | --: | --: | --- | --: | --: | --- |
| 2026 test | 4.30 | 3.76 | −0.54 (−0.84 to −0.27) | better | 4.13 | −0.17 (−0.49 to +0.15) | level |
| 2026 test, key v1.1 | 3.85 | 3.32 | −0.53 (−0.82 to −0.27) | better | 3.72 | −0.14 (−0.45 to +0.19) | level |
| WikiNews 2024 | 5.64 | 5.00 | −0.64 (−0.98 to −0.29) | better | 5.03 | −0.61 (−0.99 to −0.23) | better |
| WikiNews 2014 | 6.27 | 5.74 | −0.53 (−0.83 to −0.23) | better | 5.98 | −0.29 (−0.60 to +0.01) | level |
| WikiNewsMax | 6.21 | 5.72 | −0.49 (−0.77 to −0.22) | better | 5.98 | −0.23 (−0.53 to +0.07) | level |
| Wild2MaxDiacs | 11.04 | 10.30 | −0.73 (−1.43 to +0.00) | level | 11.00 | −0.03 (−0.87 to +0.77) | level |
| PADT | 6.40 | 5.96 | −0.43 (−0.58 to −0.29) | better | 5.99 | −0.40 (−0.56 to −0.25) | better |
| CATT | 8.66 | 8.35 | −0.31 (−0.66 to +0.06) | level | 8.59 | −0.07 (−0.46 to +0.31) | level |
| SadeedDiac-25, modern part | 6.33 | 5.84 | −0.49 (−0.73 to −0.25) | better | 6.05 | −0.28 (−0.56 to −0.03) | better |
| SadeedDiac-25, classical part | 4.67 | 4.72 | +0.05 (−0.15 to +0.24) | level | 5.13 | +0.45 (+0.21 to +0.69) | worse |
| Fadel's test | 5.11 | 5.10 | −0.01 (−0.11 to +0.09) | level | 5.54 | +0.43 (+0.32 to +0.55) | worse |

Harakat is better on the 2026 test, the 2026 test with key v1.1, WikiNews 2024, WikiNews 2014, WikiNewsMax, PADT and the modern part of SadeedDiac-25; worse on none. On the others the difference may be chance.

Harakat Mini is better on WikiNews 2024, PADT and the modern part of SadeedDiac-25; worse on the classical part of SadeedDiac-25 and Fadel's test. On the others the difference may be chance.
<!-- end -->

HarakatLab and the lab's other models that are not released stand in [SCOREBOARD.md](SCOREBOARD.md#the-labs-models-that-are-not-released).

## The 2026 test

**Text.** 332 lines of Arabic published in 2026 by GOV.UK, Global Voices, Arabic Wikipedia (articles first written between July and December 2026) and Arabic Wikinews: news, science and health, technology, business, sport, law and official statements, opinion and culture, travel, education, interviews and speeches. `bench/fresh-2026/exam/fresh-2026.meta.tsv` gives the publisher, kind, date and address of every line.

**Licence.** GOV.UK text is under the Open Government Licence v3.0, Global Voices under CC BY 3.0, Wikipedia and Wikinews under CC BY-SA 4.0. Four of the Global Voices articles were first published by its partners, who are credited in [bench/fresh-2026/README.md](bench/fresh-2026/README.md). The marked test is released under CC BY-SA 4.0 in [bench/fresh-2026/](bench/fresh-2026/), with the sources of every line.

**The key, v1.0.** The key was marked by an AI, following written conventions (`bench/fresh-2026/CONVENTIONS.md`: full case endings, a slash between two accepted writings, letters never changed). A second marking was made independently, also by an AI. Every word where the two differed is listed in `key/diff-first-second.tsv`, and each was settled by written rules (`tools-key/rules-001.tsv`; every change is in `key/settled.tsv`). The key, both markings and the tools were then locked with SHA-256 (`exam/FREEZE.sha256`) on 29 December 2026 at 12:20 UTC, before any system ran on the text. The paths are those inside `bench/fresh-2026/`; the two full markings and the tools stay in the lab, and their hashes are in the freeze file.

**A person's check.** 100 words were drawn at random from the locked v1.0 key (seed 30122026), each with a transliteration, for a person to check. The author, who taught Arabic at the Defense Language Institute (DLI), checked them: 99 right and 1 wrong. The wrong one is item 93, مُسْتَوًى in line 303, where the key also accepts مُسْتَوَى. An AI review of the same sample, made earlier, found the same word. The same second writing stood at four more words of the same kind; dropping all five, and accepting four more writings the review named (سُورِيَّا، كَامْبِرِيدْج، شِرْكَة، نَهَر), changes no score at one decimal (lab key v1.2: 3.7 and 8.5, every writing).

**Key v1.1.** Every word where one of three systems (the lab's earlier models b8q and b8nbq, and rawi-ensemble) wrote something the v1.0 key did not accept went to a blind review. The words were shuffled and carried no system names. Four reviewers, all AI, judged whether the system's writing was also right and whether the key was wrong; what they were told is in `review-v1.1/BRIEF.md`. A second round read every yes, every unsure and a sample of the no's again, and a writing was added only where both rounds said yes. The changes, with the reasons given, are in `review-v1.1/changes-v1.1.tsv`, `tools-key/rules-002.tsv` and `key/settled-v1.1.tsv`. Key v1.1 was locked (`exam-v1.1/FREEZE-v1.1.sha256`, 29 December 2026, 13:49 UTC) before any system was scored on it.

Both keys are reported. The review covered only the places where those three systems differed from the key, so a system that writes like them gains more from v1.1 than one that does not. The two models in `engine/` came after the review and were not part of it.

**How often the lab has looked at it.** On 29 December 2026 the lab ran its earlier models on this test, and on the 30th eight more: three small networks, HarakatLab and one of its two networks alone at 11:36 UTC, then three small networks from 13:39 on, Harakat and Harakat Mini among them. The second round was planned after the results of the first were known, on this test as on the others. No test decided when the training stopped or which weights were kept. Of the three, the smallest became Harakat Mini and the largest Harakat, when the counts of all three were known; the one in between stands in [SCOREBOARD.md](SCOREBOARD.md#the-labs-models-that-are-not-released). So the two models have never read this test, but their makers had seen how their predecessors did on it.

**Review verdict.** None: the review that made key v1.1 takes its place.

**Other systems on the 2026 test.** They are all in [SCOREBOARD.md](SCOREBOARD.md). The lab ran some of them first (`exam-fresh-2026.txt` for key v1.0, `exam-fresh-2026v11.txt` for key v1.1). Its numbers for CATT and Tashkeel-v3 are up to 0.7 points lower than those of the scoreboard, which come from a program that anyone can run and that gives these systems the figures their makers publish. Harakat 3.5.1, the earlier version of this repository (`old-harakat` in those logs), gets 45.2% of the words wrong with key v1.0 and 45.1% with key v1.1.

## Public tests

| Test | Kind of text | Licence | Copied here? | Review verdict |
|---|---|---|---|---|
| Wild2MaxDiacs | six kinds of writing | CC BY-SA 4.0 | no; the licence would allow it | no full review |
| WikiNewsMax | news | CC BY-SA 4.0 | no; the licence would allow it | no full review |
| WikiNews 2014 | news | none beyond "Feel free to copy and distribute the files" | no | use with caveats |
| WikiNews 2024 | news | none stated ("research purposes") | no | use with caveats; the best of the four news tests |
| PADT | news | CC BY-NC-SA 3.0 | no; measuring only | use with caveats |
| CATT | news, 2023 | Apache-2.0 (earlier CC BY-NC) | no | use with caveats, strong ones |
| SadeedDiac-25, modern | web articles | CC BY-NC-SA 4.0 | no; measuring only | use with caveats |
| SadeedDiac-25, classical | classical prose | CC BY-NC-SA 4.0 | no; measuring only | use with caveats; the clean lines only |
| Everyday web text | 25 kinds of web page | sentences from third-party sites | no | use with caveats |
| Arabic Speech Corpus news | one speaker reading the news | CC BY 4.0 | no; the licence would allow it | do not rely on |
| ClArTTS | one classical book, read aloud | CC BY 4.0 | no; the licence would allow it | do not rely on; not reported |

**Wild2MaxDiacs** (CAMeL Lab, NYU Abu Dhabi; ACL 2024; <https://github.com/CAMeL-Lab/wild_diacritics>). 3,000 sentences, 500 from each of six kinds of writing. In each sentence one word, which its writer had partly marked, is judged against the test's full marking of it; the input is the sentence, up to 25 words on each side of the word, with every mark taken off. The lab checked its availability and licence and read 12 items to confirm the extraction, but did not review the key in full. How many of the sentences stand in the training text is counted below (*Training text and the tests*). By kind of writing:

<!-- table: kinds -->
| % of words wrong | Chatbot | Children's books | News | Novels | Poetry | UN | All |
| --- | --: | --: | --: | --: | --: | --: | --: |
| **Harakat** | 7.0 | 4.6 | 8.4 | 10.8 | 18.0 | 13.0 | 10.3 |
| **Harakat Mini** | 8.6 | 5.8 | 10.0 | 10.0 | 19.0 | 12.6 | 11.0 |
| HarakatLab (not released) | 5.4 | 3.8 | 10.0 | 8.2 | 18.8 | 13.2 | 9.9 |
| Rawi ensemble | 16.0 | 16.8 | 17.8 | 27.6 | 35.6 | 31.8 | 24.3 |
<!-- end -->

**WikiNewsMax** (the same lab and licence). The WikiNews 2014 text marked again, in full. The lab put its key on its own copy of WikiNews 2014; words whose letters the new key corrects are not judged. libtashkeel is not compared on it, because it was almost certainly trained on this text.

**WikiNews 2014** (released by QCRI with Farasa). News from Arabic WikiNews. The review found the key clean, but much of what strong systems "get wrong" is foreign and proper names that the key writes with a bare sukun and no case. libtashkeel was almost certainly trained on this key and is never compared on it.

**WikiNews 2024** (QCRI; EMNLP 2025, main conference, paper 846). News from Arabic WikiNews, marked with full sukun by two expert annotators, with a list of accepted alternatives; score it with every writing. The articles are CC BY-SA, but the set states no licence of its own, so it is not copied here.

**PADT** (UD Arabic-PADT, dev and test files). News. A morphological analyser proposed the vowelled forms and annotators chose among them. The key is accurate where it has marks, but it leaves 7% of words bare (those are not scored) and almost never writes a sukun. The lab's exam keeps 1,493 of its 1,589 sentences, those of more than 20 letters with marks on more than 0.45 of their letters; bench/ and SCOREBOARD.md read all 1,589.

**CATT** (the CATT project's test). 742 sentences taken from a news site in 2023, marked by two experts and checked by a third. The key mixes two marking styles and leaves foreign names bare, and 35 sentences appear twice with different marks: the two copies disagree on 8 to 10% of their words. It should not rank systems that are within about 3 points of each other.

**SadeedDiac-25** (Misraj AI; arXiv 2504.21635; Hugging Face `Misraj/SadeedDiac-25`). The modern part is 454 paragraphs of web articles, first marked by a language model and then corrected by two experts; about 2% of its words are noise. The classical part is 600 paragraphs from the Fadel test set of Tashkeela, with its marks almost unchanged, so it inherits that test's errors and its overlap with Tashkeela. Only its lines that share no run of 8 words with Tashkeela's training file are reported here, since Tashkeela is in the training text of many systems. Which lines those are cannot be checked from this repository, so SCOREBOARD.md counts all 600. Its third part, 146 lines of news (`WikiNewsTruth.txt` in the published file), is not reported here; SCOREBOARD.md says how it counts it.

On classical text, other systems still do better than Harakat. On those clean lines (`exam-sadeed-classic-clean.txt`, `exam-c7nbq.txt`, % of words wrong): Tashkeel-v3 2.9, CATT 4.1 (encoder only) and 4.6 (encoder-decoder), the lab's earlier model trained with Tashkeela (b8q, not released) 4.7, the same design trained without it (b8nbq) 7.6, Harakat 5.2, Harakat Mini 5.7, the previous Harakat 5.2 and the one before that 7.4, rawi-ensemble 8.7, libtashkeel 20.9. Part of the gain from 7.4 may come from the training text: Arabic Wikisource and the web carry the same classical books as this test, though none of these lines shares a run of 8 words with the text of any stage of the training.

**Everyday web text** (the lab's test). 227 everyday modern sentences from web pages, in 25 kinds. It is counted with the lab's own program for this test, which also accepts a shadda whose vowel the key leaves open. Its key was written in the lab by an AI, without looking at any system's output; where a word can be read more than one way, the key lists every reading. The review, also by an AI, found no key error in its samples and recommends a person's check. The sentences belong to third-party sites, so the test is not published. The words that the previous Harakat gets wrong, by kind, are in `varied-c7nbq.txt`.

**Arabic Speech Corpus news.** Transcripts of one speaker reading the news. The key is a transcript of what he said, with his slips and pause forms; about 5 words in 100 carry a real error. Shown in the table for completeness only.

**ClArTTS** (arXiv 2303.00069). 205 transcripts of a speech corpus recorded from one classical book. That book is in the training text of every system tested, ours included, so its numbers are not reported, and its rows were removed from the copies of the logs.

**Reviewed but not run by the lab.** The Fadel Tashkeela test: drawn from Tashkeela (GPL), and about 40% of its lines stand word for word in the Tashkeela training file that other systems learned from; SadeedDiac-25's classical part covers the same ground. It has been run since, and is in SCOREBOARD.md. CamelProp, a test of proper names (CC BY-SA according to its paper): suitable only as a side test of names. Not available: ATB3 (LDC, paid, non-commercial), MultiDiac, KSAA 2026 (key hidden), the Fanar poetry test (not released), Dia2 (gated, and not a test). NADI 2025 has no licence tag.

## Training text and the tests

Harakat and Harakat Mini were trained in three stages, each starting from the weights of the one before, and read the same text in all three. The second table counts the test lines that stand in the text of each stage: a line counts if it shares a run of 8 words with the text or, when it has only 4 to 7 words, stands in it whole. Letters only, hamza forms alike.

<!-- table: touched -->
| Stage | What it read | Pieces of text | Words |
| --: | --- | --: | --: |
| 1 | web text from FineWeb-2, and fully marked lines from Arabic Wikipedia and Wiktionary | 17,435,248 | 456,091,780 |
| 2 | more of FineWeb-2, modern and classical, and lines from Arabic Wikisource | 11,149,199 | 261,719,331 |
| 3 | text of the second stage, more of FineWeb-2, Wikisource and Wikipedia, and the grammar of Sibawayh | 13,295,271 | 311,849,217 |

| Test | Lines | in stage 1 | in stage 2 | in stage 3 | Harakat, words wrong, % | without those lines, % | Harakat Mini, words wrong, % | without those lines, % |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| 2026 test | 332 | 4 | 0 | 0 | 3.76 | 3.77 | 4.13 | 4.12 |
| WikiNews 2024 | 356 | 1 | 0 | 0 | 5.00 | 5.00 | 5.03 | 5.03 |
| WikiNews 2014 | 393 | 0 | 0 | 0 | 5.74 | 5.74 | 5.98 | 5.98 |
| Wild2MaxDiacs | 3,000 | 206 | 1 | 0 | 10.30 | 10.57 | 11.00 | 11.35 |
| PADT | 1,589 | 3 | 1 | 0 | 5.96 | 5.96 | 5.99 | 6.00 |
| CATT | 742 | 2 | 0 | 0 | 8.35 | 8.35 | 8.59 | 8.59 |
| SadeedDiac-25, modern part | 454 | 5 | 0 | 0 | 5.84 | 5.86 | 6.05 | 6.06 |
| SadeedDiac-25, classical part | 600 | 11 | 0 | 0 | 4.72 | 4.70 | 5.13 | 5.13 |
| Fadel's test | 2,500 | 78 | 470 | 0 | 5.10 | 4.99 | 5.54 | 5.41 |
<!-- end -->

WikiNewsMax has the text of WikiNews 2014. Test lines of one to three words are not counted: they stand whole in any large text. The numbers of the lines are in [lab.json](bench/results/lab.json), so the columns "without those lines" can be worked out again from [bench/scores/](bench/scores/).

**How the tests were kept out.** They are used only to measure, never to train. Before the third stage every line of its text was checked against every test, and lines that touched one were left out. Before the second, the new text was checked the same way, but not against Fadel's test, which the lab did not use then. What the first stage had read was found only afterwards.

**Where the text comes from.** FineWeb-2 is Arabic web text (ODC-By 1.0). The lines of Arabic Wikipedia, Wiktionary and Wikisource are under CC BY-SA 4.0, text by the contributors of each; those of Wikisource (<https://ar.wikisource.org>) are from the dump of 1 December 2026, without its Quran pages. The grammar of Sibawayh is the edition of <https://github.com/sibawayhi/kitab> (CC0). In the first two stages, lines that were fully marked kept their own marks, and a teacher marked the others: t2nb in the first, t3nb in the second. In the third, t3nb and a newer one, t4nb, together marked everything. No Tashkeela (GPL) was used, either in the two models or in their teachers, nor any model that learned from it, and no text under a non-commercial or research-only licence.

**What it shares with Tashkeela.** Tashkeela is a collection of public-domain classical books (hadith, fiqh, sira and more), mostly from al-Maktaba al-Shamila, and the same books are copied on many websites, Islamic libraries above all, and on Wikisource. Many of the lines above therefore share words with Tashkeela without coming from it. Of the classical web lines of the second stage, 27% share a run of 8 words with Tashkeela (443,643 of 1,656,580); of the modern web lines, 3%; of the fully marked Wikisource lines, 9% (28,097 of 303,871). These lines came from FineWeb-2 and Wikisource, not from Tashkeela, and none of the sites they come from looked like a copy of Tashkeela's files. The share was not measured for the partly marked web lines, or for the Wikisource lines that were partly marked or bare.

## Names in the logs

- `js-c7nbq-lead+j`: the previous Harakat, as it shipped (the network with the empty sign before a line and the guard, then the rules). `js-c7nbq+j`: the same without the empty sign before a line.
- `js-b9h+j`: the model before that (run b9nbq), as it shipped. `js-b9h`: without the rules. `js-b9g+j`: an earlier form of the guard. `b9nbq-packed`, `b9nbq-packed+j`: the same model run by the lab's Python code, without the guard.
- `b8nbq-packed`: an earlier model, also trained without Tashkeela. `b8q-packed`, `b8sq-packed`, `b7q`, `b6q`, `b5q`: earlier lab models, some of them trained with Tashkeela. `t1`, `t2`, `t1nb` to `t4nb`: the lab's large models (`nb`: without Tashkeela). HarakatLab is `t3nb` and `t4nb` together. None of these is released.
- `rawi-ensemble`, `rawi-v3-int8`: models of text2tashkeel. A `+j` after a rival's name means our rules were added to it; those rows are for reference only.
- `libtashkeel`, `bilstm`, `v3` (Tashkeel-v3), `catt-eo` and `catt-ed` (CATT's encoder-only and encoder-decoder models): other public systems, each run as its authors publish it.
- `old-harakat`: version 3.5.1 of this repository.

## The Quran

The Tanzil text is not used as a test of the network. The review of it found the text exact, and the lookup writes every quotation from it verbatim, so a score on it would measure the lookup. The lookup has its own test, `node engine/test_quran.mjs engine/quran-simple.txt`, which puts every verse and every run of 4, 5, 6 and 8 words through it, also typed without hamzas. Its output (`bench/results/quran-test.txt`): all 6,236 verses come out verbatim, 6,234 from their own place and 2 (15:5 and 80:32) from another verse with the same letters (23:43 and 79:33); the 112 first verses that Tanzil's file writes after a basmala come out exactly without it too; and no run comes out wrong.

The Quran text is the Tanzil Quran Text (Simple, version 1.1), Copyright (C) 2007-2026 Tanzil Project, CC BY 3.0, from <https://tanzil.net>, used unchanged with its notice.

سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ

Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
