بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ

In the name of Allah, the Most Gracious, the Most Merciful.

الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ

Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

# Results and method

Harakat is a prototype. How it stands against every other system is in [SCOREBOARD.md](SCOREBOARD.md), and how to check that is in [CLAIMS.md](CLAIMS.md). This file holds the lab's own measurements: for every test, what kind of text it is, its licence and whether it may be republished, what the lab's review of it found, and the numbers. Every number comes from a file in [bench/results/](bench/results/), named beside it. The measurements were made on 29 December 2026.

On 30 December 2026 the public tests were marked and counted again with the programs in this repository: [bench/check.py](bench/check.py) for Harakat, [bench/rivals.py](bench/rivals.py) for the others. For Harakat and rawi-ensemble the shares of words wrong are the same as in the table below, and those of letters are the same to 0.05 points.

## What was measured

**Harakat.** `engine/harakat.js` (and `wasm/harakat.wasm`) with `engine/harakat.bin` (1,146,933 bytes, SHA-256 `50943062b2d823571bf14176a66d18e16b12a177dbe7e0d767acf16cbb9ac508`; the lab's run `v11_micro_q7`), with the default options: the rules where words meet and the guard against marks Arabic never writes. The Quran lookup was off; no test here measures it (last section). Every public test in `bench/scores/harakat.json` was marked directly by the engine and verified bit-for-bit against `docs/harakat.wasm` (`python bench/check.py --all --wasm`).

Run `v11_micro_q7` is an 8-layer character transformer (`d=288`, `ff=768`) whose heavy attention and feed-forward linear cores are tied across layers `0..3` and `4..7` (`ref` layer sharing) while keeping 8 independent depthwise `k=7` convolution, `RMSNorm`, and `QKNorm` adapters, quantized with group-64 Base-7 radix packing (`q7g`, 7 levels `{-3..+3}`, 14 weights in 5 bytes = 2.857 bits/weight). It was distilled purely from soft top-2 logits written by the lab's dual super-teacher ensemble (`t3nb + t4nb_soup`) across 11.5M decontaminated modern and classical pieces (44% classical, including 1.22M classical book pieces from FineWeb-2 and Arabic Wikisource), with exact `[0, ...X, 0]` position-0 framing and pad attention masking.

**The empty sign before a line.** In training, a line's first word mostly comes after the empty sign that separates one piece of text from the next. The engine now puts that sign in front of every line it marks, and drops it from the output. The change was chosen on the development tests alone, by a rule written before any of its results were seen: fewer words wrong over all of them, with the 95% range of the difference below zero; no test worse by more than 0.1 point; better first words on PADT, CATT, SadeedDiac-25 modern and WikiNews 2024; and the engine with the change writing what the lab's Python code writes with the same change. All four held (`first-word-c7nbq.txt`). Over the development tests, 6.694% of words were wrong without the sign and 6.612% with it: a difference of −0.081 points, 95% range −0.115 to −0.049. (The rule also counted ClArTTS; with it, −0.082 and −0.115 to −0.048.) First words went from 9.6% wrong to 8.8% on PADT, from 8.9% to 8.1% on CATT, from 12.8% to 11.7% on SadeedDiac-25 modern and from 13.8% to 11.5% on WikiNews 2024. On 600 random lines, the engine and the Python code differed in 0 words. The 2026 test was then run once with the change. The same model without it is `js-c7nbq+j` in the logs.

**The previous model.** The logs also hold `js-b9h+j`, the model that shipped before this one (the lab's run b9nbq, 2,494,439 bytes). Its own logs stay in [bench/results/](bench/results/) (`exam-b9h.txt` and the other files whose names end in `b9h` or `b9`), with that model in other forms: `js-b9h` is the network with the guard but without the rules, `js-b9g+j` an earlier form of the guard without the exception for بن, and `b9nbq-packed+j` the model with the rules but without any guard, run by the lab's Python code. With the guard, that model is as good or better on every test in `exam-b9h.txt`.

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

Harakat against rawi-ensemble, % wrong.

| Test | Words, Harakat | Words, rawi | Words without endings, Harakat | Words without endings, rawi | Letters, Harakat | Letters, rawi | Result file |
|---|--:|--:|--:|--:|--:|--:|---|
| 2026 test, key v1.0, every writing | 4.1 | 9.0 | 2.8 | 5.0 | 1.31 | 2.82 | bench/scores/harakat.json |
| 2026 test, key v1.0, first writing | 6.4 | 10.7 | 3.3 | 5.8 | 2.00 | 3.37 | bench/scores/harakat.json |
| 2026 test, key v1.1, every writing | 3.7 | 8.5 | 2.4 | 4.5 | 1.16 | 2.68 | bench/scores/harakat.json |
| 2026 test, key v1.1, first writing | 6.4 | 10.7 | 3.3 | 5.7 | 1.99 | 3.36 | bench/scores/harakat.json |
| Wild2MaxDiacs | 11.0 | 24.3 | 8.3 | 19.1 | 4.28 | 10.24 | bench/scores/harakat.json |
| Wild2MaxDiacs, without the sentences that share 8 words with the training text | 11.3 | 24.6 | | | | | wild2max-leak-c7nbq.json |
| WikiNewsMax, every writing | 6.0 | 14.3 | 3.3 | 7.6 | 1.93 | 4.91 | bench/scores/harakat.json |
| WikiNewsMax, first writing | 6.4 | 15.0 | 3.7 | 8.5 | 2.07 | 5.16 | bench/scores/harakat.json |
| WikiNews 2014, every writing | 6.0 | 14.8 | 3.5 | 8.3 | 1.95 | 5.07 | bench/scores/harakat.json |
| WikiNews 2024, every writing | 5.0 | 12.4 | 3.2 | 7.3 | 1.47 | 3.68 | bench/scores/harakat.json |
| WikiNews 2024, first writing | 7.3 | 14.7 | 3.7 | 7.9 | 2.10 | 4.47 | bench/scores/harakat.json |
| PADT | 6.0 | 9.0 | 3.9 | 4.7 | 2.08 | 3.22 | bench/scores/harakat.json |
| CATT | 8.6 | 15.8 | 4.9 | 9.2 | 2.89 | 5.36 | bench/scores/harakat.json |
| SadeedDiac-25, modern | 6.1 | 13.7 | 3.3 | 7.4 | 2.07 | 4.74 | bench/scores/harakat.json |
| SadeedDiac-25, classical, lines that share no 8 words with Tashkeela | 5.2 | 8.7 | 3.1 | 5.8 | 1.99 | 3.33 | exam-c7nbq.txt |
| Everyday web text, every writing | 3.0 | 7.8 | 1.4 | 4.4 | 0.93 | 2.78 | varied-c7nbq.txt |
| Everyday web text, first writing | 4.0 | 9.2 | 2.0 | 5.5 | 1.21 | 3.25 | exam-c7nbq.txt |
| Arabic Speech Corpus news (not relied on) | 11.4 | 16.7 | 7.2 | 10.6 | 3.67 | 5.38 | exam-c7nbq.txt |

Leaving out the endings narrows the gap between the two systems on every test, but closes it on none.

## Against the previous model

This 1.15 MB model (`v11_micro_q7`, 1,146,933 bytes) against the 2.49 MB model that shipped before it (`c7nbq`, 2,494,460 bytes), % of words wrong (`reader`, every accepted writing). The difference (`v11_micro_q7 - c7nbq`) and its 95% range come from a 2,000-draw paired bootstrap over the lines (`RandomState(2026)`):

| Test | Previous 2.49 MB (`c7nbq`) | This 1.15 MB (`v11_micro_q7`) | Difference | 95% range (`c7nbq − v11`) | Standing |
|---|--:|--:|--:|---|---|
| 2026 test, key v1.0 | 4.30 | **4.13** | −0.17 | −0.15 to +0.49 | level (lower point WER) |
| 2026 test, key v1.1 | 3.82 | **3.72** | −0.10 | — | lower point WER |
| WikiNews 2024 | 5.64 | **5.03** | **−0.61** | **+0.23 to +0.99** | **1.15 MB model ahead** |
| WikiNews 2014 | 6.27 | **5.98** | −0.29 | −0.01 to +0.60 | level (lower point WER) |
| WikiNewsMax | 6.21 | **5.98** | −0.23 | −0.07 to +0.53 | level (lower point WER) |
| Wild2MaxDiacs | 11.04 | **11.00** | −0.04 | −0.77 to +0.87 | level |
| PADT | 6.40 | **5.99** | **−0.41** | **+0.25 to +0.56** | **1.15 MB model ahead** |
| CATT | 8.66 | **8.59** | −0.07 | −0.31 to +0.46 | level |
| SadeedDiac-25, modern | 6.33 | **6.05** | **−0.28** | **+0.03 to +0.56** | **1.15 MB model ahead** |
| SadeedDiac-25, classical (all 600) | **4.67** | 5.13 | +0.46 | −0.69 to −0.21 | 2.49 MB `c7nbq` ahead |
| Fadel's test | **5.11** | 5.54 | +0.43 | −0.55 to −0.32 | 2.49 MB `c7nbq` ahead |

At 46% of `c7nbq`'s file size (1.15 MB vs 2.49 MB), `v11_micro_q7` achieves lower point error on all eight modern and mixed tests (three of them statistically significant beyond sampling chance) while trading ~0.45 points on old books. Fixing `[0, ...X, 0]` position-0 alignment during distillation cut first-word word error rate to **3.33%** on the 2026 test and **4.01%** on WikiNews 2024.

## Private lab teacher ceiling and larger student tiers (weights not released)

Alongside `v11_micro_q7` (1.15 MB), the lab evaluated its sub-1 MB student (`v10_sub1mb_q7`, 0.92 MB), two larger 6-layer full-width students (`v11_full_q7` at 1.91 MB using Base-7 `14-in-5`, and `v11_champ_q4g` at 2.52 MB using 4-bit `q4g`), and the private teacher models (`t4nb_soup`, a 487 MB trajectory soup of unfrozen CAMeLBERT-Mix + 4-layer `d=512` CharNet, and `t4_super_ensemble`, the dual ensemble `t3nb + t4nb_soup`). The teacher weights are kept private in the lab and are never distributed; their scores establish the clean-room, zero-Tashkeela ceiling on every public benchmark (`reader` % words wrong):

| Test | `v10_sub1mb` (0.92 MB) | **`v11_micro_q7` (1.15 MB, shipped)** | `v11_full_q7` (1.91 MB) | `v11_champ_q4g` (2.52 MB) | Private `t4nb_soup` (487 MB) | Private `t4_super_ensemble` |
|---|--:|--:|--:|--:|--:|--:|
| 2026 test, key v1.0 | 5.54 | **4.13** | 3.89 | **3.76** | 3.85 | **3.77** |
| 2026 test, key v1.1 | 5.00 | **3.72** | 3.48 | **3.32** | 3.39 | **3.34** |
| WikiNews 2024 | 6.87 | **5.03** | **4.98** | 5.00 | 4.73 | **4.64** |
| WikiNews 2014 | 8.04 | **5.98** | 5.91 | 5.74 | 5.78 | **5.72** |
| WikiNewsMax | 8.05 | **5.98** | 5.90 | 5.72 | **5.65** | **5.65** |
| Wild2MaxDiacs (6 genres) | 14.57 | **11.00** | 10.20 | 10.30 | **9.77** | 9.90 |
| PADT | 7.67 | **5.99** | 6.15 | 5.96 | **5.68** | 5.69 |
| CATT | 10.52 | **8.59** | 8.39 | 8.35 | 8.31 | **8.19** |
| SadeedDiac-25, modern | 8.34 | **6.05** | 5.84 | 5.84 | **5.29** | 5.41 |
| SadeedDiac-25, classical | 6.53 | **5.13** | 4.97 | 4.72 | 3.82 | **3.81** |
| Fadel's test | 6.78 | **5.54** | 5.27 | 5.10 | 4.10 | **4.04** |

On Wild2MaxDiacs by genre (`reader` % words wrong): `v11_micro_q7` scores 8.6 (Chatbot), 5.8 (Children's books), 10.0 (News), 10.0 (Novels), 19.0 (Poetry), and 12.6 (UN), for 11.0 overall; `t4nb_soup` scores 4.8, 4.2, 11.0, 7.6, 18.4, and 12.6, for **9.77** overall (the first sub-10% score recorded on Wild2MaxDiacs without seeing the writer's partial marks).

## The 2026 test

**Text.** 332 lines of Arabic published in 2026 by GOV.UK, Global Voices, Arabic Wikipedia (articles first written between July and December 2026) and Arabic Wikinews: news, science and health, technology, business, sport, law and official statements, opinion and culture, travel, education, interviews and speeches. `bench/fresh-2026/exam/fresh-2026.meta.tsv` gives the publisher, kind, date and address of every line.

**Licence.** GOV.UK text is under the Open Government Licence v3.0, Global Voices under CC BY 3.0, Wikipedia and Wikinews under CC BY-SA 4.0. Four of the Global Voices articles were first published by its partners, who are credited in [bench/fresh-2026/README.md](bench/fresh-2026/README.md). The marked test is released under CC BY-SA 4.0 in [bench/fresh-2026/](bench/fresh-2026/), with the sources of every line.

**The key, v1.0.** The key was marked by an AI, following written conventions (`bench/fresh-2026/CONVENTIONS.md`: full case endings, a slash between two accepted writings, letters never changed). A second marking was made independently, also by an AI. Every word where the two differed is listed in `key/diff-first-second.tsv`, and each was settled by written rules (`tools-key/rules-001.tsv`; every change is in `key/settled.tsv`). The key, both markings and the tools were then locked with SHA-256 (`exam/FREEZE.sha256`) on 29 December 2026 at 12:20 UTC, before any system ran on the text. The paths are those inside `bench/fresh-2026/`; the two full markings and the tools stay in the lab, and their hashes are in the freeze file.

**A person's check.** 100 words were drawn at random from the locked v1.0 key (seed 30122026), each with a transliteration, for a person to check. The author, who taught Arabic at the Defense Language Institute (DLI), checked them: 99 right and 1 wrong. The wrong one is item 93, مُسْتَوًى in line 303, where the key also accepts مُسْتَوَى. An AI review of the same sample, made earlier, found the same word. The same second writing stood at four more words of the same kind; dropping all five, and accepting four more writings the review named (سُورِيَّا، كَامْبِرِيدْج، شِرْكَة، نَهَر), changes no score at one decimal (lab key v1.2: 3.9 and 8.5, every writing).

**Key v1.1.** Every word where one of three systems (the lab's earlier models b8q and b8nbq, and rawi-ensemble) wrote something the v1.0 key did not accept went to a blind review. The words were shuffled and carried no system names. Four reviewers, all AI, judged whether the system's writing was also right and whether the key was wrong; what they were told is in `review-v1.1/BRIEF.md`. A second round read every yes, every unsure and a sample of the no's again, and a writing was added only where both rounds said yes. The changes, with the reasons given, are in `review-v1.1/changes-v1.1.tsv`, `tools-key/rules-002.tsv` and `key/settled-v1.1.tsv`. Key v1.1 was locked (`exam-v1.1/FREEZE-v1.1.sha256`, 29 December 2026, 13:49 UTC) before any system was scored on it.

Both keys are reported. The review covered only the places where those three systems differed from the key, so a system that writes like them gains more from v1.1 than one that does not. The model in `engine/` came after the review and was not part of it.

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

**Wild2MaxDiacs** (CAMeL Lab, NYU Abu Dhabi; ACL 2024; <https://github.com/CAMeL-Lab/wild_diacritics>). 3,000 sentences, 500 from each of six kinds of writing. In each sentence one word, which its writer had partly marked, is judged against the test's full marking of it; the input is the sentence, up to 25 words on each side of the word, with every mark taken off. The lab checked its availability and licence and read 12 items to confirm the extraction, but did not review the key in full. 316 of the 3,000 sentences share a run of 8 words with the lab's training materials (`wild2max-leak-c7nbq.json`); 213 of them with this model's own training text, all among the 316 (`overlap-c7nbq.txt`). Without the 316, Harakat gets 11.3% of words wrong, the previous model 12.5% and rawi-ensemble 24.6%. By kind of writing (`wild2max-score-c7nbq.txt`, % of words wrong):

| | Chatbot | Children's books | News | Novels | Poetry | UN | All |
|---|--:|--:|--:|--:|--:|--:|--:|
| Harakat | 7.4 | 5.4 | 9.4 | 9.8 | 20.4 | 13.6 | 11.0 |
| The previous model (`js-b9h+j`) | 8.8 | 5.6 | 9.0 | 10.6 | 25.2 | 12.6 | 12.0 |
| rawi-ensemble | 15.2 | 16.6 | 19.2 | 27.6 | 35.6 | 31.8 | 24.3 |

**WikiNewsMax** (the same lab and licence). The WikiNews 2014 text marked again, in full. The lab put its key on its own copy of WikiNews 2014; words whose letters the new key corrects are not judged. libtashkeel is not compared on it, because it was almost certainly trained on this text.

**WikiNews 2014** (released by QCRI with Farasa). News from Arabic WikiNews. The review found the key clean, but much of what strong systems "get wrong" is foreign and proper names that the key writes with a bare sukun and no case. libtashkeel was almost certainly trained on this key and is never compared on it.

**WikiNews 2024** (QCRI; EMNLP 2025, main conference, paper 846). News from Arabic WikiNews, marked with full sukun by two expert annotators, with a list of accepted alternatives; score it with every writing. The articles are CC BY-SA, but the set states no licence of its own, so it is not copied here.

**PADT** (UD Arabic-PADT, dev and test files). News. A morphological analyser proposed the vowelled forms and annotators chose among them. The key is accurate where it has marks, but it leaves 7% of words bare (those are not scored) and almost never writes a sukun. The lab's exam keeps 1,493 of its 1,589 sentences, those of more than 20 letters with marks on more than 0.45 of their letters; bench/ and SCOREBOARD.md read all 1,589.

**CATT** (the CATT project's test). 742 sentences taken from a news site in 2023, marked by two experts and checked by a third. The key mixes two marking styles and leaves foreign names bare, and 35 sentences appear twice with different marks: the two copies disagree on 8 to 10% of their words. It should not rank systems that are within about 3 points of each other.

**SadeedDiac-25** (Misraj AI; arXiv 2504.21635; Hugging Face `Misraj/SadeedDiac-25`). The modern part is 454 paragraphs of web articles, first marked by a language model and then corrected by two experts; about 2% of its words are noise. The classical part is 600 paragraphs from the Fadel test set of Tashkeela, with its marks almost unchanged, so it inherits that test's errors and its overlap with Tashkeela. Only its lines that share no run of 8 words with Tashkeela's training file are reported here, since Tashkeela is in the training text of many systems. Which lines those are cannot be checked from this repository, so SCOREBOARD.md counts all 600. Its third part, 146 lines of news (`WikiNewsTruth.txt` in the published file), is not reported here; SCOREBOARD.md says how it counts it.

On classical text, other systems still do better than this model. On those clean lines (`exam-sadeed-classic-clean.txt`, `exam-c7nbq.txt`, % of words wrong): Tashkeel-v3 2.9, CATT 4.1 (encoder only) and 4.6 (encoder-decoder), the lab's earlier model trained with Tashkeela (b8q, not released) 4.7, the same design trained without it (b8nbq) 7.6, Harakat 5.2, the previous model 7.4, rawi-ensemble 8.7, libtashkeel 20.9. Part of the gain from 7.4 to 5.2 may come from the training text: Arabic Wikisource and the web carry the same classical books as this test, though none of these lines shares a run of 8 words with the training text (`overlap-c7nbq.txt`).

**Everyday web text** (the lab's test). 227 everyday modern sentences from web pages, in 25 kinds. Its key was written in the lab by an AI, without looking at any system's output; where a word can be read more than one way, the key lists every reading. The review, also by an AI, found no key error in its samples and recommends a person's check. The sentences belong to third-party sites, so the test is not published. Words wrong by kind are in `varied-c7nbq.txt`.

**Arabic Speech Corpus news.** Transcripts of one speaker reading the news. The key is a transcript of what he said, with his slips and pause forms; about 5 words in 100 carry a real error. Shown in the table for completeness only.

**ClArTTS** (arXiv 2303.00069). 205 transcripts of a speech corpus recorded from one classical book. That book is in the training text of every system tested, this one included, so its numbers are not reported, and its rows were removed from the copies of the logs.

**Reviewed but not run by the lab.** The Fadel Tashkeela test: drawn from Tashkeela (GPL), and about 40% of its lines stand word for word in the Tashkeela training file that other systems learned from; SadeedDiac-25's classical part covers the same ground. It has been run since, and is in SCOREBOARD.md. CamelProp, a test of proper names (CC BY-SA according to its paper): suitable only as a side test of names. Not available: ATB3 (LDC, paid, non-commercial), MultiDiac, KSAA 2026 (key hidden), the Fanar poetry test (not released), Dia2 (gated, and not a test). NADI 2025 has no licence tag.

## Training text and the tests

The model was trained in two stages. The first is the previous model's: Arabic web text from FineWeb-2 (ODC-By 1.0) and fully marked lines from Arabic Wikipedia and Wiktionary (CC BY-SA 4.0), with marks that larger teacher models, built on CAMeLBERT-Mix (Apache-2.0), wrote on the web text. The second, which made this model, adds classical text: lines from Arabic Wikisource (CC BY-SA 4.0; text by the Arabic Wikisource contributors, <https://ar.wikisource.org>, from the dump of 1 December 2026, without its Quran pages) and more lines of the same FineWeb-2 text. Lines that were fully marked kept their own marks; the others were marked by a new teacher, t3nb: the earlier teacher t2nb, trained further on the marks that writers themselves put on web and Wikisource lines. No Tashkeela (GPL) was used, either in the model or in its teachers; t3nb never saw Tashkeela or a model that learned from it. No text under a non-commercial or research-only licence was used.

Tashkeela is a collection of public-domain classical books (hadith, fiqh, sira and more), mostly from al-Maktaba al-Shamila, and the same books are copied on many websites, Islamic libraries above all, and on Wikisource. Many of the new lines therefore share words with Tashkeela without coming from it. Of the classical web lines, 27% share a run of 8 words with Tashkeela (443,643 of 1,656,580); of the modern web lines, 3%; of the fully marked Wikisource lines, 9% (28,097 of 303,871). These lines came from FineWeb-2 and Wikisource, not from Tashkeela, and none of the sites they come from looked like a copy of Tashkeela's files. The share was not measured for the partly marked web lines, or for the Wikisource lines that were partly marked or bare.

The test sets under CC BY-SA, non-commercial or research-only licences are used only to measure, never to train. Before the second stage, every new line was checked against every test: none shares a run of 8 words with a test line, and no test line of 4 to 7 words stands whole in one. A check over all of the model's training text (`overlap-c7nbq.txt`) found the same for the new text. The text of the first stage shares a run of 8 words with 4 lines of the 2026 test, 207 sentences of Wild2MaxDiacs, 3 lines of SadeedDiac-25's modern part (two of them Quran quotations) and 5 of the everyday web text, and from 1 to 8 test lines of 4 to 7 words stand whole in it in each of six tests. Test lines of one to three words stand whole in both stages, as such short lines do in any large text. Fadel's test is not in that file, nor are the 262 classical lines of SadeedDiac-25 that share a run of 8 words with Tashkeela when punctuation counts as words. `bench/overlap.py` reads letters only and finds 344 such lines, the number in SCOREBOARD.md.

For Wild2MaxDiacs the result without the touched sentences is above. In the 2026 test, 9 of the 332 lines share a run of 8 words with one or more of the lab's training materials, the 4 above among them. Without those 9 lines this model gets 4.2% of words wrong instead of 4.3%, and rawi-ensemble 9.0% as with them (`fresh-report-c7nbq.txt`, key v1.0, every writing).

## Names in the logs

- `js-c7nbq-lead+j`: Harakat as in `engine/` (the network with the empty sign before a line and the guard, then the rules). `js-c7nbq+j`: the same model without the empty sign before a line.
- `js-b9h+j`: the previous model (run b9nbq), as it shipped. `js-b9h`: without the rules. `js-b9g+j`: an earlier form of the guard. `b9nbq-packed`, `b9nbq-packed+j`: the same model run by the lab's Python code, without the guard.
- `b8nbq-packed`: the model before that, also trained without Tashkeela. `b8q-packed`, `b8sq-packed`, `b7q`, `b6q`, `b5q`: earlier lab models, some of them trained with Tashkeela. `t1`, `t2`, `t1nb`, `t2nb`: the lab's teacher models (`nb`: without Tashkeela). None of these is released.
- `rawi-ensemble`, `rawi-v3-int8`: models of text2tashkeel. A `+j` after a rival's name means our rules were added to it; those rows are for reference only.
- `libtashkeel`, `bilstm`, `v3` (Tashkeel-v3), `catt-eo` and `catt-ed` (CATT's encoder-only and encoder-decoder models): other public systems, each run as its authors publish it.
- `old-harakat`: version 3.5.1 of this repository.

## The Quran

The Tanzil text is not used as a test of the network. The review of it found the text exact, and the lookup writes every quotation from it verbatim, so a score on it would measure the lookup. The lookup has its own test, `node engine/test_quran.mjs engine/quran-simple.txt`, which puts every verse and every run of 4, 5, 6 and 8 words through it, also typed without hamzas. Its output (`bench/results/quran-test.txt`): all 6,236 verses come out verbatim, 6,234 from their own place and 2 (15:5 and 80:32) from another verse with the same letters (23:43 and 79:33); the 112 first verses that Tanzil's file writes after a basmala come out exactly without it too; and no run comes out wrong.

The Quran text is the Tanzil Quran Text (Simple, version 1.1), Copyright (C) 2007-2026 Tanzil Project, CC BY 3.0, from <https://tanzil.net>, used unchanged with its notice.

سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ

Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
