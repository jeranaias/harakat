بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ

In the name of Allah, the Most Gracious, the Most Merciful.

الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ

Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

# Results and method

Harakat is a prototype. This file gives, for every test it was measured on, what kind of text the test is, its licence and whether it may be republished, what the lab's review of the test found, and the numbers. Every number comes from a file in [bench/results/](bench/results/), named beside it. The measurements were made on 29 December 2026.

## What was measured

**Harakat.** `engine/harakat.js` with `engine/harakat.bin` (2,494,439 bytes; the lab's run b9nbq, packed at 4 bits a weight), with the default options: the rules where words meet and the guard against marks Arabic never writes. The Quran lookup was off; no test here measures it (last section). In the logs this is `js-b9h+j`. The lab ran it through its own copy of the engine; the copy in `engine/` writes the same text byte for byte, as checked on the 2026 test and on WikiNews 2024 with `node engine/mark.mjs --no-quran`.

The logs also hold the same model in other forms, for comparison: `js-b9h` is the network with the guard but without the rules, `js-b9g+j` an earlier form of the guard without the exception for بن, and `b9nbq-packed+j` the model with the rules but without any guard, run by the lab's Python code. With the guard, Harakat is as good or better on every test in `exam-b9h.txt`.

**The rival.** rawi-ensemble: `rawi_ensemble.int8.onnx`, 4,943,114 bytes, SHA-256 `bceeed6a1a4e897ee5bec37502ea327b20927595a9d92e82ff1f885c50e282d0`, from text2tashkeel by TigreGotico (Apache-2.0; <https://github.com/TigreGotico/text2tashkeel>, commit bf263a3, version 6.1.0a3; the model from <https://huggingface.co/TigreGotico/rawi>). It was run as its authors publish it: `Diacritizer('rawi-ensemble').diacritize(line)` on every line with the marks taken off. Its output was scored as it came, without our rules.

Other systems appear in some logs; see *Names in the logs* at the end.

## How a word is counted

- Each system gets every test line with its marks taken off, and writes them back.
- A word counts as wrong if any of its marks is wrong, the ending included.
- Where a key allows two writings, either counts. "Every writing" in the tables means this count; "first writing" means only the key's first writing counts.
- Letters the key leaves bare are not judged. A sukun and no mark count the same. A bare letter before the long vowel that already spells its sound, and a bare plain alef, are not counted wrong.
- Where the public keys disagree with one another, both writings count, for every system: the sukun of a word read alone or the connecting vowel before a joining alef (قَرَّرَتْ / قَرَّرَتِ الشَّرِكَةُ), and the article's helping kasra on the lam or on the alef (الِاسْتِقْلَالُ / الْاِسْتِقْلَالُ).
- "Letters wrong" is the share of judged letters with a wrong mark. "No endings" leaves out the last letter of every word. The 95% ranges in the logs come from 400 resamples of the lines.
- The scorer is [bench/score.py](bench/score.py), the lab's scorer with its own command line. On the 2026 test it gives the numbers of the lab's logs exactly, for both keys and both systems.
- The logs also have a "strict" column: text2tashkeel's own scorer (its `benchmarks/suite.py`, Apache-2.0), which judges every letter, including those the key leaves bare. It is not used in the tables here.

## All numbers

Harakat against rawi-ensemble, % wrong. "pending" marks a figure not yet measured.

| Test | Words, Harakat | Words, rawi | Words without endings, Harakat | Words without endings, rawi | Letters, Harakat | Letters, rawi | Result file |
|---|--:|--:|--:|--:|--:|--:|---|
| 2026 test, key v1.0, every writing | 5.1 | 9.0 | 3.4 | 5.0 | 1.62 | 2.82 | exam-b9h.txt |
| 2026 test, key v1.0, first writing | 7.7 | 10.7 | 4.0 | 5.8 | 2.44 | 3.37 | exam-b9h.txt |
| 2026 test, key v1.1, every writing | pending | 8.5 | pending | 4.5 | pending | 2.68 | exam-fresh-2026v11.txt |
| 2026 test, key v1.1, first writing | pending | 10.7 | pending | 5.7 | pending | 3.36 | exam-fresh-2026v11.txt |
| Wild2MaxDiacs | 12.0 | 24.3 | 8.8 | 19.1 | 4.68 | 10.24 | exam-b9h.txt |
| Wild2MaxDiacs, without the sentences that share 8 words with the training text | pending | 24.6 | | | | | wild2max-leak-b9.json |
| WikiNewsMax, every writing | 6.9 | 14.3 | 3.9 | 7.6 | 2.22 | 4.91 | exam-b9h.txt |
| WikiNewsMax, first writing | 7.5 | 15.0 | 4.5 | 8.5 | 2.41 | 5.16 | exam-b9h.txt |
| WikiNews 2014, every writing | pending | 14.8 | pending | 8.3 | pending | 5.07 | exam-b9nbq-packed.txt |
| WikiNews 2024, every writing | 6.1 | 12.4 | 3.5 | 7.3 | 1.75 | 3.68 | exam-b9h.txt |
| WikiNews 2024, first writing | 8.2 | 14.7 | 4.2 | 7.9 | 2.35 | 4.47 | exam-b9h.txt |
| PADT | 6.6 | 9.0 | 3.9 | 4.7 | 2.33 | 3.22 | exam-b9h.txt |
| CATT | 10.2 | 15.8 | 5.9 | 9.2 | 3.47 | 5.36 | exam-b9h.txt |
| SadeedDiac-25, modern | 6.8 | 13.7 | 3.6 | 7.4 | 2.30 | 4.74 | exam-b9h.txt |
| SadeedDiac-25, classical, lines that share no 8 words with Tashkeela | 7.4 | 8.7 | 4.6 | 5.8 | 2.90 | 3.33 | exam-b9h.txt |
| Everyday web text, every writing | 3.6 | 7.8 | 1.8 | 4.4 | 1.12 | 2.78 | varied-b9h.txt |
| Everyday web text, first writing | 4.5 | 9.2 | 2.3 | 5.5 | 1.42 | 3.25 | exam-b9h.txt |
| Arabic Speech Corpus news (not relied on) | 12.2 | 16.7 | 7.8 | 10.6 | 3.95 | 5.38 | exam-b9h.txt |

Leaving out the endings narrows the gap between the two systems on every test, but closes it on none.

## The 2026 test

**Text.** 332 lines of Arabic published in 2026 by GOV.UK, Global Voices, Arabic Wikipedia (articles first written between July and December 2026) and Arabic Wikinews: news, science and health, technology, business, sport, law and official statements, opinion and culture, travel, education, interviews and speeches. `bench/fresh-2026/exam/fresh-2026.meta.tsv` gives the publisher, kind, date and address of every line.

**Licence.** GOV.UK text is under the Open Government Licence v3.0, Global Voices under CC BY 3.0, Wikipedia and Wikinews under CC BY-SA 4.0. Four of the Global Voices articles were first published by its partners, who are credited in [bench/fresh-2026/README.md](bench/fresh-2026/README.md). The marked test is released under CC BY-SA 4.0 in [bench/fresh-2026/](bench/fresh-2026/), with the sources of every line.

**The key, v1.0.** The key was marked by an AI, following written conventions (`bench/fresh-2026/CONVENTIONS.md`: full case endings, a slash between two accepted writings, letters never changed). A second marking was made independently, also by an AI. Every word where the two differed is listed in `key/diff-first-second.tsv`, and each was settled by written rules (`tools-key/rules-001.tsv`; every change is in `key/settled.tsv`). The key, both markings and the tools were then locked with SHA-256 (`exam/FREEZE.sha256`) on 29 December 2026 at 12:20 UTC, before any system ran on the text. The paths are those inside `bench/fresh-2026/`; the two full markings and the tools stay in the lab, and their hashes are in the freeze file.

**A person's check.** 100 words were drawn at random from the locked v1.0 key (seed 30122026), each with a transliteration, for a person to check. The author, who taught Arabic at the Defense Language Institute (DLI), checked them: 99 right and 1 wrong. An AI review of the same sample, made earlier, also found 99 right and 1 wrong. The word it found wrong is مُسْتَوًى in line 303, where the key also accepts مُسْتَوَى. The same second writing stood at four more words of the same kind; dropping all five, and accepting four more writings the review named (سُورِيَّا، كَامْبِرِيدْج، شِرْكَة، نَهَر), changes no score at one decimal (lab key v1.2: 4.5 and 8.5, every writing).

**Key v1.1.** Every word where one of three systems (the lab's earlier models b8q and b8nbq, and rawi-ensemble) wrote something the v1.0 key did not accept went to a blind review. The words were shuffled and carried no system names. Four reviewers, all AI, judged whether the system's writing was also right and whether the key was wrong; what they were told is in `review-v1.1/BRIEF.md`. A second round read every yes, every unsure and a sample of the no's again, and a writing was added only where both rounds said yes. The changes, with the reasons given, are in `review-v1.1/changes-v1.1.tsv`, `tools-key/rules-002.tsv` and `key/settled-v1.1.tsv`. Key v1.1 was locked (`exam-v1.1/FREEZE-v1.1.sha256`, 29 December 2026, 13:49 UTC) before any system was scored on it.

Both keys are reported. The review covered only the places where those three systems differed from the key, so a system that writes like them gains more from v1.1 than one that does not. The model in `engine/` came after the review and was not part of it.

**Review verdict.** None: the review that made key v1.1 takes its place.

**Other systems on the 2026 test**, % of words wrong, every writing (`exam-fresh-2026.txt` for key v1.0, `exam-fresh-2026v11.txt` for key v1.1):

| System | Key v1.0 | Key v1.1 |
|---|--:|--:|
| rawi-v3-int8 (text2tashkeel) | 9.0 | 8.4 |
| Tashkeel-v3 (`v3`) | 13.2 | 13.0 |
| CATT, encoder-decoder (`catt-ed`) | 13.4 | 12.9 |
| CATT, encoder only (`catt-eo`) | 14.7 | 14.4 |
| libtashkeel | 18.8 | 18.5 |
| `bilstm` | 30.2 | 30.0 |
| Harakat 3.5.1, the earlier version of this repository (`old-harakat`) | 45.2 | 45.1 |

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

**Wild2MaxDiacs** (CAMeL Lab, NYU Abu Dhabi; ACL 2024; <https://github.com/CAMeL-Lab/wild_diacritics>). 3,000 sentences, 500 from each of six kinds of writing. In each sentence one word, which its writer had partly marked, is judged against the test's full marking of it; the input is the sentence, up to 25 words on each side of the word, with every mark taken off. The lab checked its availability and licence and read 12 items to confirm the extraction, but did not review the key in full. 316 of the 3,000 sentences share a run of 8 words with our training text (`wild2max-leak-b9.json`). Without them, the same model without the guard gets 12.6% of words wrong and rawi-ensemble 24.6%; the figure with the guard is pending. By kind of writing (`wild2max-score-b9h.txt`, % of words wrong):

| | Chatbot | Children's books | News | Novels | Poetry | UN | All |
|---|--:|--:|--:|--:|--:|--:|--:|
| Harakat | 8.8 | 5.6 | 9.0 | 10.6 | 25.2 | 12.6 | 12.0 |
| rawi-ensemble | 15.2 | 16.6 | 19.2 | 27.6 | 35.6 | 31.8 | 24.3 |

**WikiNewsMax** (the same lab and licence). The WikiNews 2014 text marked again, in full. The lab put its key on its own copy of WikiNews 2014; words whose letters the new key corrects are not judged. libtashkeel is not compared on it, because it was trained on this text.

**WikiNews 2014** (released by QCRI with Farasa). News from Arabic WikiNews. The review found the key clean, but much of what strong systems "get wrong" is foreign and proper names that the key writes with a bare sukun and no case. libtashkeel was almost certainly trained on this key and is never compared on it.

**WikiNews 2024** (QCRI; EMNLP 2025, main conference, paper 846). News from Arabic WikiNews, marked with full sukun by two expert annotators, with a list of accepted alternatives; score it with every writing. The articles are CC BY-SA, but the set states no licence of its own, so it is not copied here.

**PADT** (UD Arabic-PADT, dev and test files). News. A morphological analyser proposed the vowelled forms and annotators chose among them. The key is accurate where it has marks, but it leaves 7% of words bare (those are not scored) and almost never writes a sukun.

**CATT** (the CATT project's test). 742 sentences taken from a news site in 2023, marked by two experts and checked by a third. The key mixes two marking styles and leaves foreign names bare, and 35 sentences appear twice with different marks: the two copies disagree on 8 to 10% of their words. It should not rank systems that are within about 3 points of each other.

**SadeedDiac-25** (Misraj AI; arXiv 2504.21635; Hugging Face `Misraj/SadeedDiac-25`). The modern part is 454 paragraphs of web articles, first marked by a language model and then corrected by two experts; about 2% of its words are noise. The classical part is 600 paragraphs from the Fadel test set of Tashkeela, with its marks almost unchanged, so it inherits that test's errors and its overlap with Tashkeela. Only its lines that share no run of 8 words with Tashkeela's training file are reported here, since Tashkeela is in the training text of many systems.

Classical text is where this model does least well. On those clean lines (`exam-sadeed-classic-clean.txt`, `exam-b9h.txt`, % of words wrong): Tashkeel-v3 2.9, CATT 4.1 (encoder only) and 4.6 (encoder-decoder), the lab's earlier model trained with Tashkeela (b8q, not released) 4.7, the same design trained without it (b8nbq) 7.6, Harakat 7.4, rawi-ensemble 8.7, libtashkeel 20.9. Without Tashkeela, the model loses accuracy on classical text.

**Everyday web text** (the lab's test). 227 everyday modern sentences from web pages, in 25 kinds. Its key was written in the lab by an AI, without looking at any system's output; where a word can be read more than one way, the key lists every reading. The review, also by an AI, found no key error in its samples and recommends a person's check. The sentences belong to third-party sites, so the test is not published. Words wrong by kind are in `varied-b9h.txt`.

**Arabic Speech Corpus news.** Transcripts of one speaker reading the news. The key is a transcript of what he said, with his slips and pause forms; about 5 words in 100 carry a real error. Shown in the table for completeness only.

**ClArTTS** (arXiv 2303.00069). 205 transcripts of a speech corpus recorded from one classical book. That book is in the training text of every system tested, this one included, so its numbers are not reported, and its rows were removed from the copies of the logs.

**Reviewed but not run.** The Fadel Tashkeela test: drawn from Tashkeela (GPL), and about 40% of its lines stand word for word in the Tashkeela training file that other systems learned from; SadeedDiac-25's classical part covers the same ground. CamelProp, a test of proper names (CC BY-SA according to its paper): suitable only as a side test of names. Not available: ATB3 (LDC, paid, non-commercial), MultiDiac, KSAA 2026 (key hidden), the Fanar poetry test (not released), Dia2 (gated, and not a test). NADI 2025 has no licence tag.

## Training text and the tests

The model was trained on Arabic web text from FineWeb-2 (ODC-By 1.0) and on fully marked lines from Arabic Wikipedia and Wiktionary (CC BY-SA 4.0). It learned from those lines and from marks that larger teacher models, built on CAMeLBERT-Mix (Apache-2.0), wrote on the web text. No Tashkeela (GPL) was used, either in the model or in its teachers, and no text under a non-commercial or research-only licence.

The test sets under CC BY-SA, non-commercial or research-only licences are used only to measure, never to train. Before training, every training line that shared a run of 8 words with a test line was dropped. Wild2MaxDiacs and the 2026 test came after that, so their overlap was measured instead. For Wild2MaxDiacs the result is above. In the 2026 test, 9 of the 332 lines share a run of 8 words with the lab's training materials; leaving them out moved the scores of the systems measured at the time by 0.1 point or less (`fresh-report.txt`, made with earlier lab models; the check for this model is pending).

## Names in the logs

- `js-b9h+j`: Harakat as in `engine/` (the network with the guard, then the rules). `js-b9h`: without the rules. `js-b9g+j`: an earlier form of the guard. `b9nbq-packed`, `b9nbq-packed+j`: the same model run by the lab's Python code, without the guard.
- `b8nbq-packed`: the previous model, also trained without Tashkeela. `b8q-packed`, `b8sq-packed`, `b7q`, `b6q`, `b5q`: earlier lab models, some of them trained with Tashkeela. `t1`, `t2`, `t1nb`, `t2nb`: the lab's teacher models (`nb`: without Tashkeela). None of these is released.
- `rawi-ensemble`, `rawi-v3-int8`: models of text2tashkeel. A `+j` after a rival's name means our rules were added to it; those rows are for reference only.
- `libtashkeel`, `bilstm`, `v3` (Tashkeel-v3), `catt-eo` and `catt-ed` (CATT's encoder-only and encoder-decoder models): other public systems, each run as its authors publish it.
- `old-harakat`: version 3.5.1 of this repository.

## The Quran

The Tanzil text is not used as a test of the network. The review of it found the text exact, and the lookup writes every quotation from it verbatim, so a score on it would measure the lookup. The lookup has its own test, `node engine/test_quran.mjs engine/quran-simple.txt`, which puts every verse and every run of 4, 5, 6 and 8 words through it, also typed without hamzas. Its output (`bench/results/quran-test.txt`): all 6,236 verses come out verbatim, 6,234 from their own place and 2 from another verse with the same letters, and no run comes out wrong.

The Quran text is the Tanzil Quran Text (Simple, version 1.1), Copyright (C) 2007-2026 Tanzil Project, CC BY 3.0, from <https://tanzil.net>, used unchanged with its notice.

سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ

Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
