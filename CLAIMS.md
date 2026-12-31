<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

# What we claim, and how to check it

This page is for anyone, a person or an AI, who wants to know whether what this repository says about Harakat and Harakat Mini is true. You need not take our word for any of it.

## The claims

<!-- table: claims -->
|  | What we say | Does it hold? |
| --: | --- | --- |
| 1 | The two models are one file each: Harakat, `engine/harakat.bin`, 2,516,161 bytes, SHA-256 `e3a298943a7c8300d9f8c27adbc535155c47f31323dc48df426f7c10268d843f`; Harakat Mini, `engine/harakat-mini.bin`, 1,146,933 bytes, SHA-256 `50943062b2d823571bf14176a66d18e16b12a177dbe7e0d767acf16cbb9ac508`. Every count here was made with them. | yes |
| 2 | The engine has no dependencies: it imports nothing but its own files. | yes |
| 3 | Harakat Mini is smaller than every one of the 24 other systems. (The next, Abdelsattar BiGRU, small, has 1,167,202 bytes.) | yes |
| 4 | No system that is smaller than Harakat is as accurate, on any of the ten tests. (Six are smaller.) | yes |
| 5 | No system under 10 MB is ahead of Harakat, or of Harakat Mini, on any of the eight tests that are not old books. (14 are under 10 MB.) | yes |
| 6 | Counted with other people's programs, on every test that is not old books, both get fewer words wrong than every other system under 10 MB. (12 counts, with the programs of QCRI, CAMeL Lab, Sadeed, CATT and text2tashkeel; on SadeedDiac-25 the count is of its modern part and its 146 lines of news. The smallest lead is 0.59 points, of Harakat Mini over BARQ on CATT; so small a lead may be chance.) | yes |
| 7 | On the 2026 test both are ahead of every system that we ran, of any size. (24 systems, the largest 1.6 GB.) | yes |
| 8 | So they are on Wild2MaxDiacs, with its six kinds of writing. | yes |
<!-- end -->

This table is not written by hand. [bench/scoreboard.py](bench/scoreboard.py) works every claim out from the counts, and the workflow [Check our claims](https://github.com/jeranaias/harakat/actions/workflows/claims.yml) fails if one of them stops being true. The systems and all numbers are in [SCOREBOARD.md](SCOREBOARD.md).

## Check them yourself

```sh
git clone https://github.com/jeranaias/harakat
cd harakat
pip install numpy

python bench/scoreboard.py --check   # the claims and tables, from the counts: a few seconds
python bench/check.py                # marks two tests here and counts them: a few minutes
python bench/check.py --all --wasm   # all eleven with the demo page's WebAssembly copy, ten times as fast: a few minutes
python bench/check.py --all          # all eleven with engine/harakat.js: an hour or more
```

`check.py` needs Python 3.10 or later and Node 18 or later. It fetches the tests from their publishers, compares their SHA-256, marks them with the engine in this repository and both models, and ends with an error if a single count differs by one word.

Without a computer of your own: the [latest runs](https://github.com/jeranaias/harakat/actions/workflows/claims.yml) show the same check on GitHub's machines, and in a fork you can start it yourself under Actions. "Run the other systems" does the same for the other systems.

| What | Where |
|---|---|
| The counts of Harakat and of Harakat Mini on every test, line by line | [bench/scores/harakat.json](bench/scores/harakat.json), [bench/scores/harakat-mini.json](bench/scores/harakat-mini.json) |
| The counts of the others, with the SHA-256 of their files and the run that made them | [bench/scores/](bench/scores/) |
| The tests: addresses and SHA-256 | [bench/tests.py](bench/tests.py) |
| The scorers, ours and six of other people | [bench/score.py](bench/score.py), [bench/scorers.py](bench/scorers.py) |
| The proof that our copies count as the originals do | [bench/check_scorers.py](bench/check_scorers.py) |
| How each other system is run | [bench/rivals.py](bench/rivals.py) |
| What others published, with sources | [bench/published.json](bench/published.json) |

## What a sceptic should ask

**Does your scorer favour Harakat?** It accepts both sides of the known quarrels of spelling, for every system. Where others published figures for a test, every system is also counted with the program that made those figures, and our copies of these programs are compared with the originals on every line. That is every test made by others but PADT. On all of them that are not old books, these programs put Harakat and Harakat Mini ahead of every other system under 10 MB. On old books both are behind BARQ and others, in our count and in theirs.

**You made the 2026 test yourselves.** Yes, so do not rely on it alone. An AI marked its key by written rules, and AI reviewers went over it. The author, who taught Arabic at the Defense Language Institute (DLI), checked 100 random words and found 99 right; no independent reader has checked the rest. The key was locked with SHA-256 before any system ran on the text. The text, both keys and every correction are in [bench/fresh-2026/](bench/fresh-2026/). The other nine rows were made by others. Two public tests are missing, and [SCOREBOARD.md](SCOREBOARD.md#not-here) says why.

**Did you make choices by looking at these tests?** Yes, so the lab is no stranger to them. Seven of the ten rows were its development tests from the start. The other three, the 2026 test, WikiNews 2014 and Fadel's test, were not, but on 30 December 2026 an earlier round of models was counted on all ten, and the round that made these two was planned with those results in hand. That round made three small models. The smallest became Harakat Mini and the largest Harakat, when the counts of all three were known. No test decided when their training stopped or which of their weights were kept, and nothing in the text that they were themselves trained on comes from a test (next question).

**Perhaps you ran the others badly.** They run as their makers publish them, at a fixed version, with their default settings. Where they publish a figure on one of these tests, ours stands next to it in [SCOREBOARD.md](SCOREBOARD.md#did-we-run-them-right). If a system drops digits or joins words, its marks are put back on the original letters, so that it loses nothing by that. All 24 were run a second time from scratch: 21 got the same counts to the last word, and two were within 0.1 points. Shakkala's 8-bit copy varies by up to 2.6 points from one machine to the next, and its better run is the one that counts here. If you know a better way to run one, open a pull request: GitHub runs it and shows the numbers.

**Did Harakat learn from the tests?** This you cannot check from outside, because the training text is not published. The lab compared all of it with every test:

<!-- table: read -->
The text that these two models themselves were trained on is the same, and it shares nothing with any of these tests: no run of 8 words, and no whole line of 4 to 7 words. The models that they grew from had read text that touches 4 of the 332 lines of the 2026 test, 207 of the 3,000 lines of Wild2MaxDiacs, 498 of the 2,500 lines of Fadel's test and 23 lines of the others. Words wrong without those lines, and with them in brackets: Harakat 3.77% (3.76%) on the 2026 test, 10.57% (10.30%) on Wild2MaxDiacs and 4.99% (5.10%) on Fadel's test; Harakat Mini 4.12% (4.13%) on the 2026 test, 11.35% (11.00%) on Wild2MaxDiacs and 5.41% (5.54%) on Fadel's test.
<!-- end -->

[RESULTS.md](RESULTS.md#training-text-and-the-tests) has the counts for every test, and [bench/results/lab.json](bench/results/lab.json) the numbers of the lines. The page [SCOREBOARD.md](SCOREBOARD.md#tests-that-some-systems-have-seen) says which other systems have seen a test.

## What we do not claim

- **Not the smallest program possible.** Harakat Mini is smaller than the 24 other systems on the scoreboard; a list of rules without a network can be smaller.
- **Not the best on old books.** Systems that learned from classical collections are ahead there.
- **Not the best ever published.** QCRI's model of 2025, among others, has better figures on news. It is not public. [SCOREBOARD.md](SCOREBOARD.md#figures-that-others-published) lists every published figure that is better than ours.
- **No longer:** the 2.29% character error rate of versions up to 3.5.1. It was measured on a test drawn from the same collection as the training text. See [Earlier versions](README.md#earlier-versions).

## What you cannot check from outside

- The everyday web text test in RESULTS.md: its sentences belong to other sites, so it is not published. No claim here rests on it.
- The 338 "clean" classical lines in RESULTS.md: which lines share words with Tashkeela was worked out in the lab. The scoreboard counts all 600 instead.
- That the key of the 2026 test was locked before the lab ran any system on the text: the time stands in the lab's own file. The other systems on the scoreboard ran on GitHub's machines on 30 December 2026, after the key had become public here on the 29th.
- The scores of HarakatLab and of the lab's other models that are not released (on the README, SCOREBOARD.md, RESULTS.md and the site): the programs here counted their marked text, but the models stay in the lab.
- What the models learned from, what that shares with the tests, and that no Tashkeela and no restricted text was used: this is the lab's word. The training code and the list of texts are not part of this repository.

Found something that is wrong? Please [open an issue](https://github.com/jeranaias/harakat/issues).

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
