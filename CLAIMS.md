<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

# What we claim, and how to check it

This page is for anyone, a person or an AI, who wants to know whether what this repository says about Harakat is true. You need not take our word for any of it.

## The claims

<!-- table: claims -->
|  | What we say | Does it hold? |
| --: | --- | --- |
| 1 | The model is one file of 2,494,460 bytes, `engine/harakat.bin`, SHA-256 `f879fb92c0033e0b83bca5dee7f64eca8ac0f74b08ee2cca4dab1fecb43c6242`, and every count here was made with it. | yes |
| 2 | The engine has no dependencies: it imports nothing but its own files. | yes |
| 3 | In our count, no smaller system that we found is as accurate, on any of the ten tests. (6 are smaller. Fadel's program, which accepts only the writing of the test's key (a sukun where two words meet, for one), puts four of them ahead on Fadel's test.) | yes |
| 4 | No system under 10 MB is ahead of Harakat on any of the eight tests that are not old books. (14 are under 10 MB.) | yes |
| 5 | Counted with other people's programs, on every test that is not old books, Harakat gets fewer words wrong than every other system under 10 MB. (12 counts, with the programs of QCRI, CAMeL Lab, Sadeed, CATT and text2tashkeel; on SadeedDiac-25 the count is of its modern part and its 146 lines of news. The smallest lead is 0.35 points, over BARQ on WikiNews 2024; so small a lead may be chance.) | yes |
| 6 | On the 2026 test Harakat is ahead of every system that we ran, of any size. (24 systems, the largest 1.6 GB.) | yes |
| 7 | So it is on Wild2MaxDiacs, with its six kinds of writing. | yes |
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
python bench/check.py --all          # all eleven with engine/harakat.js: half an hour or more
```

`check.py` needs Python 3.10 or later and Node 18 or later. It fetches the tests from their publishers, compares their SHA-256, marks them with the engine in this repository, and ends with an error if a single count differs by one word.

Without a computer of your own: the [latest runs](https://github.com/jeranaias/harakat/actions/workflows/claims.yml) show the same check on GitHub's machines, and in a fork you can start it yourself under Actions. "Run the other systems" does the same for the other systems.

| What | Where |
|---|---|
| Harakat's counts on every test, line by line | [bench/scores/harakat.json](bench/scores/harakat.json) |
| The counts of the others, with the SHA-256 of their files and the run that made them | [bench/scores/](bench/scores/) |
| The tests: addresses and SHA-256 | [bench/tests.py](bench/tests.py) |
| The scorers, ours and six of other people | [bench/score.py](bench/score.py), [bench/scorers.py](bench/scorers.py) |
| The proof that our copies count as the originals do | [bench/check_scorers.py](bench/check_scorers.py) |
| How each other system is run | [bench/rivals.py](bench/rivals.py) |
| What others published, with sources | [bench/published.json](bench/published.json) |

## What a sceptic should ask

**Does your scorer favour Harakat?** It accepts both sides of the known quarrels of spelling, for every system. Where others published figures for a test, every system is also counted with the program that made those figures, and our copies of these programs are compared with the originals on every line. That is every test made by others but PADT. On all of them that are not old books, these programs put Harakat first among the systems under 10 MB. On old books it is behind: on Fadel's test in our count, and further in Fadel's; on the classical part of SadeedDiac-25 BARQ is a little ahead in both, by so little that it may be chance.

**You made the 2026 test yourselves.** Yes, so do not rely on it alone. An AI marked its key by written rules, and AI reviewers went over it. The author, who taught Arabic at the Defense Language Institute (DLI), checked 100 random words and found 99 right; no independent reader has checked the rest. The key was locked with SHA-256 before any system ran on the text. The text, both keys and every correction are in [bench/fresh-2026/](bench/fresh-2026/). The other nine rows were made by others. Two public tests are missing, and [SCOREBOARD.md](SCOREBOARD.md#not-here) says why.

**Did you make choices by looking at these tests?** At most of the public ones, yes. Seven of the ten rows were the lab's development tests; the 2026 test, WikiNews 2014 and Fadel's test were not, though WikiNews 2014 has the text of WikiNewsMax. The last change to the engine was chosen on them, by a rule written before its results were seen. It is worth 0.08 points ([RESULTS.md](RESULTS.md)).

**Perhaps you ran the others badly.** They run as their makers publish them, at a fixed version, with their default settings. Where they publish a figure on one of these tests, ours stands next to it in [SCOREBOARD.md](SCOREBOARD.md#did-we-run-them-right). If a system drops digits or joins words, its marks are put back on the original letters, so that it loses nothing by that. If you know a better way to run one, open a pull request: GitHub runs it and shows the numbers.

**Did Harakat learn from the tests?** This you cannot check from outside, because the training text is not published. The lab compared it with the tests. The text that was added last shares no run of 8 words with any of them; the older text shares one with 4 lines of the 2026 test, 207 sentences of Wild2MaxDiacs and 3 lines of SadeedDiac-25. Without every line that touches any of the lab's texts, Harakat gets 4.2% of the 2026 test wrong instead of 4.3%, and 11.3% of Wild2MaxDiacs instead of 11.0% ([RESULTS.md](RESULTS.md#training-text-and-the-tests)). Fadel's test was not compared, nor the 262 classical lines of SadeedDiac-25 that share a run of 8 words with Tashkeela when punctuation counts (344 when only letters count, as in SCOREBOARD.md). Both are old books, and only claim 3 speaks of them.

## What we do not claim

- **Not the smallest.** Smaller systems exist; claim 3 is that in our count none of them is as accurate.
- **Not the best on old books.** Systems that learned from classical collections are ahead there.
- **Not the best ever published.** QCRI's model of 2025, among others, has better figures on news. It is not public. [SCOREBOARD.md](SCOREBOARD.md#figures-that-others-published) lists every published figure that is better than ours.
- **No longer:** the 2.29% character error rate of versions up to 3.5.1. It was measured on a test drawn from the same collection as the training text. See [Earlier versions](README.md#earlier-versions).

## What you cannot check from outside

- The everyday web text test in RESULTS.md: its sentences belong to other sites, so it is not published. No claim here rests on it.
- The 338 "clean" classical lines in RESULTS.md: which lines share words with Tashkeela was worked out in the lab. The scoreboard counts all 600 instead.
- That the key of the 2026 test was locked before the lab ran any system on the text: the time stands in the lab's own file. The other systems on the scoreboard ran on GitHub's machines on 30 December 2026, after the key had become public here on the 29th.
- What the model learned from, what that shares with the tests, and that no Tashkeela and no restricted text was used: this is the lab's word. The training code and the list of texts are not part of this repository.

Found something that is wrong? Please [open an issue](https://github.com/jeranaias/harakat/issues).

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
