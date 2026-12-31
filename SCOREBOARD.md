<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

# Scoreboard

Harakat and Harakat Mini against every other system that we found, on every public test that we could get: who is ahead, where, by how much, and why. The numbers are the share of words with at least one wrong mark, the ending included. Lower is better.

[In short](#in-short) · [Every system that we ran](#every-system-that-we-ran) · [Who beats Harakat](#who-beats-harakat) · [Counted with other people's programs](#counted-with-other-peoples-programs) · [Did we run them right?](#did-we-run-them-right) · [Tests that some systems have seen](#tests-that-some-systems-have-seen) · [Not here](#not-here) · [Check it, or add a system](#check-it-or-add-a-system)

- **Harakat** is the 2.52 MB model, `engine/harakat.bin`. **Harakat Mini** is the 1.15 MB model, `engine/harakat-mini.bin`. **HarakatLab** is the lab's large model, 975 MB, from which both learned. It is not released, and it stands [outside the rankings](#the-labs-models-that-are-not-released).
- **▲** ahead of Harakat. **≈** level with it. No sign: behind it. In the first table the signs hold for Harakat Mini too, unless the cell says otherwise. We say "ahead" or "behind" only where the difference is not chance: the lines of a test are drawn 2,000 times with replacement, and 95% of the differences must lie on one side of zero.
- **(in brackets)**: the system has seen this text, so it has no place there.
- **MB**: the model, 1 MB = 1,000,000 bytes. BARQ's 4.08 are its model (2.86) and the library that reads it (1.22); Harakat's program is another 0.03. Harakat's Quran lookup and the Tanzil text that it copies from (another 1.35) are off in every count here.
- **SadeedDiac-25** has three parts: 600 lines from old books, 454 of web articles and 146 of news. The tables give the first two as tests of their own. Counted with Sadeed's program, as its makers count it, it is the whole test, and claim 5 in [CLAIMS.md](CLAIMS.md) counts the web articles and the news together.

## In short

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

## Every system that we ran

In our own count ([bench/score.py](bench/score.py)): a word is wrong if any of its marks is wrong. Where a key accepts two writings, either is right. A sukun and no mark are the same, and letters that the key leaves bare are not judged. So a system loses nothing for its habits of writing. Sorted by the 2026 test, the newest text.

<!-- table: matrix -->
| System | MB | 2026 | Wiki News 2024 | Wiki News 2014 | Wiki News Max | Wild2 Max | PADT | CATT | Sadeed modern | Sadeed old | Fadel |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **Harakat** | 2.52 | **3.76** | **5.00** | **5.74** | **5.72** | **10.30** | **5.96** | **8.35** | **5.84** | **4.72** | **5.10** |
| **Harakat Mini** | 1.15 | **4.13** | **5.03** ≈ | **5.98** ≈ | **5.98** ≈ | **11.00** ≈ | **5.99** ≈ | **8.59** ≈ | **6.05** ≈ | **5.13** | **5.54** |
| [HAT-803M](https://huggingface.co/nizarun/HAT-Tashkeel-803M) | 1,607 | 5.56 | 7.00 | 7.94 | 7.43 | 13.30 | 7.31 | 10.54 | 7.06 | 3.32 ▲ | (3.05) |
| [Nutq](https://github.com/gomoodh-droid/nutq) | 23.0 | 5.74 | 5.52 ≈ | 5.63 ≈ | 6.19 | 20.11 | 7.46 | 10.77 | 11.77 | 8.75 | 6.93 |
| [BARQ](https://github.com/PlanetBlindTech/barq) | 4.08 | 5.98 | 6.18 | 8.00 | 7.48 | 16.94 | 6.34 | 9.13 | 9.16 | 4.39 ▲ | 4.74 ▲ |
| [Fasih, 8-bit](https://github.com/riadassoum/Fasih) | 2.48 | 7.37 | 9.46 | 10.63 | 10.62 | 23.34 | 8.92 | 14.30 | 13.21 | 8.91 | 6.59 |
| [ichkil](https://huggingface.co/ichkil/ichkil) | 22.3 | 7.38 | 7.62 | 10.36 | 9.87 | 17.34 | 9.71 | 10.09 | 10.18 | 4.37 ▲ | 4.28 ▲ |
| [Fasih (Rawi v3 trained further)](https://github.com/riadassoum/Fasih) | 9.76 | 7.47 | 9.39 | 10.58 | 10.57 | 23.41 | 8.93 | 14.25 | 13.23 | 8.94 | 6.55 |
| [Abdelsattar BiLSTM, large](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer) | 15.9 | 8.01 | 9.92 | 12.65 | 12.10 | 25.74 | 8.14 | 12.28 | 12.26 | 5.22 | 4.76 ▲ |
| [Rawi v3, 8-bit](https://github.com/TigreGotico/text2tashkeel) | 2.47 | 8.96 | 12.41 | 14.82 | 14.36 | 24.61 | 8.98 | 15.72 | 13.66 | 8.47 | 6.40 |
| [Rawi ensemble](https://github.com/TigreGotico/text2tashkeel) | 4.95 | 8.97 | 12.40 | 14.81 | 14.34 | 24.27 | 9.03 | 15.82 | 13.66 | 8.44 | 6.36 |
| [Abdelsattar BiLSTM, medium](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer) | 4.29 | 9.91 | 12.66 | 14.71 | 14.15 | 28.24 | 9.37 | 14.00 | 14.14 | 6.29 | 5.86 |
| [Rawi v2](https://github.com/TigreGotico/text2tashkeel) | 9.75 | 10.22 | 15.75 | 17.14 | 16.74 | 26.71 | 10.37 | 17.15 | 16.40 | 9.72 | 7.59 |
| [Rawi v2, 8-bit](https://github.com/TigreGotico/text2tashkeel) | 2.47 | 10.28 | 15.73 | 17.41 | 16.98 | 26.88 | 10.43 | 17.04 | 16.39 | 9.84 | 7.65 |
| [Tashkeel-v3](https://huggingface.co/gyoom-sa/Tashkeel-v3) | 686 | 13.34 | 13.61 | 14.55 | 14.30 | 15.11 | 11.88 | 14.88 | 9.62 | 2.70 ▲ | 2.99 ▲ |
| [Tashkeel Nano 1.1M, 8-bit](https://huggingface.co/ahmadsy/tashkeel-nano-1p1m) | 1.91 | 13.70 | (16.46) | 17.58 | 16.98 | 23.27 | 14.82 | 19.03 | 14.99 | 6.24 | 5.77 |
| [CATT, encoder-decoder](https://github.com/abjadai/catt) | 92.7 | 14.01 | 14.37 | 17.18 | 17.01 | 20.27 | 12.97 | 15.91 | 13.96 | 4.85 ≈ | 5.31 ≈ |
| [Tashkeel Nano 1.1M, commercial](https://huggingface.co/ahmadsy/tashkeel-nano-1p1m-commercial) | 4.35 | 14.17 | 16.36 | 18.52 | 18.20 | 26.41 | 14.29 | 18.21 | 16.69 | 8.56 | 6.56 |
| [Abdelsattar BiGRU, small](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer) | 1.17 | 14.24 | 15.00 | 17.66 | 17.13 | 34.64 | 12.46 | 18.68 | 19.95 | 10.03 | 9.26 |
| [CATT, encoder only](https://github.com/abjadai/catt) | 78.0 | 15.01 | 16.71 | 18.84 | 18.55 | 20.67 | 15.22 | 17.55 | 14.64 | 4.58 ≈ | 4.37 ▲ |
| [Tashkeel Kitab (a font)](https://github.com/ieasybooks/tashkeel-kitab) | 1.87 | 18.28 | 20.00 | 20.61 | 19.85 | 27.98 | 19.30 | 23.81 | 24.14 | 25.05 | 24.76 |
| [libtashkeel](https://github.com/mush42/libtashkeel) | 4.79 | 18.83 | 15.33 | (6.94) | (6.94) | 32.91 | 14.63 | 22.88 | 23.96 | 18.85 | 17.00 |
| [Mishkala](https://huggingface.co/flokymind/mishkala) | 160 | 23.51 | 23.18 | 23.68 | 23.60 | 24.11 | 19.77 | 23.87 | 17.82 | 5.88 | 8.19 |
| [arabic-diacritizer](https://github.com/Z-Mahmood/arabic-diacritizer-public-release) | 48.1 | 30.08 | 30.21 | 31.39 | 31.05 | 29.88 | 26.28 | 29.70 | 20.27 | 8.82 | 4.83 ≈ |
| [Horse Tashkeel](https://www.npmjs.com/package/@2008-horse/horse-tashkeel) | 3.65 | 38.99 | 36.47 | 41.08 | 40.76 | 41.91 | 33.36 | 30.95 | 39.08 | 45.51 | 45.93 |
| [Shakkala, 8-bit copy by text2tashkeel](https://github.com/Barqawiz/Shakkala) | 10.1 | 46.57 | 39.28 | 47.88 | 47.58 | 37.11 | 37.02 | 34.36 | 32.11 | 29.79 | 33.72 |
<!-- end -->

<!-- table: in letters -->
<details>
<summary>The same in letters: % of the judged letters with a wrong mark</summary>

| System | MB | 2026 | Wiki News 2024 | Wiki News 2014 | Wiki News Max | Wild2 Max | PADT | CATT | Sadeed modern | Sadeed old | Fadel |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **Harakat** | 2.52 | **1.21** | **1.46** | **1.86** | **1.83** | **4.00** | **2.06** | **2.83** | **1.97** | **1.85** | **2.01** |
| **Harakat Mini** | 1.15 | **1.31** | **1.47** | **1.95** | **1.93** | **4.28** | **2.08** | **2.89** | **2.07** | **2.04** | **2.21** |
| [HAT-803M](https://huggingface.co/nizarun/HAT-Tashkeel-803M) | 1,607 | 1.76 | 2.10 | 2.51 | 2.32 | 5.37 | 2.53 | 3.48 | 2.40 | 1.22 | (1.13) |
| [Nutq](https://github.com/gomoodh-droid/nutq) | 23.0 | 1.89 | 1.65 | 1.87 | 2.03 | 8.52 | 2.63 | 3.64 | 4.27 | 3.37 | 2.75 |
| [BARQ](https://github.com/PlanetBlindTech/barq) | 4.08 | 2.01 | 1.82 | 2.75 | 2.54 | 7.51 | 2.30 | 3.16 | 3.36 | 1.81 | 1.95 |
| [Fasih, 8-bit](https://github.com/riadassoum/Fasih) | 2.48 | 2.33 | 2.86 | 3.58 | 3.59 | 9.84 | 3.16 | 4.79 | 4.67 | 3.25 | 2.58 |
| [ichkil](https://huggingface.co/ichkil/ichkil) | 22.3 | 2.29 | 2.28 | 3.43 | 3.23 | 7.32 | 4.35 | 3.32 | 3.57 | 1.68 | 1.68 |
| [Fasih (Rawi v3 trained further)](https://github.com/riadassoum/Fasih) | 9.76 | 2.36 | 2.84 | 3.56 | 3.58 | 9.89 | 3.16 | 4.77 | 4.68 | 3.26 | 2.57 |
| [Abdelsattar BiLSTM, large](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer) | 15.9 | 2.59 | 2.97 | 4.29 | 4.11 | 10.31 | 2.90 | 4.22 | 4.46 | 2.05 | 1.89 |
| [Rawi v3, 8-bit](https://github.com/TigreGotico/text2tashkeel) | 2.47 | 2.82 | 3.70 | 5.07 | 4.92 | 10.35 | 3.20 | 5.34 | 4.75 | 3.15 | 2.51 |
| [Rawi ensemble](https://github.com/TigreGotico/text2tashkeel) | 4.95 | 2.82 | 3.69 | 5.07 | 4.92 | 10.22 | 3.22 | 5.36 | 4.74 | 3.14 | 2.49 |
| [Abdelsattar BiLSTM, medium](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer) | 4.29 | 3.26 | 3.84 | 5.15 | 4.96 | 11.66 | 3.34 | 4.97 | 5.20 | 2.45 | 2.35 |
| [Rawi v2](https://github.com/TigreGotico/text2tashkeel) | 9.75 | 3.29 | 4.70 | 5.90 | 5.77 | 11.24 | 3.66 | 5.90 | 5.87 | 3.64 | 2.96 |
| [Rawi v2, 8-bit](https://github.com/TigreGotico/text2tashkeel) | 2.47 | 3.31 | 4.72 | 6.01 | 5.86 | 11.39 | 3.69 | 5.89 | 5.84 | 3.68 | 2.99 |
| [Tashkeel-v3](https://huggingface.co/gyoom-sa/Tashkeel-v3) | 686 | 5.02 | 4.94 | 6.13 | 5.98 | 6.39 | 4.73 | 6.08 | 3.84 | 1.07 | 1.17 |
| [Tashkeel Nano 1.1M, 8-bit](https://huggingface.co/ahmadsy/tashkeel-nano-1p1m) | 1.91 | 4.47 | (4.97) | 6.07 | 5.85 | 10.06 | 5.27 | 6.66 | 5.44 | 2.42 | 2.28 |
| [CATT, encoder-decoder](https://github.com/abjadai/catt) | 92.7 | 5.49 | 4.95 | 7.19 | 7.10 | 8.94 | 5.05 | 5.85 | 5.30 | 1.67 | 3.17 |
| [Tashkeel Nano 1.1M, commercial](https://huggingface.co/ahmadsy/tashkeel-nano-1p1m-commercial) | 4.35 | 4.75 | 5.17 | 6.38 | 6.30 | 11.01 | 5.17 | 6.27 | 6.00 | 3.20 | 2.57 |
| [Abdelsattar BiGRU, small](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer) | 1.17 | 4.83 | 4.59 | 6.12 | 5.94 | 14.59 | 4.48 | 6.56 | 7.49 | 3.94 | 3.69 |
| [CATT, encoder only](https://github.com/abjadai/catt) | 78.0 | 5.13 | 5.47 | 6.91 | 6.83 | 8.45 | 5.56 | 6.11 | 5.23 | 1.47 | 1.95 |
| [Tashkeel Kitab (a font)](https://github.com/ieasybooks/tashkeel-kitab) | 1.87 | 5.74 | 5.60 | 6.57 | 6.28 | 12.48 | 6.65 | 7.84 | 8.50 | 10.45 | 10.51 |
| [libtashkeel](https://github.com/mush42/libtashkeel) | 4.79 | 6.23 | 4.75 | (2.15) | (2.14) | 14.36 | 5.17 | 7.78 | 8.93 | 7.60 | 7.05 |
| [Mishkala](https://huggingface.co/flokymind/mishkala) | 160 | 8.78 | 8.03 | 9.41 | 9.25 | 10.58 | 7.44 | 9.16 | 6.94 | 2.69 | 4.36 |
| [arabic-diacritizer](https://github.com/Z-Mahmood/arabic-diacritizer-public-release) | 48.1 | 11.65 | 10.34 | 12.34 | 12.10 | 12.42 | 10.00 | 11.11 | 7.99 | 3.46 | 1.89 |
| [Horse Tashkeel](https://www.npmjs.com/package/@2008-horse/horse-tashkeel) | 3.65 | 14.44 | 12.61 | 15.78 | 15.49 | 18.74 | 12.82 | 11.63 | 15.21 | 20.65 | 20.92 |
| [Shakkala, 8-bit copy by text2tashkeel](https://github.com/Barqawiz/Shakkala) | 10.1 | 22.68 | 14.68 | 24.36 | 24.09 | 16.09 | 16.67 | 13.14 | 13.07 | 18.03 | 22.31 |

</details>
<!-- end -->

<!-- table: learned -->
<details>
<summary>What each system learned from, as its makers say, and its licence</summary>

| System | Licence | Learned from |
| --- | --- | --- |
| **Harakat** | Apache-2.0 | web text, Arabic Wikipedia, Wiktionary and Wikisource, marked by people or by larger models of our own; no Tashkeela |
| **Harakat Mini** | Apache-2.0 | the same text as Harakat |
| [HAT-803M](https://huggingface.co/nizarun/HAT-Tashkeel-803M) | CC BY-NC-SA 4.0 | classical text, Tashkeela among it, and the author's own text |
| [Nutq](https://github.com/gomoodh-droid/nutq) | MIT | Tashkeela, the Quran and hadith, and 5 million words of Wikipedia that QCRI's 2025 model marked |
| [BARQ](https://github.com/PlanetBlindTech/barq) | GPL-3.0 | not stated |
| [Fasih, 8-bit](https://github.com/riadassoum/Fasih) | GPL-3.0 | as Fasih |
| [ichkil](https://huggingface.co/ichkil/ichkil) | MIT | 830 million characters: Tashkeela, Shamela, hadith, Wikipedia, news |
| [Fasih (Rawi v3 trained further)](https://github.com/riadassoum/Fasih) | GPL-3.0 | Rawi's text, Shamela, ArVoice and 150,000 Wikipedia sentences that QCRI's 2025 model marked |
| [Abdelsattar BiLSTM, large](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer/blob/300f547c1c5ea35f992bcd2948fef27d7e9e5e47/docs/benchmarks.md) | MIT | as Abdelsattar BiGRU, small |
| [Rawi v3, 8-bit](https://huggingface.co/TigreGotico/rawi-v3) | Apache-2.0 | a collection of many public marked texts |
| [Rawi ensemble](https://huggingface.co/TigreGotico/rawi-ensemble) | Apache-2.0 | a collection of many public marked texts |
| [Abdelsattar BiLSTM, medium](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer/blob/300f547c1c5ea35f992bcd2948fef27d7e9e5e47/docs/benchmarks.md) | MIT | as Abdelsattar BiGRU, small |
| [Rawi v2](https://huggingface.co/TigreGotico/rawi-v2) | Apache-2.0 | a collection of many public marked texts |
| [Rawi v2, 8-bit](https://huggingface.co/TigreGotico/rawi-v2) | Apache-2.0 | as Rawi v2 |
| [Tashkeel-v3](https://huggingface.co/gyoom-sa/Tashkeel-v3) | Apache-2.0 | not stated (its successor: Sadeed's edition of Tashkeela and the author's own text) |
| [Tashkeel Nano 1.1M, 8-bit](https://huggingface.co/ahmadsy/tashkeel-nano-1p1m) | research only | Sadeed's, Abdou's and Fadel's training text, most of it Tashkeela, and WikiNews 2024 |
| [CATT, encoder-decoder](https://aclanthology.org/2024.arabicnlp-1.21) | Apache-2.0 | as CATT, encoder only |
| [Tashkeel Nano 1.1M, commercial](https://huggingface.co/ahmadsy/tashkeel-nano-1p1m-commercial) | Apache-2.0 | Tashkeela, and Wikipedia that CATT marked |
| [Abdelsattar BiGRU, small](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer/blob/300f547c1c5ea35f992bcd2948fef27d7e9e5e47/docs/benchmarks.md) | MIT | Hareef's corpus and news that Gemini 2.5 Flash marked |
| [CATT, encoder only](https://aclanthology.org/2024.arabicnlp-1.21) | Apache-2.0 | all of Tashkeela and 14 million words that an earlier CATT model marked |
| [Tashkeel Kitab (a font)](https://github.com/ieasybooks/tashkeel-kitab) | OFL-1.1 | 5 million words of modern text, Tashkeela and the Quran |
| [libtashkeel](https://github.com/mush42/libtashkeel) | MIT | mainly modern text, through Hareef |
| [Mishkala](https://huggingface.co/flokymind/mishkala) | Apache-2.0 | Tashkeela, the Quran and Sadeed's edition of Tashkeela |
| [arabic-diacritizer](https://github.com/Z-Mahmood/arabic-diacritizer-public-release) | MIT | Tashkeela |
| [Horse Tashkeel](https://www.npmjs.com/package/@2008-horse/horse-tashkeel) | non-commercial | not stated |
| [Shakkala, 8-bit copy by text2tashkeel](https://github.com/Barqawiz/Shakkala) | MIT | a million sentences, most of them from old books |

</details>
<!-- end -->

## Who beats Harakat

### Systems that we ran

<!-- table: who -->
| Test | Ahead of Harakat | MB | Its words wrong, % | Harakat's | Difference | 95% range |
| --- | --- | --: | --: | --: | --: | --- |
| SadeedDiac-25, classical part | Tashkeel-v3 | 686 | 2.70 | 4.72 | −2.03 | −2.34 to −1.72 |
| SadeedDiac-25, classical part | HAT-803M | 1,607 | 3.32 | 4.72 | −1.40 | −1.73 to −1.08 |
| SadeedDiac-25, classical part | ichkil | 22.3 | 4.37 | 4.72 | −0.35 | −0.66 to −0.05 |
| SadeedDiac-25, classical part | BARQ | 4.08 | 4.39 | 4.72 | −0.33 | −0.65 to −0.02 |
| Fadel's test | Tashkeel-v3 | 686 | 2.99 | 5.10 | −2.11 | −2.26 to −1.96 |
| Fadel's test | ichkil | 22.3 | 4.28 | 5.10 | −0.82 | −1.12 to −0.57 |
| Fadel's test | CATT, encoder only | 78.0 | 4.37 | 5.10 | −0.74 | −1.33 to −0.17 |
| Fadel's test | BARQ | 4.08 | 4.74 | 5.10 | −0.36 | −0.51 to −0.21 |
| Fadel's test | Abdelsattar BiLSTM, large | 15.9 | 4.76 | 5.10 | −0.34 | −0.49 to −0.18 |

The same systems are ahead of Harakat Mini on the same tests, and also CATT, encoder only, on the classical part of SadeedDiac-25 (4.58 against 5.13) and arabic-diacritizer, on Fadel's test (4.83 against 5.54).

**Why they are ahead**

- **Tashkeel-v3**: a language model with 172 million weights (MARBERTv2), trained further on marked text; 270 times the size of Harakat. ([source](https://huggingface.co/gyoom-sa/Tashkeel-v3))
- **HAT-803M**: a language model with 803 million weights, trained on classical text; 640 times the size of Harakat. ([source](https://huggingface.co/nizarun/HAT-Tashkeel-803M))
- **ichkil**: learned from Tashkeela, Shamela and hadith, the same books as these tests, without the test lines; 9 times the size of Harakat. ([source](https://huggingface.co/ichkil/ichkil))
- **BARQ**: a list of 372,859 marked words, grammar rules and a small network; what it learned from is not stated. ([source](https://github.com/PlanetBlindTech/barq))
- **CATT, encoder only**: learned from all of Tashkeela, 42 million words, the collection these tests are drawn from; 31 times the size of Harakat. ([source](https://aclanthology.org/2024.arabicnlp-1.21))
- **Abdelsattar BiLSTM, large**: learned from Hareef's corpus of mostly old books; 6 times the size of Harakat. ([source](https://github.com/Muhammad-Abdelsattar/Arabic-Diacritizer/blob/300f547c1c5ea35f992bcd2948fef27d7e9e5e47/docs/benchmarks.md))
<!-- end -->

### Figures that others published

We could not run these systems, so these are their makers' figures, or those of other researchers, and not checked by us. Harakat is counted here on the same test with the same program. Published figures that Harakat beats are in the tables further down.

<!-- table: others -->
| System | Test | Counted with | Its words / letters wrong, % | Harakat's | Harakat Mini's | From |
| --- | --- | --- | --: | --: | --: | --- |
| QCRI 2025 | WikiNews 2014, one writing | QCRI's program | 3.61 / 0.93 | 4.19 / 1.05 | 4.35 / 1.10 | [Table 6](https://aclanthology.org/2025.emnlp-main.846) |
| QCRI 2025 | WikiNews 2014 | QCRI's program | 3.12 / 0.90 | 3.82 / 1.05 | 3.99 / 1.09 | [Table 7](https://aclanthology.org/2025.emnlp-main.846) |
| QCRI 2025 | WikiNews 2024 | QCRI's program | 2.70 / 0.94 | 3.21 / 1.16 | 3.30 / 1.15 | [Table 7](https://aclanthology.org/2025.emnlp-main.846) |
| CAMeL Lab CT++ | Wild2MaxDiacs | CAMeL Lab's program | 11.10 | 12.07 | 12.63 | [Table 3(b): 88.9% right](https://aclanthology.org/2024.acl-long.792) |
| Tashkeel-v4 | SadeedDiac-25 | Sadeed's program | 5.15 / 1.40 | 6.12 / 1.74 | 6.43 / 1.87 | [its card](https://huggingface.co/ahmedsamirtarjama/Tashkeel-v4) |
| Tashkeel-v4 | CATT | Sadeed's program | 10.37 / 2.95 | 10.94 / 3.00 | 11.09 / 3.03 | [its card](https://huggingface.co/ahmedsamirtarjama/Tashkeel-v4) |
| Claude 3.7 Sonnet | SadeedDiac-25 | Sadeed's program | 4.67 / 1.39 | 6.12 / 1.74 | 6.43 / 1.87 | [Table 8](https://arxiv.org/abs/2504.21635) |
| GPT-4 | SadeedDiac-25 | Sadeed's program | 5.27 / 3.86 | 6.12 / 1.74 | 6.43 / 1.87 | [Table 8](https://arxiv.org/abs/2504.21635) |
| SUKOUN | Fadel's test | Fadel's program | 3.34 / 1.16 | 9.83 / 2.95 | 10.26 / 3.12 | [Table 6 of the Sadeed paper](https://arxiv.org/abs/2504.21635) |
| PTCAD | Fadel's test | Fadel's program | 4.19 / 1.10 | 9.83 / 2.95 | 10.26 / 3.12 | [Table 6 of the Sadeed paper](https://arxiv.org/abs/2504.21635) |
| Sadeed | Fadel's test | Fadel's program | 4.49 / 1.68 | 9.83 / 2.95 | 10.26 / 3.12 | [Table 6](https://arxiv.org/abs/2504.21635) |
| Deep Diacritization D3 | Fadel's test | Fadel's program | 5.34 / 1.83 | 9.83 / 2.95 | 10.26 / 3.12 | [Table 6 of the Sadeed paper](https://arxiv.org/abs/2504.21635) |
| BARQ with its option KEEP_SUKUN | Fadel's test | Fadel's program | 8.57 / 2.67 | 9.83 / 2.95 | 10.26 / 3.12 | [README](https://github.com/PlanetBlindTech/barq#readme) |
| Fadel and others 2019 | Fadel's test | Fadel's program | 5.38 / 1.78 | 9.83 / 2.95 | 10.26 / 3.12 | [Table 6 of the Sadeed paper](https://arxiv.org/abs/2504.21635) |

**Why they are ahead**

- **QCRI 2025**: learned from 4.7 million words marked by professionals, licensed from a company (RDI), and from 4.6 million words of news that an earlier model of theirs marked; the institute also made this test and its scorer. The model is not published. By our calculation it has about 22 million weights.
- **CAMeL Lab CT++**: it is given the marks that the writer had put on the word, which Harakat never sees, and it needs a morphological database that the LDC sells.
- **Tashkeel-v4**: a language model with 172 million weights (MARBERTv2), trained further on Sadeed's edition of Tashkeela and on the author's own text; 270 times the size of Harakat. We could not check it: the model is behind a form that asks for a name and allows research only.
- **Claude 3.7 Sonnet**: a large closed model, asked over the internet. The modern half of this test was first marked by a language model and then corrected by people.
- **GPT-4**: a large closed model. This row contradicts itself in the paper: with the word endings left out it has more words wrong (10.93), not fewer.
- **SUKOUN**: a language model (BERT) that learned from Tashkeela; not published.
- **PTCAD**: a language model (AraBERT) that learned from the training half of this very collection; its weights are public (539 MB), a program to run them is not.
- **Sadeed**: a language model with 1.5 billion weights that learned from its makers' edition of Tashkeela; not published.
- **Deep Diacritization D3**: learned from the training half of this very collection.
- **BARQ with its option KEEP_SUKUN**: with this option it leaves a sukun where two words meet, as this test's key does. With its default settings, as we ran it, we count 9.52.
- **Fadel and others 2019**: the makers of this test; learned from its training half.
<!-- end -->

### The lab's models that are not released

Harakat and Harakat Mini learned to write what HarakatLab writes, the lab's large model. HarakatLab is two networks that answer together. Here it stands with one of its networks alone and with two other small networks that learned from it, counted with the same programs. They stay in the lab, so nobody can check these rows from outside, and they stand outside every ranking on this page.

<!-- table: lab -->
| Model | MB | 2026 | Wiki News 2024 | Wiki News 2014 | Wiki News Max | Wild2 Max | PADT | CATT | Sadeed modern | Sadeed old | Fadel |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **Harakat** | 2.52 | **3.76** | **5.00** | **5.74** | **5.72** | **10.30** | **5.96** | **8.35** | **5.84** | **4.72** | **5.10** |
| **Harakat Mini** | 1.15 | **4.13** | **5.03** | **5.98** | **5.98** | **11.00** | **5.99** | **8.59** | **6.05** | **5.13** | **5.54** |
| HarakatLab | 975 | 3.77 | 4.64 | 5.72 | 5.65 | 9.90 | 5.69 | 8.19 | 5.41 | 3.81 | 4.04 |
| One of its two networks alone | 487 | 3.85 | 4.73 | 5.78 | 5.65 | 9.77 | 5.68 | 8.31 | 5.29 | 3.82 | 4.10 |
| A student in between | 1.91 | 3.89 | 4.98 | 5.91 | 5.90 | 10.20 | 6.15 | 8.39 | 5.84 | 4.97 | 5.27 |
| A smaller student | 0.92 | 5.54 | 6.87 | 8.04 | 8.05 | 14.57 | 7.67 | 10.52 | 8.34 | 6.53 | 6.78 |

Counted with other people's programs, beside the best figure of anybody else, published or run by us (% of words wrong):

| Test | Counted with | Harakat | Harakat Mini | HarakatLab | One of its networks | Best of the others |
| --- | --- | --: | --: | --: | --: | --- |
| WikiNews 2024 | QCRI's program | 3.21 | 3.30 | 2.98 | 2.97 | 2.70, QCRI 2025 |
| WikiNews 2014 | QCRI's program | 3.82 | 3.99 | 3.52 | 3.48 | 3.12, QCRI 2025 |
| WikiNews 2014, one writing | QCRI's program | 4.19 | 4.35 | 3.93 | 3.86 | 3.61, QCRI 2025 |
| WikiNewsMax | CAMeL Lab's program | 7.26 | 7.49 | 7.26 | 7.28 | 8.72, BARQ |
| Wild2MaxDiacs | CAMeL Lab's program | 12.07 | 12.63 | 11.70 | 11.60 | 11.10, CAMeL Lab CT++ |
| CATT | Sadeed's program | 10.94 | 11.09 | 10.81 | 10.90 | 10.37, Tashkeel-v4 |
| SadeedDiac-25 | Sadeed's program | 6.12 | 6.43 | 5.54 | 5.50 | 4.67, Claude 3.7 Sonnet |
| Fadel's test | Fadel's program | 9.83 | 10.26 | 8.80 | 8.85 | 3.34, SUKOUN |
<!-- end -->

## Counted with other people's programs

Every group counts mistakes in its own way, so figures from two papers can be compared only if the same program made them. Here every system is counted with the programs that the published figures were made with. Our copies of them are in [bench/scorers.py](bench/scorers.py), and on every change they are compared with the originals, line by line. Open a line to see the table.

<!-- table: leagues -->
<details>
<summary><b>WikiNews 2024, counted with QCRI's program</b>: of 26, Harakat is number 2 and Harakat Mini number 3</summary>

QCRI's program: knows every accepted writing where its key gives them, and also counts numbers and punctuation as words.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | QCRI 2025 |  | 2.70 | 0.94 | [Table 7](https://aclanthology.org/2025.emnlp-main.846) |
| 2 | **Harakat** | 2.52 | 3.21 | 1.16 | our run |
| 3 | **Harakat Mini** | 1.15 | 3.30 | 1.15 | our run |
| 4 | BARQ | 4.08 | 4.16 | 1.45 | our run |
| 5 | Nutq | 23.0 | 4.31 | 1.44 | our run |
| 6 | HAT-803M | 1,607 | 4.88 | 1.74 | our run |
| 7 | ichkil | 22.3 | 5.02 | 1.68 | our run |
| 8 | Fasih (Rawi v3 trained further) | 9.76 | 6.88 | 2.21 | our run |
| 9 | Fasih, 8-bit | 2.48 | 6.90 | 2.23 | our run |
| 10 | Abdelsattar BiLSTM, large | 15.9 | 7.04 | 2.23 | our run |
| 11 | Rawi v3, 8-bit | 2.47 | 8.69 | 2.72 | our run |
| 12 | Rawi ensemble | 4.95 | 8.70 | 2.72 | our run |
| 13 | Abdelsattar BiLSTM, medium | 4.29 | 8.90 | 2.78 | our run |
| 14 | Tashkeel-v3 | 686 | 9.02 | 3.19 | our run |
| 15 | CATT, encoder-decoder | 92.7 | 9.95 | 3.46 | our run |
| 16 | Abdelsattar BiGRU, small | 1.17 | 10.69 | 3.33 | our run |
| 17 | Rawi v2, 8-bit | 2.47 | 10.99 | 3.29 | our run |
| 18 | Rawi v2 | 9.75 | 11.04 | 3.30 | our run |
| 19 | libtashkeel | 4.79 | 11.41 | 3.60 | our run |
| 20 | Tashkeel Nano 1.1M, commercial | 4.35 | 11.49 | 3.68 | our run |
| – | Tashkeel Nano 1.1M, 8-bit | 1.91 | 11.81 | 3.65 | our run, has seen this text |
| 21 | CATT, encoder only | 78.0 | 12.00 | 4.00 | our run |
| 22 | Tashkeel Kitab (a font) | 1.87 | 15.38 | 4.43 | our run |
| 23 | Mishkala | 160 | 15.94 | 5.19 | our run |
| 24 | arabic-diacritizer | 48.1 | 22.07 | 7.10 | our run |
| 25 | Horse Tashkeel | 3.65 | 26.51 | 8.35 | our run |
| 26 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 29.59 | 10.19 | our run |

</details>

<details>
<summary><b>WikiNews 2014, counted with QCRI's program</b>: of 35, Harakat is number 2 and Harakat Mini number 3</summary>

QCRI's program: knows every accepted writing where its key gives them, and also counts numbers and punctuation as words.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| – | GPT-4 Turbo |  | 0.62 | 0.19 | its output, published by the CATT authors, has seen this text |
| 1 | QCRI 2025 |  | 3.12 | 0.90 | [Table 7](https://aclanthology.org/2025.emnlp-main.846) |
| 2 | **Harakat** | 2.52 | 3.82 | 1.05 | our run |
| 3 | **Harakat Mini** | 1.15 | 3.99 | 1.09 | our run |
| 4 | Nutq | 23.0 | 4.50 | 1.27 | our run |
| 5 | BARQ | 4.08 | 5.16 | 1.40 | our run |
| – | libtashkeel | 4.79 | 5.58 | 1.46 | our run, has seen this text |
| 6 | HAT-803M | 1,607 | 5.73 | 1.53 | our run |
| 7 | ichkil | 22.3 | 6.17 | 1.65 | our run |
| 8 | Fasih, 8-bit | 2.48 | 8.01 | 2.22 | our run |
| 9 | Fasih (Rawi v3 trained further) | 9.76 | 8.02 | 2.23 | our run |
| 10 | Abdelsattar BiLSTM, large | 15.9 | 8.61 | 2.33 | our run |
| 11 | Tashkeel-v3 | 686 | 8.90 | 2.62 | our run |
| 12 | Abdelsattar BiLSTM, medium | 4.29 | 10.16 | 2.75 | our run |
| 13 | Rawi v3, 8-bit | 2.47 | 10.23 | 2.76 | our run |
| 14 | Rawi ensemble | 4.95 | 10.33 | 2.78 | our run |
| 15 | Farasa |  | 11.17 | 3.09 | its output, published by the CATT authors |
| 16 | Rawi v2 | 9.75 | 12.04 | 3.23 | our run |
| 17 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 12.17 | 3.33 | our run |
| 18 | Rawi v2, 8-bit | 2.47 | 12.26 | 3.30 | our run |
| 19 | Abdelsattar BiGRU, small | 1.17 | 12.34 | 3.32 | our run |
| 20 | Sakhr |  | 12.37 | 3.23 | its output, published by the CATT authors |
| 21 | CATT, encoder-decoder | 92.7 | 12.50 | 4.16 | our run |
| 22 | Tashkeel Nano 1.1M, commercial | 4.35 | 13.46 | 3.60 | our run |
| 23 | CATT, encoder only | 78.0 | 14.20 | 4.11 | our run |
| 24 | Mishkala | 160 | 16.72 | 4.78 | our run |
| 25 | Tashkeel Kitab (a font) | 1.87 | 16.82 | 4.36 | our run |
| 26 | CBHG |  | 20.26 | 5.69 | its output, published by the CATT authors |
| 27 | Alkhalil |  | 21.97 | 7.27 | its output, published by the CATT authors |
| 28 | Deep Diacritization D3 |  | 23.48 | 6.80 | its output, published by the CATT authors |
| 29 | arabic-diacritizer | 48.1 | 23.56 | 6.86 | our run |
| 30 | Multilevel diacritizer |  | 23.64 | 6.97 | its output, published by the CATT authors |
| 31 | Command R+ |  | 25.81 | 11.05 | its output, published by the CATT authors |
| 32 | Shakkala |  | 27.43 | 7.91 | its output, published by the CATT authors |
| 33 | Horse Tashkeel | 3.65 | 31.60 | 9.21 | our run |
| 34 | Mishkal |  | 36.27 | 10.65 | its output, published by the CATT authors |
| 35 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 38.76 | 15.78 | our run |

</details>

<details>
<summary><b>WikiNews 2014, one writing, counted with QCRI's program</b>: of 39, Harakat is number 2 and Harakat Mini number 3</summary>

QCRI's program: knows every accepted writing where its key gives them, and also counts numbers and punctuation as words.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| – | GPT-4 Turbo |  | 0.47 | 0.14 | its output, published by the CATT authors, has seen this text |
| 1 | QCRI 2025 |  | 3.61 | 0.93 | [Table 6](https://aclanthology.org/2025.emnlp-main.846) |
| 2 | **Harakat** | 2.52 | 4.19 | 1.05 | our run |
| 3 | **Harakat Mini** | 1.15 | 4.35 | 1.10 | our run |
| 4 | Mubarak and others 2019 |  | 4.49 | 1.21 | [Table 6 of the QCRI 2025 paper](https://aclanthology.org/2025.emnlp-main.846) |
| 5 | Nutq | 23.0 | 5.02 | 1.30 | our run |
| 6 | BARQ | 4.08 | 5.44 | 1.40 | our run |
| – | libtashkeel | 4.79 | 5.70 | 1.45 | our run, has seen this text |
| 7 | Elmallah and others 2024 |  | 5.70 | 1.40 | [Table 6 of the QCRI 2025 paper](https://aclanthology.org/2025.emnlp-main.846) |
| 8 | HAT-803M | 1,607 | 6.05 | 1.53 | our run |
| 9 | ichkil | 22.3 | 6.45 | 1.65 | our run |
| 10 | Fasih, 8-bit | 2.48 | 8.38 | 2.23 | our run |
| 11 | Fasih (Rawi v3 trained further) | 9.76 | 8.39 | 2.24 | our run |
| 12 | GPT-4o |  | 8.55 | 3.31 | [Table 6 of the QCRI 2025 paper](https://aclanthology.org/2025.emnlp-main.846) |
| 13 | Abdelsattar BiLSTM, large | 15.9 | 8.88 | 2.32 | our run |
| 14 | Tashkeel-v3 | 686 | 9.14 | 2.60 | our run |
| 15 | Abdelsattar BiLSTM, medium | 4.29 | 10.45 | 2.75 | our run |
| 16 | Rawi v3, 8-bit | 2.47 | 10.52 | 2.76 | our run |
| 17 | Rawi ensemble | 4.95 | 10.63 | 2.78 | our run |
| 18 | Farasa 2017 |  | 11.50 | 3.06 | [Table 6 of the QCRI 2025 paper](https://aclanthology.org/2025.emnlp-main.846) |
| 19 | Farasa |  | 11.54 | 3.09 | its output, published by the CATT authors |
| 20 | Rawi v2 | 9.75 | 12.32 | 3.22 | our run |
| 21 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 12.42 | 3.32 | our run |
| 22 | Rawi v2, 8-bit | 2.47 | 12.53 | 3.29 | our run |
| 23 | Abdelsattar BiGRU, small | 1.17 | 12.63 | 3.34 | our run |
| 24 | Sakhr |  | 12.71 | 3.22 | its output, published by the CATT authors |
| 25 | CATT, encoder-decoder | 92.7 | 12.81 | 4.16 | our run |
| 26 | Tashkeel Nano 1.1M, commercial | 4.35 | 13.81 | 3.61 | our run |
| 27 | CATT, encoder only | 78.0 | 14.55 | 4.12 | our run |
| 28 | Tashkeel Kitab (a font) | 1.87 | 17.03 | 4.35 | our run |
| 29 | Mishkala | 160 | 17.10 | 4.79 | our run |
| 30 | CBHG |  | 20.54 | 5.69 | its output, published by the CATT authors |
| 31 | Alkhalil |  | 22.22 | 7.25 | its output, published by the CATT authors |
| 32 | Deep Diacritization D3 |  | 23.73 | 6.80 | its output, published by the CATT authors |
| 33 | arabic-diacritizer | 48.1 | 23.77 | 6.84 | our run |
| 34 | Multilevel diacritizer |  | 23.85 | 6.96 | its output, published by the CATT authors |
| 35 | Command R+ |  | 26.05 | 11.05 | its output, published by the CATT authors |
| 36 | Shakkala |  | 27.69 | 7.92 | its output, published by the CATT authors |
| 37 | Horse Tashkeel | 3.65 | 31.83 | 9.21 | our run |
| 38 | Mishkal |  | 36.53 | 10.62 | its output, published by the CATT authors |
| 39 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 38.99 | 15.79 | our run |

</details>

<details>
<summary><b>WikiNews 2014, one writing, counted with the CATT authors' program</b>: of 34, Harakat is number 2 and Harakat Mini number 3</summary>

The CATT authors' program: one accepted writing, and every letter is judged, also those that the key leaves bare.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| – | GPT-4 Turbo |  | 2.18 | 0.50 | its output, published by the CATT authors, has seen this text |
| 1 | Nutq | 23.0 | 7.43 | 1.58 | our run |
| 2 | **Harakat** | 2.52 | 8.21 | 1.71 | our run |
| 3 | **Harakat Mini** | 1.15 | 8.44 | 1.77 | our run |
| – | libtashkeel | 4.79 | 8.90 | 1.74 | our run, has seen this text |
| 4 | BARQ | 4.08 | 10.49 | 2.31 | our run |
| 5 | HAT-803M | 1,607 | 12.54 | 2.67 | our run |
| 6 | ichkil | 22.3 | 12.99 | 2.78 | our run |
| 7 | Fasih (Rawi v3 trained further) | 9.76 | 14.01 | 3.04 | our run |
| 8 | Fasih, 8-bit | 2.48 | 14.05 | 3.05 | our run |
| 9 | Rawi v3, 8-bit | 2.47 | 17.19 | 3.91 | our run |
| 10 | Tashkeel-v3 | 686 | 17.87 | 5.70 | our run |
| 11 | Rawi ensemble | 4.95 | 18.61 | 4.19 | our run |
| 12 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 20.06 | 4.49 | our run |
| 13 | Rawi v2 | 9.75 | 20.21 | 4.66 | our run |
| 14 | CATT, encoder-decoder | 92.7 | 20.33 | 6.07 | our run |
| 15 | Rawi v2, 8-bit | 2.47 | 20.41 | 4.73 | our run |
| 16 | Tashkeel Nano 1.1M, commercial | 4.35 | 20.78 | 4.75 | our run |
| 17 | CATT, encoder only | 78.0 | 22.09 | 5.41 | our run |
| 18 | Tashkeel Kitab (a font) | 1.87 | 22.75 | 4.72 | our run |
| 19 | Mishkala | 160 | 26.01 | 6.95 | our run |
| 20 | CBHG |  | 29.91 | 7.69 | its output, published by the CATT authors |
| 21 | Deep Diacritization D3 |  | 32.63 | 9.28 | its output, published by the CATT authors |
| 22 | arabic-diacritizer | 48.1 | 32.89 | 9.32 | our run |
| 23 | Shakkala |  | 37.22 | 10.01 | its output, published by the CATT authors |
| 24 | Sakhr |  | 38.46 | 7.93 | its output, published by the CATT authors |
| 25 | Abdelsattar BiLSTM, large | 15.9 | 40.34 | 9.40 | our run |
| 26 | Abdelsattar BiLSTM, medium | 4.29 | 41.55 | 9.91 | our run |
| 27 | Abdelsattar BiGRU, small | 1.17 | 43.20 | 10.45 | our run |
| 28 | Horse Tashkeel | 3.65 | 43.48 | 11.05 | our run |
| 29 | Alkhalil |  | 43.69 | 12.75 | its output, published by the CATT authors |
| 30 | Multilevel diacritizer |  | 45.06 | 12.47 | its output, published by the CATT authors |
| 31 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 50.39 | 20.97 | our run |
| 32 | Command R+ |  | 53.80 | 21.40 | its output, published by the CATT authors |
| 33 | Mishkal |  | 54.18 | 15.28 | its output, published by the CATT authors |
| 34 | Farasa |  | 69.53 | 19.63 | its output, published by the CATT authors |

</details>

<details>
<summary><b>WikiNewsMax, counted with CAMeL Lab's program</b>: of 26, Harakat is number 1 and Harakat Mini number 2</summary>

CAMeL Lab's program: a word is right only if every mark is as in the key; it does not count letters.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | **Harakat** | 2.52 | 7.26 |  | our run |
| 2 | **Harakat Mini** | 1.15 | 7.49 |  | our run |
| – | libtashkeel | 4.79 | 8.33 |  | our run, has seen this text |
| 3 | BARQ | 4.08 | 8.72 |  | our run |
| 4 | Nutq | 23.0 | 9.72 |  | our run |
| 5 | CAMeL Lab CT++ |  | 10.30 |  | [section 6.2: 89.7% right](https://aclanthology.org/2024.acl-long.792) |
| 6 | HAT-803M | 1,607 | 11.02 |  | our run |
| 7 | ichkil | 22.3 | 11.30 |  | our run |
| 8 | Fasih (Rawi v3 trained further) | 9.76 | 12.90 |  | our run |
| 9 | Fasih, 8-bit | 2.48 | 12.93 |  | our run |
| 10 | Rawi v3, 8-bit | 2.47 | 15.39 |  | our run |
| 11 | Tashkeel-v3 | 686 | 15.66 |  | our run |
| 12 | Rawi ensemble | 4.95 | 16.63 |  | our run |
| 13 | CATT, encoder-decoder | 92.7 | 17.88 |  | our run |
| 14 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 18.11 |  | our run |
| 15 | Rawi v2 | 9.75 | 18.68 |  | our run |
| 16 | Rawi v2, 8-bit | 2.47 | 18.86 |  | our run |
| 17 | Tashkeel Kitab (a font) | 1.87 | 18.92 |  | our run |
| 18 | Tashkeel Nano 1.1M, commercial | 4.35 | 19.27 |  | our run |
| 19 | CATT, encoder only | 78.0 | 19.44 |  | our run |
| 20 | Mishkala | 160 | 22.92 |  | our run |
| 21 | arabic-diacritizer | 48.1 | 31.51 |  | our run |
| 22 | Abdelsattar BiLSTM, large | 15.9 | 37.63 |  | our run |
| 23 | Horse Tashkeel | 3.65 | 38.09 |  | our run |
| 24 | Abdelsattar BiLSTM, medium | 4.29 | 38.92 |  | our run |
| 25 | Abdelsattar BiGRU, small | 1.17 | 40.98 |  | our run |
| 26 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 46.58 |  | our run |

</details>

<details>
<summary><b>Wild2MaxDiacs, counted with CAMeL Lab's program</b>: of 27, Harakat is number 2 and Harakat Mini number 3</summary>

CAMeL Lab's program: a word is right only if every mark is as in the key; it does not count letters.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | CAMeL Lab CT++ |  | 11.10 |  | [Table 3(b): 88.9% right](https://aclanthology.org/2024.acl-long.792) |
| 2 | **Harakat** | 2.52 | 12.07 |  | our run |
| 3 | **Harakat Mini** | 1.15 | 12.63 |  | our run |
| 4 | HAT-803M | 1,607 | 15.13 |  | our run |
| 5 | Tashkeel-v3 | 686 | 16.67 |  | our run |
| 6 | BARQ | 4.08 | 18.57 |  | our run |
| 7 | ichkil | 22.3 | 19.40 |  | our run |
| 8 | CATT, encoder-decoder | 92.7 | 22.07 |  | our run |
| 9 | Nutq | 23.0 | 22.73 |  | our run |
| 10 | CATT, encoder only | 78.0 | 22.80 |  | our run |
| 11 | Mishkala | 160 | 25.57 |  | our run |
| 12 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 25.60 |  | our run |
| 13 | Fasih, 8-bit | 2.48 | 26.27 |  | our run |
| 14 | Fasih (Rawi v3 trained further) | 9.76 | 26.33 |  | our run |
| 15 | Rawi v3, 8-bit | 2.47 | 27.77 |  | our run |
| 16 | Rawi ensemble | 4.95 | 28.30 |  | our run |
| 17 | Tashkeel Nano 1.1M, commercial | 4.35 | 28.50 |  | our run |
| 18 | Tashkeel Kitab (a font) | 1.87 | 28.77 |  | our run |
| 19 | Rawi v2 | 9.75 | 30.03 |  | our run |
| 20 | Rawi v2, 8-bit | 2.47 | 30.17 |  | our run |
| 21 | arabic-diacritizer | 48.1 | 32.17 |  | our run |
| 22 | libtashkeel | 4.79 | 34.40 |  | our run |
| 23 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 39.73 |  | our run |
| 24 | Horse Tashkeel | 3.65 | 43.27 |  | our run |
| 25 | Abdelsattar BiLSTM, large | 15.9 | 43.30 |  | our run |
| 26 | Abdelsattar BiLSTM, medium | 4.29 | 45.33 |  | our run |
| 27 | Abdelsattar BiGRU, small | 1.17 | 50.47 |  | our run |

</details>

<details>
<summary><b>CATT, counted with the CATT authors' program</b>: of 36, Harakat is number 1 and Harakat Mini number 2</summary>

The CATT authors' program: one accepted writing, and every letter is judged, also those that the key leaves bare.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | **Harakat** | 2.52 | 27.52 | 6.60 | our run |
| 2 | **Harakat Mini** | 1.15 | 27.67 | 6.63 | our run |
| 3 | BARQ | 4.08 | 28.28 | 6.81 | our run |
| 4 | ichkil | 22.3 | 29.49 | 6.92 | our run |
| 5 | HAT-803M | 1,607 | 30.38 | 7.20 | our run |
| 6 | Nutq | 23.0 | 31.37 | 7.48 | our run |
| 7 | Fasih (Rawi v3 trained further) | 9.76 | 32.85 | 7.90 | our run |
| 8 | Fasih, 8-bit | 2.48 | 32.87 | 7.90 | our run |
| 9 | Tashkeel-v3 | 686 | 32.99 | 9.28 | our run |
| 10 | CATT, encoder-decoder | 92.7 | 34.19 | 8.62 | our run |
| 11 | Rawi v3, 8-bit | 2.47 | 34.80 | 8.46 | our run |
| 12 | Rawi ensemble | 4.95 | 35.37 | 8.53 | our run |
| 13 | CATT, encoder only | 78.0 | 35.56 | 8.77 | our run |
| 14 | Tashkeel Nano 1.1M, commercial | 4.35 | 35.81 | 8.81 | our run |
| 15 | Rawi v2, 8-bit | 2.47 | 36.16 | 8.84 | our run |
| 16 | Rawi v2 | 9.75 | 36.22 | 8.87 | our run |
| 17 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 36.66 | 8.86 | our run |
| 18 | GPT-4 Turbo |  | 38.26 | 9.52 | its output, published by the CATT authors |
| 19 | libtashkeel | 4.79 | 39.11 | 9.60 | our run |
| 20 | Tashkeel Kitab (a font) | 1.87 | 39.90 | 9.64 | our run |
| 21 | Mishkala | 160 | 39.91 | 10.69 | our run |
| 22 | CBHG |  | 42.68 | 10.81 | its output, published by the CATT authors |
| 23 | Horse Tashkeel | 3.65 | 45.53 | 12.18 | our run |
| 24 | arabic-diacritizer | 48.1 | 46.95 | 12.49 | our run |
| 25 | Command R+ |  | 48.37 | 13.24 | its output, published by the CATT authors |
| 26 | Deep Diacritization D3 |  | 49.42 | 13.31 | its output, published by the CATT authors |
| 27 | Shakkala |  | 50.39 | 13.49 | its output, published by the CATT authors |
| 28 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 50.41 | 13.50 | our run |
| 29 | Alkhalil |  | 53.42 | 14.23 | its output, published by the CATT authors |
| 30 | Abdelsattar BiLSTM, large | 15.9 | 53.76 | 13.38 | our run |
| 31 | Abdelsattar BiLSTM, medium | 4.29 | 55.07 | 13.89 | our run |
| 32 | Sakhr |  | 56.29 | 13.84 | its output, published by the CATT authors |
| 33 | Abdelsattar BiGRU, small | 1.17 | 58.07 | 14.89 | our run |
| 34 | Multilevel diacritizer |  | 58.08 | 16.50 | its output, published by the CATT authors |
| 35 | Mishkal |  | 60.85 | 16.49 | its output, published by the CATT authors |
| 36 | Farasa |  | 65.79 | 17.83 | its output, published by the CATT authors |

</details>

<details>
<summary><b>CATT, counted with Sadeed's program</b>: of 38, Harakat is number 2 and Harakat Mini number 3</summary>

Sadeed's program: one accepted writing; it leaves out the letters that the key leaves bare.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | Tashkeel-v4 |  | 10.37 | 2.95 | [its card](https://huggingface.co/ahmedsamirtarjama/Tashkeel-v4) |
| 2 | **Harakat** | 2.52 | 10.94 | 3.00 | our run |
| 3 | **Harakat Mini** | 1.15 | 11.09 | 3.03 | our run |
| 4 | BARQ | 4.08 | 11.68 | 3.26 | our run |
| 5 | ichkil | 22.3 | 12.73 | 3.37 | our run |
| 6 | Tashkeel-v3, later weights |  | 14.04 | 4.98 | [its card](https://huggingface.co/ahmedsamirtarjama/Tashkeel-v3) |
| 7 | HAT-803M | 1,607 | 14.25 | 3.81 | our run |
| 8 | Nutq | 23.0 | 15.43 | 4.09 | our run |
| 9 | Tashkeel-v3 | 686 | 17.42 | 6.38 | our run |
| 10 | Fasih (Rawi v3 trained further) | 9.76 | 17.50 | 4.75 | our run |
| 11 | Fasih, 8-bit | 2.48 | 17.51 | 4.76 | our run |
| 12 | CATT, encoder-decoder | 92.7 | 18.81 | 5.58 | our run |
| 13 | Rawi v3, 8-bit | 2.47 | 19.50 | 5.37 | our run |
| 14 | Rawi ensemble | 4.95 | 20.11 | 5.48 | our run |
| 15 | CATT, encoder only | 78.0 | 20.57 | 5.85 | our run |
| 16 | Tashkeel Nano 1.1M, commercial | 4.35 | 20.85 | 5.85 | our run |
| 17 | Rawi v2, 8-bit | 2.47 | 21.12 | 5.89 | our run |
| 18 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 21.25 | 5.90 | our run |
| 19 | Rawi v2 | 9.75 | 21.32 | 5.93 | our run |
| 20 | GPT-4 Turbo |  | 23.80 | 6.78 | its output, published by the CATT authors |
| 21 | libtashkeel | 4.79 | 25.12 | 6.94 | our run |
| 22 | Mishkala | 160 | 25.73 | 8.09 | our run |
| 23 | Tashkeel Kitab (a font) | 1.87 | 25.96 | 6.86 | our run |
| 24 | CBHG |  | 29.17 | 8.49 | its output, published by the CATT authors |
| 25 | Horse Tashkeel | 3.65 | 32.74 | 10.01 | our run |
| 26 | arabic-diacritizer | 48.1 | 33.81 | 10.72 | our run |
| 27 | Deep Diacritization D3 |  | 36.89 | 11.40 | its output, published by the CATT authors |
| 28 | Abdelsattar BiLSTM, large | 15.9 | 37.46 | 10.48 | our run |
| 29 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 38.05 | 11.72 | our run |
| 30 | Shakkala |  | 38.05 | 11.72 | its output, published by the CATT authors |
| 31 | Command R+ |  | 38.54 | 12.63 | its output, published by the CATT authors |
| 32 | Abdelsattar BiLSTM, medium | 4.29 | 38.97 | 11.13 | our run |
| 33 | Sakhr |  | 41.60 | 11.12 | its output, published by the CATT authors |
| 34 | Abdelsattar BiGRU, small | 1.17 | 42.59 | 12.43 | our run |
| 35 | Alkhalil |  | 42.83 | 12.71 | its output, published by the CATT authors |
| 36 | Multilevel diacritizer |  | 48.40 | 15.56 | its output, published by the CATT authors |
| 37 | Mishkal |  | 50.27 | 16.22 | its output, published by the CATT authors |
| 38 | Farasa |  | 63.96 | 20.93 | its output, published by the CATT authors |

</details>

<details>
<summary><b>SadeedDiac-25, counted with Sadeed's program</b>: of 33, Harakat is number 4 and Harakat Mini number 5</summary>

Sadeed's program: one accepted writing; it leaves out the letters that the key leaves bare.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | Claude 3.7 Sonnet |  | 4.67 | 1.39 | [Table 8](https://arxiv.org/abs/2504.21635) |
| 2 | Tashkeel-v4 |  | 5.15 | 1.40 | [its card](https://huggingface.co/ahmedsamirtarjama/Tashkeel-v4) |
| 3 | GPT-4 |  | 5.27 | 3.86 | [Table 8](https://arxiv.org/abs/2504.21635) |
| 4 | **Harakat** | 2.52 | 6.12 | 1.74 | our run |
| 5 | **Harakat Mini** | 1.15 | 6.43 | 1.87 | our run |
| 6 | Tashkeel-v3, later weights |  | 6.63 | 2.26 | [its card](https://huggingface.co/ahmedsamirtarjama/Tashkeel-v3) |
| 7 | HAT-803M | 1,607 | 6.82 | 1.89 | our run |
| 8 | BARQ | 4.08 | 7.58 | 2.29 | our run |
| 9 | Tashkeel-v3 | 686 | 7.90 | 2.85 | our run |
| 10 | Gemini 2.0 Flash |  | 7.99 | 3.19 | [Table 8](https://arxiv.org/abs/2504.21635) |
| 11 | ichkil | 22.3 | 8.65 | 2.48 | our run |
| 12 | CATT, encoder-decoder | 92.7 | 10.18 | 3.17 | our run |
| 13 | CATT, encoder only | 78.0 | 10.79 | 3.14 | our run |
| 14 | Rawi ensemble | 4.95 | 11.68 | 3.37 | our run |
| 15 | Fasih, 8-bit | 2.48 | 11.73 | 3.38 | our run |
| 16 | Fasih (Rawi v3 trained further) | 9.76 | 11.75 | 3.39 | our run |
| 17 | Nutq | 23.0 | 11.81 | 3.47 | our run |
| 18 | Rawi v3, 8-bit | 2.47 | 11.91 | 3.46 | our run |
| 19 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 12.34 | 3.69 | our run |
| 20 | Rawi v2 | 9.75 | 13.54 | 3.99 | our run |
| 21 | Rawi v2, 8-bit | 2.47 | 13.61 | 4.01 | our run |
| 22 | Mishkala | 160 | 13.62 | 4.67 | our run |
| 23 | Sadeed |  | 13.74 | 7.29 | [Table 8](https://arxiv.org/abs/2504.21635) |
| 24 | Tashkeel Nano 1.1M, commercial | 4.35 | 14.51 | 4.35 | our run |
| 25 | arabic-diacritizer | 48.1 | 20.56 | 7.01 | our run |
| 26 | libtashkeel | 4.79 | 20.93 | 6.48 | our run |
| 27 | Tashkeel Kitab (a font) | 1.87 | 24.96 | 7.56 | our run |
| 28 | Abdelsattar BiLSTM, large | 15.9 | 30.51 | 8.72 | our run |
| 29 | Abdelsattar BiLSTM, medium | 4.29 | 31.83 | 9.20 | our run |
| 30 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 33.66 | 15.40 | our run |
| 31 | Abdelsattar BiGRU, small | 1.17 | 35.30 | 10.65 | our run |
| 32 | Horse Tashkeel | 3.65 | 42.88 | 14.69 | our run |
| 33 | Aya-23-8B |  | 47.49 | 25.63 | [Table 8](https://arxiv.org/abs/2504.21635) |

</details>

<details>
<summary><b>Fadel's test, counted with Fadel's program</b>: of 31, Harakat is number 22 and Harakat Mini number 23</summary>

Fadel's program: one accepted writing, and every letter is judged, also those that the key leaves bare.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | SUKOUN |  | 3.34 | 1.16 | [Table 6 of the Sadeed paper](https://arxiv.org/abs/2504.21635) |
| 2 | PTCAD |  | 4.19 | 1.10 | [Table 6 of the Sadeed paper](https://arxiv.org/abs/2504.21635) |
| 3 | Sadeed |  | 4.49 | 1.68 | [Table 6](https://arxiv.org/abs/2504.21635) |
| 4 | CATT, encoder only | 78.0 | 4.58 | 1.78 | our run |
| 5 | arabic-diacritizer | 48.1 | 5.09 | 1.67 | our run |
| 6 | Deep Diacritization D3 |  | 5.34 | 1.83 | [Table 6 of the Sadeed paper](https://arxiv.org/abs/2504.21635) |
| 7 | Fadel and others 2019 |  | 5.38 | 1.78 | [Table 6 of the Sadeed paper](https://arxiv.org/abs/2504.21635) |
| – | HAT-803M | 1,607 | 5.42 | 1.58 | our run, has seen this text |
| 8 | CATT, encoder-decoder | 92.7 | 5.71 | 3.50 | our run |
| 9 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 6.25 | 2.06 | our run |
| 10 | Tashkeel Nano 1.1M, commercial | 4.35 | 6.86 | 2.26 | our run |
| 11 | Rawi v3, 8-bit | 2.47 | 7.09 | 2.34 | our run |
| 12 | Tashkeel-v3 | 686 | 7.49 | 2.17 | our run |
| 13 | Rawi ensemble | 4.95 | 7.51 | 2.44 | our run |
| 14 | ichkil | 22.3 | 7.75 | 2.33 | our run |
| 15 | Nutq | 23.0 | 7.87 | 2.59 | our run |
| 16 | BARQ with its option KEEP_SUKUN |  | 8.57 | 2.67 | [README](https://github.com/PlanetBlindTech/barq#readme) |
| 17 | Rawi v2 | 9.75 | 8.68 | 2.84 | our run |
| 18 | Rawi v2, 8-bit | 2.47 | 8.74 | 2.85 | our run |
| 19 | Fasih (Rawi v3 trained further) | 9.76 | 9.09 | 2.90 | our run |
| 20 | Fasih, 8-bit | 2.48 | 9.12 | 2.91 | our run |
| 21 | BARQ | 4.08 | 9.52 | 2.92 | our run |
| 22 | **Harakat** | 2.52 | 9.83 | 2.95 | our run |
| 23 | **Harakat Mini** | 1.15 | 10.26 | 3.12 | our run |
| 24 | Mishkala | 160 | 12.65 | 5.59 | our run |
| 25 | libtashkeel | 4.79 | 20.94 | 7.06 | our run |
| 26 | Abdelsattar BiLSTM, large | 15.9 | 23.85 | 6.85 | our run |
| 27 | Abdelsattar BiLSTM, medium | 4.29 | 24.77 | 7.23 | our run |
| 28 | Abdelsattar BiGRU, small | 1.17 | 27.57 | 8.34 | our run |
| 29 | Tashkeel Kitab (a font) | 1.87 | 27.94 | 9.77 | our run |
| 30 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 35.67 | 25.42 | our run |
| 31 | Horse Tashkeel | 3.65 | 49.82 | 19.09 | our run |

</details>

<details>
<summary><b>WikiNews 2024, counted with text2tashkeel's program</b>: of 25, Harakat is number 2 and Harakat Mini number 3</summary>

Text2tashkeel's program: every letter is judged, also those that the key leaves bare.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | Nutq | 23.0 | 31.66 | 6.98 | our run |
| 2 | **Harakat** | 2.52 | 32.36 | 7.07 | our run |
| 3 | **Harakat Mini** | 1.15 | 32.45 | 7.08 | our run |
| 4 | BARQ | 4.08 | 33.42 | 7.40 | our run |
| 5 | ichkil | 22.3 | 34.74 | 7.87 | our run |
| 6 | HAT-803M | 1,607 | 34.96 | 8.01 | our run |
| 7 | Fasih (Rawi v3 trained further) | 9.76 | 36.18 | 8.64 | our run |
| 8 | Fasih, 8-bit | 2.48 | 36.26 | 8.65 | our run |
| 9 | Rawi v3, 8-bit | 2.47 | 38.44 | 9.08 | our run |
| 10 | Rawi ensemble | 4.95 | 38.77 | 9.53 | our run |
| 11 | Tashkeel-v3 | 686 | 39.20 | 11.50 | our run |
| 12 | CATT, encoder-decoder | 92.7 | 40.44 | 10.52 | our run |
| 13 | libtashkeel | 4.79 | 40.67 | 10.18 | our run |
| – | Tashkeel Nano 1.1M, 8-bit | 1.91 | 41.11 | 10.22 | our run, has seen this text |
| 14 | Rawi v2 | 9.75 | 41.19 | 10.37 | our run |
| 15 | Rawi v2, 8-bit | 2.47 | 41.23 | 10.38 | our run |
| 16 | Tashkeel Nano 1.1M, commercial | 4.35 | 42.01 | 10.45 | our run |
| 17 | CATT, encoder only | 78.0 | 42.52 | 10.92 | our run |
| 18 | Tashkeel Kitab (a font) | 1.87 | 42.58 | 10.57 | our run |
| 19 | Mishkala | 160 | 46.65 | 12.96 | our run |
| 20 | arabic-diacritizer | 48.1 | 51.72 | 15.98 | our run |
| 21 | Abdelsattar BiLSTM, large | 15.9 | 52.88 | 15.67 | our run |
| 22 | Abdelsattar BiLSTM, medium | 4.29 | 54.33 | 16.39 | our run |
| 23 | Horse Tashkeel | 3.65 | 55.15 | 16.90 | our run |
| 24 | Abdelsattar BiGRU, small | 1.17 | 55.69 | 17.03 | our run |
| 25 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 58.81 | 20.10 | our run |

</details>

<details>
<summary><b>WikiNews 2014, one writing, counted with text2tashkeel's program</b>: of 34, Harakat is number 2 and Harakat Mini number 3</summary>

Text2tashkeel's program: every letter is judged, also those that the key leaves bare.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| – | GPT-4 Turbo |  | 2.19 | 0.61 | its output, published by the CATT authors, has seen this text |
| 1 | Nutq | 23.0 | 7.43 | 1.92 | our run |
| 2 | **Harakat** | 2.52 | 8.21 | 2.07 | our run |
| 3 | **Harakat Mini** | 1.15 | 8.44 | 2.14 | our run |
| – | libtashkeel | 4.79 | 8.90 | 2.11 | our run, has seen this text |
| 4 | BARQ | 4.08 | 10.49 | 2.81 | our run |
| 5 | HAT-803M | 1,607 | 12.54 | 3.23 | our run |
| 6 | ichkil | 22.3 | 12.99 | 3.38 | our run |
| 7 | Fasih (Rawi v3 trained further) | 9.76 | 14.01 | 3.69 | our run |
| 8 | Fasih, 8-bit | 2.48 | 14.05 | 3.70 | our run |
| 9 | Rawi v3, 8-bit | 2.47 | 17.19 | 4.74 | our run |
| 10 | Tashkeel-v3 | 686 | 17.87 | 7.17 | our run |
| 11 | Rawi ensemble | 4.95 | 18.61 | 5.09 | our run |
| 12 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 20.06 | 5.44 | our run |
| 13 | Rawi v2 | 9.75 | 20.21 | 5.65 | our run |
| 14 | CATT, encoder-decoder | 92.7 | 20.33 | 7.40 | our run |
| 15 | Rawi v2, 8-bit | 2.47 | 20.41 | 5.73 | our run |
| 16 | Tashkeel Nano 1.1M, commercial | 4.35 | 20.78 | 5.77 | our run |
| 17 | CATT, encoder only | 78.0 | 22.09 | 6.58 | our run |
| 18 | Tashkeel Kitab (a font) | 1.87 | 22.75 | 5.73 | our run |
| 19 | Mishkala | 160 | 26.01 | 8.47 | our run |
| 20 | CBHG |  | 29.91 | 9.36 | its output, published by the CATT authors |
| 21 | Deep Diacritization D3 |  | 32.63 | 11.30 | its output, published by the CATT authors |
| 22 | arabic-diacritizer | 48.1 | 32.89 | 11.34 | our run |
| 23 | Shakkala |  | 37.22 | 12.20 | its output, published by the CATT authors |
| 24 | Sakhr |  | 38.46 | 9.61 | its output, published by the CATT authors |
| 25 | Abdelsattar BiLSTM, large | 15.9 | 40.34 | 11.39 | our run |
| 26 | Abdelsattar BiLSTM, medium | 4.29 | 41.55 | 12.02 | our run |
| 27 | Abdelsattar BiGRU, small | 1.17 | 43.20 | 12.69 | our run |
| 28 | Horse Tashkeel | 3.65 | 43.48 | 13.45 | our run |
| 29 | Alkhalil |  | 43.69 | 15.51 | its output, published by the CATT authors |
| 30 | Multilevel diacritizer |  | 45.06 | 15.15 | its output, published by the CATT authors |
| 31 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 50.39 | 25.45 | our run |
| 32 | Command R+ |  | 53.80 | 25.96 | its output, published by the CATT authors |
| 33 | Mishkal |  | 54.18 | 18.55 | its output, published by the CATT authors |
| 34 | Farasa |  | 69.53 | 23.78 | its output, published by the CATT authors |

</details>

<details>
<summary><b>CATT, counted with text2tashkeel's program</b>: of 36, Harakat is number 1 and Harakat Mini number 2</summary>

Text2tashkeel's program: every letter is judged, also those that the key leaves bare.

|  | System | MB | Words wrong, % | Letters wrong, % | From |
| --: | --- | --: | --: | --: | --- |
| 1 | **Harakat** | 2.52 | 27.50 | 8.00 | our run |
| 2 | **Harakat Mini** | 1.15 | 27.65 | 8.03 | our run |
| 3 | BARQ | 4.08 | 28.26 | 8.25 | our run |
| 4 | ichkil | 22.3 | 29.48 | 8.38 | our run |
| 5 | HAT-803M | 1,607 | 30.37 | 8.72 | our run |
| 6 | Nutq | 23.0 | 31.36 | 9.07 | our run |
| 7 | Fasih (Rawi v3 trained further) | 9.76 | 32.83 | 9.57 | our run |
| 8 | Fasih, 8-bit | 2.48 | 32.85 | 9.57 | our run |
| 9 | Tashkeel-v3 | 686 | 32.97 | 11.37 | our run |
| 10 | CATT, encoder-decoder | 92.7 | 34.18 | 10.46 | our run |
| 11 | Rawi v3, 8-bit | 2.47 | 34.78 | 10.24 | our run |
| 12 | Rawi ensemble | 4.95 | 35.35 | 10.33 | our run |
| 13 | CATT, encoder only | 78.0 | 35.54 | 10.63 | our run |
| 14 | Tashkeel Nano 1.1M, commercial | 4.35 | 35.80 | 10.68 | our run |
| 15 | Rawi v2, 8-bit | 2.47 | 36.14 | 10.71 | our run |
| 16 | Rawi v2 | 9.75 | 36.21 | 10.75 | our run |
| 17 | Tashkeel Nano 1.1M, 8-bit | 1.91 | 36.64 | 10.75 | our run |
| 18 | GPT-4 Turbo |  | 38.24 | 11.54 | its output, published by the CATT authors |
| 19 | libtashkeel | 4.79 | 39.09 | 11.64 | our run |
| 20 | Mishkala | 160 | 39.89 | 12.96 | our run |
| 21 | Tashkeel Kitab (a font) | 1.87 | 39.89 | 11.67 | our run |
| 22 | CBHG |  | 42.67 | 13.12 | its output, published by the CATT authors |
| 23 | Horse Tashkeel | 3.65 | 45.51 | 14.78 | our run |
| 24 | arabic-diacritizer | 48.1 | 46.93 | 15.15 | our run |
| 25 | Command R+ |  | 48.55 | 16.13 | its output, published by the CATT authors |
| 26 | Deep Diacritization D3 |  | 49.40 | 16.14 | its output, published by the CATT authors |
| 27 | Shakkala |  | 50.37 | 16.37 | its output, published by the CATT authors |
| 28 | Shakkala, 8-bit copy by text2tashkeel | 10.1 | 50.39 | 16.38 | our run |
| 29 | Alkhalil |  | 53.40 | 17.27 | its output, published by the CATT authors |
| 30 | Abdelsattar BiLSTM, large | 15.9 | 53.76 | 16.20 | our run |
| 31 | Abdelsattar BiLSTM, medium | 4.29 | 55.06 | 16.82 | our run |
| 32 | Sakhr |  | 56.29 | 16.77 | its output, published by the CATT authors |
| 33 | Abdelsattar BiGRU, small | 1.17 | 58.06 | 18.03 | our run |
| 34 | Multilevel diacritizer |  | 58.06 | 20.02 | its output, published by the CATT authors |
| 35 | Mishkal |  | 60.92 | 20.02 | its output, published by the CATT authors |
| 36 | Farasa |  | 65.79 | 21.58 | its output, published by the CATT authors |

</details>
<!-- end -->

## Did we run them right?

Every system runs as its makers publish it, at a fixed version and with its default settings, without our rules. (One exception: Nutq runs without its list of words, as in its author's own benchmark. The list would cost it 0.2 points on WikiNews 2014.) Where its makers, or others, publish a figure for one of these tests, we counted our run with the same program.

<!-- table: theirs -->
Of 33 such figures, for 15 systems, 26 are within 0.2 points of ours. The largest difference is 1.31 points (BARQ on CATT).

<details>
<summary>All of them</summary>

| System | Test | Counted with |  | They say, % | We count, % | Difference | Where they say it |
| --- | --- | --- | --- | --: | --: | --: | --- |
| BARQ | WikiNews 2014, one writing | Fadel's program | words | 10.48 | 10.49 | +0.02 | README |
| BARQ | CATT | text2tashkeel's program | letters | 9.56 | 8.25 | −1.31 | text2tashkeel's benchmark report, which does not name the version of BARQ |
| BARQ | WikiNews 2024 | text2tashkeel's program | letters | 8.08 | 7.40 | −0.68 | text2tashkeel's benchmark report, which does not name the version of BARQ |
| BARQ | WikiNews 2014, one writing | text2tashkeel's program | letters | 3.50 | 2.81 | −0.69 | text2tashkeel's benchmark report, which does not name the version of BARQ |
| CATT, encoder only | CATT | the CATT authors' program | words | 35.51 | 35.56 | +0.05 | paper, version 3 on arXiv, Table 4; the printed version has 35.60 and 8.81 |
| CATT, encoder only | WikiNews 2014, one writing | the CATT authors' program | words | 22.13 | 22.09 | −0.04 | paper, version 3 on arXiv, Table 5 |
| CATT, encoder-decoder | CATT | the CATT authors' program | words | 34.19 | 34.19 | +0.00 | paper, version 3 on arXiv, Table 4 |
| CATT, encoder-decoder | WikiNews 2014, one writing | the CATT authors' program | words | 20.06 | 20.33 | +0.27 | paper, version 3 on arXiv, Table 5; the printed version has 20.75 and 6.07 |
| Deep Diacritization D3 | CATT | the CATT authors' program | words | 49.42 | 49.42 | +0.00 | CATT paper, Table 4 |
| Deep Diacritization D3 | WikiNews 2014, one writing | the CATT authors' program | words | 32.62 | 32.63 | +0.01 | CATT paper, Table 5 |
| Fasih (Rawi v3 trained further) | CATT | text2tashkeel's program | letters | 9.57 | 9.57 | +0.00 | text2tashkeel's benchmark report |
| Fasih (Rawi v3 trained further) | WikiNews 2024 | text2tashkeel's program | letters | 8.64 | 8.64 | −0.00 | text2tashkeel's benchmark report |
| Fasih (Rawi v3 trained further) | WikiNews 2014, one writing | text2tashkeel's program | letters | 3.69 | 3.69 | +0.00 | text2tashkeel's benchmark report |
| GPT-4 Turbo | CATT | the CATT authors' program | words | 38.31 | 38.26 | −0.05 | CATT paper, Table 4 |
| ichkil | Fadel's test | Fadel's program | words | 7.74 | 7.75 | +0.01 | card |
| libtashkeel | CATT | text2tashkeel's program | letters | 11.64 | 11.64 | +0.00 | text2tashkeel's benchmark report |
| libtashkeel | WikiNews 2024 | text2tashkeel's program | letters | 10.18 | 10.18 | +0.00 | text2tashkeel's benchmark report |
| libtashkeel | WikiNews 2014, one writing | text2tashkeel's program | letters | 2.11 | 2.11 | −0.00 | text2tashkeel's benchmark report |
| Nutq | WikiNews 2014, one writing | QCRI's program | words | 4.91 | 5.02 | +0.11 | README |
| Nutq | WikiNews 2014 | QCRI's program | words | 4.40 | 4.50 | +0.10 | README |
| Nutq | WikiNews 2024 | QCRI's program | words | 4.34 | 4.31 | −0.03 | README |
| Nutq | CATT | the CATT authors' program | words | 31.38 | 31.37 | −0.01 | benchmark/manifest.json |
| Rawi ensemble | CATT | text2tashkeel's program | letters | 10.39 | 10.33 | −0.06 | text2tashkeel's benchmark report |
| Rawi ensemble | WikiNews 2024 | text2tashkeel's program | letters | 9.63 | 9.53 | −0.10 | text2tashkeel's benchmark report |
| Rawi ensemble | WikiNews 2014, one writing | text2tashkeel's program | letters | 5.22 | 5.09 | −0.13 | text2tashkeel's benchmark report |
| Rawi v2, 8-bit | CATT | text2tashkeel's program | letters | 10.71 | 10.71 | +0.00 | text2tashkeel's benchmark report |
| Rawi v2, 8-bit | WikiNews 2024 | text2tashkeel's program | letters | 10.37 | 10.38 | +0.01 | text2tashkeel's benchmark report |
| Rawi v2, 8-bit | WikiNews 2014, one writing | text2tashkeel's program | letters | 5.73 | 5.73 | +0.00 | text2tashkeel's benchmark report |
| Sakhr | CATT | the CATT authors' program | words | 56.66 | 56.29 | −0.37 | CATT paper, Table 4 |
| Tashkeel Kitab (a font) | Fadel's test | Fadel's program | words | 27.29 | 27.94 | +0.65 | README |
| Tashkeel Nano 1.1M, 8-bit | SadeedDiac-25 | Sadeed's program | words | 12.73 | 12.34 | −0.39 | card, for the 32-bit weights |
| Tashkeel-v3 | SadeedDiac-25 | Sadeed's program | words | 7.91 | 7.90 | −0.01 | card |
| Tashkeel-v3 | CATT | Sadeed's program | words | 17.39 | 17.42 | +0.03 | card |

</details>
<!-- end -->

[bench/rivals.py](bench/rivals.py) is the program that runs them. The address of the run on GitHub, and the size and SHA-256 of every model file, are kept with the counts in [bench/scores/](bench/scores/).

## Tests that some systems have seen

<!-- table: seen -->
- **libtashkeel** on WikiNews 2014 and WikiNewsMax: It gets 6.9% of the words of WikiNews 2014 wrong and 15.3% of WikiNews 2024, the same kind of news marked by the same people. No other system is so uneven, so we take it that WikiNews 2014 was in its training text. Its makers do not say.
- **GPT-4 Turbo** on WikiNews 2014: The CATT authors believe that it was trained on WikiNews 2014: it gets 1.2% of its words wrong, and 19.2% of the words of CATT, which was published later (their section 5).
- **Tashkeel Nano 1.1M, 8-bit** on WikiNews 2024: Its card says that WikiNews 2024 is in its training text.
- **HAT-803M** on Fadel's test: Its card says that 84% of the lines of Fadel's test stand almost word for word in its training text.
- **The Rawi models and Fasih** on WikiNews 2014, in part: their makers say that 119 of its 393 lines share ten words in a row with Rawi's training text. Their numbers stand without brackets. ([source](https://github.com/TigreGotico/text2tashkeel/blob/bf263a357b4f9b9886dac57b49eb763a03d4d104/docs/14-regression-suite.md))
- **Whoever learned from Tashkeela,** on the two tests of old books, which are drawn from it: 1,431 of the 2,500 lines of Fadel's test and 344 of the 600 classical lines of SadeedDiac-25 share a run of eight words, or the whole of a shorter line, with the training text that the CATT authors published (`python bench/overlap.py`). **That does not explain why these systems are ahead.** On the lines that share nothing with it, Harakat gets 5.4% and 5.2% of the words wrong, and still ahead of it are, on Fadel's test, CATT, encoder only (2.4%), CATT, encoder-decoder (2.9%), Tashkeel-v3 (3.1%), ichkil (4.9%), BARQ (4.9%) and Abdelsattar BiLSTM, large (5.0%), and on the classical part of SadeedDiac-25 Tashkeel-v3 (3.1%), HAT-803M (3.7%), CATT, encoder only (4.3%), BARQ (4.4%) and ichkil (4.5%). So their numbers stand in the tables without brackets.
- **The tests that are not old books:** 30 of the 3,000 sentences of Wild2MaxDiacs and 17 of the 454 lines of the modern part of SadeedDiac-25 share such a run with that training text, and no line of the others.
<!-- end -->

What the training text of Harakat and Harakat Mini shares with the tests is in [RESULTS.md](RESULTS.md#training-text-and-the-tests). It was not compared with Fadel's test, nor with the 262 classical lines of SadeedDiac-25 that share a run of 8 words with Tashkeela when punctuation counts (344 when only letters count, as above).

## Not here

<!-- table: left out -->
- **[Tashkeel-v4; the later weights of Tashkeel-v3](https://huggingface.co/ahmedsamirtarjama/Tashkeel-v4)**: behind a form that asks for a name and how the model will be used; v4 allows research only. The figures on their cards are in the tables.
- **QCRI 2025, Mubarak 2019, Elmallah 2024, SUKOUN, Sadeed**: the models are not published. Their figures are in the tables.
- **[CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools)**: its open diacritizer, `camel_diac`, has not been run yet. Its own lab counts 50.8% of the words of Wild2MaxDiacs and 52.5% of WikiNewsMax wrong with its current database (Table 3(b) and section 6.2 of the CT++ paper); its marks follow another convention, and that program forgives none.
- **[Deep Diacritization D2](https://github.com/abjadai/catt)**: of the outputs that the CATT authors published for this project, the files named d2 give the figures that their paper prints for D3, and stand here as D3; the files named d3 are broken, with 99% of the words wrong.
- **[PTCAD](https://huggingface.co/AbderrahmanSkiredj1/arabertv02_tashkeel_fadel)**: the weights are published without a program or a word on how to use them. Its figure is in the tables.
- **Claude, GPT, Gemini and other chatbots**: they cost money and change without notice. The figures that others published are in the tables; nobody has published any for the newest ones.
- **[Fine-Tashkeel](https://huggingface.co/basharalrfooh/Fine-Tashkeel)**: a ByT5 that writes the text out one byte at a time, too slow for these tests on a processor. It learned from Tashkeela; its card gives 0.95% of letters and 2.49% of words wrong on old books, by its own test.
- **Tashkeel-50M, Emhotob-50M, Tashkeel-350M and 700M, Qwen3.5-4B with DiacriticS, Flan-T5 small**: they write the text out word by word and can change it. Where they give figures on a test used here, Harakat is ahead: DiacriticS 8.2% of words wrong on SadeedDiac-25, by its own edition of that test's scorer.
- **[Tashkeel Nano 4.5M](https://huggingface.co/ahmadsy/tashkeel-nano-4p5m)**: its author replaced it with the 1.1M model, which is here; its card gives 31% of words wrong on SadeedDiac-25.
- **Tashkeel-v2; dengjen-tashkeel; alfareed-tashkeel; text2tashkeel's copies of arabic-diacritizer (bilstm) and CATT; Abdelsattar's other sizes**: an older version, copies and sisters of systems that are here.
- **Tashkeel-v4-Saudi, VoiceTut Egyptian and others for a dialect**: they write a dialect, not Standard Arabic.
- **Al-Sila/Rawi; the CNN by mohamed300atef**: not open: the first behind a form, the second without weights or program.
<!-- end -->

Two public tests are missing: ClArTTS, because the book that it reads is in Harakat's training text, and in that of every other system the lab looked at; and the news of the Arabic Speech Corpus, because its key is a transcript with about 5 wrong words in 100. The lab counted 11.1% there for Harakat, 11.4% for Harakat Mini and 16.7% for Rawi ([RESULTS.md](RESULTS.md)).

## Check it, or add a system

- **Our counts:** `python bench/check.py --all` marks every test on your computer with both sizes and compares every count. It needs Python with numpy, and Node.
- **The others:** fork this repository, open Actions, choose "Run the other systems" and press "Run workflow". GitHub's machines fetch every model from its makers, run it and count it.
- **The tables on this page:** `python bench/scoreboard.py --check` makes them again from the counts.
- **To add a system,** write it into `SYSTEMS` and `loader()` in [bench/rivals.py](bench/rivals.py) and open a pull request. The workflow runs it on every test, and its numbers stand on the page of the run.
- **To add a published figure,** write it with its source into [bench/published.json](bench/published.json) and run `python bench/scoreboard.py`.

The outputs of the systems without a size were published by the authors of the CATT paper ([Alasmary and others, 2024](https://aclanthology.org/2024.arabicnlp-1.21)). Horse Tashkeel: Powered by Horse Models (https://2008-horse.com/licensing/).

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
