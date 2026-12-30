<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

# Changelog

All notable changes to Harakat will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

A new engine and model replace the Python package of version 3.5.1. [README.md](README.md) describes them, and [RESULTS.md](RESULTS.md) gives every test.

### Added
- `engine/harakat.js`, an ES module with no dependencies, and its model `engine/harakat.bin` (1,146,933 bytes = 1.15 MB, run `v11_micro_q7`: 8-layer adapter-shared transformer packed with Base-7 `14-in-5` group-64 quantization, `q7g` + `ref`). They run in a web page or in Node, with bit-exact SIMD128 WebAssembly acceleration in `wasm/harakat.wasm`. No Tashkeela was used, either in the model or in its teachers.
- The Quran lookup, `engine/quran.js`. Four or more words in a row that stand in the Quran, and a text that is a whole short verse (the first verse of a sura also without its basmala), are written from the Tanzil Project's verified text, `engine/quran-simple.txt` (CC BY 3.0), not by the network.
- `engine/mark.mjs`, a command line for Node, and `engine/test_quran.mjs`, the test of the Quran lookup.
- Optional WebAssembly (SIMD128) forward pass in `wasm/`, copied to `docs/harakat-wasm.js` and `docs/harakat.wasm`. The site loads it in parallel and falls back silently to the JavaScript engine when WebAssembly SIMD is unavailable or loading fails, or when `?engine=js` is in the URL.
- `bench/`: the scorer, the result logs, and the 2026 test with its two keys and their SHA-256 hashes.
- `SCOREBOARD.md`: Harakat and 24 other systems on every public test, counted by us and with the programs of six other groups, beside the figures that others published: who is ahead, where, by how much and why.
- `CLAIMS.md`: what this repository claims, how to check each claim, and what it does not claim.
- `bench/check.py` marks every public test again and compares every count with the published one; with `--wasm` it does so with the network that the demo page runs, in a few minutes. `bench/rivals.py` runs the other systems, `bench/check_scorers.py` compares our copies of other people's scorers with the originals, and `bench/scoreboard.py` makes the tables from the counts and works out the claims.
- Two workflows: "Check our claims", on every change and every Friday, and "Run the other systems". Anyone can start them in a fork.

### Changed
- Licence: the Apache License 2.0, with a NOTICE file, in place of MIT. The earlier Python package in `legacy/` and `examples/` stays under MIT (`legacy/LICENSE`).
- The site at <https://jeranaias.github.io/harakat/> runs the new engine in the browser.
- CI tests the new engine: the Quran lookup on the whole Tanzil text, and a short marking test. The tests of version 3.5.1 run from `legacy/`.
- The files of version 3.5.1 moved to `legacy/`; tag `v3.5.1` has them in their original places. Its examples stay in `examples/`, and its image `docs/demo.gif` stays where it is, because pages outside this repository link to them.
- CONTRIBUTING.md moved to `.github/`.
- The model `engine/harakat.bin` is now the lab's run `v11_micro_q7` (1,146,933 bytes = 1.15 MB, SHA-256 `50943062b2d823571bf14176a66d18e16b12a177dbe7e0d767acf16cbb9ac508`), distilled from the lab's private `t3nb + t4nb_soup` super-teacher ensemble across 11.5M decontaminated modern and classical pieces with `[0, ...X, 0]` position-0 framing and pad attention masking. At 1.15 MB it is the smallest of all 25 systems on `SCOREBOARD.md` while getting 4.13% of words wrong on the 2026 test (3.72% with key v1.1), 5.03% on WikiNews 2024, and 5.99% on PADT. [SCOREBOARD.md](SCOREBOARD.md) and [RESULTS.md](RESULTS.md) also report the scores-only reference ceiling of the private lab super-teachers (weights not released).
- `engine/harakat.js` puts one empty sign in front of every line before the network reads it, as in most of its training. The first word of a line comes out better.

### Fixed
- `mark()` takes off only Arabic marks before marking, so the marks of other scripts (Hebrew points, Devanagari signs, a Latin accent that has no precomposed letter) pass through unchanged.

> **The figures in the entries below** are the ones versions 1.0.0 to 3.5.1 reported. Version 3.5.1's README gave a 2.29% character error rate, measured on a test drawn from the same collection as its training text. On the 2026 test (key v1.0, every writing) that model gets 45.2% of words wrong (`bench/results/exam-fresh-2026.txt`, row `old-harakat`); see [Earlier versions](README.md#earlier-versions) in README.md.

## [3.5.1] - 2025-01-01

### Added
- Docker support with multi-stage build (`Dockerfile`, `docker-compose.yml`)
- OpenAPI documentation with Swagger UI at `/docs` and ReDoc at `/redoc`
- Batch diacritization API endpoint (`/api/diacritize/batch`)
- Terminal demo script and GIF recording tools
- CONTRIBUTING.md with contribution guidelines

### Fixed
- Famous proverb "من جد وجد ومن زرع حصد" now correctly diacritized
- Fixed من/مَنْ (who) vs مِنْ (from) disambiguation in proverb context

## 3.5.0 - 2024-12-29

### Added
- **Quran Mode**: 99.997% accuracy on Quranic text (82,240/82,242 words correct)
- Automatic detection of Quranic phrases
- Embedded Uthmani Quran lookup table (~0.5 MB LZMA compressed)
- `--quran` CLI flag for explicit Quran mode
- `quran_mode` parameter in Python API
- Google Colab interactive notebook
- Comprehensive test suite (23 tests)
- GitHub Actions CI (Python 3.8-3.12)
- Modern Python packaging (pyproject.toml)

### Changed
- Model size: 6 MB → 6.7 MB (includes Quran lookup)
- Improved DER (no case): 1.95% → 1.53% (22% improvement)
- Updated documentation with accurate metrics

### Fixed
- Consistent diacritic statistics across all documentation
- Various minor bug fixes

## 3.0.0 - 2024-12-15

### Added
- ML homograph disambiguation (50+ classifiers)
- Voice correction system (active/passive)
- Calibrated confidence thresholds per classifier
- TF-IDF context features for disambiguation

### Changed
- DER: 2.29% (maintained from V2)
- Improved internal vowel accuracy

## 2.0.0 - 2024-11-01

### Added
- Neural case predictor (BiLSTM + Attention ensemble)
- 97.4% case ending accuracy
- Hybrid correction system

### Changed
- DER: 4.46% → 2.29% (49% reduction)
- Model size: 3.14 MB → ~6 MB

## 1.0.0 - 2024-10-01

### Added
- Initial release
- Error-report disambiguation methodology
- Triple-key lookup architecture
- Confidence routing system
- Regression blacklist

### Performance
- DER: 4.46%
- WER: 12.19%
- Model size: 3.14 MB
- 77% DER reduction from base model (9.06%)

---

## Version Comparison

As each version reported them; see the note above version 3.5.1.

| Version | DER | DER (no case) | WER | Size | Key Feature |
|---------|-----|---------------|-----|------|-------------|
| 3.5.1 | 2.29% | 1.53% | 6.37% | 6.7 MB | Docker, OpenAPI, proverb fix |
| 3.5.0 | 2.29% | 1.53% | 6.37% | 6.7 MB | Quran mode |
| 3.0.0 | 2.29% | 1.95% | 6.44% | ~6 MB | ML classifiers |
| 2.0.0 | 2.29% | — | 6.44% | ~6 MB | Neural case |
| 1.0.0 | 4.46% | — | 12.19% | 3.14 MB | Initial release |

---

## Upgrade Guide

### From 3.5.1 to the new engine

There is no Python package for the new engine. It is a JavaScript module; see [Using the engine](README.md#using-the-engine) in README.md. Version 3.5.1 stays at tag `v3.5.1`, and its files are in `legacy/`.

### From 3.0.0 to 3.5.0

No breaking changes. New features:

```python
# Quran mode (new)
result = diacritize(text, quran_mode=True)

# Auto-detection (default behavior)
result = diacritize(text)  # Detects Quran automatically
```

### From 2.0.0 to 3.0.0

No breaking changes. ML corrections are applied automatically.

### From 1.0.0 to 2.0.0

No breaking changes. Neural case prediction is applied automatically.

---

[Unreleased]: https://github.com/jeranaias/harakat/compare/v3.5.1...main
[3.5.1]: https://github.com/jeranaias/harakat/tree/v3.5.1

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
