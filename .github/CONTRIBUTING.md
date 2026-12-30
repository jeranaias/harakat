<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

# Contributing to Harakat

Thank you for your interest in contributing to Harakat! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [How to Contribute](#how-to-contribute)
- [Before You Edit](#before-you-edit)
- [Pull Request Process](#pull-request-process)
- [Style Guidelines](#style-guidelines)
- [Testing](#testing)
- [Reporting Bugs](#reporting-bugs)
- [Suggesting Features](#suggesting-features)

## Code of Conduct

This project follows a simple code of conduct: be respectful, be constructive, and focus on the work. We welcome contributors of all backgrounds and experience levels.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally
3. Set up the development environment
4. Create a branch for your changes
5. Make your changes and test them
6. Submit a pull request

## Development Setup

### Prerequisites

- Node 22 (the engine is tested with it), or a current browser
- Git
- Python 3 with numpy, only to score a test with `bench/score.py`

The engine has no dependencies, so there is nothing to install.

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/harakat.git
cd harakat
```

### Verify Installation

```bash
# Mark a line
echo 'ذهب الولد إلى المدرسة' | node engine/mark.mjs

# Test the Quran lookup on the whole Tanzil text
node engine/test_quran.mjs engine/quran-simple.txt
```

The earlier Python version is in `legacy/`; see [Testing](#testing) for its tests.

## How to Contribute

### Types of Contributions

1. **Bug Fixes**: Fix issues in the existing code
2. **Documentation**: Improve or add documentation
3. **Tests**: Add or improve test coverage
4. **Features**: Add new functionality (please discuss first)
5. **Performance**: Optimize existing code

### Before You Start

- Check existing [issues](https://github.com/jeranaias/harakat/issues) to avoid duplicating work
- For large changes, open an issue first to discuss the approach
- Make sure you're working on the latest version of `main`

## Before You Edit

- `engine/quran-simple.txt`, and its copy `docs/quran-simple.txt`, is the Tanzil Project's text. Its licence allows verbatim copies only, so the file must not be edited; updates are listed at <http://tanzil.net/updates/>.
- `bench/fresh-2026/`: the 2026 test and its keys, checked by the SHA-256 hashes in `exam/FREEZE.sha256` and `exam-v1.1/FREEZE-v1.1.sha256`.
- `docs/` holds copies of `harakat.js`, `harakat.bin`, `harakat-mini.bin`, `quran.js` and `quran-simple.txt` for the site. Make changes in `engine/`, then copy the files over.
- Files about the Quran open and close with the formulas (see `engine/quran.js`). Keep them when you edit those files.

## Pull Request Process

1. **Create a branch**: Use a descriptive name like `fix-shadda-detection` or `add-batch-processing`

2. **Make your changes**: Keep commits focused and atomic

3. **Write tests**: All new code should have tests

4. **Update documentation**: If your change affects usage, update the README

5. **Run the tests**: Ensure all tests pass
   ```bash
   node engine/test_quran.mjs engine/quran-simple.txt
   ```
   If the change can move the scores, count every test again, write the tables again, and look at what changed:
   ```bash
   python bench/check.py --all --write
   python bench/scoreboard.py
   ```

6. **Submit the PR**:
   - Provide a clear description of the changes
   - Reference any related issues
   - Include before/after examples if applicable

7. **Address feedback**: Be responsive to review comments

## Style Guidelines

### JavaScript Style

- ES modules with no dependencies: the engine runs unchanged in a browser and in Node
- Use descriptive variable names
- Keep functions focused and small

### Python Style (`bench/` and `legacy/`)

- Follow PEP 8 guidelines
- Add docstrings to functions and classes

### Commit Messages

- Use present tense ("Add feature" not "Added feature")
- Keep the first line under 50 characters
- Add details in the body if needed

Example:
```
Add batch processing for multiple texts

- Implement batch_diacritize() function
- Add tests for batch processing
- Update README with usage examples
```

### Code Comments

- Comment complex logic, not obvious code
- Use Arabic comments for Arabic-specific logic if helpful
- Keep comments up to date with code changes

## Testing

### Running Tests

```bash
# The Quran lookup, on every verse and every run of 4, 5, 6 and 8 words
node engine/test_quran.mjs engine/quran-simple.txt

# Mark a test and score it (Python 3 with numpy)
node engine/mark.mjs --no-quran bench/fresh-2026/exam/fresh-2026.txt > pred.txt
python bench/score.py bench/fresh-2026/exam/fresh-2026.txt pred.txt

# The tests of the earlier Python version (torch, numpy, scikit-learn, pytest)
cd legacy && python -m pytest tests -v
```

CI runs the Quran lookup test, a short marking test, the examples shown on the pages and the earlier version's tests on every push and pull request to `main`. The workflow "Check our claims" marks and counts every public test again and compares every number on our pages with the counts. To add another system to the comparison, see [SCOREBOARD.md](../SCOREBOARD.md#check-it-or-add-a-system).

### Writing Tests

- The engine's tests are Node scripts in `engine/`, like `test_quran.mjs`
- Use descriptive test names
- Test both success and failure cases

Example:
```js
import { readFileSync } from 'node:fs';
import { Harakat } from './harakat.js';

const h = Harakat.from(readFileSync(new URL('./harakat.bin', import.meta.url)));
if (h.mark('مرحبا') === 'مرحبا') throw new Error('no marks were written');
```

## Reporting Bugs

When reporting a bug, please include:

1. **Description**: Clear explanation of the bug
2. **Steps to reproduce**: How to trigger the bug
3. **Expected behavior**: What should happen
4. **Actual behavior**: What actually happens
5. **Environment**: Node version or browser, operating system, and the commit you used
6. **Example input**: The Arabic text that causes the issue

If the wrong marks are in a quotation from the Quran, give the sura and verse instead of pasting the wrongly marked words.

## Suggesting Features

For feature suggestions:

1. Check if the feature already exists
2. Check if it's already been suggested
3. Open an issue with:
   - Clear description of the feature
   - Use case / motivation
   - Example of how it would work
   - Any implementation ideas

## Questions?

- Open an issue for questions about contributing
- Check existing documentation first
- Be patient - this is a solo-maintained project

---

Thank you for contributing to Harakat!

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
