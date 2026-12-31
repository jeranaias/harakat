# bench

How the numbers on our pages are made, and how to make them again. Everything needs Python 3.10 and numpy; `check.py` also needs Node 18.

| Program | What it does |
|---|---|
| [`check.py`](check.py) | marks the public tests with the engine in this repository and both models, Harakat and Harakat Mini, counts the mistakes and compares every count with the published one; `--model` takes only one of them; `--wasm` does it with the WebAssembly network of the demo page ([`mark_page.mjs`](mark_page.mjs)), about ten times as fast; `--write` publishes new ones |
| [`scoreboard.py`](scoreboard.py) | makes the tables of [SCOREBOARD.md](../SCOREBOARD.md), [README.md](../README.md), [CLAIMS.md](../CLAIMS.md) and [RESULTS.md](../RESULTS.md) and the numbers on the demo page from the counts, and works out every claim; `--check` only compares |
| [`rivals.py`](rivals.py) | runs the other systems, each as its makers publish it, and counts them the same way. These are other people's programs: read them first, or let the workflow "Run the other systems" do it on GitHub's machines |
| [`check_scorers.py`](check_scorers.py) | compares our copies of other people's scorers with their own programs, line by line |
| [`check_examples.mjs`](check_examples.mjs) | marks the examples shown on the README and on the demo page again, and ends with an error if one of them is not what the models write |
| [`overlap.py`](overlap.py) | finds the test lines that stand in the training text that the CATT authors published |
| [`score.py`](score.py) | our scorer, for any text and key (below) |
| [`tests.py`](tests.py), [`scorers.py`](scorers.py) | where every test comes from and how its lines are read; our copies of other people's scorers |
| [`published.json`](published.json) | what other people published about their systems, with the source of every figure |

## score.py

`score.py` scores a system's marked text against an answer key, the way every number in [RESULTS.md](../RESULTS.md) was counted:

```sh
python bench/score.py KEY PRED            # the key's first writing of every word
python bench/score.py KEY-any.txt PRED    # every accepted writing (form1/form2); --any does the same for another file name
```

It needs Python 3 and numpy. It prints the share of judged letters with a wrong mark (with a 95% range), the same without word endings, the share of words wrong, and the share of words wrong without endings.

## scores/

One file a system, made by `check.py` (`harakat.json`, `harakat-mini.json`) and `rivals.py` (the others). For every test and every scorer it holds five numbers: words judged, words wrong, letters judged, letters wrong, and lines that the scorer left out. `reader` is our scorer with every accepted writing and `first` with the key's first writing only; the other names are in `scorers.py`. For `reader` there are also the words judged and the words wrong of every line, so that two systems can be compared line by line. The SHA-256 of the text and of the model, and the address of the run on GitHub, stand beside the counts. No line of a test is in these files. `overlap.json` is written by `overlap.py`.

## results/

The lab's own counts and logs, behind the numbers in RESULTS.md that `check.py` and `rivals.py` do not make. In the logs the systems have the names that the end of RESULTS.md explains.

| File | What it holds |
|---|---|
| `lab.json` | for Harakat, Harakat Mini and Rawi ensemble: the rows of the big table in RESULTS.md, some of which only the lab can count; and the test lines that stand in the text of each stage of the training of our two models |
| `lab-models.json` | the counts of HarakatLab and of the lab's other models that are not released |
| `harakat-c7nbq.json` | the counts of the previous Harakat, in the form of `scores/` |
| `exam-c7nbq.txt` | the previous Harakat (`js-c7nbq-lead+j`), the same without the empty sign before a line (`js-c7nbq+j`), the one before that (`js-b9h+j`) and rawi-ensemble, on every test (Wild2MaxDiacs as a whole, the everyday web text with the key's first writing only) |
| `exam-fresh-2026v11-c7nbq.txt` | the same four on the 2026 test, key v1.1 |
| `wild2max-score-c7nbq.txt`, `varied-c7nbq.txt` | the same four: Wild2MaxDiacs by kind of writing; the everyday web text, every writing, by kind of page |
| `first-word-c7nbq.txt` | the empty sign before a line: words wrong at the start of a line and over all words, with and without it |
| `bootstrap-c7nbq.txt`, `fresh-report-c7nbq.txt`, `overlap-c7nbq.txt`, `wild2max-leak-c7nbq.json` | `c7nbq` against `b9nbq` line by line; on the 2026 test by publisher and kind of text; and the test lines that its training text touches |
| `exam-b9h.txt`, `exam-fresh-2026v11-b9.txt`, `wild2max-score-b9h.txt`, `varied-b9h.txt`, `wild2max-leak-b9.json`, `exam-b9nbq-packed.txt` | the same for `b9nbq` and earlier lab models |
| `exam-fresh-2026.txt`, `exam-fresh-2026v11.txt` | every system on the 2026 test, key v1.0 and key v1.1, as the lab ran them |
| `fresh-report.txt` | the 2026 test as first scored (key v1.0, earlier lab models) |
| `exam-wild2max.txt` | every system on Wild2MaxDiacs |
| `exam-sadeed-classic-clean.txt` | every system on SadeedDiac-25's classical part, all of it and the lines that share no run of 8 words with Tashkeela |
| `quran-test.txt` | the output of `node engine/test_quran.mjs engine/quran-simple.txt` |

## A new model

1. Put the new `harakat.bin` or `harakat-mini.bin` into `engine/` and `docs/`. Copy the old counts, `scores/harakat.json`, to `results/harakat-<run>.json`, and name that file at `BEFORE` in `scoreboard.py`.
2. `python bench/check.py --all --write` counts both models on every test, and `python bench/check.py --all --wasm` must then find the same counts.
3. Bring `results/lab.json` up to date: `scoreboard.py --check` fails until that file names the new model and agrees with the counts.
4. `python bench/scoreboard.py` fills every table and every number about the model, in the pages and on the site. Read what it changed: a claim that no longer holds is an error.
5. Bring *What was measured* and *Where the text comes from* in RESULTS.md up to date by hand.

The rows for ClArTTS were taken out of `exam-b9h.txt` and `exam-b9nbq-packed.txt`, and the later logs were made without it: the book that test reads is in the training text. In the four Wild2MaxDiacs files, the kind of writing that the test names after the chatbot that wrote it is labelled `Chatbot`. Nothing else in the logs was changed.

## fresh-2026/

The 2026 test: its text, both answer keys, the sources of every line and the records of how the keys were made. See [fresh-2026/README.md](fresh-2026/README.md).
