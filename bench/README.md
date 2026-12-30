# bench

How the numbers on our pages are made, and how to make them again. Everything needs Python 3.10 and numpy; `check.py` also needs Node 18.

| Program | What it does |
|---|---|
| [`check.py`](check.py) | marks the public tests with the engine in this repository, counts the mistakes and compares every count with the published one; `--wasm` does it with the WebAssembly network of the demo page ([`mark_page.mjs`](mark_page.mjs)), about ten times as fast; `--write` publishes new ones |
| [`scoreboard.py`](scoreboard.py) | makes the tables of [SCOREBOARD.md](../SCOREBOARD.md), [README.md](../README.md) and [CLAIMS.md](../CLAIMS.md) from the counts, and works out every claim; `--check` only compares |
| [`rivals.py`](rivals.py) | runs the other systems, each as its makers publish it, and counts them the same way. These are other people's programs: read them first, or let the workflow "Run the other systems" do it on GitHub's machines |
| [`check_scorers.py`](check_scorers.py) | compares our copies of other people's scorers with their own programs, line by line |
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

One file a system, made by `check.py` (Harakat) and `rivals.py` (the others). For every test and every scorer it holds five numbers: words judged, words wrong, letters judged, letters wrong, and lines that the scorer left out. `reader` is our scorer with every accepted writing and `first` with the key's first writing only; the other names are in `scorers.py`. For `reader` there are also the words judged and the words wrong of every line, so that two systems can be compared line by line. The SHA-256 of the text and of the model, and the address of the run on GitHub, stand beside the counts. No line of a test is in these files. `overlap.json` is written by `overlap.py`.

## results/

The logs behind every number in README.md and RESULTS.md, copied from the lab. Each is a plain table; the systems' names are explained at the end of RESULTS.md.

| File | What it holds |
|---|---|
| `exam-c7nbq.txt` | Harakat as in `engine/` (`js-c7nbq-lead+j`), the same model without the empty sign before a line (`js-c7nbq+j`), the previous model (`js-b9h+j`) and rawi-ensemble, on every test (Wild2MaxDiacs as a whole, the everyday web text with the key's first writing only) |
| `exam-fresh-2026v11-c7nbq.txt` | the same four on the 2026 test, key v1.1 |
| `wild2max-score-c7nbq.txt` | Wild2MaxDiacs, words wrong by kind of writing |
| `varied-c7nbq.txt` | the everyday web text with every writing the key lists, words wrong by kind of page |
| `wild2max-leak-c7nbq.json` | the Wild2MaxDiacs sentences that share a run of 8 words with the lab's training materials, and the scores without them |
| `fresh-report-c7nbq.txt` | the 2026 test (key v1.0, every writing) by publisher and kind of text, and without the lines that share a run of 8 words with the lab's training materials |
| `bootstrap-c7nbq.txt` | this model against the previous one, line by line: the difference in words wrong, with a 95% range |
| `first-word-c7nbq.txt` | the empty sign before a line: words wrong at the start of a line and over all words, with and without it |
| `overlap-c7nbq.txt` | the test lines that this model's training text touches |
| `exam-b9h.txt` | the previous model (`js-b9h+j`), the same model in other forms, an earlier lab model and rawi-ensemble, on every test (Wild2MaxDiacs as a whole, the everyday web text with the key's first writing only) |
| `exam-fresh-2026v11-b9.txt` | the previous model, earlier lab models and rawi-ensemble on the 2026 test, key v1.1 |
| `wild2max-score-b9h.txt` | the previous model on Wild2MaxDiacs, words wrong by kind of writing |
| `varied-b9h.txt` | the previous model on the everyday web text with every writing the key lists, words wrong by kind of page |
| `wild2max-leak-b9.json` | the Wild2MaxDiacs sentences that share a run of 8 words with the training text, and the scores without them (the previous model without the guard) |
| `exam-b9nbq-packed.txt` | the previous model without the guard, run by the lab's Python code, with WikiNews 2014 and all of SadeedDiac-25's classical part |
| `exam-fresh-2026.txt`, `exam-fresh-2026v11.txt` | every system on the 2026 test, key v1.0 and key v1.1 |
| `fresh-report.txt` | the 2026 test as first scored (key v1.0, earlier lab models): by publisher and kind of text, and without the lines that share a run of 8 words with the training materials |
| `exam-wild2max.txt` | every system on Wild2MaxDiacs |
| `exam-sadeed-classic-clean.txt` | every system on SadeedDiac-25's classical part, all of it and the lines that share no run of 8 words with Tashkeela |
| `quran-test.txt` | the output of `node engine/test_quran.mjs engine/quran-simple.txt` |

The rows for ClArTTS were taken out of `exam-b9h.txt` and `exam-b9nbq-packed.txt`, and the logs of this model were made without it: the book that test reads is in the training text. In the four Wild2MaxDiacs files, the kind of writing that the test names after the chatbot that wrote it is labelled `Chatbot`. Nothing else in the logs was changed.

## fresh-2026/

The 2026 test: its text, both answer keys, the sources of every line and the records of how the keys were made. See [fresh-2026/README.md](fresh-2026/README.md).
