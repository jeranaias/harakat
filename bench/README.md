# bench

`score.py` scores a system's marked text against an answer key, the way every number in [RESULTS.md](../RESULTS.md) was counted:

```sh
python bench/score.py KEY PRED            # the key's first writing of every word
python bench/score.py KEY-any.txt PRED    # every accepted writing (form1/form2); --any does the same for another file name
```

It needs Python 3 and numpy. It prints the share of judged letters with a wrong mark (with a 95% range), the same without word endings, the share of words wrong, and the share of words wrong without endings.

## results/

The logs behind every number in README.md and RESULTS.md, copied from the lab. Each is a plain table; the systems' names are explained at the end of RESULTS.md.

| File | What it holds |
|---|---|
| `exam-b9h.txt` | Harakat as in `engine/` (`js-b9h+j`), the same model in other forms, an earlier lab model and rawi-ensemble, on every test (Wild2MaxDiacs as a whole, the everyday web text with the key's first writing only) |
| `wild2max-score-b9h.txt` | Wild2MaxDiacs, words wrong by kind of writing |
| `varied-b9h.txt` | the everyday web text with every writing the key lists, words wrong by kind of page |
| `wild2max-leak-b9.json` | the Wild2MaxDiacs sentences that share a run of 8 words with the training text, and the scores without them (model without the guard) |
| `exam-b9nbq-packed.txt` | the model without the guard, run by the lab's Python code, with WikiNews 2014 and all of SadeedDiac-25's classical part |
| `exam-fresh-2026.txt`, `exam-fresh-2026v11.txt` | every system on the 2026 test, key v1.0 and key v1.1 |
| `fresh-report.txt` | the 2026 test as first scored (key v1.0, earlier lab models): by publisher and kind of text, and without the lines that share a run of 8 words with the training materials |
| `exam-wild2max.txt` | every system on Wild2MaxDiacs |
| `exam-sadeed-classic-clean.txt` | every system on SadeedDiac-25's classical part, all of it and the lines that share no run of 8 words with Tashkeela |
| `quran-test.txt` | the output of `node engine/test_quran.mjs engine/quran-simple.txt` |

The rows for ClArTTS were taken out of `exam-b9h.txt` and `exam-b9nbq-packed.txt`: the book that test reads is in the training text. In the two Wild2MaxDiacs files, the kind of writing that the test names after the chatbot that wrote it is labelled `Chatbot`. Nothing else in the logs was changed.

## fresh-2026/

The 2026 test: its text, both answer keys, the sources of every line and the records of how the keys were made. See [fresh-2026/README.md](fresh-2026/README.md).
