# The 2026 test

332 lines of Arabic published in 2026, with full answer keys made for Harakat's tests. How the keys were made, and the scores, are in [RESULTS.md](../../RESULTS.md).

## Licence and sources

The marked test is released under the Creative Commons Attribution-ShareAlike 4.0 licence (CC BY-SA 4.0, <https://creativecommons.org/licenses/by-sa/4.0/>). The letters are the publishers' own; the marks were added for this test. `exam/fresh-2026.meta.tsv` gives the publisher, kind of text, date and address of every line (columns `test_line`, `input_line`, `publisher`, `kind`, `date`, `url`).

- GOV.UK: contains public sector information licensed under the Open Government Licence v3.0 (<https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/>).
- Global Voices in Arabic (<https://ar.globalvoices.org>): CC BY 3.0. The authors and translators of each article are named on its page.
- Arabic Wikipedia: CC BY-SA 4.0. The authors of each article are listed in its history.
- Arabic Wikinews: CC BY-SA 4.0.

Four of the Global Voices articles were first published by Global Voices' partners and republished by Global Voices under content-sharing agreements. Their 14 lines are credited to the first publishers below. The Arabic versions appeared on Global Voices in 2026; the IciCongo original is from 2024.

| Test lines | Global Voices article | First published by | Original article |
|---|---|---|---|
| 215-219 | <https://ar.globalvoices.org/2026/11/15/100380/> | Exile Hub, 15 August 2026 | <https://www.exile-hub.org/post/through-the-days-i-long-to-go-home> |
| 231-233 | <https://ar.globalvoices.org/2026/10/08/98577/> | IciCongo, 12 December 2024 | <https://icicongo.net/2024/12/12/quand-des-civils-abusent-aussi-et-violent-des-deplaces-de-guerre-en-ville-de-goma/> |
| 244-246 | <https://ar.globalvoices.org/2026/12/19/100895/> | Dialogue Earth, 11 November 2026 | <https://dialogue.earth/en/climate/mama-aleta-dont-wait-for-permission-to-protect-mother-nature/> |
| 249-251 | <https://ar.globalvoices.org/2026/12/18/101217/> | CONNECTAS, 7 October 2026 | <https://www.connectas.org/analisis/envejecimiento-america-latina-pensiones-cuidados/> |

## Files

The paths are those of the lab's test folder, so the freeze files below can check them.

| File | What it is |
|---|---|
| `CONVENTIONS.md` | the marking rules of key v1.0, frozen with it. Its words "two people mark it independently" were written before the marking: both markings were made by an AI (see RESULTS.md) |
| `exam/fresh-2026.txt` | key v1.0 with the first writing of every word; take the marks off to get the input |
| `exam/fresh-2026-any.txt` | key v1.0 with every accepted writing, written form1/form2 |
| `exam/fresh-2026.lines` | for every test line, its line in the collected text |
| `exam/fresh-2026.meta.tsv` | the source of every line |
| `exam/FREEZE.sha256` | SHA-256 of every file behind key v1.0, written on 29 December 2026 at 12:20 UTC, before any system ran on the text |
| `key/diff-first-second.tsv` | every word where the first and the second marking differ |
| `tools-key/rules-001.tsv`, `key/settled.tsv` | how each difference was settled, and every change it made |
| `exam-v1.1/` | key v1.1 (the same lines), its added rules (`CONVENTIONS-v1.1.md`) and its hashes (`FREEZE-v1.1.sha256`, 13:49 UTC) |
| `review-v1.1/BRIEF.md`, `review-v1.1/round2/BRIEF.md` | what the reviewers of key v1.1 were told |
| `review-v1.1/changes-v1.1.tsv`, `tools-key/rules-002.tsv`, `key/settled-v1.1.tsv` | the changes of key v1.1 and the reasons given |

The freeze files also list files that stay in the lab (the two full markings, the review items and verdicts, the tools). To check the files that are here:

```sh
cd bench/fresh-2026
sha256sum -c --ignore-missing exam/FREEZE.sha256 exam-v1.1/FREEZE-v1.1.sha256
```
