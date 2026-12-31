# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Write the tables of the scoreboard, and check that our pages say what the counts give.

    python bench/scoreboard.py            writes the tables in SCOREBOARD.md, README.md and CLAIMS.md, the picture, and the numbers of the demo page
    python bench/scoreboard.py --check    writes nothing; ends with an error if a table, a claim or a file is not as it should be

The tables stand between <!-- table: NAME --> and <!-- end --> in those pages. They are made from bench/scores/ (our counts,
written by check.py for Harakat and by rivals.py for the others) and from bench/published.json (what other people say about
their systems). It needs Python 3.10 and numpy, no network, and a few seconds.

"Ahead" and "behind" are said only where the difference is not chance: the lines of a test are drawn 2,000 times with
replacement, and 95% of the differences between the two systems must lie on one side of zero. Otherwise the two are level.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import numpy as np
import check

ROWS = {   # row: (test, its lines, short name, name, kind of text)
    '2026': ('2026', None, '2026', '2026 test', 'news, official statements and encyclopedia articles published in 2026'),
    'wikinews-2024': ('wikinews-2024', None, 'Wiki News 2024', 'WikiNews 2024', 'news'),
    'wikinews-2014': ('wikinews-2014', None, 'Wiki News 2014', 'WikiNews 2014', 'news'),
    'wikinewsmax': ('wikinewsmax', None, 'Wiki News Max', 'WikiNewsMax', 'the news of WikiNews 2014 with a newer key'),
    'wild2max': ('wild2max', None, 'Wild2 Max', 'Wild2MaxDiacs', "chatbot text, children's books, news, novels, poetry, UN documents"),
    'padt': ('padt', None, 'PADT', 'PADT', 'news'),
    'catt': ('catt', None, 'CATT', 'CATT', 'news'),
    'sadeed-modern': ('sadeed-25', (600, 1054), 'Sadeed modern', 'SadeedDiac-25, modern part', 'web articles'),
    'sadeed-old': ('sadeed-25', (0, 600), 'Sadeed old', 'SadeedDiac-25, classical part', 'old books'),
    'fadel': ('fadel', None, 'Fadel', "Fadel's test", 'old books'),
}
OLD = ('sadeed-old', 'fadel')
MODERN = [r for r in ROWS if r not in OLD]
IN_TEXT = {'2026': 'the 2026 test', 'sadeed-modern': 'the modern part of SadeedDiac-25', 'sadeed-old': 'the classical part of SadeedDiac-25'}   # names inside a sentence
said = lambda row: IN_TEXT.get(row, ROWS[row][3])
NAMES = {**{test: name for test, _, _, name, _ in ROWS.values()}, 'wikinews-2014-one': 'WikiNews 2014, one writing', 'sadeed-25': 'SadeedDiac-25'}
COUNTERS = {   # whose program: what it does
    'qcri': ("QCRI's program", 'knows every accepted writing where its key gives them, and also counts numbers and punctuation as words'),
    'camel': ("CAMeL Lab's program", 'a word is right only if every mark is as in the key; it does not count letters'),
    'catt': ("the CATT authors' program", 'one accepted writing, and every letter is judged, also those that the key leaves bare'),
    'sadeed': ("Sadeed's program", 'one accepted writing; it leaves out the letters that the key leaves bare'),
    'fadel': ("Fadel's program", 'one accepted writing, and every letter is judged, also those that the key leaves bare'),
    'strict': ("text2tashkeel's program", 'every letter is judged, also those that the key leaves bare'),
}
LEAGUES = [('wikinews-2024', 'qcri'), ('wikinews-2014', 'qcri'), ('wikinews-2014-one', 'qcri'), ('wikinews-2014-one', 'catt'), ('wikinewsmax', 'camel'), ('wild2max', 'camel'),
           ('catt', 'catt'), ('catt', 'sadeed'), ('sadeed-25', 'sadeed'), ('fadel', 'fadel'), ('wikinews-2024', 'strict'), ('wikinews-2014-one', 'strict'), ('catt', 'strict')]
SMALL = 10_000_000                                                    # bytes

S = {}
for p in sorted(check.SCORES.glob('*.json')):
    if p.stem != 'overlap': S[p.stem] = json.loads(p.read_text('utf-8'))
OVERLAP = json.loads((check.SCORES / 'overlap.json').read_text('utf-8'))
OURS = list(check.MODELS)                                             # our two sizes: 'harakat' and 'harakat-mini'
US, MINI = (S[s] for s in OURS)
RESULT = lambda f: json.loads((HERE / 'results' / f).read_text('utf-8'))
LAB, LAB_MODELS, BEFORE = RESULT('lab.json'), RESULT('lab-models.json'), RESULT('harakat-c7nbq.json')   # what only the lab can count; its models that stay there; the previous Harakat
BIG = LAB_MODELS['t4_super_ensemble']                                 # HarakatLab, the lab's large model, from which both sizes learned; it is not released
times = lambda s: f"{float(f'{S[s]['bytes'] / US['bytes']:.2g}'):,.0f}"   # how many times the size of Harakat, to two digits
P = json.loads(re.sub(r'\{times ([\w-]+)\}', lambda m: times(m[1]), (HERE / 'published.json').read_text('utf-8')))
RUN = [s for s in S if s not in OURS and not S[s].get('stored')]      # the systems that we ran; of the others somebody published the output
SEEN = {(x['system'], t) for x in P['seen'] for t in x['tests']}
name = lambda s: P['systems'][s]['name']
size = lambda b: f'{b / 1e6:.2f}' if b < 1e7 else f'{b / 1e6:,.1f}' if b < 1e8 else f'{b / 1e6:,.0f}'
listed = lambda x: ' and '.join([', '.join(x[:-1]), x[-1]] if len(x) > 1 else x)
number = lambda n: ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'][n] if n < 13 else str(n)


per_line = lambda counts, test, key: np.array(counts['tests'][test][key].split(), dtype=np.int64)


def rate_of(counts, row, letters=False):
    """% of words, or letters, wrong on one of the ROWS"""
    test, part, *_ = ROWS[row]; r = counts['tests'][test]
    return check.rate((r['kinds'][{'sadeed-modern': 'modern', 'sadeed-old': 'classical'}[row]] if part else r)['reader'], letters)


def chance(words, wrong):
    """of every system (a row of `wrong`, line by line) the % of words wrong, and what gives the 95% range of all differences from system number k"""
    n = len(words)
    drawn = np.random.RandomState(2026).randint(0, n, (2000, n), dtype=np.int64) + np.arange(2000)[:, None] * n   # a generator that gives the same numbers everywhere
    times = np.bincount(drawn.ravel(), minlength=2000 * n).reshape(2000, n)
    rates = 100 * (times @ wrong.T) / (times @ words)[:, None]
    return 100 * wrong.sum(1) / words.sum(), lambda k: np.percentile(rates - rates[:, [k]], [2.5, 97.5], axis=0)


def compare(row, new=False):
    """for each of our models {system: (% of words wrong, difference from our model, its 95% range, 'ahead', 'level' or 'behind')} in our count, best first.
    new: only the lines that share nothing with the training text of overlap.py"""
    test, part, *_ = ROWS[row]
    have = [s for s in S if test in S[s]['tests']]
    keep = np.arange(US['tests'][test]['lines'])[slice(*(part or (None,)))]
    if new: keep = np.setdiff1d(keep, np.array(OVERLAP[test]['shared']) - 1)
    words, wrong = per_line(US, test, 'words_by_line')[keep], np.array([per_line(S[s], test, 'wrong_by_line')[keep] for s in have])
    if any((per_line(S[s], test, 'words_by_line')[keep] != words).any() for s in have): raise SystemExit(f'{test}: not every system was judged on the same words')
    rate, span = chance(words, wrong); order = sorted(range(len(have)), key=lambda i: rate[i])
    def against(k):
        low, high = span(k)
        return {have[i]: (rate[i], rate[i] - rate[k], low[i], high[i], 'ahead' if high[i] < 0 else 'behind' if low[i] > 0 else 'level') for i in order}
    return {own: against(have.index(own)) for own in OURS}


BOTH = {row: compare(row) for row in ROWS}
C, M = ({row: BOTH[row][own] for row in ROWS} for own in OURS)          # every system against Harakat; against Harakat Mini
AGAINST = dict(zip(OURS, (C, M)))
NEW = {row: compare(row, new=True)['harakat'] for row in OLD}
fair = lambda row, systems: [s for s in C[row] if s in systems and (s, ROWS[row][0]) not in SEEN]   # best first
ahead = lambda row, systems, how=('ahead',), own='harakat': [s for s in fair(row, systems) if AGAINST[own][row][s][4] in how]
LITTLE = [s for s in RUN if S[s]['bytes'] < SMALL]
smaller = lambda own: [s for s in RUN if S[s]['bytes'] < S[own]['bytes']]
mb = lambda s: size(S[s]['bytes'])
MARK = {'ahead': ' ▲', 'level': ' ≈', 'behind': ''}


def table(head, rows, right=''):
    """a Markdown table; `right` has an r for every column that stands on the right"""
    align = ['--:' if c == 'r' else '---' for c in right.ljust(len(head), 'l')[:len(head)]]
    return '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in [head, align, *rows])


def stand():
    """the table for the README: every test, our two sizes and the lab's large model, the best of the others"""
    def best(row, systems):
        s = fair(row, systems)[0]; one, two = C[row][s][4], M[row][s][4]
        return f'{name(s)}{" " if "-" in name(s) else "&nbsp;"}{C[row][s][0]:.1f}{MARK[one].replace(" ", "&nbsp;")}' + ('' if one == two else f' (Harakat Mini:{MARK[two] or " behind"})')
    rows = [[f'**{ROWS[r][3]}**', *(f'**{C[r][s][0]:.1f}**' for s in OURS), f'{rate_of(BIG, r):.1f}', best(r, LITTLE), best(r, RUN), ROWS[r][4]] for r in ROWS]
    return table(['Test', *(f'{name(s)} ({mb(s)}&nbsp;MB)' for s in OURS), f"{BIG['name']} ({size(BIG['bytes'])}&nbsp;MB, not&nbsp;released)", 'Best other under 10&nbsp;MB', 'Best other of any size', 'Kind of text'], rows, 'lrrr')


def where(systems, rows, how=('ahead',)):
    """{one of our models: {system: the tests on which it is ahead of that model (or level with it)}}"""
    out = {own: {} for own in OURS}
    for own in OURS:
        for r in rows:
            for s in ahead(r, systems, how, own): out[own].setdefault(s, []).append(said(r))
    return out


def short():
    """the same in sentences"""
    say = lambda found: '; '.join(f'{name(s)} ({mb(s)} MB) is ahead of {name(own)} on {listed(tests_)}' for own in OURS for s, tests_ in found[own].items()) + '.'
    out = [f'- We ran {len(RUN)} other systems, every open one that we found and could run, on the same tests, and counted them with the same program.']
    near = min(RUN, key=lambda s: S[s]['bytes']); less = smaller('harakat')
    if smaller('harakat-mini') or not less: raise SystemExit('one of the others is smaller than Harakat Mini, or none is smaller than Harakat: write the line on size in short() again')
    good = not any(where(less, ROWS, ('ahead', 'level'))['harakat'])
    out.append(f"- **Size:** Harakat Mini is smaller than all of them. The next is {name(near)}, {mb(near)} MB, with {C['2026'][near][0]:.1f}% of the words of the 2026 test wrong against {C['2026']['harakat-mini'][0]:.1f}%. "
               f"{number(len(less)).capitalize()} of the {len(RUN)} are smaller than Harakat; " + ('not one of them is as accurate on any of the ten tests.' if good else say(where(less, ROWS, ('ahead', 'level')))))
    found, eight = where(LITTLE, MODERN, ('ahead', 'level')), number(len(MODERN))
    out.append(f'- **Under 10 MB:** {number(len(LITTLE))} systems. ' + (f'Both sizes are ahead of all of them on all {eight} tests that are not old books.' if not any(found.values()) else f'On the {eight} tests that are not old books: ' + say(found)))
    found = where(RUN, MODERN); lower = [(own, r, s) for own in OURS for r in MODERN for s in ahead(r, RUN, ('level',), own) if C[r][s][0] < C[r][own][0]]
    out.append(f'- **Of any size,** on the same {eight} tests: ' + ('none is ahead of either.' if not any(found.values()) else say(found))
               + ''.join(f" {name(s)} ({mb(s)} MB) has a lower figure on {said(r)}, {C[r][s][0]:.1f}% against {' and '.join(f'{C[r][own][0]:.1f}% of {name(own)}' for own, q, x in lower if (q, x) == (r, s))}, but that may be chance." for r, s in dict.fromkeys((r, s) for _, r, s in lower)))
    n = {own: [number(len(ahead(r, RUN, own=own))) for r in OLD] for own in OURS}
    out.append('- **Old books:** here others do better than Harakat, ' + listed([f'{k} of them on {said(r)}' for k, r in zip(n['harakat'], OLD)]) + ('.' if n['harakat'] == n['harakat-mini'] else f"; better than Harakat Mini, {listed(n['harakat-mini'])}."))
    better = [r for r in ROWS if M[r]['harakat'][4] == 'ahead']
    out.append(f'- **The two sizes:** Harakat makes fewer mistakes than Harakat Mini on every test. On {number(len(better))} of the ten the difference is more than chance: {listed([said(r) for r in better])}.' if all(C[r]['harakat'][0] < C[r]['harakat-mini'][0] for r in ROWS) else
               f'- **The two sizes:** Harakat makes fewer mistakes than Harakat Mini on {listed([said(r) for r in better])}; on the others the difference may be chance.')
    big = lambda r: f'{rate_of(BIG, r):.1f}%'
    if big('2026') != f"{C['2026']['harakat'][0]:.1f}%" or any(rate_of(BIG, r) >= C[r]['harakat'][0] for r in OLD): raise SystemExit('the line on HarakatLab is no longer true: write it in short() again')
    out.append(f"- **{BIG['name']}**, {size(BIG['bytes'])} MB, is the lab's large model; both sizes learned from it. On the 2026 test Harakat matches it, {big('2026')} each. On old books {BIG['name']} makes fewer mistakes: "
               + ' and '.join(f"{big(r)} against {C[r]['harakat'][0]:.1f}% on {said(r)}" for r in OLD) + '. It is not released, so nobody can check its figures from outside.')
    return '\n'.join(out)


def matrix(letters=False):
    """every system on every test, in our count"""
    def cell(row, s):
        test = ROWS[row][0]; t = f'{rate_of(S[s], row, True) if letters else C[row][s][0]:.2f}'
        return f'**{t}**' + ('' if letters or s == 'harakat' else MARK[C[row][s][4]]) if s in OURS else f'({t})' if (s, test) in SEEN else t if letters else t + MARK[C[row][s][4]]
    order = OURS + sorted(RUN, key=lambda s: C['2026'][s][0])
    rows = [[f'**{name(s)}**' if s in OURS else f"[{name(s)}]({S[s]['link']})", mb(s), *(cell(r, s) for r in ROWS)] for s in order]
    return table(['System', 'MB', *(x[2] for x in ROWS.values())], rows, 'l' + 'r' * 11)


def in_letters():
    return '<details>\n<summary>The same in letters: % of the judged letters with a wrong mark</summary>\n\n' + matrix(letters=True) + '\n\n</details>'


def learned():
    """what each system learned from, by the word of its makers"""
    rows = [[f'**{name(s)}**' if s in OURS else f"[{name(s)}]({P['systems'][s]['source']})", ('Apache-2.0' if s in OURS else S[s].get('licence') or 'MIT'), P['systems'][s]['learned']] for s in OURS + sorted(RUN, key=lambda s: C['2026'][s][0])]
    return '<details>\n<summary>What each system learned from, as its makers say, and its licence</summary>\n\n' + table(['System', 'Licence', 'Learned from'], rows) + '\n\n</details>'


def who():
    """the systems that we ran and that are ahead of Harakat: where, by how much"""
    rows = [[ROWS[r][3], name(s), mb(s), f'{C[r][s][0]:.2f}', f"{C[r]['harakat'][0]:.2f}", f'{C[r][s][1]:+.2f}'.replace('-', '−'), f'{C[r][s][2]:+.2f} to {C[r][s][3]:+.2f}'.replace('-', '−')]
            for r in ROWS for s in ahead(r, RUN)]
    names = list(dict.fromkeys(s for r in ROWS for s in ahead(r, RUN)))
    more = [(r, s) for r in ROWS for s in ahead(r, RUN, own='harakat-mini') if s not in ahead(r, RUN)]
    less = [(r, s) for r in ROWS for s in ahead(r, RUN) if s not in ahead(r, RUN, own='harakat-mini')]
    if less: raise SystemExit(f'{less}: ahead of Harakat, but not of Harakat Mini: write the last line of who() again')
    mini = 'The same systems are ahead of Harakat Mini on the same tests' + ('.' if not more else ', and also ' + listed([f'{name(s)}, on {said(r)} ({C[r][s][0]:.2f} against {C[r]["harakat-mini"][0]:.2f})' for r, s in more]) + '.')
    return (table(['Test', 'Ahead of Harakat', 'MB', 'Its words wrong, %', "Harakat's", 'Difference', '95% range'], rows, 'llrrrr') + '\n\n' + mini + '\n\n**Why they are ahead**\n\n'
            + '\n'.join(f"- **{name(s)}**: {P['systems'][s]['why']}. ([source]({P['systems'][s]['source']}))" for s in names))


def ours(test, count, own='harakat'):
    t = S[own]['tests'][test][count]
    return check.rate(t), check.rate(t, True) if t[2] else None


both = lambda words, letters: f'{words:.2f}' + (f' / {letters:.2f}' if letters else '')


def others():
    """published figures that are better than Harakat's in the same count"""
    rows, why = [], {}
    for x in P['published']:
        two = [ours(x['test'], x['count'], own) for own in OURS]
        if x['words'] < two[0][0]:
            rows.append([x['name'], NAMES[x['test']], COUNTERS[x['count']][0], both(x['words'], x.get('letters')), *(both(w, l if x.get('letters') else None) for w, l in two), f"[{x['where']}]({x['source']})"])
            if x.get('why'): why[x['name']] = x['why']
    return table(['System', 'Test', 'Counted with', 'Its words / letters wrong, %', "Harakat's", "Harakat Mini's", 'From'], rows, 'lllrrr') + '\n\n**Why they are ahead**\n\n' + '\n'.join(f'- **{n}**: {w}.' for n, w in why.items())


def leagues():
    """one table for every other person's program, published figures among ours"""
    out = []
    for test, count in LEAGUES:
        rows = [(check.rate(t := S[s]['tests'][test][count]), check.rate(t, True) if t[2] else None, s, None) for s in S if test in S[s]['tests']]
        rows += [(x['words'], x.get('letters'), None, x) for x in P['published'] if (x['test'], x['count']) == (test, count)]
        rows.sort(key=lambda r: r[0]); place, lines, at = 0, [], {}
        for w, l, s, x in rows:
            seen = s and (s, test) in SEEN; place += not seen
            who = name(s) if s else x['name']
            source = f"[{x['where']}]({x['source']})" if x else 'its output, published by the CATT authors' if S[s].get('stored') else 'our run'
            lines.append(['–' if seen else place, f'**{who}**' if s in OURS else who, size(S[s]['bytes']) if s and 'bytes' in S[s] else '', f'{w:.2f}', f'{l:.2f}' if l else '', source + (', has seen this text' if seen else '')])
            if s in OURS: at[s] = place
        program, what = COUNTERS[count]
        out.append(f"<details>\n<summary><b>{NAMES[test]}, counted with {program}</b>: of {place}, Harakat is number {at['harakat']} and Harakat Mini number {at['harakat-mini']}</summary>\n\n{program[0].upper() + program[1:]}: {what}.\n\n" + table(['', 'System', 'MB', 'Words wrong, %', 'Letters wrong, %', 'From'], lines, 'rlrrr') + '\n\n</details>')
    return '\n\n'.join(out)


def theirs():
    """what the makers say about systems that we ran, beside our run"""
    rows, off = [], []
    for x in sorted(P['their_own'], key=lambda x: name(x['system']).lower()):
        t = S[x['system']]['tests'][x['test']][x['count']]; what = 'words' if 'words' in x else 'letters'
        gap = check.rate(t, what == 'letters') - x[what]; off.append((abs(gap), f"{name(x['system'])} on {NAMES[x['test']]}"))
        rows.append([name(x['system']), NAMES[x['test']], COUNTERS[x['count']][0], what, f'{x[what]:.2f}', f"{check.rate(t, what == 'letters'):.2f}", f'{gap:+.2f}'.replace('-', '−'), x['where']])
    near = sum(g <= 0.2 for g, _ in off); g, far = max(off)
    return (f'Of {len(rows)} such figures, for {len({x["system"] for x in P["their_own"]})} systems, {near} are within 0.2 points of ours. The largest difference is {g:.2f} points ({far}).\n\n<details>\n<summary>All of them</summary>\n\n'
            + table(['System', 'Test', 'Counted with', '', 'They say, %', 'We count, %', 'Difference', 'Where they say it'], rows, 'llllrrr') + '\n\n</details>')


def seen():
    """tests that some systems have seen"""
    o = lambda t, a=0, b=10**6: sum(a < i <= b for i in OVERLAP[t]['shared'])
    still = lambda r: listed([f'{name(s)} ({NEW[r][s][0]:.1f}%)' for s in NEW[r] if s in RUN and (s, ROWS[r][0]) not in SEEN and NEW[r][s][4] == 'ahead'])
    rows = [f"- **{name(x['system'])}** on {listed([NAMES[t] for t in x['tests'] if t != 'wikinews-2014-one'])}: {x['why']}" for x in P['seen']]
    rows += [f"- **{x['systems']}** on {NAMES[x['test']]}, in part: {x['why']} ([source]({x['source']}))" for x in P['seen_in_part']]
    rows.append(f"- **Whoever learned from Tashkeela,** on the two tests of old books, which are drawn from it: {o('fadel'):,} of the 2,500 lines of Fadel's test and {o('sadeed-25', 0, 600)} of the 600 classical lines of SadeedDiac-25 share a run of eight words, "
                f"or the whole of a shorter line, with the training text that the CATT authors published (`python bench/overlap.py`). **That does not explain why these systems are ahead.** On the lines that share nothing with it, Harakat gets {NEW['fadel']['harakat'][0]:.1f}% and "
                f"{NEW['sadeed-old']['harakat'][0]:.1f}% of the words wrong, and still ahead of it are, on Fadel's test, {still('fadel')}, and on the classical part of SadeedDiac-25 {still('sadeed-old')}. So their numbers stand in the tables without brackets.")
    a, b = ROWS['sadeed-modern'][1]
    rest = sum(len(OVERLAP[t]['shared']) for t in OVERLAP if t not in ('fadel', 'sadeed-25', 'wild2max')) + o('sadeed-25', b)
    rows.append(f"- **The tests that are not old books:** {o('wild2max')} of the 3,000 sentences of Wild2MaxDiacs and {o('sadeed-25', a, b)} of the {b - a} lines of the modern part of SadeedDiac-25 share such a run with that training text, "
                + ('and no line of the others.' if not rest else f'and {rest:,} lines of the others.'))
    return '\n'.join(rows)



signed = lambda x: f'{x:+.2f}'.replace('-', '−')


def against(new, old):
    """two models on the same lines: [(test, its name inside a sentence, % of words wrong of the old one, of the new one, the difference in words, better, worse or level)]"""
    out = []
    tests_ = [(x[3], x[0], x[1], said(r)) for r, x in ROWS.items()]; tests_.insert(1, ('2026 test, key v1.1', '2026-v1.1', None, 'the 2026 test with key v1.1'))
    for title, test, part, inside in tests_:
        cut = slice(*(part or (None,))); (was, now), span = chance(per_line(US, test, 'words_by_line')[cut], np.array([per_line(m, test, 'wrong_by_line')[cut] for m in (old, new)]))
        low, high = (x[1] for x in span(0)); verdict = 'better' if high < 0 else 'worse' if low > 0 else 'level'
        out.append((title, inside, was, now, f'{signed(now - was)} ({signed(low)} to {signed(high)})', verdict))
    return out


def before():
    """our two models against the previous Harakat, on the same lines"""
    one, two = (against(S[s], BEFORE) for s in OURS); of = lambda rows, v: listed([r[1] for r in rows if r[5] == v]) or 'none'
    return (table(['Test', f"Previous Harakat ({size(BEFORE['bytes'])} MB)", f"Harakat ({mb('harakat')} MB)", 'Difference (95% range)', '', f"Harakat Mini ({mb('harakat-mini')} MB)", 'Difference (95% range)', ''],
                  [[a[0], f'{a[2]:.2f}', f'{a[3]:.2f}', a[4], a[5], f'{b[3]:.2f}', b[4], b[5]] for a, b in zip(one, two)], 'lrrrlrr')
            + ''.join(f"\n\n{name(s)} is better on {of(rows, 'better')}; worse on {of(rows, 'worse')}. On the others the difference may be chance." for s, rows in zip(OURS, (one, two))))


def sizes():
    """our two models against each other"""
    rows = against(US, MINI)
    return table(['Test', f"Harakat Mini ({mb('harakat-mini')} MB)", f"Harakat ({mb('harakat')} MB)", 'Difference (95% range)', ''], [[r[0], f'{r[2]:.2f}', f'{r[3]:.2f}', r[4], r[5]] for r in rows], 'lrrr')


def kinds():
    """Wild2MaxDiacs by kind of writing"""
    K = {'Chatbot': 'Chatbot', 'Children': "Children's books", 'News': 'News', 'Novels': 'Novels', 'Poetry': 'Poetry', 'UN': 'UN'}
    rows = [(who, counts['tests']['wild2max']) for who, counts in (*((f'**{name(s)}**', S[s]) for s in OURS), (f"{BIG['name']} (not released)", BIG), (name('rawi-ensemble'), S['rawi-ensemble']))]
    return table(['% of words wrong', *K.values(), 'All'], [[who, *(f"{check.rate(r['kinds'][k]['reader']):.1f}" for k in K), f"{check.rate(r['reader']):.1f}"] for who, r in rows], 'l' + 'r' * 7)


def lab():
    """the lab's models that are not released: their counts, for reference"""
    rows = [[f'**{name(s)}**', mb(s), *(f'**{rate_of(S[s], r):.2f}**' for r in ROWS)] for s in OURS] + [[x['name'], size(x['bytes']), *(f'{rate_of(x, r):.2f}' for r in ROWS)] for x in (BIG, *(LAB_MODELS[m] for m in ('t4nb_soup', 'v11_full_q7', 'v10_sub1mb_q7')))]
    more = []
    for test, count in LEAGUES:
        if count not in ('qcri', 'camel', 'sadeed', 'fadel'): continue
        best = min([(check.rate(S[s]['tests'][test][count]), name(s)) for s in RUN if (s, test) not in SEEN] + [(x['words'], x['name']) for x in P['published'] if (x['test'], x['count']) == (test, count)])
        more.append([NAMES[test], COUNTERS[count][0], *(f"{check.rate(m['tests'][test][count]):.2f}" for m in (US, MINI, BIG, LAB_MODELS['t4nb_soup'])), f'{best[0]:.2f}, {best[1]}'])
    return (table(['Model', 'MB', *(x[2] for x in ROWS.values())], rows, 'l' + 'r' * 11) + "\n\nCounted with other people's programs, beside the best figure of anybody else, published or run by us (% of words wrong):\n\n"
            + table(['Test', 'Counted with', 'Harakat', 'Harakat Mini', BIG['name'], 'One of its networks', 'Best of the others'], more, 'llrrrr'))


def without(row, own='harakat'):
    """(the lines of a test that our models, or those that they grew from, have read in part, a list for every stage of training; the % of words wrong without those lines)"""
    test, part, *_ = ROWS[row]; a, b = part or (0, 10**6)
    read = [[i - 1 for i in s['lines'].get(test, []) if a < i <= b] for s in LAB['text']]
    words, wrong = (per_line(S[own], test, k) for k in ('words_by_line', 'wrong_by_line'))
    keep = np.setdiff1d(np.arange(len(words))[slice(*(part or (None,)))], np.array(sum(read, []), dtype=np.int64))
    return read, 100 * wrong[keep].sum() / words[keep].sum()


APART = [r for r in ROWS if r != 'wikinewsmax']                         # WikiNewsMax has the text of WikiNews 2014
touched_lines = lambda row: len(set(sum(without(row)[0], [])))


def touched():
    """the stages of training, and the test lines that stand in the text of each"""
    stages = table(['Stage', 'What it read', 'Pieces of text', 'Words'], [[i, s['what'], f"{s['pieces']:,}", f"{s['words']:,}"] for i, s in enumerate(LAB['text'], 1)], 'rlrr')
    rows = [[ROWS[r][3], f"{len(per_line(US, ROWS[r][0], 'words_by_line')[slice(*(ROWS[r][1] or (None,)))]):,}", *(len(x) for x in without(r)[0]), *(f'{x:.2f}' for s in OURS for x in (C[r][s][0], without(r, s)[1]))] for r in APART]
    return stages + '\n\n' + table(['Test', 'Lines', *(f'in stage {i}' for i, _ in enumerate(LAB['text'], 1)), *(x for s in OURS for x in (f'{name(s)}, words wrong, %', 'without those lines, %'))], rows, 'l' + 'r' * 9)


def read():
    """the same in sentences"""
    own = sum(len(without(r)[0][-1]) for r in APART); three = ('2026', 'wild2max', 'fadel')
    lines = lambda r: len(per_line(US, ROWS[r][0], 'words_by_line'))
    return (('The text that these two models themselves were trained on is the same, and it shares nothing with any of these tests: no run of 8 words, and no whole line of 4 to 7 words.' if not own else f'The text that these two models themselves were trained on touches {own} lines of these tests.')
            + f" The models that they grew from had read text that touches {listed([f'{touched_lines(r):,} of the {lines(r):,} lines of {said(r)}' for r in three] + [f'{sum(touched_lines(r) for r in APART if r not in three)} lines of the others'])}. "
            + 'Words wrong without those lines, and with them in brackets: ' + '; '.join(f'{name(s)} ' + listed([f'{without(r, s)[1]:.2f}% ({C[r][s][0]:.2f}%) on {said(r)}' for r in three]) for s in OURS) + '.')


def numbers():
    """the big table of RESULTS.md: words, words without their endings, and letters wrong. From lab.json; what bench/scores/ holds too, from there"""
    who = (*OURS, 'rawi-ensemble')
    def cell(s, row, k):
        x = LAB['models'][s]['rows'][row][k]
        if row in RESULTS and k != 1: test, count, kind = RESULTS[row]; r = S[s]['tests'][test]; x = check.rate((r['kinds'][kind] if kind else r)[count], k == 2)
        return f'{x:.2f}' if k == 2 else f'{x:.1f}'
    return table(['Test', *(f'{what}, {name(s)}' for what in ('Words', 'No endings', 'Letters') for s in who)], [[row, *(cell(s, row, k) for k in range(3) for s in who)] for row in LAB['models']['harakat']['rows']], 'l' + 'r' * 9)


def left_out():
    return '\n'.join(f"- **{'[' + x['name'] + '](' + x['source'] + ')' if 'source' in x else x['name']}**: {x['why']}" for x in P['not_run'])


def claims():
    """(what we say, does it hold?)"""
    def count(s, t, c):                                                # without the old books, which are half of SadeedDiac-25
        r = S[s]['tests'][t]
        return check.rate([sum(x) for x in zip(*(r['kinds'][k][c] for k in ('modern', 'news')))] if t == 'sadeed-25' else r[c])
    leads = [(min((count(s, t, c), s) for s in LITTLE if (s, t) not in SEEN), count(own, t, c), t, own) for t, c in LEAGUES if t != 'fadel' for own in OURS]
    lead, close, where_, own = min((a - h, s, t, own) for (a, s), h, t, own in leads)
    f = [S[s]['files'][0] for s in OURS]; near = min(RUN, key=lambda s: S[s]['bytes']); less = smaller('harakat')
    either = lambda rows, systems, how: not any(ahead(r, systems, how, s) for r in rows for s in OURS)
    return [
        ('The two models are one file each: ' + '; '.join(f"{name(s)}, `{x['file']}`, {x['bytes']:,} bytes, SHA-256 `{x['sha256']}`" for s, x in zip(OURS, f)) + '. Every count here was made with them.', [check.files(s)[0] for s in OURS] == f),
        ('The engine has no dependencies: it imports nothing but its own files.', not foreign()),
        (f"Harakat Mini is smaller than every one of the {len(RUN)} other systems. (The next, {name(near)}, has {S[near]['bytes']:,} bytes.)", not smaller('harakat-mini')),
        (f'No system that is smaller than Harakat is as accurate, on any of the ten tests. ({number(len(less)).capitalize()} are smaller.)', not any(ahead(r, less, ('ahead', 'level')) for r in ROWS)),
        (f'No system under 10 MB is ahead of Harakat, or of Harakat Mini, on any of the eight tests that are not old books. ({len(LITTLE)} are under 10 MB.)', either(MODERN, LITTLE, ('ahead',))),
        (f"Counted with other people's programs, on every test that is not old books, both get fewer words wrong than every other system under 10 MB. ({len(leads) // 2} counts, with the programs of QCRI, CAMeL Lab, Sadeed, CATT and text2tashkeel; on SadeedDiac-25 the count is of its modern part and its {OVERLAP['sadeed-25']['lines'] - ROWS['sadeed-modern'][1][1]} lines of news. The smallest lead is {lead:.2f} points, of {name(own)} over {name(close)} on {NAMES[where_]}; so small a lead may be chance.)", lead > 0),
        (f'On the 2026 test both are ahead of every system that we ran, of any size. ({len(RUN)} systems, the largest {max(S[s]["bytes"] for s in RUN) / 1e9:.1f} GB.)', either(['2026'], RUN, ('ahead', 'level'))),
        ('So they are on Wild2MaxDiacs, with its six kinds of writing.', either(['wild2max'], RUN, ('ahead', 'level'))),
    ]


def claims_table():
    return table(['', 'What we say', 'Does it hold?'], [[i, c, 'yes' if holds else '**NO**'] for i, (c, holds) in enumerate(claims(), 1)], 'r')


def foreign():
    """whatever the engine imports that is not its own"""
    found = [i for p in (ROOT / 'engine').glob('*.*js') if not p.name.startswith('test_') for i in re.findall(r'''(?:from|import|require\(|import\()\s*['"]([^'"]+)['"]''', p.read_text('utf-8'))]
    package = json.loads((ROOT / 'engine/package.json').read_text('utf-8'))
    return [i for i in found if not i.startswith(('./', 'node:'))] + [k for k in package if 'ependencies' in k]


LABELS = {   # system: (what the picture calls it, its place beside the dot: x, y, anchor)
    'harakat': ('Harakat', 12, 8, 'start'), 'harakat-mini': ('Harakat Mini', -8, -14, 'middle'), 'barq': ('BARQ', 11, 4, 'start'), 'nutq': ('Nutq', 11, 9, 'start'), 'ichkil': ('ichkil', 11, 0, 'start'), 'hat-803m': ('HAT-803M', 0, -13, 'middle'),
    'rawi-fasih-int8': ('Fasih', 11, 1, 'start'), 'rawi-ensemble': ('Rawi', 11, 1, 'start'), 'tashkeel-v3': ('Tashkeel-v3', 0, -13, 'middle'), 'catt-ed': ('CATT', 11, 6, 'start'), 'mishkala': ('Mishkala', 11, 4, 'start'),
    'libtashkeel': ('libtashkeel', 11, 4, 'start'), 'tashkeel-nano-1p1m': ('Nano', 11, 1, 'start'), 'tashkeel-kitab': ('Tashkeel Kitab', 0, -13, 'middle'), 'abdelsattar-bigru-small': ('Abdelsattar', 0, 22, 'middle'),
    'arabic-diacritizer': ('arabic-diacritizer', 11, 4, 'start'), 'horse-tashkeel': ('Horse', 11, 4, 'start'), 'shakkala-int8': ('Shakkala', 11, 4, 'start'),
}


def picture(dark):
    """size against mistakes on the 2026 test, one dot a system; an open ring for the model that is not released"""
    text, soft, line, dot, own, ground = ('#f1f5f9', '#94a3b8', '#334155', '#94a3b8', '#38bdf8', '#0f172a') if dark else ('#0f172a', '#475569', '#e2e8f0', '#64748b', '#0284c7', '#ffffff')
    x = lambda b: 64 + (np.log10(b / 1e6) + 0.2) * 222
    y = lambda rate: 502 - rate * 8.4
    points = RUN + OURS
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="560" viewBox="0 0 880 560" role="img" aria-label="Size against mistakes, for Harakat, Harakat Mini, {BIG['name']} and {len(RUN)} other systems: Harakat makes the fewest mistakes, Harakat Mini is the smallest" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif" font-size="13">',
           '<title>Size against mistakes on the 2026 test</title>',
           '<desc>' + '; '.join(f"{name(s).replace('&', 'and')}: {size(S[s]['bytes'])} MB, {C['2026'][s][0]:.1f}%" for s in sorted(points, key=lambda s: C['2026'][s][0])) + f"; {BIG['name']}, not released: {size(BIG['bytes'])} MB, {rate_of(BIG, '2026'):.1f}%</desc>",
           f'<rect x="0.5" y="0.5" width="879" height="559" rx="12" fill="{ground}" stroke="{line}"/>',
           f'<text x="24" y="34" fill="{text}" font-size="16" font-weight="600">Words with a wrong mark, %, on the 2026 test</text>', f'<text x="24" y="54" fill="{soft}">Lower is better. Smaller is further left.</text>']
    for r in range(0, 51, 10): out.append(f'<line x1="64" x2="856" y1="{y(r):.1f}" y2="{y(r):.1f}" stroke="{line}"/><text x="54" y="{y(r) + 4:.1f}" fill="{soft}" text-anchor="end">{r}</text>')
    for b, word in ((1e6, '1 MB'), (1e7, '10 MB'), (1e8, '100 MB'), (1e9, '1 GB')): out.append(f'<text x="{x(b):.1f}" y="524" fill="{soft}" text-anchor="middle">{word}</text>')
    out.append(f'<text x="460" y="546" fill="{soft}" text-anchor="middle">Size of all the files a system needs (each step is ten times larger)</text>')
    for s in points:
        ours = s in OURS; px, py = x(S[s]['bytes']), y(C['2026'][s][0])
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{8 if ours else 5}" fill="{own if ours else dot}" stroke="{ground}" stroke-width="2"/>')
        if s in LABELS:
            word, dx, dy, anchor = LABELS[s]
            out.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" fill="{text if ours else soft}" stroke="{ground}" stroke-width="4" paint-order="stroke"' + (' font-size="15" font-weight="700"' if ours else '') + f'>{word}' + (f" {C['2026'][s][0]:.1f}%" if ours else '') + '</text>')
    px, py = x(BIG['bytes']), y(rate_of(BIG, '2026'))
    out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="{ground}" stroke="{own}" stroke-width="3"/><text x="{px - 15:.1f}" y="{py + 3:.1f}" text-anchor="end" fill="{text}" font-size="15" font-weight="700">{BIG["name"]} {rate_of(BIG, "2026"):.1f}%</text>'
               f'<text x="{px - 15:.1f}" y="{py + 20:.1f}" text-anchor="end" fill="{soft}">{size(BIG["bytes"])} MB, not released</text>')
    return '\n'.join(out) + '\n</svg>\n'


def chart():
    """the picture on the README"""
    if min(OURS + RUN, key=lambda s: C['2026'][s][0]) != 'harakat' or smaller('harakat-mini'): raise SystemExit('the words under the picture are no longer true: write chart() again')
    return (f'<p align="center">\n  <picture>\n    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/size-dark.svg">\n    <img alt="Chart: size against mistakes on the 2026 test, for Harakat, Harakat Mini, {BIG['name']} and {len(RUN)} other systems. Harakat makes the fewest mistakes, '
            f'{C["2026"]["harakat"][0]:.1f}% of the words; Harakat Mini, {C["2026"]["harakat-mini"][0]:.1f}%, is the smallest of all. {BIG["name"]}, the lab\'s large model, {size(BIG["bytes"])} MB and not released, gets {rate_of(BIG, "2026"):.1f}% wrong. The numbers are in SCOREBOARD.md." src="docs/readme/size-light.svg" width="880">\n  </picture>\n</p>')


RIVAL = 'barq'                                                        # the other system on the demo page
ARABIC = str.maketrans('0123456789.,%', '٠١٢٣٤٥٦٧٨٩٫٬٪')


def raw(path):
    """the bytes of a file of the repository, a text file with the line ends it has in git"""
    b = (ROOT / path).read_bytes(); return b if path.endswith(('.bin', '.wasm')) else b.replace(b'\r\n', b'\n')


def values(own):
    """how many numbers the model file stores"""
    b = raw('engine/' + check.MODELS[own]); header = json.loads(b[8:8 + int.from_bytes(b[4:8], 'little')])
    return sum(int(np.prod(t['shape'])) for t in header['t'] if t['k'] != 'ref')                             # ref: a table that another layer shares


def site(html):
    """the demo page with the numbers that the counts give, in every element with data-is="TEST SYSTEM\""""
    rate = lambda test, s: f"{rate_of(BIG, test) if s == 'harakat-lab' else C[test][s][0] if test in C else check.rate(S[s]['tests'][test]['reader']):.1f}%"
    best = fair('2026', RUN)[0]
    other = {'others': str(len(RUN)), 'beaten': f"{min(len(ahead('2026', RUN, ('behind',), s)) for s in OURS)} / {len(RUN)}", 'next': rate('2026', best), 'next name': name(best), 'next size': f"{S[best]['bytes'] / 1e9:.1f}",
             **{f'bytes {s}': f"{S[s]['bytes']:,}" for s in (*OURS, RIVAL)}, **{f'mb {s}': mb(s) for s in (*OURS, RIVAL)}, 'mb harakat-lab': size(BIG['bytes']), **{f'times {s}': times(s) for s in RUN},
             **{f'read {r}': f'{touched_lines(r):,}' for r in APART}, 'read others': str(sum(touched_lines(r) for r in APART if r not in ('2026', 'wild2max', 'fadel'))), **{f'without {r} {s}': f'{without(r, s)[1]:.1f}%' for r in APART for s in OURS},
             'bytes wasm': f"{len(raw('docs/harakat.wasm')):,}", **{f'values {s}': f'{values(s) / 1e6:.2f}' for s in OURS}, **{f'bits {s}': f"{8 * S[s]['bytes'] / values(s):.0f}" for s in OURS}}
    def put(m):
        new = other.get(m[3]) or rate(*m[3].split())
        return m[1] + (new.translate(ARABIC) if re.search('[٠-٩]', m[4]) else new)
    html = re.sub(r'(<(\w+)[^>]*\bdata-is="([^"]+)"[^>]*>)([^<]*)(?=</\2>)', put, html)
    return re.sub(r'(--v:)[\d.]+("><i></i><span class="n" data-is="[^"]+">)([\d.]+)%', r'\g<1>\3\2\3%', html)


def facts():
    """numbers about the model in running text: {page: [(what stands before the number, the number, what stands after it)]}"""
    sha = {s: S[s]['files'][0]['sha256'] for s in OURS}; n = {s: S[s]['bytes'] for s in OURS}; wasm, quran = (len(raw(f)) for f in ('wasm/harakat.wasm', 'docs/quran-simple.txt'))
    big, mini = mb('harakat'), mb('harakat-mini')
    return {
        'README.md': [('<b>Harakat</b>, ', big, '&nbsp;MB'), ('<b>Harakat Mini</b>, ', mini, '&nbsp;MB'), ('than all ', len(RUN), ' other systems'), ('| the model Harakat, ', big, ' MB'), ('| the model Harakat Mini, ', mini, ' MB'), ('alt="Models: ', big, ' MB and'), (f'alt="Models: {big} MB and ', mini, ' MB"'), ('badge/models-', big, '%20MB'), (f'badge/models-{big}%20MB%20%2F%20', mini, '%20MB')],
        'CLAIMS.md': [('Harakat Mini is smaller than the ', len(RUN), ' other systems on the scoreboard')],
        'RESULTS.md': [('`engine/harakat.bin` (', f"{n['harakat']:,}", ' bytes'), ('SHA-256 `', sha['harakat'], '`; the lab\'s run `v11_champ_q4g`'), ('`engine/harakat-mini.bin` (', f"{n['harakat-mini']:,}", ' bytes'), ('SHA-256 `', sha['harakat-mini'], '`; the lab\'s run `v11_micro_q7`')],
        'wasm/README.md': [('`harakat.wasm`: the program (', f'{wasm:,}', ' bytes'), ('Harakat (SHA-256 `', sha['harakat'][:16], '…`)'), ('Harakat Mini (SHA-256 `', sha['harakat-mini'][:16], '…`)')],
        'docs/index.html': [('Two sizes, ', big, ' MB and'), (f'Two sizes, {big} MB and ', mini, ' MB.'), ("{ 'harakat-mini': ", n['harakat-mini'], ', harakat: '), (f"{{ 'harakat-mini': {n['harakat-mini']}, harakat: ", n['harakat'], ' };'), ('const REST = ', quran, ' + (forceJs'), ('(forceJs ? 0 : ', wasm, ');')],
    }


def fill(page, text):
    """a page with these numbers in it; it fails if a sentence is gone, so that no number is left without its check"""
    for start, new, end in facts().get(page, []):
        text, n = re.subn(f'({re.escape(start)})[\\w.,]+({re.escape(end)})', rf'\g<1>{new}\2', text)
        if not n: raise SystemExit(f'{page}: "{start}... {end}" is gone; change facts() in bench/scoreboard.py with it')
    return text


def beside():
    """(what the demo page says about its two systems, is it so?)"""
    html = (ROOT / 'docs/index.html').read_text('utf-8')
    rows = re.findall(rf'data-is="(\S+) {RIVAL}">[\d.]+%</span></div>', html); how = {r: {AGAINST[s][r][RIVAL][4] for s in OURS} for r in rows}
    page = dict(re.findall(r'data-(level|behind)="([^"]+)"', html))
    return [(f'{name(RIVAL)}, the rival on the demo page, is the strongest other system under 10 MB on every test', len(rows) > 5 and all(fair(r, LITTLE)[0] == RIVAL for r in ROWS)),
            ('the demo page says where our two models are level with it and where they are behind', all(set(page[k].split()) == {r for r in rows if how[r] == {v}} for k, v in (('level', 'level'), ('behind', 'ahead'))) and all(len(x) == 1 for x in how.values()))]


TABLES = {'chart': chart, 'stand': stand, 'short': short, 'matrix': matrix, 'in letters': in_letters, 'learned': learned, 'who': who, 'others': others, 'leagues': leagues, 'theirs': theirs, 'seen': seen, 'left out': left_out, 'claims': claims_table,
          'before': before, 'sizes': sizes, 'kinds': kinds, 'lab': lab, 'touched': touched, 'read': read, 'numbers': numbers}
PAGES = ['SCOREBOARD.md', 'README.md', 'CLAIMS.md', 'RESULTS.md']
PLACE = re.compile(r'(<!-- table: ([\w ]+) -->\n)(?:(?!<!-- table).)*?(<!-- end -->)', re.S)

RESULTS = {   # rows of the big table in RESULTS.md: (test, count, kind of text)
    '2026 test, key v1.0, every writing': ('2026', 'reader', None), '2026 test, key v1.0, first writing': ('2026', 'first', None),
    '2026 test, key v1.1, every writing': ('2026-v1.1', 'reader', None), '2026 test, key v1.1, first writing': ('2026-v1.1', 'first', None),
    'Wild2MaxDiacs': ('wild2max', 'reader', None), 'WikiNewsMax, every writing': ('wikinewsmax', 'reader', None), 'WikiNewsMax, first writing': ('wikinewsmax', 'first', None),
    'WikiNews 2014, every writing': ('wikinews-2014', 'reader', None), 'WikiNews 2024, every writing': ('wikinews-2024', 'reader', None), 'WikiNews 2024, first writing': ('wikinews-2024', 'first', None),
    'PADT': ('padt', 'reader', None), 'CATT': ('catt', 'reader', None), 'SadeedDiac-25, modern': ('sadeed-25', 'reader', 'modern'),
}


def files():
    """(what should be so, is it so?) about the files of the repository"""
    out = [('the demo in docs/ runs the files of engine/ and wasm/', all(raw('docs/' + f) == raw('engine/' + f) for f in ('harakat.js', *check.MODELS.values(), 'quran.js', 'quran-simple.txt'))
            and all(raw('docs/' + f) == raw('wasm/' + f) for f in ('harakat-wasm.js', 'harakat.wasm')))]
    test = HERE / 'fresh-2026'
    for frozen in ('exam/FREEZE.sha256', 'exam-v1.1/FREEZE-v1.1.sha256'):
        listing = [l.split(' *') for l in (test / frozen).read_text('utf-8').splitlines() if ' *' in l]
        here = [(h, p) for h, p in listing if (test / p).exists()]
        out.append((f'{len(here)} files of the 2026 test have the hashes frozen in {frozen}', len(here) > 3 and all(hashlib.sha256((test / p).read_bytes()).hexdigest() == h for h, p in here)))
    out.append(("the lab's own counts (bench/results/lab.json) were made with these two models", all(LAB['models'][s]['sha256'] == S[s]['files'][0]['sha256'] for s in OURS)))
    for s, x in LAB['models'].items():
        for row, (test_, count, kind) in RESULTS.items():
            r = S[s]['tests'][test_]; n = (r['kinds'][kind] if kind else r)[count]
            for shown, got in ((x['rows'][row][0], check.rate(n)), (x['rows'][row][2], check.rate(n, True))):
                if abs(shown - got) > (0.0051 if s in OURS else 0.051): out.append((f'lab.json, {name(s)}, {row}: {shown} is {got:.3f} in our count', False))
    out.append((f"the lab's counts of {len(RESULTS)} rows are those of bench/scores/, and all three systems have the same {len(LAB['models']['harakat']['rows'])} rows", len({tuple(x['rows']) for x in LAB['models'].values()}) == 1))
    return out


def broken():
    """the tables of our pages that GitHub would show as plain text: the second line must have as many cells as the first"""
    cells = lambda line: len(re.split(r'(?<!\\)\|', line.strip().strip('|')))
    out = []
    for page in PAGES:
        lines = (ROOT / page).read_text('utf-8').splitlines()
        out += [f'{page}:{i}' for i in range(1, len(lines)) if re.fullmatch(r'\|( *:?-+:? *\|)+', lines[i].strip()) and not cells(lines[i - 1]) == cells(lines[i]) == cells(lines[min(i + 1, len(lines) - 1)])]
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    good = True
    for what, holds in [*files(), *beside(), *((re.sub(r' \(\d.*', '', c), h) for c, h in claims())]:
        print('ok   ' if holds else 'ERROR', what); good &= holds
    for path, make in (('docs/readme/size-light.svg', lambda _: picture(False)), ('docs/readme/size-dark.svg', lambda _: picture(True)), ('docs/index.html', lambda text: fill('docs/index.html', site(text))), ('wasm/README.md', lambda text: fill('wasm/README.md', text))):
        old = (ROOT / path).read_text('utf-8') if (ROOT / path).exists() else ''; new = make(old)
        if a.check: print('ok   ' if new == old else 'ERROR', f'{path}: the numbers are those of the counts'); good &= new == old
        else: (ROOT / path).write_text(new, 'utf-8', newline='\n'); print('wrote', path)
    for page in PAGES:
        old = (ROOT / page).read_text('utf-8')
        new, n = PLACE.subn(lambda m: m[1] + TABLES[m[2]]() + '\n' + m[3], old)
        if n != old.count('<!-- table: ') or not n: raise SystemExit(f'{page}: a table has no end')
        new = fill(page, new)
        if a.check: print('ok   ' if new == old else 'ERROR', f'{page}: {n} tables are what the counts give'); good &= new == old
        else: (ROOT / page).write_text(new, 'utf-8', newline='\n'); print('wrote', page, f'({n} tables)')
    bad = broken(); print('ERROR ' + ', '.join(bad) + ': not a table' if bad else 'ok    every table on the pages has as many columns in its second line as in its first'); good &= not bad
    print('\nEverything holds.' if good else '\nFAILED. If a count changed for a good reason, run python bench/scoreboard.py and look at what it changes.')
    sys.exit(not good)


if __name__ == '__main__':
    main()

# سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
# Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
