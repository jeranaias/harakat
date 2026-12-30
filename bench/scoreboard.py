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
US = S['harakat']
RESULT = lambda f: json.loads((HERE / 'results' / f).read_text('utf-8'))
LAB, LAB_MODELS, BEFORE = RESULT('lab.json'), RESULT('lab-models.json'), RESULT('harakat-c7nbq.json')   # what only the lab can count; its models that stay there; the model before this one
times = lambda s: f"{float(f'{S[s]['bytes'] / US['bytes']:.2g}'):,.0f}"   # how many times our size, to two digits
P = json.loads(re.sub(r'\{times ([\w-]+)\}', lambda m: times(m[1]), (HERE / 'published.json').read_text('utf-8')))
RUN = [s for s in S if s != 'harakat' and not S[s].get('stored')]     # the systems that we ran; of the others somebody published the output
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


def chance(words, wrong, against):
    """of every system (a row of `wrong`, line by line) the % of words wrong, and the 95% range of its difference from system number `against`"""
    n = len(words)
    drawn = np.random.RandomState(2026).randint(0, n, (2000, n), dtype=np.int64) + np.arange(2000)[:, None] * n   # a generator that gives the same numbers everywhere
    times = np.bincount(drawn.ravel(), minlength=2000 * n).reshape(2000, n)
    rates = 100 * (times @ wrong.T) / (times @ words)[:, None]
    low, high = np.percentile(rates - rates[:, [against]], [2.5, 97.5], axis=0)
    return 100 * wrong.sum(1) / words.sum(), low, high


def compare(row, new=False):
    """{system: (% of words wrong, difference from Harakat, its 95% range, 'ahead', 'level' or 'behind')} in our count, best first.
    new: only the lines that share nothing with the training text of overlap.py"""
    test, part, *_ = ROWS[row]
    have = [s for s in S if test in S[s]['tests']]
    keep = np.arange(US['tests'][test]['lines'])[slice(*(part or (None,)))]
    if new: keep = np.setdiff1d(keep, np.array(OVERLAP[test]['shared']) - 1)
    words, wrong = per_line(US, test, 'words_by_line')[keep], np.array([per_line(S[s], test, 'wrong_by_line')[keep] for s in have])
    if any((per_line(S[s], test, 'words_by_line')[keep] != words).any() for s in have): raise SystemExit(f'{test}: not every system was judged on the same words')
    rate, low, high = chance(words, wrong, have.index('harakat')); own = rate[have.index('harakat')]
    return {s: (rate[i], rate[i] - own, low[i], high[i], 'ahead' if high[i] < 0 else 'behind' if low[i] > 0 else 'level') for i, s in sorted(enumerate(have), key=lambda x: rate[x[0]])}


C = {row: compare(row) for row in ROWS}
NEW = {row: compare(row, new=True) for row in OLD}
fair = lambda row, systems: [s for s in C[row] if s in systems and (s, ROWS[row][0]) not in SEEN]   # best first
ahead = lambda row, systems, how=('ahead',): [s for s in fair(row, systems) if C[row][s][4] in how]
LITTLE = [s for s in RUN if S[s]['bytes'] < SMALL]
SMALLER = [s for s in RUN if S[s]['bytes'] < US['bytes']]
MARK = {'ahead': ' ▲', 'level': ' ≈', 'behind': ''}


def table(head, rows, right=''):
    """a Markdown table; `right` has an r for every column that stands on the right"""
    align = ['--:' if c == 'r' else '---' for c in right.ljust(len(head), 'l')[:len(head)]]
    return '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in [head, align, *rows])


def stand():
    """the table for the README: every test, Harakat, the best of the others"""
    def best(row, systems):
        s = fair(row, systems)[0]
        return f'{name(s)} {C[row][s][0]:.1f}{MARK[C[row][s][4]]}'
    rows = [[f'**{ROWS[r][3]}**', f"**{C[r]['harakat'][0]:.1f}**", best(r, LITTLE), best(r, RUN), ROWS[r][4]] for r in ROWS]
    return table(['Test', f"Harakat ({size(US['bytes'])} MB)", 'Best other under 10 MB', 'Best other of any size', 'Kind of text'], rows, 'lr')


def short():
    """the same in sentences"""
    first = [r for r in MODERN if not ahead(r, LITTLE, ('ahead', 'level'))]
    level = sorted({s for r in MODERN for s in ahead(r, LITTLE, ('level',))}, key=lambda s: S[s]['bytes'])
    out = [f'- We ran {len(RUN)} other systems, every open one that we found and could run, on the same tests, and counted them with the same program.']
    bad = [r for r in ROWS if ahead(r, SMALLER, ('ahead', 'level'))]
    if not SMALLER:
        near = min(RUN, key=lambda s: S[s]['bytes'])
        out.append(f"- **Size:** Harakat is the smallest of the {len(RUN) + 1}. The next is {name(near)}, {size(S[near]['bytes'])} MB, with {C['2026'][near][0]:.1f}% of the words of the 2026 test wrong against {C['2026']['harakat'][0]:.1f}%.")
    else:
        nf = len(in_fadels_count())
        out.append(f'- **Smaller than Harakat:** {number(len(SMALLER))} systems. ' + ('In our count not one of them is as accurate on any of the ten tests.' if not bad else 'As accurate or better on ' + listed([ROWS[r][3] for r in bad]) + '.') + f" Fadel's own program puts {'none' if nf == 0 else number(nf)} of them ahead on Fadel's test.")
    bad = [r for r in MODERN if ahead(r, LITTLE)]
    if len(first) == len(MODERN): out.append(f'- **Under 10 MB:** {number(len(LITTLE))} systems. Harakat is ahead of all of them on all {number(len(MODERN))} tests that are not old books.')
    else:
        out.append(f'- **Under 10 MB:** {number(len(LITTLE))} systems. On the {number(len(MODERN))} tests that are not old books, ' + ('none is ahead of Harakat' if not bad else 'some are ahead on ' + listed([ROWS[r][3] for r in bad]))
                   + f". On {number(len(first))} of them Harakat is ahead of all" + (f"; on {listed([ROWS[r][3] for r in MODERN if r not in first])}, {listed([name(s) for s in level])} is level with it." if level else '.'))
    bad = [(r, s) for r in MODERN for s in ahead(r, RUN)]
    lower = [(r, s) for r in MODERN for s in ahead(r, RUN, ('level',)) if C[r][s][0] < C[r]['harakat'][0]]
    out.append(f'- **Of any size,** on the same {number(len(MODERN))} tests: ' + ('none is ahead.' if not bad else '; '.join(f'{name(s)} ({size(S[s]["bytes"])} MB) is ahead on ' + listed([ROWS[r][3] for r, t in bad if t == s]) for s in dict.fromkeys(s for _, s in bad)) + '. Nobody else is ahead anywhere.')
               + ''.join(f" {name(s)} ({size(S[s]['bytes'])} MB) has the lower figure on {ROWS[r][3]}, {C[r][s][0]:.1f}% against {C[r]['harakat'][0]:.1f}%, but the difference is within chance." for r, s in lower))
    out.append('- **Old books:** here others do better, ' + listed([f'{number(len(ahead(r, RUN)))} of them on {what}' for r, what in (('sadeed-old', 'the classical part of SadeedDiac-25'), ('fadel', "Fadel's test"))]) + '.')
    return '\n'.join(out)


def matrix(letters=False):
    """every system on every test, in our count"""
    def cell(row, s):
        test = ROWS[row][0]; t = f'{rate_of(S[s], row, True) if letters else C[row][s][0]:.2f}'
        return f'**{t}**' if s == 'harakat' else f'({t})' if (s, test) in SEEN else t if letters else t + MARK[C[row][s][4]]
    order = ['harakat'] + sorted(RUN, key=lambda s: C['2026'][s][0])
    rows = [[f'**{name(s)}**' if s == 'harakat' else f"[{name(s)}]({S[s]['link']})", size(S[s]['bytes']), *(cell(r, s) for r in ROWS)] for s in order]
    return table(['System', 'MB', *(x[2] for x in ROWS.values())], rows, 'l' + 'r' * 11)


def in_letters():
    return '<details>\n<summary>The same in letters: % of the judged letters with a wrong mark</summary>\n\n' + matrix(letters=True) + '\n\n</details>'


def learned():
    """what each system learned from, by the word of its makers"""
    rows = [[f'**{name(s)}**' if s == 'harakat' else f"[{name(s)}]({P['systems'][s]['source']})", ('Apache-2.0' if s == 'harakat' else S[s].get('licence') or 'MIT'), P['systems'][s]['learned']] for s in ['harakat'] + sorted(RUN, key=lambda s: C['2026'][s][0])]
    return '<details>\n<summary>What each system learned from, as its makers say, and its licence</summary>\n\n' + table(['System', 'Licence', 'Learned from'], rows) + '\n\n</details>'


def who():
    """the systems that we ran and that are ahead of Harakat: where, by how much"""
    rows = [[ROWS[r][3], name(s), size(S[s]['bytes']), f'{C[r][s][0]:.2f}', f"{C[r]['harakat'][0]:.2f}", f'{C[r][s][1]:+.2f}'.replace('-', '−'), f'{C[r][s][2]:+.2f} to {C[r][s][3]:+.2f}'.replace('-', '−')]
            for r in ROWS for s in ahead(r, RUN)]
    names = list(dict.fromkeys(s for r in ROWS for s in ahead(r, RUN)))
    return table(['Test', 'Ahead of Harakat', 'MB', 'Its words wrong, %', "Harakat's", 'Difference', '95% range'], rows, 'llrrrr') + '\n\n**Why they are ahead**\n\n' + '\n'.join(f"- **{name(s)}**: {P['systems'][s]['why']}. ([source]({P['systems'][s]['source']}))" for s in names)


def ours(test, count):
    t = US['tests'][test][count]
    return check.rate(t), check.rate(t, True) if t[2] else None


both = lambda words, letters: f'{words:.2f}' + (f' / {letters:.2f}' if letters else '')


def others():
    """published figures that are better than Harakat's in the same count"""
    rows, why = [], {}
    for x in P['published']:
        w, l = ours(x['test'], x['count'])
        if x['words'] < w:
            rows.append([x['name'], NAMES[x['test']], COUNTERS[x['count']][0], both(x['words'], x.get('letters')), both(w, l if x.get('letters') else None), f"[{x['where']}]({x['source']})"])
            if x.get('why'): why[x['name']] = x['why']
    return table(['System', 'Test', 'Counted with', 'Its words / letters wrong, %', "Harakat's", 'From'], rows, 'lllrr') + '\n\n**Why they are ahead**\n\n' + '\n'.join(f'- **{n}**: {w}.' for n, w in why.items())


def leagues():
    """one table for every other person's program, published figures among ours"""
    out = []
    for test, count in LEAGUES:
        rows = [(check.rate(t := S[s]['tests'][test][count]), check.rate(t, True) if t[2] else None, s, None) for s in S if test in S[s]['tests']]
        rows += [(x['words'], x.get('letters'), None, x) for x in P['published'] if (x['test'], x['count']) == (test, count)]
        rows.sort(key=lambda r: r[0]); place, lines = 0, []
        for w, l, s, x in rows:
            seen = s and (s, test) in SEEN; place += not seen
            who = name(s) if s else x['name']
            source = f"[{x['where']}]({x['source']})" if x else 'its output, published by the CATT authors' if S[s].get('stored') else 'our run'
            lines.append(['–' if seen else place, f'**{who}**' if s == 'harakat' else who, size(S[s]['bytes']) if s and 'bytes' in S[s] else '', f'{w:.2f}', f'{l:.2f}' if l else '', source + (', has seen this text' if seen else '')])
            if s == 'harakat': at = place
        program, what = COUNTERS[count]
        out.append(f"<details>\n<summary><b>{NAMES[test]}, counted with {program}</b>: Harakat is number {at} of {place}</summary>\n\n{program[0].upper() + program[1:]}: {what}.\n\n" + table(['', 'System', 'MB', 'Words wrong, %', 'Letters wrong, %', 'From'], lines, 'rlrrr') + '\n\n</details>')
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



IN_TEXT = {'2026': 'the 2026 test', 'sadeed-modern': 'the modern part of SadeedDiac-25', 'sadeed-old': 'the classical part of SadeedDiac-25'}   # names inside a sentence
signed = lambda x: f'{x:+.2f}'.replace('-', '−')


def before():
    """this model against the one before it, on the same lines"""
    rows, better, worse = [], [], []
    tests_ = [(x[3], x[0], x[1], IN_TEXT.get(r, x[3])) for r, x in ROWS.items()]; tests_.insert(1, ('2026 test, key v1.1', '2026-v1.1', None, 'the 2026 test with key v1.1'))
    for label, test, part, said in tests_:
        cut = slice(*(part or (None,))); wrong = np.array([per_line(m, test, 'wrong_by_line')[cut] for m in (BEFORE, US)])
        (was, now), low, high = chance(per_line(US, test, 'words_by_line')[cut], wrong, 0)
        verdict = 'better' if high[1] < 0 else 'worse' if low[1] > 0 else 'level'
        if verdict != 'level': (better if verdict == 'better' else worse).append(said)
        rows.append([label, f'{was:.2f}', f'{now:.2f}', signed(now - was), f'{signed(low[1])} to {signed(high[1])}', verdict])
    return (table(['Test', f"Before ({size(BEFORE['bytes'])} MB)", f"Now ({size(US['bytes'])} MB)", 'Difference', '95% range', ''], rows, 'lrrrr')
            + f"\n\nBetter on {listed(better) or 'none'}; worse on {listed(worse) or 'none'}. On the others the difference may be chance.")


def kinds():
    """Wild2MaxDiacs by kind of writing"""
    K = {'Chatbot': 'Chatbot', 'Children': "Children's books", 'News': 'News', 'Novels': 'Novels', 'Poetry': 'Poetry', 'UN': 'UN'}
    rows = [(who, counts['tests']['wild2max']) for who, counts in (('**Harakat**', US), ('The model before it', BEFORE), ("The lab's teacher (not released)", LAB_MODELS['t4nb_soup']), (name('rawi-ensemble'), S['rawi-ensemble']))]
    return table(['% of words wrong', *K.values(), 'All'], [[who, *(f"{check.rate(r['kinds'][k]['reader']):.1f}" for k in K), f"{check.rate(r['reader']):.1f}"] for who, r in rows], 'l' + 'r' * 7)


def lab():
    """the lab's models that are not released: their counts, for reference"""
    rows = [['**Harakat**', size(US['bytes']), *(f'**{rate_of(US, r):.2f}**' for r in ROWS)]] + [[x['name'], size(x['bytes']), *(f'{rate_of(x, r):.2f}' for r in ROWS)] for x in LAB_MODELS.values()]
    one, two = LAB_MODELS['t4nb_soup'], LAB_MODELS['t4_super_ensemble']; more = []
    for test, count in LEAGUES:
        if count not in ('qcri', 'camel', 'sadeed', 'fadel'): continue
        best = min([(check.rate(S[s]['tests'][test][count]), name(s)) for s in RUN if (s, test) not in SEEN] + [(x['words'], x['name']) for x in P['published'] if (x['test'], x['count']) == (test, count)])
        more.append([NAMES[test], COUNTERS[count][0], *(f"{check.rate(m['tests'][test][count]):.2f}" for m in (US, one, two)), f'{best[0]:.2f}, {best[1]}'])
    return (table(['Model', 'MB', *(x[2] for x in ROWS.values())], rows, 'l' + 'r' * 11) + "\n\nCounted with other people's programs, beside the best figure of anybody else, published or run by us (% of words wrong):\n\n"
            + table(['Test', 'Counted with', 'Harakat', 'The teacher', 'Two teachers', 'Best of the others'], more, 'llrrr'))


def without(row):
    """(the lines of a test that this model, or one that it grew from, has read in part, a list for every stage of training; its % of words wrong without those lines)"""
    test, part, *_ = ROWS[row]; a, b = part or (0, 10**6)
    read = [[i - 1 for i in s['lines'].get(test, []) if a < i <= b] for s in LAB['text']]
    words, wrong = (per_line(US, test, k) for k in ('words_by_line', 'wrong_by_line'))
    keep = np.setdiff1d(np.arange(len(words))[slice(*(part or (None,)))], np.array(sum(read, []), dtype=np.int64))
    return read, 100 * wrong[keep].sum() / words[keep].sum()


APART = [r for r in ROWS if r != 'wikinewsmax']                         # WikiNewsMax has the text of WikiNews 2014
touched_lines = lambda row: len(set(sum(without(row)[0], [])))


def touched():
    """the stages of training, and the test lines that stand in the text of each"""
    stages = table(['Stage', 'What it read', 'Pieces of text', 'Words'], [[i, s['what'], f"{s['pieces']:,}", f"{s['words']:,}"] for i, s in enumerate(LAB['text'], 1)], 'rlrr')
    rows = [[ROWS[r][3], f"{len(per_line(US, ROWS[r][0], 'words_by_line')[slice(*(ROWS[r][1] or (None,)))]):,}", *(len(x) for x in without(r)[0]), f'{C[r]["harakat"][0]:.2f}', f'{without(r)[1]:.2f}'] for r in APART]
    return stages + '\n\n' + table(['Test', 'Lines', *(f'in stage {i}' for i, _ in enumerate(LAB['text'], 1)), 'Words wrong, %', 'without those lines, %'], rows, 'l' + 'r' * 7)


def read():
    """the same in sentences"""
    own = sum(len(without(r)[0][-1]) for r in APART); three = ('2026', 'wild2max', 'fadel')
    lines = lambda r: len(per_line(US, ROWS[r][0], 'words_by_line'))
    return (('The text that this model itself was trained on shares nothing with any of these tests: no run of 8 words, and no whole line of 4 to 7 words.' if not own else f'The text that this model itself was trained on touches {own} lines of these tests.')
            + f" The models that it grew from had read text that touches {listed([f'{touched_lines(r):,} of the {lines(r):,} lines of {IN_TEXT.get(r, ROWS[r][3])}' for r in three] + [f'{sum(touched_lines(r) for r in APART if r not in three)} lines of the others'])}. "
            + f"Words wrong without those lines, and with them in brackets: {listed([f'{without(r)[1]:.2f}% ({C[r]["harakat"][0]:.2f}%) on {IN_TEXT.get(r, ROWS[r][3])}' for r in three])}.")


def left_out():
    return '\n'.join(f"- **{'[' + x['name'] + '](' + x['source'] + ')' if 'source' in x else x['name']}**: {x['why']}" for x in P['not_run'])


def claims():
    """(what we say, does it hold?)"""
    def count(s, t, c):                                                # without the old books, which are half of SadeedDiac-25
        r = S[s]['tests'][t]
        return check.rate([sum(x) for x in zip(*(r['kinds'][k][c] for k in ('modern', 'news')))] if t == 'sadeed-25' else r[c])
    leads = [min((count(s, t, c), s) for s in LITTLE if (s, t) not in SEEN) + (count('harakat', t, c), t) for t, c in LEAGUES if t != 'fadel']
    lead, close, where = min((a - h, s, t) for a, s, h, t in leads)
    f = US['files'][0]
    return [
        (f"The model is one file of {f['bytes']:,} bytes, `engine/harakat.bin`, SHA-256 `{f['sha256']}`, and every count here was made with it.", check.files()[0] == f),
        ('The engine has no dependencies: it imports nothing but its own files.', not foreign()),
        ((f'It is the smallest of the {len(RUN) + 1} systems. (The next, {name(min(RUN, key=lambda s: S[s]["bytes"]))}, has {min(S[s]["bytes"] for s in RUN):,} bytes.)', True) if not SMALLER else
         (f"In our count, no smaller system that we found is as accurate, on any of the ten tests. ({len(SMALLER)} are smaller. Fadel's program, which accepts only the writing of the test's key (a sukun where two words meet, for one), puts {number(len(in_fadels_count()))} of them ahead on Fadel's test.)", not any(ahead(r, SMALLER, ('ahead', 'level')) for r in ROWS))),
        (f'No system under 10 MB is ahead of Harakat on any of the eight tests that are not old books. ({len(LITTLE)} are under 10 MB.)', not any(ahead(r, LITTLE) for r in MODERN)),
        (f"Counted with other people's programs, on every test that is not old books, Harakat gets fewer words wrong than every other system under 10 MB. ({len(leads)} counts, with the programs of QCRI, CAMeL Lab, Sadeed, CATT and text2tashkeel; on SadeedDiac-25 the count is of its modern part and its {OVERLAP['sadeed-25']['lines'] - ROWS['sadeed-modern'][1][1]} lines of news. The smallest lead is {lead:.2f} points, over {name(close)} on {NAMES[where]}; so small a lead may be chance.)", lead > 0),
        (f'On the 2026 test Harakat is ahead of every system that we ran, of any size. ({len(RUN)} systems, the largest {max(S[s]["bytes"] for s in RUN) / 1e9:.1f} GB.)', not ahead('2026', RUN, ('ahead', 'level'))),
        ('So it is on Wild2MaxDiacs, with its six kinds of writing.', not ahead('wild2max', RUN, ('ahead', 'level'))),
    ]


def in_fadels_count():
    """the smaller systems that Fadel's own program puts ahead of Harakat on Fadel's test"""
    return [s for s in SMALLER if check.rate(S[s]['tests']['fadel']['fadel']) < ours('fadel', 'fadel')[0]]


def claims_table():
    return table(['', 'What we say', 'Does it hold?'], [[i, c, 'yes' if holds else '**NO**'] for i, (c, holds) in enumerate(claims(), 1)], 'r')


def foreign():
    """whatever the engine imports that is not its own"""
    found = [i for p in (ROOT / 'engine').glob('*.*js') if not p.name.startswith('test_') for i in re.findall(r'''(?:from|import|require\(|import\()\s*['"]([^'"]+)['"]''', p.read_text('utf-8'))]
    package = json.loads((ROOT / 'engine/package.json').read_text('utf-8'))
    return [i for i in found if not i.startswith(('./', 'node:'))] + [k for k in package if 'ependencies' in k]


LABELS = {   # system: (what the picture calls it, its place beside the dot: x, y, anchor)
    'harakat': ('Harakat', 12, 5, 'start'), 'barq': ('BARQ', 11, 4, 'start'), 'nutq': ('Nutq', 11, 9, 'start'), 'ichkil': ('ichkil', 11, 0, 'start'), 'hat-803m': ('HAT-803M', 0, -13, 'middle'),
    'rawi-fasih-int8': ('Fasih', -11, 0, 'end'), 'rawi-ensemble': ('Rawi', 11, 1, 'start'), 'tashkeel-v3': ('Tashkeel-v3', 0, -13, 'middle'), 'catt-ed': ('CATT', 11, 6, 'start'), 'mishkala': ('Mishkala', 11, 4, 'start'),
    'libtashkeel': ('libtashkeel', 11, 4, 'start'), 'tashkeel-nano-1p1m': ('Nano', 11, 1, 'start'), 'tashkeel-kitab': ('Tashkeel Kitab', 0, -13, 'middle'), 'abdelsattar-bigru-small': ('Abdelsattar', 0, 22, 'middle'),
    'arabic-diacritizer': ('arabic-diacritizer', 11, 4, 'start'), 'horse-tashkeel': ('Horse', 11, 4, 'start'), 'shakkala-int8': ('Shakkala', 11, 4, 'start'),
}


def picture(dark):
    """size against mistakes on the 2026 test, one dot a system"""
    text, soft, line, dot, own, ground = ('#f1f5f9', '#94a3b8', '#334155', '#94a3b8', '#38bdf8', '#0f172a') if dark else ('#0f172a', '#475569', '#e2e8f0', '#64748b', '#0284c7', '#ffffff')
    x = lambda b: 64 + (np.log10(b / 1e6) + 0.1) * 230
    y = lambda rate: 442 - rate * 7.2
    points = sorted(['harakat', *RUN], key=lambda s: s == 'harakat')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="500" viewBox="0 0 880 500" role="img" aria-label="Size of {len(points)} systems against their mistakes: Harakat makes the fewest mistakes and is among the smallest" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif" font-size="13">',
           '<title>Size against mistakes on the 2026 test</title>',
           '<desc>' + '; '.join(f"{name(s).replace('&', 'and')}: {size(S[s]['bytes'])} MB, {C['2026'][s][0]:.1f}%" for s in sorted(points, key=lambda s: C['2026'][s][0])) + '</desc>',
           f'<rect x="0.5" y="0.5" width="879" height="499" rx="12" fill="{ground}" stroke="{line}"/>',
           f'<text x="24" y="34" fill="{text}" font-size="16" font-weight="600">Words with a wrong mark, %, on the 2026 test</text>', f'<text x="24" y="54" fill="{soft}">Lower is better. Smaller is further left.</text>']
    for r in range(0, 51, 10): out.append(f'<line x1="64" x2="856" y1="{y(r):.1f}" y2="{y(r):.1f}" stroke="{line}"/><text x="54" y="{y(r) + 4:.1f}" fill="{soft}" text-anchor="end">{r}</text>')
    for b, word in ((1e6, '1 MB'), (1e7, '10 MB'), (1e8, '100 MB'), (1e9, '1 GB')): out.append(f'<text x="{x(b):.1f}" y="464" fill="{soft}" text-anchor="middle">{word}</text>')
    out.append(f'<text x="460" y="486" fill="{soft}" text-anchor="middle">Size of all the files a system needs (each step is ten times larger)</text>')
    for s in points:
        ours = s == 'harakat'; px, py = x(S[s]['bytes']), y(C['2026'][s][0])
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{8 if ours else 5}" fill="{own if ours else dot}" stroke="{ground}" stroke-width="2"/>')
        if s in LABELS:
            word, dx, dy, anchor = LABELS[s]
            out.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" fill="{text if ours else soft}" stroke="{ground}" stroke-width="4" paint-order="stroke"' + (' font-size="15" font-weight="700"' if ours else '') + f'>{word}' + (f" {C['2026'][s][0]:.1f}%" if ours else '') + '</text>')
    return '\n'.join(out) + '\n</svg>\n'


def chart():
    """the picture on the README"""
    first = min(['harakat', *RUN], key=lambda s: C['2026'][s][0]); place = 1 + len(SMALLER)
    return (f'<p align="center">\n  <picture>\n    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/size-dark.svg">\n    <img alt="Chart: the size of {len(RUN) + 1} systems against their mistakes on the 2026 test. {name(first)} makes the fewest mistakes, '
            f'{C["2026"][first][0]:.1f}% of the words; Harakat is number {place} in size, from the smallest. The numbers are in SCOREBOARD.md." src="docs/readme/size-light.svg" width="880">\n  </picture>\n</p>')


RIVAL = 'barq'                                                        # the other system on the demo page
ARABIC = str.maketrans('0123456789.,%', '٠١٢٣٤٥٦٧٨٩٫٬٪')


def raw(path):
    """the bytes of a file of the repository, a text file with the line ends it has in git"""
    b = (ROOT / path).read_bytes(); return b if path.endswith(('.bin', '.wasm')) else b.replace(b'\r\n', b'\n')


def values():
    """how many numbers the model file stores"""
    b = raw('engine/harakat.bin'); header = json.loads(b[8:8 + int.from_bytes(b[4:8], 'little')])
    return sum(int(np.prod(t['shape'])) for t in header['t'] if t['k'] != 'ref')                             # ref: a table that another layer shares


def site(html):
    """the demo page with the numbers that the counts give, in every element with data-is="TEST SYSTEM\""""
    rate = lambda test, s: f"{C[test][s][0] if test in C else check.rate(S[s]['tests'][test]['reader']):.1f}%"
    best = fair('2026', RUN)[0]
    other = {'others': str(len(RUN)), 'beaten': f"{len(ahead('2026', RUN, ('behind',)))} / {len(RUN)}", 'next': rate('2026', best), 'next name': name(best), 'next size': f"{S[best]['bytes'] / 1e9:.1f}",
             **{f'bytes {s}': f"{S[s]['bytes']:,}" for s in ('harakat', RIVAL)}, **{f'mb {s}': size(S[s]['bytes']) for s in ('harakat', RIVAL)}, **{f'times {s}': times(s) for s in RUN},
             **{f'read {r}': f'{touched_lines(r):,}' for r in APART}, 'read others': str(sum(touched_lines(r) for r in APART if r not in ('2026', 'wild2max', 'fadel'))), **{f'without {r}': f'{without(r)[1]:.1f}%' for r in APART},
             'bytes wasm': f"{len(raw('docs/harakat.wasm')):,}", 'values harakat': f'{values() / 1e6:.2f}', 'bits harakat': f"{8 * US['bytes'] / values():.0f}"}
    def put(m):
        new = other.get(m[3]) or rate(*m[3].split())
        return m[1] + (new.translate(ARABIC) if re.search('[٠-٩]', m[4]) else new)
    html = re.sub(r'(<(\w+)[^>]*\bdata-is="([^"]+)"[^>]*>)([^<]*)(?=</\2>)', put, html)
    return re.sub(r'(--v:)[\d.]+("><i></i><span class="n" data-is="[^"]+">)([\d.]+)%', r'\g<1>\3\2\3%', html)


def facts():
    """numbers about the model in running text: {page: [(what stands before the number, the number, what stands after it)]}"""
    mb, sha, wasm = size(US['bytes']), US['files'][0]['sha256'], len(raw('wasm/harakat.wasm'))
    bar = sum(len(raw('docs/' + f)) for f in ('harakat.bin', 'quran-simple.txt'))                              # what the page's loading bar waits for
    return {
        'README.md': [('with a ', mb, '&nbsp;MB model'), ('the smallest of the ', len(RUN) + 1, ' systems on our'), ('alt="Model: ', mb, ' MB"'), ('badge/model-', mb, '%20MB')],
        'CLAIMS.md': [('It is the smallest of the ', len(RUN) + 1, ' on the scoreboard')],
        'RESULTS.md': [('`engine/harakat.bin` (', f"{US['bytes']:,}", ' bytes'), ('SHA-256 `', sha, '`; the lab')],
        'wasm/README.md': [('`harakat.wasm`: the program (', f'{wasm:,}', ' bytes'), ('SHA-256 `', sha[:16], '…`')],
        'docs/index.html': [('. A ', mb, ' MB model that runs'), ('content="A ', mb, ' MB Arabic'), ('const BYTES = forceJs ? ', bar, ' : '), (f'forceJs ? {bar} : ', bar + wasm, ';')],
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
    rows = re.findall(rf'data-is="(\S+) {RIVAL}">[\d.]+%</span></div>', html); how = {r: C[r][RIVAL][4] for r in rows}
    said = dict(re.findall(r'data-(level|behind)="([^"]+)"', html))
    return [(f'{name(RIVAL)}, the rival on the demo page, is the strongest other system under 10 MB on every test', len(rows) > 5 and all(fair(r, LITTLE)[0] == RIVAL for r in ROWS)),
            ('the demo page says where the two are level and where Harakat is behind', all(set(said[k].split()) == {r for r in rows if how[r] == v} for k, v in (('level', 'level'), ('behind', 'ahead'))))]


TABLES = {'chart': chart, 'stand': stand, 'short': short, 'matrix': matrix, 'in letters': in_letters, 'learned': learned, 'who': who, 'others': others, 'leagues': leagues, 'theirs': theirs, 'seen': seen, 'left out': left_out, 'claims': claims_table,
          'before': before, 'kinds': kinds, 'lab': lab, 'touched': touched, 'read': read}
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
    out = [('the demo in docs/ runs the files of engine/ and wasm/', all(raw('docs/' + f) == raw('engine/' + f) for f in ('harakat.js', 'harakat.bin', 'quran.js', 'quran-simple.txt'))
            and all(raw('docs/' + f) == raw('wasm/' + f) for f in ('harakat-wasm.js', 'harakat.wasm')))]
    test = HERE / 'fresh-2026'
    for frozen in ('exam/FREEZE.sha256', 'exam-v1.1/FREEZE-v1.1.sha256'):
        listing = [l.split(' *') for l in (test / frozen).read_text('utf-8').splitlines() if ' *' in l]
        here = [(h, p) for h, p in listing if (test / p).exists()]
        out.append((f'{len(here)} files of the 2026 test have the hashes frozen in {frozen}', len(here) > 3 and all(hashlib.sha256((test / p).read_bytes()).hexdigest() == h for h, p in here)))
    out.append(("the lab's own counts (bench/results/lab.json) were made with this model", LAB['model'] == US['files'][0]['sha256']))
    text = (ROOT / 'RESULTS.md').read_text('utf-8'); text = text[text.index('## All numbers'):text.index('## Against the model before it')]
    found = set()
    def same(row, system, shown, got):
        if abs(float(shown) - got) > 0.051: out.append((f'RESULTS.md, {row}, {system}: {shown} is {got:.3f} in our count', False))
    for line in text.splitlines():
        x = [c.strip() for c in line.strip('|').split('|')]
        if x[0] not in LAB['rows']: continue
        found.add(x[0])
        for shown, got in zip((x[1], x[3], x[5]), LAB['rows'][x[0]]): same(x[0], 'harakat', shown, got)
        for system, words, letters in (('harakat', x[1], x[5]), ('rawi-ensemble', x[2], x[6])) if x[0] in RESULTS else ():
            test_, count, kind = RESULTS[x[0]]; r = S[system]['tests'][test_]; n = (r['kinds'][kind] if kind else r)[count]
            same(x[0], system, words, check.rate(n)); same(x[0], system, letters, check.rate(n, True))
    out.append((f"the numbers in {len(found)} rows of RESULTS.md are those of bench/scores/ and of the lab, to 0.05 points", found == set(LAB['rows'])))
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
