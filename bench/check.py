# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Check our numbers yourself.

    python bench/check.py                       the 2026 test and WikiNews 2024, a few minutes
    python bench/check.py --all                 every public test, an hour on a fast computer, three on a small one
    python bench/check.py catt padt             only these tests
    python bench/check.py --all --wasm          every test with the WebAssembly network that the demo page runs, a few minutes
    python bench/check.py --model harakat-mini  one of the two models; without it both, one after the other

It fetches the tests from their publishers, marks them with the engine in this repository, counts the mistakes with our
scorer and with those of other people, and compares every count with the ones published here (bench/scores/harakat.json
and harakat-mini.json). It ends with an error if a test file is not the one we used or if one count differs by one.

Needs Python 3.10, numpy and Node 18. Nothing is sent anywhere; the test files are kept in bench/.cache/.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import tests, scorers

ENGINE = HERE.parent / 'engine'
SCORES = HERE / 'scores'
QUICK = ['2026', 'wikinews-2024']
MODELS = {'harakat': 'harakat.bin', 'harakat-mini': 'harakat-mini.bin'}   # the two sizes: the name in bench/scores/, the file in engine/

# Who counts what. Our own count (reader; first: only the key's first writing) is on every test. Beside it stands the count
# of the test's own makers, and any count that somebody's published number on that test was made with (strict: text2tashkeel;
# fadel on WikiNews 2014: HAT; sadeed on CATT: Tashkeel-v3; catt on WikiNews 2014: the CATT paper).
COUNTS = {
    '2026': ['reader', 'first'],
    '2026-v1.1': ['reader', 'first'],
    'wikinews-2024': ['reader', 'first', 'qcri', 'strict'],
    'wikinews-2014': ['reader', 'first', 'qcri'],
    'wikinews-2014-one': ['reader', 'qcri', 'catt', 'fadel', 'strict'],
    'wikinewsmax': ['reader', 'first', 'camel'],
    'wild2max': ['reader', 'camel'],
    'padt': ['reader'],
    'catt': ['reader', 'catt', 'sadeed', 'strict'],
    'sadeed-25': ['reader', 'sadeed'],
    'fadel': ['reader', 'fadel'],
}
ONE_WRITING = {'sadeed', 'catt', 'fadel'}                             # these scorers know only one accepted writing


def mark(lines, processes=0, wasm=False, model='harakat'):
    """the lines marked by engine/mark.mjs, or by the files of the demo page, without the Quran lookup, split over several Node processes"""
    command = [str(HERE / 'mark_page.mjs'), MODELS[model]] if wasm else [str(ENGINE / 'mark.mjs'), '--no-quran', f'--model={ENGINE / MODELS[model]}']
    n = processes or min(16, os.cpu_count() or 4)
    parts = [list(range(i, len(lines), n * 3)) for i in range(min(n * 3, len(lines)))]

    def run(part):
        p = subprocess.run(['node', *command], input='\n'.join(lines[i] for i in part) + '\n',
                           capture_output=True, encoding='utf-8')
        out = p.stdout.split('\n')[:-1]
        if p.returncode or len(out) != len(part): raise SystemExit(p.stderr or 'the engine gave back another number of lines')
        return zip(part, out)

    with ThreadPoolExecutor(n) as pool:
        done = dict(x for part in pool.map(run, parts) for x in part)
    return [done[i] for i in range(len(lines))]


def tidy(line, small_alif=False):
    """the marks of a letter in one order for every system, the shadda first; and without the small alif some systems write
    in words like هذا, unless the test's key writes it too"""
    for v in '\u064b\u064c\u064d\u064e\u064f\u0650': line = line.replace(v + '\u0651', '\u0651' + v)
    return line if small_alif else line.replace('\u0670', '')


def one_slash(key):
    """for the strict count, which splits at every slash: a slash the writer typed (24/7) becomes another sign"""
    return ' '.join(w if len(scorers.ours.alts(w)) > 1 else w.replace('/', '\u2215') for w in key.split())


def given(s, items, marked):
    """what scorer s is given: (key, marked line) for every line. Where one word of a sentence is judged, that word"""
    small_alif = any('\u0670' in t.key for t in items)
    for t, p in zip(items, marked, strict=True):
        key, p = t.key, tidy(p or '', small_alif)
        if t.at is not None and s != 'reader':
            words = p.split()
            key, p = key.split()[t.at], words[t.at] if len(words) == len(t.plain.split()) else ''
        yield one_slash(key) if s == 'strict' else key, p


def count(name, items, marked):
    """{scorer: [(words, wrong, letters, wrong letters) of every line]}"""
    f = lambda s, t, key, p: scorers.reader_at(key, p, t.at, t.plain) if t.at is not None and s == 'reader' else scorers.SCORERS[s](key, p, s not in ONE_WRITING)
    return {s: [f(s, t, *x) for t, x in zip(items, given(s, items, marked))] for s in COUNTS[name]}


def totals(rows):
    """[words, wrong, letters, wrong letters, lines the scorer left out]"""
    a = np.array(rows, dtype=np.int64).reshape(-1, 4)
    return [int(x) for x in a.sum(0)] + [int((a[:, 0] == 0).sum())]


def fingerprint(items):
    return hashlib.sha256('\n'.join(t.plain for t in items).encode()).hexdigest()


def record(items, counts):
    """what is kept of one test: the text's fingerprint, the totals of every scorer, also by kind of text where the test
    names one, and in our count the words judged and the words wrong of every line. Never the text itself"""
    r = {'text_sha256': fingerprint(items), 'lines': len(items), **{s: totals(c) for s, c in counts.items()}}
    kinds = sorted({t.kind for t in items} - {''})
    if kinds: r['kinds'] = {k: {s: totals([x for x, t in zip(c, items) if t.kind == k]) for s, c in counts.items()} for k in kinds}
    return {**r, 'words_by_line': ' '.join(str(x[0]) for x in counts['reader']), 'wrong_by_line': ' '.join(str(x[1]) for x in counts['reader'])}


def rate(t, letters=False):
    return 100 * t[3] / t[2] if letters else 100 * t[1] / t[0]


def row(name, s, t):
    return (f'{name:<20}{s:<9}{t[0]:>9,}{t[1]:>8,}{rate(t):>8.2f}%' + (f'{t[2]:>10,}{t[3]:>8,}{rate(t, True):>8.2f}%' if t[2] else ' ' * 27)
            + (f'  {t[4]} lines left out by the scorer' if t[4] else ''))


HEAD = f"{'test':<20}{'count':<9}{'words':>9}{'wrong':>8}{'':>9}{'letters':>10}{'wrong':>8}"


def files(model):
    """the model and the two programs, as they are in the repository (Git on Windows may have turned their line ends)"""
    read = lambda f: (ENGINE / f).read_bytes() if f.endswith('.bin') else (ENGINE / f).read_bytes().replace(b'\r\n', b'\n')
    return [{'file': 'engine/' + f, 'bytes': len(read(f)), 'sha256': hashlib.sha256(read(f)).hexdigest()} for f in (MODELS[model], 'harakat.js', 'mark.mjs')]


def one(model, names, a):
    """mark and count these tests with one model; what is not as published"""
    path = SCORES / f'{model}.json'
    known = json.loads(path.read_text('utf-8')) if path.exists() else {'system': model, 'tests': {}}
    bad, done = [], {}
    for f in files(model):
        print(f"{f['file']:<24}{f['bytes']:>11,} bytes  SHA-256 {f['sha256']}")
        if f['file'].endswith('.bin') and not a.write and f != known['files'][0]: bad.append(f"{f['file']} is not the model these numbers belong to")
    if a.wasm: b = (HERE.parent / 'docs/harakat.wasm').read_bytes(); print(f"{'docs/harakat.wasm':<24}{len(b):>11,} bytes  SHA-256 {hashlib.sha256(b).hexdigest()}  marks the tests, as on the demo page")
    print('\n' + HEAD)
    for name in names:
        t0, items = time.time(), tests.load(name)
        text = fingerprint(items)                                      # two tests with the same text are marked once
        if text not in done:
            done[text] = ((Path(a.marked) / model / f'{name}.txt').read_text('utf-8').split('\n')[:-1] if a.marked else mark([t.plain for t in items], a.processes, a.wasm, model))
        if a.keep: (Path(a.keep) / model).mkdir(parents=True, exist_ok=True); (Path(a.keep) / model / f'{name}.txt').write_text('\n'.join(done[text]) + '\n', 'utf-8')
        got, old = record(items, count(name, items, done[text])), known['tests'].get(name)
        for s in COUNTS[name]:
            same = a.write or old and old.get(s) == got[s]
            if not same: bad.append(f'{model}, {name}, {s}: counted {got[s]}, published {old and old.get(s)}')
            print(row(name, s, got[s]) + ('' if a.write else '   as published' if same else '   DIFFERENT'))
        if not a.write and old and got != old and not any(b.startswith(f'{model}, {name},') for b in bad): bad.append(f'{model}, {name}: the counts of single lines differ')
        if a.write: known['tests'][name] = got
        print(f"{'':<20}{len(items):,} lines, {time.time() - t0:.0f} s", flush=True)
    if a.write:
        known |= {'system': model, 'files': files(model), 'bytes': files(model)[0]['bytes']}
        known['tests'] = {n: known['tests'][n] for n in tests.TESTS if n in known['tests']}
        SCORES.mkdir(exist_ok=True); path.write_text(json.dumps(known, ensure_ascii=False, indent=1) + '\n', 'utf-8', newline='\n')
        print('written to', path)
    return bad


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('test', nargs='*', help='names from bench/tests.py')
    ap.add_argument('--all', action='store_true'); ap.add_argument('--processes', type=int, default=0)
    ap.add_argument('--model', choices=MODELS, help='only this one of the two models')
    ap.add_argument('--wasm', action='store_true', help='mark with the WebAssembly network that the demo page runs, about ten times as fast')
    ap.add_argument('--write', action='store_true', help='write the counts to bench/scores/ instead of comparing')
    ap.add_argument('--keep', metavar='FOLDER', help='write the marked text there: FOLDER/MODEL/TEST.txt')
    ap.add_argument('--marked', metavar='FOLDER', help='count text marked earlier (--keep) instead of marking it now')
    a = ap.parse_args()
    if a.wasm and a.write: ap.error('the published counts are made with engine/harakat.js, not with --wasm')
    names, bad = list(tests.TESTS) if a.all else a.test or QUICK, []
    for i, model in enumerate([a.model] if a.model else MODELS):
        if i: print()
        bad += one(model, names, a)
    for b in bad: print('ERROR', b)
    print('\n' + ('FAILED' if bad else 'Every count is as published.' if not a.write else ''))
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()

# سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
# Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
