# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Which test lines stand in the text that other systems learned from?

    python bench/overlap.py            reads the training text that the CATT authors published (209 MB), about five minutes
    python bench/overlap.py --write    writes the result to bench/scores/overlap.json instead of comparing it

Most systems that do well on old books learned from Tashkeela, and the two tests of old books are drawn from Tashkeela. The
CATT authors publish their copy of it. A test line is "shared" if eight words in a row, or the whole of a shorter line of
four words or more, stand in that file, whatever their marks. Only the numbers of the lines are kept, never their text.
"""
import argparse, io, json, re, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tests

tests.FILES['catt-dataset.zip'] = ('https://github.com/abjadai/catt/releases/download/v2/dataset.zip', 'fa332ca9d3118ed8bc974debc681ba3f9d5ebca3cb824073b24bef0314e5fb00')
RESULT = HERE / 'scores' / 'overlap.json'
WORD = re.compile('[\u0621-\u063a\u0641-\u064a]+')


def words(line):
    return WORD.findall(tests.strip(line).replace('\u0640', ''))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    where = {}                                                         # a run of words: the test lines it stands in
    texts = {}
    for name in tests.TESTS:
        texts[name] = [words(t.plain) for t in tests.load(name)]
        for i, w in enumerate(texts[name]):
            n = min(8, len(w))
            if n >= 4:
                for k in range(len(w) - n + 1): where.setdefault(' '.join(w[k:k + n]), set()).add((name, i))
    lengths, hit = sorted({r.count(' ') + 1 for r in where}), set()
    firsts = {n: {' '.join(r.split(' ')[:2]) for r in where if r.count(' ') + 1 == n} for n in lengths}   # most runs end at their first two words
    lines = total = 0
    with zipfile.ZipFile(io.BytesIO(tests.fetch('catt-dataset.zip'))) as z:   # its test.txt is Fadel's test itself, so only the training text is read
        for line in io.TextIOWrapper(z.open('dataset/train/train.txt'), 'utf-8', errors='replace'):
            w = words(line); lines += 1; total += len(w)
            for k in range(len(w) - 1):
                two = w[k] + ' ' + w[k + 1]
                for n in lengths:
                    if two in firsts[n]:
                        found = where.get(' '.join(w[k:k + n]))
                        if found: hit |= found
    print(f'the training text has {lines:,} lines and {total:,} words')
    result = {name: {'lines': len(t), 'too_short': sum(len(w) < 4 for w in t), 'shared': sorted(i + 1 for n, i in hit if n == name)} for name, t in texts.items()}
    for name, r in result.items(): print(f"{name:<20}{len(r['shared']):>6,} of {r['lines']:>6,} lines shared, {r['too_short']} too short to tell")
    s = [i for i in result['sadeed-25']['shared'] if i <= 600]
    print(f'sadeed-25, the classical half: {len(s)} of 600 lines shared')
    if a.write: RESULT.write_text(json.dumps(result) + '\n', 'utf-8', newline='\n'); print('written to', RESULT); return
    same = RESULT.exists() and json.loads(RESULT.read_text('utf-8')) == result
    print('as published' if same else 'DIFFERENT from what is published'); sys.exit(not same)


if __name__ == '__main__':
    main()

# سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
# Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
