# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""The tests: where each one comes from, its SHA-256, and how its lines are read.

    python bench/tests.py            fetch every test, check it, print how many lines and words it has

Only the 2026 test is in this repository. The others are fetched from their publishers at a fixed revision into
bench/.cache/ and refused if a single byte differs from the SHA-256 below. They are never copied into the repository:
several of them do not allow it.

`load(name)` gives a list of Item: the text a system gets (no marks), and the key.
"""
import csv, hashlib, http.client, io, os, re, sys, time, unicodedata, urllib.request
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import first                                               # form1/form2 -> form1, a writer's own slash stays

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get('HARAKAT_BENCH_CACHE') or HERE / '.cache')

# plain: what a system is given. key: the marked line, a word with several accepted writings as form1/form2.
# at: None, or the number of the one word that is judged (Wild2MaxDiacs; its neighbours stand as their writer marked them). kind: the kind of writing, where the test names it.
Item = namedtuple('Item', 'plain key at kind', defaults=(None, ''))

QCRI = 'https://raw.githubusercontent.com/qcri/advancing-arabic-diacritization/b677f2e35818fe1cc8c71c06a250416e5e4622d1/WikiNews_Benchmarks/'
CAMEL = 'https://raw.githubusercontent.com/CAMeL-Lab/wild_diacritics/0d2f3fc100b639e6178c00dbc87ee285e9fb4716/data/'
CATT = 'https://raw.githubusercontent.com/abjadai/catt/8d5330499feb85f6625e6af632141ed2ed6065fd/benchmarking/all_models_CATT_data/'
SADEED = 'https://raw.githubusercontent.com/misraj-ai/Sadeed/b00fe29c96fe3ce93ea38ddcb221a6ef0c63fe3b/SadeedDiac-25/'
PADT = 'https://raw.githubusercontent.com/UniversalDependencies/UD_Arabic-PADT/30c8a6fc7f16adee5b2986632d3786b56aef2e6c/'
FADEL = 'https://raw.githubusercontent.com/AliOsm/arabic-text-diacritization/e083579c03e489936200b69d792fd426bb576743/dataset/'

FILES = {   # name: (address, SHA-256)
    'wikinews-2014.txt': (QCRI + 'WikiNews_2014.txt.diac', 'aa6ac8a6efc2aabef0e41c6616154b531103ad60f0e3d262b698ffb54b14edfa'),
    'wikinews-2014-multi.txt': (QCRI + 'WikiNews_2014_Multi_Ref.txt.diac', '1d0d8853cb62372bc584b304dfb5258cdc17f17d6af46cbd116c2eb61d75de0a'),
    'wikinews-2024.txt': (QCRI + 'WikiNews_2024_Multi_Ref.txt.diac', 'f750fa11ad7c8b775dff7a5054e24b36bf6587881ffa02c2919cf7321be87587'),
    'wikinewsmax.tsv': (CAMEL + 'WikiNewsMax.tsv', 'a9cc8f7725aa88529a582bbe655a522b384cbbd6b257fb8d72986d17edfdbeb2'),
    'wild2max.tsv': (CAMEL + 'Wild2Max_test.tsv', '0236d8dd8259d5cb91279df1a38ead0e1f1ba72c4f07d33fe3db4b4190f727cf'),
    'catt.txt': (CATT + 'CATT_data_gt.txt', 'a021a4247e8974b5c861a408c042a3531ffd0e9562ca229de41018e1530f53bf'),
    'sadeeddiac-25.csv': (SADEED + 'SadeedDiac.csv', '1156d28dee4e11bbeec8b49919a1f85ce4aef55994c932d3017f782f91e74489'),
    'padt-dev.conllu': (PADT + 'ar_padt-ud-dev.conllu', '24098b7696c3934d42ea0344a11f92f50139083faa9d55437193c10fa1243cb0'),
    'padt-test.conllu': (PADT + 'ar_padt-ud-test.conllu', 'd038b211a99d7a7ec54f4b13d55f54fc466ccabe9f6a09264288daefae7d6402'),
    'fadel-test.txt': (FADEL + 'test.txt', '4e851ff836f0a178abb15d9f4a8bcf92748b77cc0d67030d9fae2fbe698baa12'),
    'fadel-train.txt': (FADEL + 'train.txt', 'f8ce279b6788f6a4fd756075a087616c36d7803de46e48938e81c7d79cfcfcb5'),   # not a test: the text many systems learned from
}


def fetch(name):
    """the bytes of one published file, from the cache or from its publisher; never a file with another SHA-256"""
    url, want = FILES[name]
    path = CACHE / name
    data = path.read_bytes() if path.exists() else None
    if data is None or hashlib.sha256(data).hexdigest() != want:
        for wait in (5, 30, 0):                                        # three tries: a publisher's server may be busy
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'harakat-bench'}), timeout=120) as r: data = r.read()
                break
            except (OSError, http.client.HTTPException) as e:
                if not wait: raise SystemExit(f'{name}: {url} could not be fetched ({e}). This says nothing about our numbers; try again later.')
                time.sleep(wait)
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise SystemExit(f'{name}: the file at {url} has SHA-256 {got}, expected {want}. It is not the test our numbers were made on.')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def strip(s):
    """the text without any combining mark, as every system gets it"""
    return ''.join(c for c in unicodedata.normalize('NFC', s) if unicodedata.category(c) != 'Mn')


def lines(name):
    """the lines of a text file that hold text; the seven headings of WikiNews 2014 (# and one word) are left out"""
    return [l.strip() for l in fetch(name).decode('utf-8-sig').split('\n') if l.strip() and not l.startswith('#')]


def rows(name, **kw):
    return list(csv.DictReader(io.StringIO(fetch(name).decode('utf-8'), newline=''), **kw))


TSV = dict(dialect='excel-tab', quotechar=None, quoting=csv.QUOTE_NONE)


def _fresh(version):
    d = HERE / 'fresh-2026' / {'1.0': 'exam', '1.1': 'exam-v1.1'}[version]
    key = [l.strip() for l in (d / 'fresh-2026-any.txt').read_text('utf-8').split('\n') if l.strip()]
    main = [l.strip() for l in (d / 'fresh-2026.txt').read_text('utf-8').split('\n') if l.strip()]
    return [Item(strip(m), k) for m, k in zip(main, key, strict=True)]


def _wikinews(name):
    return [Item(strip(first(k)), k) for k in lines(name)]


def _wikinewsmax():
    out, plain, key = [], [], []
    for r in rows('wikinewsmax.tsv', **TSV) + [{'dediac': ''}]:
        w = r['dediac'].strip()
        if w:
            other = (r['max_gold_alt'] or '').strip()
            plain.append(w); key.append(r['max_gold'].strip() + ('/' + other if other else ''))
        elif plain: out.append(Item(' '.join(plain), ' '.join(key))); plain, key = [], []
    return out


def _wild2max():
    """one word is judged in each sentence; the text is up to 25 words on each side of it, all marks taken off"""
    out = []
    for r in rows('wild2max.tsv', **TSV):
        before, after = (r['context_before'] or '').split()[-25:], (r['context_after'] or '').split()[:25]
        before, after = ([w for w in side if strip(w)] for side in (before, after))     # one sentence has a mark standing alone as a word
        kind = {'ChatGPT': 'Chatbot'}.get(r['genre'], r['genre'])
        out.append(Item(strip(' '.join(before + [r['word']] + after)), ' '.join(before + [r['max_gold'].strip()] + after), len(before), kind))
    return out


def _sadeed():
    kinds = {'Our-Benchmark.csv': 'modern', 'Fadel_test.txt': 'classical', 'WikiNewsTruth.txt': 'news'}
    return [Item(strip(k), k, None, kinds[r['filename']]) for r in rows('sadeeddiac-25.csv') for k in [' '.join(r['cleaned_sentence'].split())]]


def _join(parts):
    """the vowelled parts of one written word, spelt as Arabic joins them: لِ + ال is لل, and ة before a pronoun is ت"""
    word = parts[0]
    for p in parts[1:]:
        if strip(word) in ('ل', 'ول', 'فل') and strip(p)[:2] == 'ال': p = p[1:].lstrip('\u064e\u0650\u0652')
        if strip(word)[-1:] == 'ة': word = re.sub('ة(?=[^ء-ي]*$)', 'ت', word)
        word += p
    return word


def _padt():
    """PADT gives the vowelled form of every piece (Vform); a written word is one piece or several. The text keeps the
    treebank's spelling, hamzas restored. Where the pieces do not add up to the letters in the paper (280 words of 44,021)
    the paper's word stands bare, so it is not judged."""
    fold, out = str.maketrans('أإآٱؤئى', 'ااااويي'), []
    for name in ('padt-dev.conllu', 'padt-test.conllu'):
        for block in fetch(name).decode('utf-8').split('\n\n'):
            table = [l.split('\t') for l in block.split('\n') if l and l[0] != '#']
            pieces, joined = {int(r[0]): r for r in table if r[0].isdigit()}, {int(r[0].split('-')[0]): r for r in table if '-' in r[0]}
            line, n = '', 1
            while n <= len(pieces):
                r = joined.get(n) or pieces[n]
                last = int(r[0].split('-')[-1])
                word = _join([(re.search(r'Vform=([^|]+)', pieces[k][9]) or [0, pieces[k][1]])[1] for k in range(n, last + 1)])
                line += (word if strip(word).translate(fold) == strip(r[1]).translate(fold) else r[1]) + ('' if 'SpaceAfter=No' in r[9] else ' ')
                n = last + 1
            if line: out.append(Item(strip(line.strip()), line.strip()))
    return out

TESTS = {   # name: how to read it
    '2026': lambda: _fresh('1.0'),
    '2026-v1.1': lambda: _fresh('1.1'),
    'wikinews-2024': lambda: _wikinews('wikinews-2024.txt'),
    'wikinews-2014': lambda: _wikinews('wikinews-2014-multi.txt'),
    'wikinews-2014-one': lambda: [Item(strip(k), k) for k in lines('wikinews-2014.txt')],   # the key of 2017 with one writing a word, which most papers used
    'wikinewsmax': _wikinewsmax,
    'wild2max': _wild2max,
    'padt': _padt,
    'catt': lambda: [Item(strip(k), k) for k in lines('catt.txt')],
    'sadeed-25': _sadeed,
    'fadel': lambda: [Item(strip(k), k) for k in lines('fadel-test.txt')],
}


def load(name):
    return TESTS[name]()


if __name__ == '__main__':
    for name in sys.argv[1:] or TESTS:
        T = load(name)
        print(f'{name:<16}{len(T):6,} lines {sum(len(t.plain.split()) for t in T):8,} words')

# سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
# Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
