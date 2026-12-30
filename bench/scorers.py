# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Seven scorers, six of them written by other people.

A score depends on how you count, so a number from one paper cannot be put beside a number from another unless both were
counted the same way. Each scorer here takes one marked line and its key and returns the same four numbers:

    words judged, words wrong, letters judged, letters wrong

reader   ours (score.py): a letter the key leaves bare is not judged, a sukun and no mark are the same, any accepted writing counts
first    the same, but only the key's first writing counts
strict   text2tashkeel (TigreGotico), benchmarks/suite.py: every letter is judged, and a sukun and no mark differ
qcri     QCRI, who made WikiNews 2014 and 2024: Evaluation/EvalDiac.java
sadeed   Misraj AI, who made SadeedDiac-25: Eval_code.ipynb
camel    CAMeL Lab, who made WikiNewsMax and Wild2MaxDiacs: evaluate.py. Words only: a word is right or it is not
catt     Abjad, who made the CATT test: compute_der.py. Spaces and the two ends of a line count as letters
fadel    Fadel and others, who made the test most papers quote: helpers/diacritization_stat.py

The last six are written out again here so that one command needs no Java, notebook or package. That nothing changed on
the way is checked too: bench/check_scorers.py runs the authors' own files, fetched from their repositories at a fixed
revision, on the same text, and fails if one count differs. The workflow "Check our claims" does this on every change.
"""
import re, unicodedata
import score as ours

F, D, K, FT, DT, KT, SH, SU, DAG = '\u064e', '\u064f', '\u0650', '\u064b', '\u064c', '\u064d', '\u0651', '\u0652', '\u0670'
MARKS = set(FT + DT + KT + F + D + K + SH + SU)


def reader(key, pred, any_writing=True):
    n = ours.real(key, pred, any_writing)
    return int(n[4] + n[7]), int(n[5] + n[7]), int(n[0]), int(n[1])   # a word whose letters the system changed is wrong


def first(key, pred, any_writing=False):
    return reader(ours.first(key), pred, False)


def reader_at(key, pred, at, plain):
    """the same count for one word of a sentence, with its neighbours in view (score.py looks at the next word's first letters)"""
    toks, out = unicodedata.normalize('NFC', key).split(), unicodedata.normalize('NFC', pred).split()
    forms, given = ours.alts(toks[at]), ours.word(plain.split()[at])
    if ours.bare(forms[0]) != ours.bare(given): return 0, 0, 0, 0     # the key itself has other letters than the text (1 item)
    p = ours.word(out[at]) if len(out) == len(toks) else []
    if ours.bare(p) != ours.bare(given): return 1, 1, 0, 0
    words = [ours.word(t) for t in toks]
    after = next((w for w in words[at + 1:] if w), None)
    pause = ours.pauses(' '.join(toks))[sum(map(bool, words[:at]))]
    r = min((ours.link(ours.inside(ours.judge(g, p), g, p), g, after, p, pause) for g in forms), key=lambda x: sum(y is True for y in x))
    judged, wrong = sum(x is not None for x in r), sum(x is True for x in r)
    return int(judged > 0), int(wrong > 0), judged, wrong


# ---------------------------------------------------------------- strict: text2tashkeel, benchmarks/suite.py at bf263a3

HAMZA = str.maketrans('\u0623\u0625\u0622\u0671\u0624\u0626', '\u0627\u0627\u0627\u0627\u0648\u064a')


def _letters(word):
    out, keep = [], False
    for c in word:
        if c in MARKS:
            if keep: out[-1][1] += c
        elif c == DAG: pass
        elif unicodedata.category(c) != 'Mn':
            keep = '\u0600' <= c <= '\u06ff' and unicodedata.category(c) == 'Lo'
            if keep: out.append([c, ''])
    return [(c, (SH if SH in m else '') + ''.join(sorted(m.replace(SH, '')))) for c, m in out]


def strict(key, pred, any_writing=True):
    forms = [[w for w in map(_letters, t.split('/') if any_writing else [t]) if w] for t in unicodedata.normalize('NFC', key).split()]
    forms = [f for f in forms if f]
    words = [w for w in map(_letters, unicodedata.normalize('NFC', pred or '').split()) if w]
    n_words, n_letters = len(forms), sum(len(f[0]) for f in forms)
    same = lambda W: [[c.translate(HAMZA) for c, _ in w] for w in W]
    if same(words) != same([f[0] for f in forms]): return n_words, n_words, n_letters, n_letters
    bad = wrong = 0
    for p, f in zip(words, forms):
        e = min(sum(a[1] != b[1] for a, b in zip(p, g)) for g in f if len(g) == len(p))
        bad += e > 0; wrong += e
    return n_words, bad, n_letters, wrong


# ---------------------------------------------------------------- qcri: Evaluation/EvalDiac.java at b677f2e

# removeDefaultDiac: marks that follow from the letters are taken off, and so is every sukun
_DEFAULT = [(F + '\u0627', '\u0627'), (K + '\u064a', '\u064a'), (D + '\u0648', '\u0648'), ('\u0627\u0644' + SU, '\u0627\u0644'), (SU, ''),
            (F + SH, SH + F), (K + SH, SH + K), (D + SH, SH + D), (FT + SH, SH + FT), (KT + SH, SH + KT), (DT + SH, SH + DT),
            ('\u0627' + F, '\u0627'), ('\u0627' + K, '\u0627'), ('\u0644' + K + '\u0627', '\u0644\u0627'), ('\u0627' + FT, FT + '\u0627')]
_CODE = {F: '1', K: '2', D: '3', SU: '4', FT: '5', KT: '6', DT: '7'}
_SHADDA = {F: 'A', K: 'B', D: 'C', FT: 'D', KT: 'E', DT: 'F', SU: 'G'}


def _undefault(s):
    for a, b in _DEFAULT: s = s.replace(a, b)
    return s


def _codes(s):
    """[(letter, code of its mark)], '0' for no mark, as getDiacCodes writes them"""
    out, i = [], 0
    while i < len(s):
        code, step = '0', 1
        if i + 1 < len(s):
            if s[i + 1] in _CODE: code, step = _CODE[s[i + 1]], 2
            elif s[i + 1] == SH:
                code, step = '9', 2
                if i + 2 < len(s) and s[i + 2] in _SHADDA: code, step = _SHADDA[s[i + 2]], 3
        out.append((s[i], code)); i += step
    return out


def _java_split(s, by):
    parts = re.split(by, s)
    while len(parts) > 1 and parts[-1] == '': parts.pop()
    return parts


def qcri(key, pred, any_writing=True):
    ref, out = _java_split(key, r'[ \t\n\x0b\f\r]+'), _java_split(pred, r'[ \t\n\x0b\f\r]+')
    if len(ref) != len(out): return 0, 0, 0, 0                       # their program reports the line and leaves it out
    n_words = bad = n_letters = right = 0
    for r, s in zip(ref, out):
        n_words += 1
        r = _undefault(r)
        writings = _java_split(r, '/') if any_writing and len(r) > 1 and len(_codes(r)) != len(_codes(s)) else [r]
        ok = False
        for w in writings:
            s = _undefault(s)
            a, b = _codes(w), _codes(s)
            n_letters += len(a)                                      # counted again for every writing that is tried
            if len(a) != len(b): break
            clean, j = True, 0
            while j < len(a):
                x, y = a[j][1], b[j][1]
                if x == '0' or x == '9' and y in 'ABCDEFG': x = y     # bare in the key: not judged
                if x == '5' and y == '0' and j + 1 < len(a) and a[j + 1][1] == '0' and b[j + 1][1] == '5': right += 1; j += 1; x = y
                if x == y: right += 1
                else: clean = False
                j += 1
            if clean: ok = True; break
        bad += not ok
    return n_words, bad, n_letters, n_letters - right


# ---------------------------------------------------------------- sadeed: Eval_code.ipynb at b00fe29, gt_missing_diacritic_is_error=False

_STANDARD = '\u0621\u0622\u0623\u0624\u0625\u0626\u0627\u0628\u0629\u062a\u062b\u062c\u062d\u062e\u062f\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063a\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u0649\u064a'
_ONE = set(FT + DT + KT + F + D + K + SU)                             # what pyarabic's is_haraka accepts
_MADD = set('\u0627\u0622\u0671\u0649\u0670\u0648\u06e5\u064a\u06e6')                 # MODOUD_LETTERS
_WAW, _FEH, _BEH, _KAF, _ALEF, _LAM, _YEH, _HAMZA = '\u0648', '\u0641', '\u0628', '\u0643', '\u0627', '\u0644', '\u064a', '\u0623'


def _split_marks(word):
    """the letters of one word and one mark for each (extract_harakat): what is not a mark counts as a letter"""
    letters, marks = [], []
    for c in word:
        if c in _ONE or c == SH:
            if letters:
                if marks[-1] == '': marks[-1] = c
                elif marks[-1] == SH and c != SH: marks[-1] = SH + c
        else: letters.append(c); marks.append('')
    return letters, marks


def _article(letters, marks, prefixes, first, first_marks):
    """where a fully marked article begins (has_al_alta3reef, has_ll_alta3reef with must_have_voweles=True), or None"""
    k = 0
    while k < len(letters) and (letters[k], marks[k]) in prefixes: k += 1
    if len(letters) - k < 4 or letters[k] != first or letters[k + 1] != _LAM or marks[k] not in first_marks: return None
    lam, after = marks[k + 1], marks[k + 2]
    if lam == '' and SH in after or lam == SU and SH not in after or lam == K and letters[k + 2] == _ALEF: return k
    return None


_PRE_L = {(_WAW, F), (_FEH, F), (_HAMZA, F)}
_PRE_AL = _PRE_L | {(_BEH, K), (_KAF, F)}


def _fully_marked(word):
    letters, marks = _split_marks(word)
    if len(letters) > 3:
        k = _article(letters, marks, _PRE_AL, _ALEF, ('',))
        if k is None: k = _article(letters, marks, _PRE_L, _LAM, (K, F))
        if k is not None: del letters[k:k + 2], marks[k:k + 2]
    if letters and letters[0] in (_WAW, _YEH) and marks[0] == '': return False
    return all(c in _MADD or m not in ('', SH) for c, m in zip(letters, marks))


_ARABIC = re.compile('([\u0600-\u0605\u060b\u060e-\u061a\u0620-\u0655\u0657\u0658\u066e-\u06d3\u06d5-\u06ef\u06fa-\u06ff'
                     '\u08d4-\u08e2\u08f0-\u08f3\ufd3e\ufd3f\ufdf0-\ufdf8\ufdfa-\ufdfd]+)')


def sadeed(key, pred, any_writing=False):
    split = lambda s: [w for w in _ARABIC.split(s.strip()) if w]
    out, ref = split(pred), split(key)
    if len(out) != len(ref): return 0, 0, 0, 0                       # their notebook warns and leaves the sentence out
    n_words = bad = n_letters = wrong = 0
    for v, g in zip(out, ref):
        v, g = v.strip(), g.strip()
        if not any(c in _STANDARD for c in v): continue
        (vl, vm), (gl, gm) = _split_marks(v), _split_marks(g)
        if vl != gl: return 0, 0, 0, 0                                # other letters: the sentence is left out as well
        n_words += 1; n_letters += len(gl)
        full, e = _fully_marked(g), 0
        for a, b in zip(vm, gm):
            if a == b: continue
            if b == '' and not full: n_letters -= 1                   # bare in the key: not judged
            else: e += 1
        wrong += e
        bad += e > 0 and (full or not (gm[-1] == '' and vm[-1] != ''))  # their count skips the word when only the key's last letter is bare
    return n_words, bad, n_letters, wrong


# ---------------------------------------------------------------- camel: code/exploiting_wilddiacs/evaluate.py at 0d2f3fc

_SAME = str.maketrans({'\u0625': '\u0627', '\u0623': '\u0627', '\u0622': '\u0627', '\u0671': '\u0627', '\u0649': '\u064a', '\u0629': '\u0647', '\u0640': ''})
_TANWIN = re.compile('(\u0651?)\u064b(\u0651?)(\u0627|\u0649)')


def _plain_order(word):
    word = _TANWIN.sub('\\1\\2\\3\u064b', unicodedata.normalize('NFKC', word.strip().translate(_SAME)))
    return unicodedata.normalize('NFKC', word)


def camel(key, pred, any_writing=True):
    """every token counts, punctuation too, as in their totals"""
    ref, out = key.split(), pred.split()
    if len(ref) != len(out): return len(ref), len(ref), 0, 0
    bad = 0
    for g, p in zip(ref, out):
        forms = g.split('/') if any_writing and len(g) > 1 else [g]
        bad += _plain_order(p) not in [_plain_order(f) for f in forms if f] and _plain_order(p) != _plain_order(g)
    return len(ref), bad, 0, 0


# ---------------------------------------------------------------- catt: compute_der.py, tashkeel_tokenizer.py, xer.py at 8d53304

_NOT_ARABIC = re.compile('[^\u0621-\u063a\u0640-\u0652\u0670\u0671\ufefb\ufef7\ufef5\ufef9 ]')
_VOWELS = FT + DT + KT + F + D + K


def edits(a, b):
    """the edit distance of two sequences (Myers 1999, in the form of Hyyro 2003)"""
    if not a: return len(b)
    full, top, where = (1 << len(a)) - 1, 1 << len(a) - 1, {}
    for i, x in enumerate(a): where[x] = where.get(x, 0) | 1 << i
    up, down, n = full, 0, len(a)
    for y in b:
        eq = where.get(y, 0)
        v = eq | down
        h = ((eq & up) + up ^ up) | eq
        plus, minus = down | ~(h | up) & full, up & h
        n += bool(plus & top) - bool(minus & top)
        plus, minus = (plus << 1 | 1) & full, minus << 1 & full
        up, down = minus | ~(v | plus) & full, plus & v
    return n


def _catt_pairs(line):
    line = ' '.join(_NOT_ARABIC.sub(' ', line.replace('\u0640', '').replace('\u0671', '\u0627')).split()).replace(DAG, '')
    for v in _VOWELS: line = line.replace(v + SH, SH + v)
    for m in FT + DT + KT + F + D + K + SH + SU: line = line.replace(m + m, m)
    out, i = [], 0
    for i, c in enumerate(line):
        if c in MARKS: continue
        m = line[i + 1:i + 3]
        out.append((c, '' if not m or m[0] not in MARKS else m if m[0] == SH and len(m) > 1 and m[1] in _VOWELS else m[0]))
    return out


def catt(key, pred, any_writing=False):
    a, b = _catt_pairs(key), _catt_pairs(pred)
    marks = [['<'] + [m for _, m in x] + ['>'] for x in (a, b)]
    words = [f"<{''.join(c + m for c, m in x)}>".split() for x in (a, b)]     # the two ends hang on the first and the last word
    return len(words[0]), edits(*words), len(marks[0]), edits(*marks)


# ---------------------------------------------------------------- fadel: helpers/diacritization_stat.py at e083579

_CLASSES = [F, FT, D, DT, K, KT, SU, SH, SH + F, SH + FT, SH + D, SH + DT, SH + K, SH + KT]


def _fadel_words(line):
    line = ' '.join(''.join(c if c in _STANDARD or c in MARKS else ' ' for c in line).split())
    for _ in range(2): line = ''.join(c for i, c in enumerate(line) if c not in MARKS or i > 0 and line[i - 1] != ' ')
    return line.split()


def _fadel_classes(word):
    out = []
    for i, c in enumerate(word):
        if c not in _STANDARD: continue
        m = ''.join(x for x in word[i + 1:i + 3] if x in MARKS) if word[i + 1:i + 2] and word[i + 1] in MARKS else ''
        out.append('' if not m else m if m in _CLASSES else m[::-1] if m[::-1] in _CLASSES else m[0])
    return out


def fadel(key, pred, any_writing=False):
    """with word endings, letters without a mark included: the pair of numbers that papers give"""
    a, b = [_fadel_classes(w) for w in _fadel_words(key)], [_fadel_classes(w) for w in _fadel_words(pred)]
    if [len(w) for w in a] != [len(w) for w in b]:                    # their program stops here; the line is counted as wrong
        return len(a), len(a), sum(map(len, a)), sum(map(len, a))
    return len(a), sum(x != y for x, y in zip(a, b)), sum(map(len, a)), sum(m != n for x, y in zip(a, b) for m, n in zip(x, y))


SCORERS = {'reader': reader, 'first': first, 'strict': strict, 'qcri': qcri, 'sadeed': sadeed, 'camel': camel, 'catt': catt, 'fadel': fadel}

# سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
# Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
