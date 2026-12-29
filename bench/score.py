"""Scores a system's marked text against an answer key, the way every number in RESULTS.md was counted.

    python bench/score.py KEY PRED [--any]

KEY   the answer key, one sentence a line.
      --any (or a key whose name ends in -any.txt): the key lists every accepted writing of a word as form1/form2,
      and each word is judged against the writing the system's word is closest to.
PRED  the system's output for the same lines, in the same order. Give the system the key's first writings with every
      mark taken off (engine/mark.mjs takes the marks off by itself).

Counted as a reader would (the "real" count): a letter the key leaves bare is not judged; a silent letter left bare is
right, and so is a bare letter before the long vowel that already spells its sound. A word is wrong if any of its judged
letters is wrong, the ending included. Where the answer keys of the public tests disagree with each other, both writings
count for every system: the sukun of a word read alone or the connecting vowel before a joining alef
(قَرَّرَتْ / قَرَّرَتِ الشَّرِكَةُ), and the helping kasra of the article on the lam or on the alef (الِاسْتِقْلَالُ / الْاِسْتِقْلَالُ).

Prints the share of judged letters that are wrong (with a 95% range from 400 resamples of the lines), the same without
the last letter of each word, the share of words wrong, and the share of words wrong when endings are not counted.

The functions below are the lab's scorer (exam.py) unchanged; only the command line differs. The strict count in
RESULTS.md, every letter judged, comes from text2tashkeel's own scorer (benchmarks/suite.py) and is not repeated here.
Needs numpy.
"""
import sys, unicodedata, difflib, argparse
import numpy as np

SUK, SHA, DAG = '\u0652', '\u0651', '\u0670'
FAT, DAM, KAS, FTN = '\u064e', '\u064f', '\u0650', '\u064b'
MARKS = set('\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652')
FOLD = {'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا', 'ؤ': 'و', 'ئ': 'ي'}
LONG = {'ا': FAT, 'ى': FAT, 'و': DAM, 'ي': KAS}


def strip(s):
    return ''.join(c for c in unicodedata.normalize('NFC', s) if unicodedata.category(c) != 'Mn')


def is_letter(c):
    return '\u0600' <= c <= '\u06ff' and unicodedata.category(c) == 'Lo'


def word(w):
    """[(letter, marks)] of one word; a fathatan on a final alef moves to the letter before it."""
    out, keep = [], False
    for c in w:
        if c in MARKS:
            if keep: out[-1][1].add(c)
        elif unicodedata.category(c) != 'Mn':
            keep = is_letter(c)
            if keep: out.append([c, set()])
    if len(out) > 1 and out[-1][0] in 'اى' and FTN in out[-1][1]:
        out[-1][1].discard(FTN); out[-2][1].discard(FAT); out[-2][1].add(FTN)
    return out


def words(t):
    return [w for w in map(word, unicodedata.normalize('NFC', t).split()) if w]


def bare(w):
    return ''.join(FOLD.get(c, c) for c, _ in w)


def judge(g, p):
    """per letter: None (not judged), False (right), True (wrong)"""
    r = []
    for k, ((c, gm), (_, pm)) in enumerate(zip(g, p)):
        if not gm: r.append(None); continue
        a, b = gm - {SUK}, pm - {SUK}
        if a == b: r.append(False); continue
        if not b and len(a) == 1:
            nx = g[k + 1] if k + 1 < len(g) else None
            if nx and not (nx[1] - {SUK}) and LONG.get(nx[0]) in a: r.append(False); continue
            if c == 'ا': r.append(False); continue                       # the helping vowel of a plain alef, most writers leave it out
        r.append(True)
    return r


VOW = {FAT, DAM, KAS, FTN, '\u064c', '\u064d'}
PART = {'من', 'ومن', 'فمن', 'عن', 'وعن', 'لكن', 'ولكن', 'او', 'قد', 'وقد', 'فقد', 'لقد', 'ولقد', 'هل', 'بل', 'ان', 'لم', 'ولم', 'فلم', 'يكن', 'تكن', 'نكن', 'اكن', 'كم', 'منذ'}


def pauses(t):
    """for every word with letters: does punctuation follow it?"""
    out = []
    for tok in unicodedata.normalize('NFC', t).split():
        core = [c for c in tok if unicodedata.category(c) != 'Mn']
        if any(is_letter(c) for c in core): out.append(not is_letter(core[-1]))
        elif out: out[-1] = True
    return out


def wasl_after_article(g, k):
    """the letters from k on begin with a joining alef: masdars of forms VII, VIII, X and their adjectives, and a few nouns.
    Hamza-less writing (اصدقاء for أصدقاء, اتباع for أتباع) is kept out by the letters and the marks."""
    L = [c for c, _ in g[k:]]; M = [m for _, m in g[k:]]; w = ''.join(L)
    if len(w) < 3 or w[0] != 'ا' or M[0] - {KAS}: return False
    if any(w.startswith(x) for x in ('اسم', 'ابن', 'اثن', 'امرأ', 'امرئ', 'امرؤ')): return True
    if SUK not in M[1] and SHA not in M[1]: return False
    if len(w) >= 6 and w.startswith('است'): return True
    if len(w) >= 6 and w[4] == 'ا' and SUK in M[1] and (w[2] == 'ت' or w[2] == 'ط' and w[1] in 'صضظ' or w[2] == 'د' and w[1] == 'ز'): return True   # افتعال
    if len(w) >= 6 and w[1] == 'ن' and w[4] == 'ا' and SUK in M[1]: return True                                                                   # انفعال
    return len(w) >= 5 and w[3] == 'ا' and SHA in M[1] and w[1] in 'تطد'                                                                           # اتّفاق، اطّلاع، ادّعاء


def article_lam(g):
    """where the article's lam stands when the article comes before a joining alef (الِاسْتِقْلَالُ، لِلِاسْتِبْدَالِ), else None"""
    L = [c for c, _ in g]
    for pre in ('', 'و', 'ف', 'ب', 'ك', 'وب', 'فب', 'وك'):
        k = len(pre)
        if ''.join(L[:k]) == pre and L[k:k + 2] == ['ا', 'ل']: lam = k + 1; break
    else:
        for pre in ('ل', 'ول', 'فل'):
            k = len(pre)
            if ''.join(L[:k]) == pre and L[k:k + 1] == ['ل']: lam = k; break
        else: return None
    return lam if wasl_after_article(g, lam + 1) else None


def inside(r, g, p):
    """the article before a joining alef: the helping kasra on the lam (الِاسْتِقْلَالُ, eight answer keys of nine) or on the alef
    (الْاِسْتِقْلَالُ, CATT's key) is one reading written two ways. A silent lam with a bare alef (الْاسْتِقْلَالُ) stays wrong:
    the keys agree on that one."""
    k = article_lam(g)
    if k is None or k + 1 >= min(len(r), len(p)): return r
    def form(w):
        lm, am = w[k][1] - {SUK}, w[k + 1][1]
        return 'lam' if lm == {KAS} and not am else 'alef' if not lm and am == {KAS} else None
    a, b = form(g), form(p)
    if a and b and a != b: r = list(r); r[k] = None if r[k] is None else False; r[k + 1] = None if r[k + 1] is None else False
    elif a == 'alef' and not (p[k][1] - {SUK}) and not p[k + 1][1]: r = list(r); r[k] = True      # no helping vowel anywhere
    return r


def link(r, g, gn, p, pause):
    """A word that ends silent before a joining alef: the sukun of the word read alone and the vowel of the connected
    reading (قَرَّرَتْ / قَرَّرَتِ الشَّرِكَةُ، مِنْ / مِنَ الْ) are both right. Answer keys differ here, so every model gets both."""
    if not r or r[-1] is not True or pause or gn is None or len(gn) < 3 or gn[0][0] not in 'اٱ': return r
    if gn[1][1] & VOW and not (gn[1][0] == 'ل' and gn[1][1] - {SUK} == {KAS} and wasl_after_article(gn, 2)): return r
    gm = g[-1][1] - {SUK}; w = bare(g)
    v = FAT if w in ('من', 'ومن', 'فمن') and gn[1][0] == 'ل' else DAM if g[-1][0] == 'م' and len(g) > 1 and g[-2][0] in 'هكت' and g[-2][1] & {DAM, KAS} else KAS
    if gm and gm != {v}: return r
    if gm and not (w in PART or v == DAM or g[-1][0] == 'ت' and len(g) > 2 and FAT in g[-2][1] and g[-2][0] != 'ا'): return r
    pm = p[-1][1] - {SUK}
    return r[:-1] + [False] if not pm or pm == {v} else r


def alts(t):
    """the accepted writings of one word of a multi-reference key (form1/form2, the first is the main one); a part with other
    letters is not an alternative, and two words joined by a slash with no writing in common (شُبَاط/فِبْرَايِر) are one word,
    as the plain key reads them"""
    P = t.split('/'); W = [word(p) for p in P]; w0 = W[0]
    if not w0: return []
    if len(P) > 1 and all(W) and '\u0640' not in t and all(w == w0 for w in W[1:]): return [word(t)]   # «هم/هم»: the writer's own slash between two words; a prefix with a tatweel (لِـ/لِ, اَلْـ/اَلْ) stays two writings
    A = [w0] + [w for w in W[1:] if w and bare(w) == bare(w0)]
    return [word(t)] if len(A) == 1 and len(P) > 1 and all(W) else A


def first(t):
    """a multi-reference line with only the main writing of every word; a token with one writing or none stays as the writer
    typed it, slash and all (يناير/, 24/7, شُبَاط/فِبْرَايِر)"""
    def one(x):
        P = x.split('/')
        return x if len(P) == 1 or len(alts(x)) <= 1 else P[0]
    return ' '.join(one(x) for x in unicodedata.normalize('NFC', t).split())


def real(gold, pred, many=False):
    """counts for one sentence: judged letters, wrong, judged without the last letter, wrong there, words, wrong words, wrong words without endings, words whose letters changed
    many: the key lists accepted writings (form1/form2) and every word is judged against the one the model is closest to"""
    A = [a for a in map(alts, unicodedata.normalize('NFC', gold).split()) if a] if many else None
    G, P = [a[0] for a in A] if many else words(gold), words(pred); n = np.zeros(8, dtype=np.int64)
    if many: gold = first(gold)
    a, b = [bare(w) for w in G], [bare(w) for w in P]
    pair = list(zip(range(len(G)), range(len(P)))) if a == b else [(m.a + k, m.b + k) for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() for k in range(m.size)]
    n[7] = len(G) - len(pair)
    Z = pauses(gold)
    for i, j in pair:
        R = [link(inside(judge(g, P[j]), g, P[j]), g, G[i + 1] if i + 1 < len(G) else None, P[j], Z[i] if i < len(Z) else True) for g in (A[i] if many else G[i:i + 1])]
        r = min(R, key=lambda x: sum(y is True for y in x)); body = r[:-1]                          # ties: the main writing
        if all(x is None for x in r): continue
        n[0] += sum(x is not None for x in r); n[1] += sum(x is True for x in r)
        n[2] += sum(x is not None for x in body); n[3] += sum(x is True for x in body)
        n[4] += 1; n[5] += any(x is True for x in r); n[6] += any(x is True for x in body)
    return n


def ci(E, T, draws=400):
    r = np.random.default_rng(1).integers(0, len(E), (draws, len(E))); q = E[r].sum(1) / np.maximum(T[r].sum(1), 1); return np.percentile(q, [2.5, 97.5])


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='Score marked Arabic text against an answer key.')
    ap.add_argument('key'); ap.add_argument('pred'); ap.add_argument('--any', action='store_true', help='the key lists accepted writings as form1/form2')
    a = ap.parse_args(); many = a.any or a.key.endswith('-any.txt')
    gold = [l.strip() for l in open(a.key, encoding='utf-8')]
    pred = [l.rstrip('\r\n') for l in open(a.pred, encoding='utf-8')]
    if len(pred) != len(gold): sys.exit(f'{a.pred} has {len(pred)} lines, the key {len(gold)}')
    R = np.array([real(g, p, many) for g, p in zip(gold, pred)]); t = R.sum(0); lo, hi = ci(R[:, 1], R[:, 0])
    print(f"{'letters wrong':>14}{'  (95% range)':>16}{'no endings':>12}{'words wrong':>13}{'no endings':>12}{'words judged':>14}")
    print(f"{100*t[1]/t[0]:13.2f}%{f'({100*lo:.2f}-{100*hi:.2f})':>16}{100*t[3]/t[2]:11.2f}%{100*t[5]/t[4]:12.1f}%{100*t[6]/t[4]:11.1f}%{t[4]:14,}"
          + (f'   letters changed in {t[7]} words' if t[7] else ''))
