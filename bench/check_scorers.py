# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Do the scorers in scorers.py count like the programs they were taken from?

    python bench/check_scorers.py [TEST ...] [--marked FOLDER]

It fetches the authors' own files at a fixed revision, runs them and ours on the same lines, and ends with an error if one
count of one line differs. Every scorer is tried on every test it counts here (COUNTS in check.py), each time on four texts:

    harakat   what Harakat writes
    bare      the text without a mark
    shaken    the key with one letter in ten given another mark
    broken    the same, and in every line a word missing, a word twice or a word with another letter

Needs Java 11 and, from pip, kaldialign, pyarabic, rapidfuzz, emoji and camel-tools (--no-deps); the workflow "Check our
claims" installs them. It runs other people's programs: read them before you run it on a computer you care about. Only
numbers are printed, never a line of a test.
"""
import argparse, json, pickle, random, re, subprocess, sys, tempfile, time, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check, scorers, tests

RAW = 'https://raw.githubusercontent.com/'
SUITE = RAW + 'TigreGotico/text2tashkeel/bf263a357b4f9b9886dac57b49eb763a03d4d104/benchmarks/'
QCRI = RAW + 'qcri/advancing-arabic-diacritization/b677f2e35818fe1cc8c71c06a250416e5e4622d1/Evaluation/'
SADEED = RAW + 'misraj-ai/Sadeed/b00fe29c96fe3ce93ea38ddcb221a6ef0c63fe3b/'
CAMEL = RAW + 'CAMeL-Lab/wild_diacritics/0d2f3fc100b639e6178c00dbc87ee285e9fb4716/code/exploiting_wilddiacs/'
CATT = RAW + 'abjadai/catt/8d5330499feb85f6625e6af632141ed2ed6065fd/'
FADEL = RAW + 'AliOsm/arabic-text-diacritization/e083579c03e489936200b69d792fd426bb576743/helpers/'
tests.FILES.update({   # name: (address, SHA-256)
    'suite.py': (SUITE + 'suite.py', '907e45de5dc4a735de3d23b1fb9af5e6e8bef3b91c49220d1f44f334e0111693'),
    'EvalDiac.java': (QCRI + 'EvalDiac.java', '6d21a00b6c381cfc29cd1e27c5301ccbcb06ea348e5b43361a3007cd2edb7372'),
    'Eval_code.ipynb': (SADEED + 'Eval_code.ipynb', '81bef4eb86c079e27ebc6506a2084b3121ee89b4fd7e09144da680990c3da880'),
    'evaluate.py': (CAMEL + 'evaluate.py', '138410863ccee81602873ed26ece9f823a216c25ce44f3dce77d542bba866217'),
    'wilddiac_utils.py': (CAMEL + 'wilddiac_utils.py', '29a8584ccae44e77b14dc68fb9c0a0ead8f348650458ba8908d6a87a176de05c'),
    'tashkeel_tokenizer.py': (CATT + 'tashkeel_tokenizer.py', '96d1480284f9f3f8837617c5876eed3f34ef1b7e228bb449ed6a7cb4db0e36b2'),
    'xer.py': (CATT + 'xer.py', '051318441c5e940b1af882a848f41d8c310942f3e263e91adef010de41de302c'),
    'bw2ar.py': (CATT + 'bw2ar.py', 'c8883f8d8fdc942e9138cba8c891cb0a26b6bafdd31729f4a43461c2fede5c04'),
    'utils.py': (CATT + 'utils.py', 'b3c02fdc7ba2853c4e75a6a405530765930fd6c90481197fbf49543d110751d3'),
    'diacritization_stat.py': (FADEL + 'diacritization_stat.py', '535b729c349965bfcb6863fc65c06a5465d3b900128ce19ce135998620e32fc8'),
    'ARABIC_LETTERS_LIST.pickle': (FADEL + 'constants/ARABIC_LETTERS_LIST.pickle', 'b7c174a669d31737b6cb0daf6c91bfaa0f10c6d539bd2b661fa5fce378385ec1'),
    'CLASSES_LIST.pickle': (FADEL + 'constants/CLASSES_LIST.pickle', '705141028944876bb7eca7bc8e7da48052e194d40d0404159976a275927e5271'),
})


def module(file, code=None):
    """one of the authors' files as a Python module, unchanged"""
    m = sys.modules[Path(file).stem] = types.ModuleType(Path(file).stem)
    exec(compile(code or tests.fetch(file), file, 'exec', dont_inherit=True), m.__dict__)
    return m


def unused(name, **what):
    """an empty stand-in for a large package that a file imports and the count never calls"""
    sys.modules[name] = types.ModuleType(name); sys.modules[name].__dict__.update(what)


def strict():
    suite = module('suite.py')
    def count(pairs):
        for key, line in pairs:
            n = suite.score(line, key, any_reference=True)
            yield n['words'], n['word_err'], n['letters'], n['err']
    return count


# calls QCRI's program once for every line and passes on the last line it prints
EACH = '''import java.io.*; import java.nio.file.*; import java.util.*;
public class Each {
    public static void main(String[] a) throws Exception {
        PrintStream out = System.out;
        List<String> ref = Files.readAllLines(Paths.get(a[0])), sys = Files.readAllLines(Paths.get(a[1]));
        Path r = Files.createTempFile("ref", ""), s = Files.createTempFile("sys", "");
        for (int i = 0; i < ref.size(); i++) {
            Files.write(r, List.of(ref.get(i))); Files.write(s, List.of(sys.get(i)));
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            System.setOut(new PrintStream(b, true, "UTF-8"));
            evaldiac.EvalDiac.calcDiacAccuracy(r.toString(), s.toString(), false, false);
            String[] l = b.toString("UTF-8").split("\\n");
            out.println(l[l.length - 1]);
        }
    }
}
'''


def qcri():
    d = Path(tempfile.mkdtemp())
    (d / 'EvalDiac.java').write_bytes(tests.fetch('EvalDiac.java')); (d / 'Each.java').write_text(EACH, 'utf-8')
    subprocess.run(['javac', '-encoding', 'UTF-8', '-d', d, d / 'EvalDiac.java', d / 'Each.java'], check=True)
    def count(pairs):
        for i, name in enumerate(('ref', 'sys')): (d / name).write_text('\n'.join(p[i] for p in pairs) + '\n', 'utf-8')
        out = subprocess.run(['java', '-Dfile.encoding=UTF-8', '-cp', d, 'Each', d / 'ref', d / 'sys'], check=True, capture_output=True, encoding='utf-8').stdout
        for words, right, letters, right_letters in re.findall(r'\twords:(\d+)\tcorrectWords:(\d+)\tletters:(\d+)\tcorrectLetters:(\d+)\t', out):
            yield int(words), int(words) - int(right), int(letters), int(letters) - int(right_letters)
    return count


def sadeed():
    for name, what in (('pandas', {}), ('tqdm', {'tqdm': None}), ('prettytable', {'PrettyTable': None})): unused(name, **what)
    cells = json.loads(tests.fetch('Eval_code.ipynb'))['cells']
    theirs = module('Eval_code.ipynb', ''.join(next(c['source'] for c in cells if 'class ArabicDiacritizationEvaluator' in ''.join(c['source'])))).ArabicDiacritizationEvaluator
    def count(pairs):
        for key, line in pairs:
            try: words, letters, _, wrong, _, wrong_letters, _ = theirs.caculate_error_on_single_sentence(line, key, gt_missing_diacritic_is_error=False)
            except RuntimeError: yield 0, 0, 0, 0; continue            # their notebook leaves such a sentence out
            yield words, wrong, letters, wrong_letters
    return count


def camel():
    unused('camel_tools.disambig'); unused('camel_tools.disambig.common', ScoredAnalysis=object)
    module('wilddiac_utils.py'); theirs = module('evaluate.py')
    settings = theirs.ProcessedArgs([], Path(), [], norm_consonants=True, norm_diac=True, use_gold_alt=True)
    def count(pairs):
        for key, line in pairs:
            golds, out = [g.split('/') if len(scorers.ours.alts(g)) > 1 else [g] for g in key.split()], line.split()
            if len(out) != len(golds): out = [''] * len(golds)
            n = theirs.calculate_stats([{'is_oov': 'false', 'gold_diac': g[0], 'gold_diac_alt': (g + [''])[1], 'ctpp_diac_fullctx': o} for g, o in zip(golds, out)], settings)
            yield n.num_words, n.num_words - n.ctpp_fullctx, 0, 0
    return count


def catt():
    unused('torch')
    for file in ('utils.py', 'bw2ar.py', 'xer.py'): module(file)
    theirs = module('tashkeel_tokenizer.py').TashkeelTokenizer()
    def count(pairs):                                                  # the loop of their compute_der.py
        for key, line in pairs:
            key, line = theirs.clean_text(key.strip()), theirs.clean_text(line.strip())
            words, letters = theirs.compute_wer(key, line, case_ending=True), theirs.compute_der(key, line, case_ending=True)
            yield words['ref_length'], words['distance'], letters['ref_length'], letters['distance']
    return count


def fadel():
    theirs, constants = module('diacritization_stat.py'), [pickle.loads(tests.fetch(f)) for f in ('ARABIC_LETTERS_LIST.pickle', 'CLASSES_LIST.pickle')]
    a, b = (Path(tempfile.mkdtemp()) / x for x in 'ab')
    def count(pairs):                                                  # it gives no counts, only two rates with two decimals
        for key, line in pairs:
            a.write_text(key + '\n', 'utf-8'); b.write_text(line + '\n', 'utf-8')
            try: yield theirs.calculate_wer(a, b, *constants, 'Fadel'), theirs.calculate_der(a, b, *constants, 'Fadel')
            except AssertionError: yield 100, 100                      # their program stops at a line with other letters; we count it as wrong
    return count


def texts(name, items, marked):
    """{what it is: a line for every item}"""
    chance = random.Random(name)
    def shaken(line):
        return ''.join(c + (chance.choice([''] + scorers._CLASSES) if '\u0621' <= c <= '\u064a' and chance.random() < 0.1 else marks)
                       for c, marks in re.findall('([^\u064b-\u0652\u0670])([\u064b-\u0652\u0670]*)', line))
    def broken(i, line):
        words = line.split(); k = chance.randrange(len(words))
        words[k:k + 1] = [[], [words[k]] * 2, [words[k] + 'ا']][i % 3] if len(words) > 1 else [words[k] + 'ا']
        return ' '.join(words)
    keys = [shaken(tests.first(t.key)) for t in items]
    return {'harakat': marked, 'bare': [t.plain for t in items], 'shaken': keys, 'broken': [broken(i, l) for i, l in enumerate(keys)]}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('test', nargs='*', help='names from bench/tests.py')
    ap.add_argument('--marked', metavar='FOLDER', help='text marked earlier by check.py --keep, instead of marking it now')
    a = ap.parse_args()
    programs, ready, bad = {f.__name__: f for f in (strict, qcri, sadeed, camel, catt, fadel)}, {}, 0
    for name in a.test or check.COUNTS:
        which = [s for s in check.COUNTS[name] if s in programs]
        if not which: print(f'{name}: only our own scorer counts it'); continue
        items = tests.load(name)
        marked = (Path(a.marked) / f'{name}.txt').read_text('utf-8').split('\n')[:-1] if a.marked else check.mark([t.plain for t in items])
        for what, lines in texts(name, items, marked).items():
            for s in which:
                if s not in ready: ready[s] = programs[s]()
                t0, pairs = time.time(), list(check.given(s, items, lines))
                mine = [scorers.SCORERS[s](key, line, s not in check.ONE_WRITING) for key, line in pairs]
                theirs = [tuple(x) for x in ready[s](pairs)]
                view = (lambda n: (round(n[1] / max(1, n[0]) * 100, 2), round(n[3] / max(1, n[2]) * 100, 2))) if s == 'fadel' else tuple
                differ = [i for i, (x, y) in enumerate(zip(mine, theirs, strict=True)) if view(x) != y]
                n = check.totals(mine)
                print(f'{name:<20}{s:<8}{what:<9}{len(pairs):>6,} lines {n[1]:>8,} of {n[0]:>7,} words wrong   '
                      + (f'DIFFERENT on {len(differ)} lines; line {differ[0] + 1}: ours {view(mine[differ[0]])}, theirs {theirs[differ[0]]}' if differ else 'the same on every line')
                      + f'   {time.time() - t0:.0f} s', flush=True)
                bad += len(differ)
    print('\n' + ('FAILED' if bad else 'Our scorers count every line as their authors\' programs do.'))
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()

# سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
# Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
