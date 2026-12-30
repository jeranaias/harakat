# بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ
# In the name of Allah, the Most Gracious, the Most Merciful.
#
# الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ
# Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.

"""Run the other systems on the same tests and count them with the same scorers.

    python bench/rivals.py list                                          the systems, who made them, where they are
    python bench/rivals.py install NAME                                  what NAME needs, with pip or npm
    python bench/rivals.py run NAME --out FOLDER [--shard 1/4]           marks and counts; only numbers are written
    python bench/rivals.py merge [NAME] --out FOLDER [--run ADDRESS]     joins the shards into bench/scores/NAME.json (or --to)
    python bench/rivals.py stored                                        counts the outputs that the CATT authors published
    python bench/rivals.py plan [--new] [NAME]                           the jobs of the workflow; --new: systems without a file in bench/scores/

Every system is loaded the way its authors publish it, at a fixed revision and with their default settings, and without
our rules. The text it gets has no marks. Some systems drop digits or punctuation, restore a hamza or join two words. So
that none of them loses a word to that, the marks of the output are put back on the letters of the original text, word by
word (put_back). A word whose letters are not in the output stays bare, which counts as wrong. A line that is too long for
a system is given to it in halves.

The workflow "Run the other systems" does all of this on GitHub's machines; anyone can fork the repository and press the
button. These programs and models are other people's code: read them before you run them on a computer you care about.

To add a system, write it into SYSTEMS and loader() and open a pull request: the workflow runs every system that has no
file in bench/scores/ yet and shows its numbers.
"""
import argparse, contextlib, ctypes, difflib, hashlib, importlib.util, io, json, os, re, subprocess, sys, tarfile, time, unicodedata, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tests

HF, GH = 'https://huggingface.co/', 'https://github.com/'
ONNX = ['onnxruntime==1.23.2', 'numpy==2.3.5', 'huggingface_hub==0.36.0']
T2T = [ONNX + ['text2tashkeel[hf] @ git+https://github.com/TigreGotico/text2tashkeel@bf263a357b4f9b9886dac57b49eb763a03d4d104']]
TORCH = [['--index-url', 'https://download.pytorch.org/whl/cpu', 'torch==2.9.1'], ONNX + ['safetensors==0.7.0']]
CATT = [ONNX + ['tqdm'], ['--no-deps', 'catt-tashkeel==1.0.2']]        # without the GPU runtime it asks for
T2T_AT, FASIH, ABDELSATTAR_AT = GH + 'TigreGotico/text2tashkeel', GH + 'riadassoum/Fasih', GH + 'Muhammad-Abdelsattar/Arabic-Diacritizer'
ABDELSATTAR = [ONNX] + [['--no-deps', f'git+{ABDELSATTAR_AT}@300f547c1c5ea35f992bcd2948fef27d7e9e5e47#subdirectory={d}'] for d in ('common', 'inference')]

SYSTEMS = {   # name: (made by, licence of the model, where it is, what pip or npm installs, over how many machines the tests are split)
    'rawi-ensemble': ('TigreGotico', 'Apache-2.0', T2T_AT, T2T, 1),
    'rawi-v2': ('TigreGotico', 'Apache-2.0', T2T_AT, T2T, 1),
    'rawi-v2-int8': ('TigreGotico', 'Apache-2.0', T2T_AT, T2T, 1),
    'rawi-v3-int8': ('TigreGotico', 'Apache-2.0', T2T_AT, T2T, 1),
    'rawi-fasih': ('Riad Assoum', 'GPL-3.0', FASIH, T2T, 1),
    'rawi-fasih-int8': ('Riad Assoum', 'GPL-3.0', FASIH, T2T, 1),
    'barq': ('PlanetBlindTech', 'GPL-3.0', GH + 'PlanetBlindTech/barq', [ONNX + ['barq==2026.12.30']], 1),
    'libtashkeel': ('Musharraf Omer', 'MIT', GH + 'mush42/libtashkeel', T2T, 1),
    'shakkala-int8': ('Ahmad Barqawi', 'MIT', GH + 'Barqawiz/Shakkala', T2T, 3),
    'arabic-diacritizer': ('Zain Mahmood', 'MIT', GH + 'Z-Mahmood/arabic-diacritizer-public-release', TORCH + [['arabic-diacritizer==1.0.0']], 3),
    'catt-eo': ('Abjad', 'Apache-2.0', GH + 'abjadai/catt', CATT, 3),
    'catt-ed': ('Abjad', 'Apache-2.0', GH + 'abjadai/catt', CATT, 10),
    'tashkeel-v3': ('Ahmed Samir', 'Apache-2.0', HF + 'gyoom-sa/Tashkeel-v3', TORCH + [['transformers==4.57.1', 'pyarabic==0.6.15']], 6),
    'hat-803m': ('Nizar', 'CC BY-NC-SA 4.0', HF + 'nizarun/HAT-Tashkeel-803M', TORCH, 14),
    'ichkil': ('Maaouia BenHamed', 'MIT', HF + 'ichkil/ichkil', [ONNX + ['ichkil==1.1.0']], 1),
    'nutq': ('Abdulrahman Al-Mutairi', 'MIT', GH + 'gomoodh-droid/nutq', [ONNX + ['num2words==0.5.14']], 1),
    'horse-tashkeel': ('2008-horse', 'non-commercial', 'https://www.npmjs.com/package/@2008-horse/horse-tashkeel', [['npm', '@2008-horse/horse-tashkeel@1.1.0', 'onnxruntime-web@1.31.1']], 1),
    'tashkeel-kitab': ('iEasyBooks', 'OFL-1.1', GH + 'ieasybooks/tashkeel-kitab', [['fonttools[woff]==4.69.1', 'uharfbuzz==0.57.0']], 1),
    'abdelsattar-bigru-small': ('Muhammad Abdelsattar', 'MIT', ABDELSATTAR_AT, ABDELSATTAR, 1),
    'abdelsattar-bilstm-medium': ('Muhammad Abdelsattar', 'MIT', ABDELSATTAR_AT, ABDELSATTAR, 1),
    'abdelsattar-bilstm-large': ('Muhammad Abdelsattar', 'MIT', ABDELSATTAR_AT, ABDELSATTAR, 1),
    'mishkala': ('flokymind', 'Apache-2.0', HF + 'flokymind/mishkala', TORCH + [['pytorch-crf==0.7.2']], 3),
    'tashkeel-nano-1p1m': ('ahmadsy', 'research only', HF + 'ahmadsy/tashkeel-nano-1p1m', TORCH, 1),
    'tashkeel-nano-1p1m-commercial': ('ahmadsy', 'Apache-2.0', HF + 'ahmadsy/tashkeel-nano-1p1m-commercial', TORCH, 1),
}
REVISIONS = {
    'gyoom-sa/Tashkeel-v3': '8dc0f668c47c23bb068688b7cfd2c80f86b3a94e',
    'UBC-NLP/MARBERTv2': 'fe88db9db8ccdb0c4e1627495f405c44a5f89066',   # only its configuration, for Tashkeel-v3
    'nizarun/HAT-Tashkeel-803M': '1ee09b33e18e80c9a7bd6f3b92afbe84e7369e6c',
    'ahmadsy/tashkeel-nano-1p1m': '41346d5d0175a245dbdecf2bc21af4a2d4b61c76',
    'ahmadsy/tashkeel-nano-1p1m-commercial': '46b5c3a91ee3f72bdd93bcd0f742f3fb9387a2fd',
    'flokymind/mishkala': '791f53811d0ffcca857bc7351e31d95110649986',
    'Muhammad7777/arabic-diacritizer-models': '8d01880f743ae5304762353487ac13cfbd31aaef',
    'riadassoum/Fasih': '05e45a56fa89',
    'ieasybooks/tashkeel-kitab': '525736ce062958b3cc3d2fdcaebd91efae2cdd0b',
    'gomoodh-droid/nutq': '3f70c8abc0350a277d8cf3632661833ad45c2257',
}

# What eleven more systems wrote on two tests, published by the authors of the CATT paper (July 2024) in their repository:
# (made by, file on CATT, its SHA-256, file on WikiNews 2014, its SHA-256)
STORED_AT = 'https://raw.githubusercontent.com/abjadai/catt/8d5330499feb85f6625e6af632141ed2ed6065fd/benchmarking/'
STORED = {
    'gpt-4-turbo': ('OpenAI', 'CATT_data_GPT4_output_fixed.txt', 'ccf20d3ad1354079037b8ac8c12e66dabb293410fcde7416b289277c8e6db46a',
        'WikiNews_data_GPT4_output.txt', '70a8e8455d9bfb7f436508901c7a9e2404249d3733833c7ecfc7afcf3557bbce'),
    'command-r-plus': ('Cohere', 'CATT_data_Command_R_Plus_fixed.txt', 'c53a3e9515645b4969dcb2960bb02f1a64639aae8c153aff0bf9519fbbd2aa94',
        'WikiNews_data_Command_R_Plus_v2.txt', 'b8f1331e2b639bbe37c6e9ab07a97989116c698f10ecafbdfb7bca1655cd0dde'),
    'sakhr': ('Sakhr', 'CATT_data_Sakhr_output.txt', '61cd02722de50bddcb9791294241a83466b1d4bea643f6fcbc3458d0a1b98d08',
        'WikiNews_data_Sakhr_output.txt', '6e3bd30c445d66b911baeb0bcdbda49b2fd920d027612b449ae27ba29eb1daba'),
    'farasa': ('QCRI', 'CATT_data_Farasa_output.txt', '5304045d2a3581dc5eac0a549326b2e4c256a170dfa55d8cced3f1ad0db4bb0d',
        'WikiNews_data_Farasa_output.txt', '934b5e3222bc0c4c0405a3602c0b8759f898aa9aa5db6ba95a1e4e9db961eef8'),
    'alkhalil': ('Alkhalil', 'CATT_data_TashkeelAlkhalil_output.txt', '33a876d3991982185f329690df5ca5e5a571060af250653c479ca28192a9ce3e',
        'WikiNews_data_TashkeelAlkhalil_output.txt', '4920e0a3f67c8c124841df8a5db18fa570bbe9b95f6cdd74a50c464073a774f7'),
    'cbhg': ('Madhfar and Qamar', 'CATT_data_CBHG_output_200K.txt', '3ca0fc3ada9b2446cda26e606d85d7cfeb5cdcb1606c86e79a1d43fedfd8bb50',
        'WikiNews_data_CBHG_200K_output.txt', '195a1a35d3be3ed483e09455e3f32015282728699d3151ccbad131b905f754b8'),
    # these two files are named d2, but they give the figures that the CATT paper prints for D3; the files named d3 are broken (99% of the words wrong)
    'deep-diacritization-d3': ('AlKhamissi and others', 'CATT_data_deep_diacritization_d2_output.txt', '814c11a2b714fca19f4d0b2c1ac82198f77e8247d8b55e0f001fff995f720b6b',
        'WikiNews_data_no_tashkeel_deep_diacritization_d2_output.txt', '82c9718f559434a23d94e51783ac3f58aa8371db71425bf67ca1ffa51337aa39'),
    'multilevel': ('Abbad and Xiong', 'CATT_data_Multilevel_diacritizer.txt', '800aa81f74b5abe118270cecb6c0a5a3b6d5a7787369ee566fa4a2b417de6569',
        'WikiNews_data_Multilevel_diacritizer.txt', '699b11377caa0cb56f2a91237bab8ccb47549ce446d4b5e0be92a425bc717af9'),
    'shakkala': ('Ahmad Barqawi', 'CATT_data_Shakkala_output.txt', 'abc9c6a57262d9f6f22ae70b90c82378f3d3e2579966c68d377d6fc878b03f31',
        'WikiNews_data_Shakkala_output.txt', 'a1fcb1ec45f8a611587e7fb66ce1ef14d7c0613168bc1d4d9d0b07892f311e3b'),
    'mishkal': ('Taha Zerrouki', 'CATT_data_Mishkal_output.txt', 'f6437c36df7a0769559979686fdaf464af9401a44e849dee2344550620e1b936',
        'WikiNews_data_Mishkal_output.txt', '842e6f4da95c68d6fb307aa22a6c3014bc95b349fed35ebf54b3c58ba93e800e'),
}
STORED_KEY = ('WikiNews_data_gt.txt', '7639173c6e92365e9b0f623e813ecd793ca0dfc9c59c8480e64b0dcff6797711')          # their copy of the key, 7 headings and 393 lines


NPM = tests.CACHE / 'npm'


def snapshot(repo):
    """one Hugging Face repository at its fixed revision; code inside it that downloads again gets the same one"""
    import huggingface_hub as hub
    if not hasattr(hub, 'plain_snapshot'):
        hub.plain_snapshot, hub.plain_file = hub.snapshot_download, hub.hf_hub_download
        hub.snapshot_download = lambda repo_id, **k: hub.plain_snapshot(repo_id, **{**k, 'revision': REVISIONS[repo_id]})
        hub.hf_hub_download = lambda repo_id, filename, **k: hub.plain_file(repo_id, filename, **{**k, 'revision': REVISIONS[repo_id]})
    return Path(hub.snapshot_download(repo))


def raw(repo, path):
    """one file of a GitHub repository at its fixed revision"""
    to = tests.CACHE / Path(path).name; to.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f'https://raw.githubusercontent.com/{repo}/{REVISIONS[repo]}/{path}', to)
    return to


def repository(repo):
    """a whole GitHub repository at its fixed revision"""
    to = tests.CACHE / REVISIONS[repo]
    with urllib.request.urlopen(f'https://codeload.github.com/{repo}/tar.gz/{REVISIONS[repo]}') as r, tarfile.open(fileobj=r, mode='r|gz') as t: t.extractall(to, filter='data')
    return next(to.iterdir())


HORSE = '''import { readFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';
import * as ort from 'onnxruntime-web';
import { create, files } from '@2008-horse/horse-tashkeel';
const horse = await create({ ort, model: await readFile(files.model), vocab: JSON.parse(await readFile(files.vocab, 'utf8')) });
for await (const line of createInterface({ input: process.stdin })) console.log(JSON.stringify(await horse.diacritize(JSON.parse(line)).catch(e => e.name === 'InputRejected' ? '' : null)));
'''


class Fasih8bit:
    """Fasih's own 8-bit file and its C program, in the place of the network that text2tashkeel runs"""
    def __init__(self, weights, source):
        lib = weights.parent.resolve() / 'librawi.so'
        subprocess.run(['cc', '-O2', '-std=c99', '-DRAWI_LIBRARY', '-shared', '-fPIC', '-o', lib, source, '-lm', '-lpthread'], check=True)
        self.lib = ctypes.CDLL(str(lib))
        if not self.lib.rawi_open(str(weights).encode()): raise OSError('the file did not load')

    def run(self, _, feed):
        import numpy as np
        ids = np.ascontiguousarray(feed['input'][0], np.int64); out, sure = np.zeros(len(ids), np.int32), np.zeros(len(ids), np.float32)
        if self.lib.rawi_run(*(ctypes.c_void_p(x.ctypes.data) if x is not None else ctypes.c_uint32(len(ids)) for x in (ids, None, out, sure)), 0): raise RuntimeError
        return [out[None]]


def sooner(ed, eo, src):
    """what CATT's encoder-decoder writes for one line. Its own program reads everything again after every mark, half an hour for
    80 sentences. Here it reads a whole line of guesses at once, first those of CATT's other model, then its own, until it would
    write exactly what it read. By then every mark is the one it chooses after the marks before it, as in its own program"""
    import numpy as np
    tok, read, sure = ed.tokenizer, ed._run_encoder(src), 1
    space, line = src[0] == tok.letters_map[' '], np.full_like(src, tok.tashkeel_map['<BOS>'])
    line[:, 1:-1] = eo._process_batch(src)
    while True:
        own = np.argmax(ed._run_decoder(line[:, :-1], read, src), axis=-1)[0]
        own[space[1:]] = tok.tashkeel_map[tok.no_tashkeel_tag]
        differs = np.flatnonzero(own[sure - 1:] != line[0, sure:])
        if not len(differs): return line
        sure += int(differs[0]); line[0, sure:] = own[sure - 1:]; sure += 1


def loader(name):
    """(function from lines to marked lines, the files that hold the model)"""
    each = lambda f: lambda lines: [f(l) for l in lines]
    opened = []                                                        # the .onnx files a package opens
    if importlib.util.find_spec('onnxruntime'):
        import onnxruntime
        class Session(onnxruntime.InferenceSession):
            """8-bit networks overflow on processors without VNNI unless this is set (the smallest Nano model got 13.7 or
            15.7% of the words of the 2026 test wrong, depending on the machine); so every system gets its better numbers"""
            def __init__(self, path, sess_options=None, *a, **k):
                sess_options = sess_options or onnxruntime.SessionOptions()
                sess_options.add_session_config_entry('session.x64quantprecision', '1')
                opened.append(Path(path)); super().__init__(path, sess_options, *a, **k)
        onnxruntime.InferenceSession = Session
    if SYSTEMS[name][3] is T2T:
        import text2tashkeel
        from text2tashkeel import _registry
        m, files = text2tashkeel.Diacritizer(name.replace('fasih-int8', 'fasih')), None
        if name == 'rawi-fasih-int8':
            files = [raw('riadassoum/Fasih', 'third_party/rawi/rawi_fasih.rawn'), raw('riadassoum/Fasih', 'third_party/rawi/vocab.json')]
            _registry.build_backend('rawi-fasih').sess = Fasih8bit(files[0], raw('riadassoum/Fasih', 'addon_src/rawi_host/rawi_native.c'))
        return each(m.diacritize), files or [Path(f.path()) for f in _registry._files(name) if f]
    if name == 'barq':
        import barq
        return barq.diacritize_lines, sorted(p for p in Path(barq.__file__).parent.rglob('*') if p.suffix in ('.tash', '.so'))
    if name in ('catt-eo', 'catt-ed'):
        import catt_tashkeel
        eo = catt_tashkeel.CATTEncoderOnly()
        if name == 'catt-eo': return (lambda lines: eo.do_tashkeel_batch(lines, verbose=False)), opened
        ed = catt_tashkeel.CATTEncoderDecoder()
        short = sorted((t.plain for t in tests.load('2026')), key=len)[:12]; slow = [ed.do_tashkeel(l) for l in short]
        ed._process_batch = lambda src: sooner(ed, eo, src)
        if [ed.do_tashkeel(l) for l in short] != slow: raise SystemExit('the quicker way does not write the same')
        print('twelve sentences come out the same as in their own program')
        return each(ed.do_tashkeel), opened[2:]
    if name == 'arabic-diacritizer':                                   # a network and a list of sentences it looks up first
        import diacritize
        m = diacritize.Diacritizer.from_pretrained()
        def f(l):
            if len(l) > 1000: raise MemoryError                        # its attention needs memory by the square of the length; so in halves
            return m.diacritize(l)
        return each(f), sorted(p for p in (Path(diacritize.__file__).parent / 'assets').iterdir() if p.stat().st_size > 1e6)
    if name == 'ichkil':
        import ichkil
        m = ichkil.Diacritizer(); m.diacritize('اختبار')
        return each(m.diacritize), opened
    if name.startswith('abdelsattar-'):
        import diacritizer
        repo = 'Muhammad7777/arabic-diacritizer-models'
        return each(diacritizer.Diacritizer(repo, *name.split('-')[1:], REVISIONS[repo]).diacritize), opened
    if name == 'nutq':
        d = repository('gomoodh-droid/nutq'); sys.path.insert(0, str(d))
        from nutq.text import Diacritizer
        files = [d / 'models/nutq_tashkeel_v4_int8.onnx', d / 'models/vocab_v4.json']
        return each(Diacritizer('nutq', model_path=str(files[0]), vocab_path=str(files[1]), use_lexicon=False).diacritize), files   # as in its author's benchmark; its list of words, on by default, costs it 0.2 points on WikiNews 2014
    if name == 'horse-tashkeel':                                       # its own JavaScript program, a line in and a line out
        d = NPM / 'node_modules/@2008-horse/horse-tashkeel/models'; (NPM / 'horse.mjs').write_text(HORSE, 'utf-8')
        p = subprocess.Popen(['node', NPM / 'horse.mjs'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8')
        def ask(line):
            p.stdin.write(json.dumps(line) + '\n'); p.stdin.flush(); out = json.loads(p.stdout.readline())
            if out is None: raise RuntimeError
            return out
        return each(ask), [d / 'model.int8.onnx', d / 'vocab.json']
    if name == 'tashkeel-kitab':                                       # a font: its rules set the marks when text is drawn, and its makers' own script reads them back
        import uharfbuzz
        from fontTools.ttLib import TTFont
        font, reader = (raw('ieasybooks/tashkeel-kitab', f) for f in ('dist/TashkeelKitab.woff2', 'scripts/eval_font.py'))
        sys.path.insert(0, str(reader.parent)); import eval_font
        f, whole = TTFont(font), io.BytesIO(); names = f.getGlyphOrder(); f.flavor = None; f.save(whole)
        f = uharfbuzz.Font(uharfbuzz.Face(uharfbuzz.Blob(whole.getvalue())))
        draw = lambda l: ''.join(p if i % 2 or not p else eval_font.shape_to_diacritized(f, names, p) for i, p in enumerate(re.split('([A-Za-z]+)', l)))   # Latin words are drawn apart, as in every program
        return each(draw), [font]
    repo = SYSTEMS[name][2].removeprefix(HF); d = snapshot(repo); sys.path.insert(0, str(d))
    if name == 'tashkeel-v3':
        import huggingface_hub, torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        tok, c = AutoTokenizer.from_pretrained(d), AutoConfig.from_pretrained(d, trust_remote_code=True)
        c.base_model_name_or_path = str(Path(huggingface_hub.hf_hub_download(c.base_model_name_or_path, 'config.json')).parent)
        m = AutoModel.from_pretrained(d, config=c, trust_remote_code=True).to(torch.float32).eval()
        return (lambda lines: m.diacritize(lines, tokenizer=tok, batch_size=8)), [d / 'model.safetensors']
    if name == 'hat-803m':
        from modeling_tashkeel import TashkeelModel
        m = TashkeelModel.from_pretrained(repo, revision=REVISIONS[repo]).float().eval()
        return (lambda lines: m.diacritize(lines, batch_size=4)), [d / 'model.safetensors']
    if name == 'mishkala':
        import model
        m = model.load_mishkala()
        return each(lambda l: model.tashkeel(l, *m)), [d / 'mishkala.pt']
    from tashkeel_nano import TashkeelNano
    m = TashkeelNano.from_pretrained(repo)
    if name.endswith('-commercial'): return each(m.diacritize), [d / 'model.safetensors']
    import onnxruntime, torch                                          # its card gives the size of the 8-bit file, so that file does the work
    net = onnxruntime.InferenceSession(str(d / 'onnx/model_int8.onnx'), providers=['CPUExecutionProvider'])
    m.model = lambda ids: {'logits': torch.from_numpy(net.run(['logits'], {'input_ids': ids.numpy()})[0])}
    return each(m.diacritize), [d / 'onnx/model_int8.onnx']


FOLD = str.maketrans('أإآٱؤئىة', 'ااااوييه')


def _runs(line):
    """the words of a line as runs of Arabic letters: [[(position, letter, marks), ...], ...]"""
    out, inside = [], False
    for i, c in enumerate(line):
        kind = unicodedata.category(c)
        if '\u0600' <= c <= '\u06ff' and kind == 'Lo':
            if not inside: out.append([])
            out[-1].append([i, c, '']); inside = True
        elif kind == 'Mn':
            if inside: out[-1][-1][2] += c
        elif c != '\u0640': inside = False                             # a tatweel does not end a word
    return out


def put_back(plain, out):
    """the marks of the output on the letters of the original text"""
    P, O = _runs(plain), _runs(unicodedata.normalize('NFC', out or ''))
    a, b = ([''.join(c for _, c, _ in w).translate(FOLD) for w in x] for x in (P, O))
    if ''.join(a) == ''.join(b): pairs = zip((l for w in P for l in w), (l for w in O for l in w))
    else: pairs = [z for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() for k in range(m.size) for z in zip(P[m.a + k], O[m.b + k])]
    marks = {p[0]: o[2] for p, o in pairs}
    return ''.join(c + marks.get(i, '') for i, c in enumerate(plain))


def alone(f, line, crashed):
    """one line that broke the system or stood beside one that did: in halves if need be, parted at the end of a sentence if there is one"""
    try: return list(f([line]))[0]
    except Exception as e:
        words = line.split(' ')
        if len(words) < 2: crashed.append(type(e).__name__); return ''
        i = min([i for i, w in enumerate(words[:-1], 1) if w[-1:] in ('.', '؟', '!')] or range(1, len(words)), key=lambda i: abs(i - len(words) / 2))
        return alone(f, ' '.join(words[:i]), crashed) + ' ' + alone(f, ' '.join(words[i:]), crashed)


def run(a):
    import check
    f, files = loader(a.name)
    k, n = map(int, a.shard.split('/'))
    folder = Path(a.out) / a.name; folder.mkdir(parents=True, exist_ok=True)
    about = [{'file': p.name, 'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
    (folder / 'files.json').write_text(json.dumps(about), 'utf-8')
    for x in about: print(f"{x['file']}: {x['bytes']:,} bytes, SHA-256 {x['sha256']}", flush=True)
    done, crashed = {}, []
    for test in a.tests or tests.TESTS:
        items = tests.load(test)[k - 1::n]
        text, t0 = tuple(t.plain for t in items), time.time()
        if text not in done:                                           # two tests with the same text are marked once
            done[text] = []
            for i in range(0, len(text), 16):
                part, got = list(text[i:i + 16]), []
                with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                    try: got = list(f(part))
                    except Exception: got = [alone(f, l, crashed) for l in part]
                done[text] += [put_back(l, o) for l, o in zip(part, got, strict=True)]
        if test == '2026': print('for example:', *done[text][:2], sep='\n')
        counts = check.count(test, items, done[text])
        (folder / f'{test}.{k}-{n}.json').write_text(json.dumps(counts), 'utf-8')
        words = sum(len(l.split()) for l in text)
        print(f'{test}: {len(text)} lines, {words:,} words, {time.time() - t0:.0f} s; ' + ', '.join(f'{s} {check.rate(check.totals(c)):.2f}' for s, c in counts.items()), flush=True)
    print(f'{len(crashed)} words broke it', *sorted(set(crashed)))


VARIES = {'shakkala-int8': 3}                                         # its 8-bit numbers depend on the machine: 1.3 to 2.6 points between two of GitHub's. The better run is published


def store(name, about, counts, a):
    """NAME.json, and how far it is from the one published in bench/scores/"""
    import check
    result = {'system': name, **about, 'tests': {}}
    print(f'{name}: {about["bytes"]:,} bytes\n\n{check.HEAD}' if about.get('bytes') else f'{name}\n\n{check.HEAD}')
    for test in counts:
        result['tests'][test] = check.record(tests.load(test), counts[test])
        for s in counts[test]: print(check.row(test, s, result['tests'][test][s]))
    published = check.SCORES / f'{name}.json'
    old = json.loads(published.read_text('utf-8')) if published.exists() else {'tests': {}}
    far = [(abs(check.rate(result['tests'][t][s]) - check.rate(old['tests'][t][s])), t, s) for t in counts if t in old['tests'] for s in counts[t] if s in old['tests'][t]]
    if far: print(f'the largest difference from the published numbers: {max(far)[0]:.2f} points ({max(far)[1]}, {max(far)[2]})')
    path = Path(a.to or check.SCORES) / published.name
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', 'utf-8', newline='\n')
    print()
    return not far or max(far)[0] <= VARIES.get(name, 0.2)             # an 8-bit network rounds differently on another processor


def merge(a):
    folder = Path(a.out) / a.name
    if not folder.is_dir(): print(f'{a.name}: there are no numbers\n'); return False
    made, licence, link, *_ = SYSTEMS[a.name]
    files = json.loads((folder / 'files.json').read_text('utf-8'))
    counts = {}
    for test in tests.TESTS:
        parts = sorted(folder.glob(f'{test}.*-*.json'), key=lambda p: int(p.name.rsplit('.', 2)[1].split('-')[0]))
        if not parts: continue
        n = int(parts[0].name.rsplit('.', 2)[1].split('-')[1])
        if len(parts) != n: print(f'{a.name}, {test}: only {len(parts)} of {n} parts are there'); return False
        lines, counts[test] = len(tests.load(test)), {}
        for k, p in enumerate(parts):
            for s, rows in json.loads(p.read_text('utf-8')).items(): counts[test].setdefault(s, [None] * lines)[k::n] = rows
    about = {'made_by': made, 'licence': licence, 'link': link, 'files': files, 'bytes': sum(x['bytes'] for x in files), 'run': a.run}
    return store(a.name, about, counts, a)


def stored(a):
    """the published outputs of STORED, counted like every other system"""
    import check
    for folder, i in (('all_models_CATT_data/', 1), ('all_models_WikiNews_data/', 3)):
        for name, row in STORED.items(): tests.FILES[row[i]] = (STORED_AT + folder + row[i], row[i + 1])
    tests.FILES[STORED_KEY[0]] = (STORED_AT + 'all_models_WikiNews_data/' + STORED_KEY[0], STORED_KEY[1])
    text = lambda name: tests.fetch(name).decode('utf-8').split('\n')
    keep = [i for i, l in enumerate(text(STORED_KEY[0])) if l.strip() and not l.startswith('#')]
    good = True
    for name in a.name or STORED:
        made, on_catt, _, on_news, _ = STORED[name]
        out, news = {'catt': text(on_catt)}, text(on_news)
        out['wikinews-2014-one'] = out['wikinews-2014'] = [news[i] for i in keep]
        counts = {}
        for test in ('wikinews-2014', 'wikinews-2014-one', 'catt'):
            items = tests.load(test)
            counts[test] = check.count(test, items, [put_back(t.plain, l) for t, l in zip(items, out[test])])
        good &= store(name, {'made_by': made, 'link': 'https://aclanthology.org/2024.arabicnlp-1.21', 'stored': True}, counts, a)
    return good


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('do', choices=['list', 'install', 'run', 'merge', 'stored', 'plan']); ap.add_argument('name', nargs='*')
    ap.add_argument('--out', default='rivals'); ap.add_argument('--shard', default='1/1'); ap.add_argument('--tests', nargs='*')
    ap.add_argument('--run', default='', help='the address of the run, kept with the numbers')
    ap.add_argument('--to', help='where the numbers go, instead of bench/scores/')
    ap.add_argument('--new', action='store_true', help='only systems without a file in bench/scores/')
    a = ap.parse_args()
    if a.do == 'list':
        for n, (made, licence, link, *_) in SYSTEMS.items(): print(f'{n:<32}{made:<24}{licence:<18}{link}')
    elif a.do == 'plan':                                               # for the workflow: one job a system and shard
        names = [n for n in a.name or SYSTEMS if not (a.new and (HERE / 'scores' / f'{n}.json').exists())]
        print('systems=' + ' '.join(names))
        print('jobs=' + json.dumps([{'name': n, 'shard': f'{k + 1}/{SYSTEMS[n][4]}', 'id': f'{n}-{k + 1}'} for n in names for k in range(SYSTEMS[n][4])]))
    elif a.do == 'stored': sys.exit(not stored(a))
    elif a.do == 'merge':
        good = True
        for a.name in a.name or SYSTEMS: good &= merge(a)
        sys.exit(not good)
    else:
        a.name = a.name[0]
        if a.do == 'run': run(a)
        else:
            for what in SYSTEMS[a.name][3]:
                if what[0] == 'npm': NPM.mkdir(parents=True, exist_ok=True); subprocess.run(['npm', 'install', '--silent', '--ignore-scripts', '--prefix', NPM, *what[1:]], check=True)
                else: subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', *what], check=True)
# سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
# Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)
