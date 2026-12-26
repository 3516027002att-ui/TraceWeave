"""Synthetic causal checks and optional old-window checks. No output files."""
from pathlib import Path
from types import SimpleNamespace
import sys
import json

HERE = Path(__file__).resolve().parent
S = HERE.parent
sys.path[:0] = [str(HERE), str(S/'hold')]
import trigger_a as tr
import numpy as np


class Chars:
    @staticmethod
    def encode(s, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(map(ord,s)), offsets=[(i,i+1) for i in range(len(s))])

    @staticmethod
    def decode(ids, skip_special_tokens):
        return ''.join(map(chr,ids))


def fixture(s):
    tk = Chars()
    tok = tk.encode(s,False)
    out = dict(ids=tok.ids, offsets=tok.offsets, best=[ord('1')]*len(s))
    spans = [[m.start(),m.end(),'num',m.start(),m.end()-1,m[0]] for m in tr.old.PAT.finditer(s)]
    nums = list(range(len(spans)))
    dots = {j:s.index('.',v[0],v[1])+1 for j,v in enumerate(spans)}
    values = {j:v[-1] for j,v in enumerate(spans)}
    starts = {j:s[v[0]:dots[j]] for j,v in enumerate(spans)}
    idx = {t-1:j for j,t in dots.items()}
    voc = {ord(str(k)):k for k in range(10)}
    z = np.zeros((len(nums),10))
    z[:,1] = 1.
    return s, out, spans, nums, idx, voc, None, None, None, z, dots, values, starts


def synthetic():
    tk = Chars()
    prefix = 'First 0.13, then 0.17, now 0.'
    data = fixture(prefix)
    rows = tr.scan(prefix, tk, data[1])
    assert rows[-1]['status'] == 'pool' and rows[-1]['native_in_pool']
    for suffix, expected in [('', 'no_digit'), ('1', 'one_digit'), ('12x','word_tail'),
                              ('12.3','dot_digit'), ('13.',None), ('225 and 0.14.',None)]:
        sample = fixture(prefix+suffix)
        trial = tr.scan(sample[0], tk, sample[1])
        assert rows == trial[:len(rows)]
        observed = tr.classify(trial, sample)
        item = observed['rows'][len(rows)-1]
        assert item['post']['invalid'] == expected
        if expected:
            assert observed['counts']['native_invalid'] == observed['counts']['pool_invalid'] == 1
            assert not item['post']['projection']
        else:
            assert item['post']['legacy'] and item['post']['same_pool_and_cut']
    s = 'v1.23, a.26, 0.25, +0.1, −0.13, -0.21, +0.38, 0.'
    v = fixture(s)
    proposals = tr.scan(s, tk, v[1])
    assert len(proposals) == 6 and proposals[0]['status'] == 'no_prior'
    assert proposals[1]['status'] == 'no_match'
    assert [s[r['a']:r['cut']] for r in proposals] == ['0.','+0.','−0.','-0.','+0.','0.']
    v[1]['ids'][-1] = 0
    assert tr.scan(s, tk, v[1])[-1]['align_reason'] == 'ids'
    v[1]['ids'][-1] = ord('.')
    v[1]['offsets'][-1] = (len(s)-1,len(s)+1)
    assert tr.scan(s, tk, v[1])[-1]['align_reason'] == 'offsets'
    print('synthetic ok')


class Window:
    def __init__(self, name, model):
        self.name, self.model = name, model

    def __truediv__(self, name):
        assert name in ('input.txt','output.json','read.json','read.npz')
        if name == 'input.txt':
            return S/'new/text'/(self.name+'.txt')
        return S/('runs_new' if name == 'output.json' else 'reads_new')/self.model/self.name/name


def mini():
    meta = tr.old.read(S.parents[1]/'seal.json')['pins']['models']
    for model in ('qwen','dec'):
        folder = Path.home()/'.cache/huggingface/hub' if model == 'dec' else Path('D:/model/OpenO1')
        path = folder/meta[model]['snapshot']/'tokenizer.json'
        assert tr.old.sha(path) == meta[model]['tokenizer']
        tk = tr.Tokenizer.from_file(str(path))
        tk.no_padding()
        tk.no_truncation()
        for name in sorted(p.name for p in (S/'reads_new'/model).iterdir() if p.is_dir())[:2]:
            window = Window(name,model)
            result = tr.process(window, tk)
            assert json.loads(json.dumps(result, allow_nan=False)) == result
            old = {r['j']: r['top'] for r,_,_ in tr.old.examples(window,False) if r['mode']=='pre'}
            observed = {r['post']['j']:r['post']['legacy_top'] for r in result['rows'] if r['post']['legacy']}
            assert old == observed
            print(model, name[:7], {k:v for k,v in result['counts'].items() if v})


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in ([],['old'])
    synthetic()
    if sys.argv[1:]:
        mini()
