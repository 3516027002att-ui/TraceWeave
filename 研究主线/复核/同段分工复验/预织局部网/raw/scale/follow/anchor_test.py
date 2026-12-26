"""Run synthetic checks alone, or add 'old' for three old new/ windows. No writes."""
from pathlib import Path
from unittest.mock import patch
import sys
import json
import os

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
HOME = Path(__file__).resolve().parent
S = HOME.parent
sys.path[:0] = [str(HOME), str(S/'hold')]
import anchors as a
import ranker as rk
import numpy as np

PREFIX = ('H\tEstimate\tp-value\tSE\n'
          'H2\t0.13\t0.32\t0.15\n'
          'H4\t0.17\t0.01\t0.19\n'
          'For H2, estimate = 0.13, p = 0.32 and SE = 0.')


def fixture(prefix, suffix):
    """One character per token. Change all post-cut outputs and teacher-forced truth."""
    s = prefix + suffix
    n = len(s)
    ids = list(map(ord, s))
    q = len(prefix)-1
    off = [[i,i+1] for i in range(n)]
    rng = np.random.default_rng(ord(suffix[0]))
    data = dict(offsets=off, ids=ids,
                logp=[-2.]*q+(-rng.random(n-q-1)).tolist(), rank=[2]*q+rng.integers(1,99,n-q-1).tolist(),
                best=[ord('1')]*(q+1)+rng.integers(1,99,n-q-1).tolist(),
                logz=[4.]*(q+1)+rng.random(n-q-1).tolist(),
                maxlogit=[3.]*(q+1)+rng.random(n-q-1).tolist())
    spans = [[m.start(), m.end(), 'num', m.start(), m.end()-1, m[0]] for m in rk.PAT.finditer(s)]
    nums = list(range(len(spans)))
    dots = {j:s.index('.', v[0], v[1])+1 for j,v in enumerate(spans)}
    val = {j:v[-1] for j,v in enumerate(spans)}
    pre = {j:s[v[0]:dots[j]] for j,v in enumerate(spans)}
    voc = dict(zip(map(ord,'0123456789'), range(10)))
    z = np.zeros((n,10))
    z[:,1] = 3.
    z[q+1:] = rng.random((n-q-1,10))
    attention = np.full((n,len(nums)), .02)
    attention[q+1:] = rng.random((n-q-1, len(nums)))
    word = np.zeros((len(nums),len(nums)))
    return (s,data,spans,nums,dict(enumerate(range(n))),voc,word,attention,attention,z,dots,val,pre)


def sample(prefix, suffix):
    data = fixture(prefix, suffix)
    with patch.object(rk, 'dat', return_value=data):
        out = next((row, extra) for row, _, _, extra in a.examples(None, False)
                   if row['t'] == len(prefix) and row['mode'] == 'pre')
    return out


def synthetic():
    row, enriched = sample(PREFIX, '15.')
    assert row['top'] == [0,2,3,5,6] and row['has_anchor']
    assert (row,enriched) == sample(PREFIX, '9276, H4 rejected.\nH2\t0.13\t0.15\t0.15')
    assert (row,enriched) == sample(PREFIX, '11 percent, p = 0.11.')
    # Move matching prior numbers to a different prose line or remove their table rows.
    assert not sample(PREFIX.replace('and SE', '\nSE'), '15.')[0]['has_anchor']
    assert not sample(PREFIX.replace('\t',' '), '15.')[0]['has_anchor']
    v, na, nn = enriched
    assert all(len(z) == len(v[0]) for z in v)
    mat = np.asarray(v)
    text, native, i12, iend = [x for key,x in a.subsets(mat,nn)]
    assert na > 0 and nn > 0 and native.shape[1] == text.shape[1]+nn
    assert np.array_equal(i12[:,-3:],mat[:,-6:-3]) and np.array_equal(iend[:,-3:],mat[:,-3:])
    # A direct access trap for the true token's ID, probability and rank at the cut.
    data = fixture(PREFIX, '15.')
    q = len(PREFIX)-1
    for k in ('rank','logp'):
        data[1][k] = data[1][k][:q]
    for k in ('best','maxlogit','logz','ids'):
        data[1][k] = data[1][k][:q+1]
    data[9][q+1:] = np.nan
    base = [(z[:len(z)-6-na-nn] + z[-6:]) for z in v]
    assert a.enrich(data, dict(row), base) == enriched
    print('synthetic ok', na, nn)


class OldWindow:
    """Read-only path facade for the same four old inputs as an isolated worker."""
    def __init__(self, name, model):
        self.name, self.model = name, model

    def __lt__(self, other):
        return self.name < other.name

    def __truediv__(self, name):
        assert name in ('input.txt', 'output.json', 'read.json', 'read.npz')
        if name == 'input.txt':
            return S/'new/text'/(self.name+'.txt')
        return S/('runs_new' if name == 'output.json' else 'reads_new')/self.model/self.name/name


def mini():
    # Two distinct development windows, one separate interface check, no new-batch access.
    hashes = sorted(p.name for p in (S/'reads_new/qwen').iterdir() if p.is_dir())[:3]
    assert len(hashes) == 3
    for model in ('qwen', 'dec'):
        check, small, large = (OldWindow(h,model) for h in hashes)
        def train(path):
            assert path == Path('train')
            return iter([large, small])
        # Old ranker sorts paths, order them by the same content hashes.
        class TrainingRoots:
            def __init__(self, name):
                assert name == 'train'

            def iterdir(self):
                return train(Path('train'))
        with patch.object(a,'Path',TrainingRoots), patch.object(rk,'Path',TrainingRoots):
            models, receipt = a.fit()
        assert set(receipt['windows']) == {large.name,small.name}
        baseline = rk.predict(models,check)
        out = a.predict(models,check)
        assert len(out) == len(baseline) and out
        for row, orig in zip(out,baseline,strict=True):
            if row['mode'] == 'pre':
                assert type(row['has_anchor']) is bool
            assert set(row['picks']) == set(orig['picks']) | set(a.KEYS)
            assert all(x is None or x in row['top'] for x in row['picks'].values())
            trimmed = {k:v for k,v in row.items() if k not in ('has_anchor','picks')}
            trimmed['picks'] = {k:v for k,v in row['picks'].items() if k not in a.KEYS}
            assert trimmed == orig
        assert out == json.loads(json.dumps(out, allow_nan=False))
        print(model, 'ok', len(out), receipt['rows'], receipt['groups'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in ([], ['old'])
    synthetic()
    if sys.argv[1:]:
        mini()
