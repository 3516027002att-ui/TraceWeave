"""Read-only. One preselected development window × four models, no reference graph or model calls."""
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

MED = Path(__file__).resolve().parent / '同段分工复验/预织局部网/raw/scale/follow/revisit/mediation'
OLD = MED / 'old'
RAW = Path('D:/OpenO1-research/20261224/follow/revisit/mediation/old/runs_old')
PIN = '41d75def1aedf0b72235421c199bb7e0c87c89c43c5da1d788cf085edaaeeab7'


def checked(path, digest):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'摘要不符 {path}')
    return path


def read(path, digest):
    return json.loads(checked(path, digest).read_bytes())


class Selected:
    """Only the endpoint rows exist. Unknown positions must fail, never interpolate."""
    def __init__(self, a, ends):
        self.shape, self.ends, self.rows = a.shape, ends, a[ends]
        self.mu = a.mean(axis=0, dtype='f8') if a.ndim == 2 else None

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        idx, *tail = key if isinstance(key, tuple) else (key,)
        ix = np.searchsorted(self.ends, idx)
        if not np.array_equal(self.ends[ix], idx):
            raise IndexError('未保留的位置')
        return self.rows[(ix, *tail)]

    def mean(self, axis, dtype):
        assert axis == 0 and dtype == np.float64 and self.mu is not None
        return self.mu


def replay(model, blind, state):
    seal = blind['models'][model]
    folder = OLD / 'blind' / model
    lock = read(folder / 'seal.json', seal['seal'])
    assert lock == dict(tag=seal['tag'], receipt=seal['receipt'])
    run = folder / lock['tag']
    done = read(run / 'done.json', seal['receipt'])
    start = read(run / 'start.json', done['start'])
    assert done['rc'] == 0 and not done['stop']
    assert start['pin'] == dict(lock=blind['lock'], observations=blind['states'], model=model)
    for name in ('locate.py', 'surface.py'):
        checked(MED / name, start['inputs'][name])
    import locate as loc
    key = min(state)
    assert set(state[key]) == {'observations.npz', 'output.json'}
    for name, digest in {**state[key], 'input.txt':key}.items():
        assert start['inputs'][f'data/{key}/{name}'] == digest
    src = RAW / model / key
    txt = checked(OLD / 'text' / (key+'.txt'), key).read_bytes().decode('utf8')
    out = read(src / 'output.json', state[key]['output.json'])
    archive = checked(src / 'observations.npz', state[key]['observations.npz'])
    words, nums, feats = loc.sf.scan(txt)
    spans = [loc.bound(out['offsets'], s) for s in nums + [w[:2] for w in words]]
    n, t = len(nums), len(out['ids'])
    assert n and words and len(feats) == n
    ends = np.unique([r-1 for l, r in spans]).astype('i4')
    keep, pairs = ends.nbytes, []
    with np.load(archive, allow_pickle=False) as f:
        assert len(f.files) == 8
        before = sum(f[k].nbytes for k in f.files)
        for layer in ('12', 'end'):
            expected = loc.geometry(f, spans, model, n, layer)
            q = Selected(f['q'+layer], ends)
            h = Selected(f['h'+layer], ends)
            k = f['k'+layer]
            keep += q.rows.nbytes + k.nbytes + h.rows.nbytes + h.mu.nbytes
            got = loc.geometry({'q'+layer:q, 'k'+layer:k, 'h'+layer:h}, spans, model, n, layer)
            assert np.array_equal(expected, got), (model, layer, '读数不符')
            pairs.append(got)
    prior = loc.unit(np.array([-np.mean(out['logp'][a-1:b-1]) if a else 0
                              for a,b in spans[n:]], float), .2)
    mid, end = pairs
    predictions = []
    for i, f in enumerate(feats):
        native = f['parallel'] + .23*prior
        predictions.append(dict(h12=loc.ranks(native+.8*mid[i]), hend=loc.ranks(native+.8*end[i]),
                                hidden=loc.ranks(native+.4*(mid[i]+end[i])),
                                geo=loc.ranks(np.tile(mid[i]+end[i], (3,1)))))
    frozen = read(run / (key+'.json'), done['outputs'][key+'.json'])
    assert frozen['sha'] == key and frozen['model'] == model and frozen['n'] == t
    assert frozen['spans'] == [list(x) for x in spans]
    for new, old in zip(predictions, frozen['ranks'], strict=True):
        assert all(new[k] == old[k] for k in new)
    return dict(model=model, input=key[:12], tokens=t, endpoints=len(ends), words=len(words),
                decimals=n, rank_lists=n*3*4, full_bytes=before, selected_bytes=keep)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('校验需要启用断言')
    sys.path.insert(0, str(MED))
    blind = read(OLD/'blind.json', PIN)
    states = read(OLD/'states.json', blind['states'])
    assert set(blind['models']) == set(states['models']) == {'qwen','dec','bloom','smol'}
    rows = [replay(k, blind, states['models'][k]['files']) for k in blind['models']]
    assert len({min(s['files']) for s in states['models'].values()}) == 1
    print(json.dumps(rows, indent=1))
