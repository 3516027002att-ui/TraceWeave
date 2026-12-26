"""Lock inputs, collect native states, then seal file-isolated proposals before scoring."""
from contextlib import contextmanager
from pathlib import Path
import json
import re
import sys
import tempfile

if not __debug__:
    raise RuntimeError('upstream receipt checks require assertions')

HERE = Path(__file__).resolve().parent
SCALE = HERE.parents[2]
ROOT = Path('D:/OpenO1-research/20261224/follow/revisit/mediation')
_saved = sys.path[:]
try:
    sys.path.insert(0, str(SCALE / 'follow'))
    import isolated
    from isolated import cs, pool
finally:
    sys.path[:] = _saved

K = pool.K
read, sha, put = pool.read, pool.sha, pool.put
SCRIPTS = ('locate.py', 'surface.py')
# The full local import chain of the calibrated launchers, including passive imports.
MODULES = ('pool', 'corpus', 'batch', 'extend', 'corrected', 'source_audit',
           'extra.select_long', 'reference', 'collect_states', 'run_hold',
           'graphs', 'observations', 'isolated')
CACHE_FILES = ('record.py', 'pool.py', 'operations.md', 'calibration.json')


def directory(batch):
    assert batch in ('old', 'ext')
    return HERE / batch


def writable(p):
    assert not (p / 'scored.json').exists(), 'already scored, verification only'


def plan(batch):
    p = directory(batch)
    a = read(p / 'plan.json')
    assert a['files'] == {} and a['graph'] == sha(p / 'private.json')
    order = a['order']
    assert order == sorted(set(order))
    assert set(a['tokens']) == set(K)
    for n in a['tokens'].values():
        assert type(n) is int and 2 * len(order) <= n <= 2048 * len(order)
    for h in order:
        assert re.fullmatch('[a-f0-9]{64}', h)
        f = p / 'text' / (h + '.txt')
        assert not f.is_symlink() and sha(f) == h
    return a


def pins(batch):
    p = directory(batch)
    modules = [Path(sys.modules[name].__file__).resolve() for name in MODULES]
    files = [*modules, Path(__file__).resolve(), *(SCALE / n for n in CACHE_FILES)]
    code = {f.relative_to(SCALE).as_posix(): sha(f) for f in files}
    assert read(SCALE / 'calibration.json')['passes']
    assert read(SCALE / 'calibration.json')['worker'] == code['record.py']
    scripts = {n: sha(HERE / n) for n in SCRIPTS}
    old = None
    if batch == 'ext':
        base = directory('old')
        old = sha(base / 'forward.json')
        assert read(base / 'forward.json')['lock']['scripts'] == scripts
        assert read(base / 'blind.json')['lock'] == old
    models = {m: pool.MODELS[m] for m in K}
    for m, pin in models.items():
        assert pin['snapshot'] and pin['weight']
        assert all(re.fullmatch('[a-f0-9]{64}', pin[k])
                   for k in ('expected_sha256', 'tokenizer', 'config'))
    return dict(batch=batch, plan=sha(p / 'plan.json'), code=code, scripts=scripts,
                models=models, old=old)


def lock(batch):
    p = directory(batch)
    writable(p)
    data = plan(batch)
    ident = pins(batch)
    target = p / 'forward.json'
    if target.exists():
        assert read(target)['lock'] == ident
        return
    assert not (p / 'states.json').exists() and not (p / 'blind.json').exists()
    assert not (p / 'blind').exists() and not (ROOT / batch / ('runs_' + batch)).exists()
    if data['order']:
        for m, pin in ident['models'].items():
            base = pool.folder(m)
            assert sha(base / 'tokenizer.json') == pin['tokenizer']
            assert sha(base / 'config.json') == pin['config']
            # record.py checks the full weight digest before the first tensor read.
            assert (base / pin['weight']).is_file()
    put(target, dict(utc=pool.utc(), lock=ident))
    print(batch, 'locked', sha(target), flush=True)


def locked(batch):
    p = directory(batch)
    data = plan(batch)
    assert read(p / 'forward.json')['lock'] == pins(batch)
    return data


@contextmanager
def configured(batch, start=False):
    """Scope the unchanged collection adapter to just this cache and plan."""
    data = locked(batch)
    saved = cs.G, cs.ROOT, cs.plan, pool.B, pool.surface, tempfile.tempdir
    cs.G, cs.ROOT = HERE, ROOT / batch

    def current(name):
        assert name == batch
        return data

    cs.plan = current
    try:
        if start:
            cs.setup()
        for n in CACHE_FILES:
            assert sha(cs.ROOT / n) == sha(SCALE / n)
        yield data
    finally:
        cs.G, cs.ROOT, cs.plan, pool.B, pool.surface, tempfile.tempdir = saved


@contextmanager
def gpu_slot():
    # Windows releases this process lock even after an interrupted run.
    import msvcrt
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / 'gpu.lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def tag_ok(tag):
    return bool(re.fullmatch('[A-Za-z0-9]{1,48}', tag))


def gpu(batch, tag):
    p = directory(batch)
    writable(p)
    assert tag_ok(tag)
    if (p / 'states.json').exists():
        return observed(batch, full=True)
    assert not (p / 'blind.json').exists() and not (p / 'blind').exists()
    with gpu_slot(), configured(batch, start=True) as data:
        for m in K:
            writable(p)
            if data['order']:
                # pool.run rechecks every cached receipt, runs only the missing hashes
                # and refuses to reuse a previous attempt's start file.
                pool.run(batch, m, tag)
            cs.verified(batch, m)
        writable(p)
        assert locked(batch) == data
        return cs.seal(batch, True)


def observed(batch, full=False):
    with configured(batch):
        return cs.seal(batch, False, full)


def inputs(batch, m, files):
    p = directory(batch)
    tok = pool.folder(m) / 'tokenizer.json'
    assert sha(tok) == pool.MODELS[m]['tokenizer']
    code = {n: HERE / n for n in SCRIPTS}
    data = {}
    for h, record in files.items():
        assert set(record) == {'output.json', 'observations.npz'}
        prefix = 'data/' + h + '/'
        data[prefix + 'input.txt'] = (p / 'text' / (h + '.txt'), h)
        for n, digest in record.items():
            data[prefix + n] = (ROOT / batch / ('runs_' + batch) / m / h / n, digest)
    expected = {h + '.json' for h in files}
    pin = dict(lock=sha(p / 'forward.json'), observations=sha(p / 'states.json'), model=m)
    return code, {'tokenizer.json': tok}, data, 'locate.py', [m], expected, pin


def empty_worker(p, m, dest, tag):
    """Seal a verifiable skip without fabricating a worker run or resource samples."""
    work = dest / 'empty'
    done = work / 'done.json'
    info = dict(skipped='empty plan', model=m, outputs={},
                lock=sha(p / 'forward.json'), observations=sha(p / 'states.json'))
    if tag and not (dest / 'seal.json').exists():
        writable(p)
        work.mkdir(parents=True, exist_ok=True)
        if not done.exists():
            put(done, info)
        assert read(done) == info
        put(dest / 'seal.json', dict(tag='empty', receipt=sha(done)))
    assert read(dest / 'seal.json') == dict(tag='empty', receipt=sha(done))
    assert read(done) == info and set(work.iterdir()) == {done}
    return work


def worker(batch, m, records, tag):
    p = directory(batch)
    dest = p / 'blind' / m
    if not records:
        return empty_worker(p, m, dest, tag)
    args = inputs(batch, m, records)
    if tag and not (dest / 'seal.json').exists():
        writable(p)
        isolated.launch(dest, tag, ROOT / batch, *args)
    seal = read(dest / 'seal.json')
    assert tag_ok(seal['tag'])
    work = isolated.verify(dest, *args)
    expected = args[-2]
    assert {f.name for f in work.iterdir()} == expected | {'start.json', 'done.json', 'run.log'}
    for name in expected:
        f = work / name
        assert not f.is_symlink()
        read(f)  # JSON syntax only. The parent owns all interpretation.
    return work


def proposals(batch, tag=None, full=False):
    p = directory(batch)
    report = p / 'blind.json'
    if tag is not None:
        assert tag_ok(tag)
        writable(p)
        if report.exists():
            tag = None
    if tag is None:
        assert report.is_file()
    models = observed(batch, full)
    info = dict(lock=sha(p / 'forward.json'), states=sha(p / 'states.json'), models={})
    paths = {}
    for m in K:
        work = worker(batch, m, models[m]['files'], tag)
        paths[m] = work
        info['models'][m] = dict(seal=sha(work.parent / 'seal.json'),
                                 receipt=sha(work / 'done.json'), tag=work.name)
    assert locked(batch)['order'] == sorted(models[K[0]]['files'])
    assert info['states'] == sha(p / 'states.json') and info['lock'] == sha(p / 'forward.json')
    if tag is not None:
        writable(p)
        put(report, info)
    assert read(report) == info
    print(batch, 'blind', sha(report), flush=True)
    return paths


def check(batch, full=False):
    return proposals(batch, full=full)


def run(batch, tag):
    return proposals(batch, tag=tag)


def main(argv):
    op, batch, *args = argv
    if op == 'lock' and not args:
        return lock(batch)
    if op in ('gpu', 'run') and len(args) == 1:
        return (gpu if op == 'gpu' else run)(batch, args[0])
    if op in ('observed', 'check') and args in ([], ['full']):
        return (observed if op == 'observed' else check)(batch, full=bool(args))
    raise ValueError('lock B | gpu B TAG | observed B [full] | run B TAG | check B [full]')


if __name__ == '__main__':
    main(sys.argv[1:])
