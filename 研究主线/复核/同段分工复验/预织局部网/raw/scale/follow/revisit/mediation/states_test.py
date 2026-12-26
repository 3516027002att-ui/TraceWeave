"""Offline integration tests. Run directly with python -B -X utf8 states_test.py."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SCALE = HERE.parents[2]
KEYS = ('qwen', 'dec', 'bloom', 'smol')

# Only unchanged launcher sources are copied. No release data, code from a
# scoring step, production weights, or existing receipts enter these tests.
SOURCES = ('pool.py', 'corpus.py', 'batch.py', 'extend.py', 'corrected.py',
           'source_audit.py', 'extra/select_long.py', 'decisions/reference.py',
           'decisions/collect_states.py', 'hold/run_hold.py', 'follow/graphs.py',
           'follow/observations.py', 'follow/isolated.py')

FAKE_GPU = r"""
from pathlib import Path
import hashlib, json, os, sys
assert sys.flags.isolated and sys.flags.dont_write_bytecode
assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['HF_HUB_OFFLINE']=='1'
assert {p.name for p in Path('.').iterdir()}=={'model.json','text','out','record.py'}
key, root = sys.argv[1:]
pin = json.loads(Path('model.json').read_bytes())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(Path(root)/pin['weight'])==pin['expected_sha256']
files=sorted(Path('text').glob('*.txt'))
for f in files:
    h=f.stem
    assert digest(f)==h
    w=Path('out')/h
    w.mkdir()
    (w/'output.json').write_bytes(b'{"ids":[1,2]}')
    (w/'observations.npz').write_bytes(b'opaque')
    r=dict(size=2,sha=h,model=key,weight=pin['expected_sha256'],low=2000,peak=100,
           layers=32 if key=='smol' else 24,files={p.name:digest(p) for p in w.iterdir()})
    (w/'receipt.json').write_text(json.dumps(r))
    if key=='qwen' and len(files)>1:
        sys.exit(13)  # interrupted after a single fully collected window
"""

FAKE_CPU = r"""
from pathlib import Path
import hashlib,json,os,sys
assert sys.flags.isolated and sys.flags.dont_write_bytecode
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1'
assert {p.name for p in Path('.').iterdir()}=={'data','out','locate.py','surface.py','tokenizer.json'}
sys.path.insert(0,str(Path('.').resolve()))
import surface
m,=sys.argv[1:]
assert m==Path('tokenizer.json').read_text()
for p in Path('data').iterdir():
    assert {f.name for f in p.iterdir()}=={'input.txt','output.json','observations.npz'}
    assert hashlib.sha256((p/'input.txt').read_bytes()).hexdigest()==p.name
    assert (p/'observations.npz').read_bytes()==b'opaque'
    assert json.loads((p/'output.json').read_bytes())['ids']==[1,2]
    (Path('out')/(p.name+'.json')).write_text(json.dumps([m,p.name,surface.TEST]))
"""


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, value):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf8')
    return digest(p)


def fixture(root):
    s = root / 'raw' / 'scale'
    base = s / 'follow' / 'revisit' / 'mediation'
    base.mkdir(parents=True)
    for name in SOURCES:
        (s / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SCALE / name, s / name)
    shutil.copyfile(HERE / 'states.py', base / 'states.py')
    write(base / 'surface.py', 'TEST=74')
    write(base / 'locate.py', FAKE_CPU)
    worker = write(s / 'record.py', FAKE_GPU)
    write(s / 'operations.md', 'synthetic')
    write(s / 'calibration.json', dict(passes=True, worker=worker))
    models = {}
    for m in KEYS:
        p = root / 'toy' / m
        models[m] = dict(snapshot=m, weight='stub', expected_sha256=write(p / 'stub', m + '0'),
                         config=write(p / 'config.json', {}), tokenizer=write(p / 'tokenizer.json', m))
    write(root / 'seal.json', dict(pins=dict(models=models)))
    spec = importlib.util.spec_from_file_location('toy_states', base / 'states.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ROOT = root / 'cache'
    mod.pool.folder = lambda m: root / 'toy' / m
    mod.pool.gpu = lambda: (8000, 50, 0)
    mod.pool.free = lambda: 6000
    return mod


@contextmanager
def altered(f, b=b'corrupted'):
    old = f.read_bytes()
    try:
        f.write_bytes(b)
        yield
    finally:
        f.write_bytes(old)


class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix='toy_states_')
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.api = fixture(cls.root)
        cls.addClassCleanup(patch.stopall)
        patch.object(shutil, 'disk_usage', return_value=shutil._ntuple_diskusage(2**38, 0, 2**38)).start()

    def setUp(self):
        self.rootdir = self.root / self._testMethodName
        self.api.HERE = self.base = self.rootdir / 'mediation'
        self.api.ROOT = self.rootdir / 'cache'
        write(self.base / 'locate.py', FAKE_CPU)
        write(self.base / 'surface.py', 'TEST=74')
        self.p = self.base / 'old'
        self.call = self.api.main

    def build(self, n=1, batch='old'):
        p = self.base / batch
        graph = write(p / 'private.json', 'this is deliberately invalid JSON')
        order = []
        for i in range(n):
            text = '测试' + batch + str(i)
            h = hashlib.sha256(text.encode()).hexdigest()
            write(p / 'text' / (h + '.txt'), text)
            order.append(h)
        a = dict(graph=graph, order=sorted(order), files={}, tokens={m: 2*n for m in KEYS},
                 ignored='never sent')
        write(p / 'plan.json', a)
        return a

    def test_empty(self):
        self.build(0)
        with patch.object(self.api.pool, 'run', side_effect=RuntimeError), \
             patch.object(self.api.isolated, 'launch', side_effect=RuntimeError):
            for op in ('lock old', 'gpu old r1', 'observed old full', 'run old r1', 'check old full'):
                paths = self.call(op.split())
        self.assertEqual(set(paths), set(KEYS))
        for path in paths.values():
            self.assertEqual(self.api.read(path / 'done.json')['skipped'], 'empty plan')
        self.build(0, 'ext')
        with altered(self.base / 'locate.py'):
            self.assertRaises(AssertionError, self.api.lock, 'ext')
        self.api.lock('ext')
        with altered(self.base / 'surface.py'):
            self.assertRaises(AssertionError, self.api.gpu, 'ext', 'r1')
        self.api.gpu('ext', 'r1')
        self.api.run('ext', 'r1')
        self.api.check('ext', True)

    def test_invalid(self):
        a = self.build(2)
        for override in (dict(files={'other': 1}), dict(graph='bad'), dict(order=a['order']*2),
                         dict(order=a['order'][::-1]), dict(tokens={'qwen': 4}),
                         dict(order=['../../oops']), dict(tokens={m: 0 for m in KEYS})):
            write(self.p / 'plan.json', {**a, **override})
            self.assertRaises(AssertionError, self.api.lock, 'old')
        write(self.p / 'plan.json', a)
        self.api.lock('old')
        with altered(self.p / 'private.json'):
            self.assertRaises(AssertionError, self.api.gpu, 'old', 'r1')
        with altered(self.p / 'text' / (a['order'][0] + '.txt')):
            self.assertRaises(AssertionError, self.api.gpu, 'old', 'r1')
        write(self.p / 'plan.json', {**a, 'ignored': 'changed'})
        self.assertRaises(AssertionError, self.api.gpu, 'old', 'r1')
        self.assertFalse((self.p / 'states.json').exists())

    def test_resume_and_verify(self):
        h = self.build(2)['order'][0]
        self.call(['lock', 'old'])
        self.assertRaises(RuntimeError, self.api.gpu, 'old', 'r1')
        d = self.api.ROOT / 'old' / 'runs_old' / 'qwen'
        receipt = d / h / 'receipt.json'
        before = receipt.stat().st_mtime_ns, digest(receipt)
        self.assertRaises(FileExistsError, self.api.gpu, 'old', 'r1')
        self.call(['gpu', 'old', 'r2'])
        self.assertEqual(before, (receipt.stat().st_mtime_ns, digest(receipt)))
        self.assertEqual(len(self.api.read(d / 'r2.start.json')['inputs']), 1)
        self.call(['observed', 'old', 'full'])
        with altered(d / h / 'observations.npz'):
            self.assertRaises(AssertionError, self.api.observed, 'old', True)
        launch = self.api.isolated.launch

        def stop(dest, *args):
            if dest.name == 'dec':
                raise InterruptedError()
            launch(dest, *args)

        with patch.object(self.api.isolated, 'launch', stop):
            self.assertRaises(InterruptedError, self.api.run, 'old', 'r1')
        self.assertFalse((self.p / 'blind.json').exists())
        write(self.p / 'scored.json', {})
        self.assertRaises(AssertionError, self.api.run, 'old', 'r2')
        (self.p / 'scored.json').unlink()
        paths = self.call(['run', 'old', 'r2'])
        self.assertEqual([paths[m].name for m in KEYS], ['r1', 'r2', 'r2', 'r2'])
        self.assertEqual(paths, self.call(['check', 'old', 'full']))
        for m in KEYS:
            self.assertEqual(self.api.read(paths[m] / (h + '.json')), [m, h, 74])
        write(self.p / 'scored.json', {})
        self.assertEqual(paths, self.api.check('old'))
        self.assertRaises(AssertionError, self.api.run, 'old', 'r3')
        for f in (paths['dec'] / (h + '.json'), paths['qwen'] / 'run.log',
                  self.base / 'surface.py', self.api.pool.folder('qwen') / 'tokenizer.json'):
            with altered(f):
                self.assertRaises(AssertionError, self.api.check, 'old')
        write(paths['bloom'] / 'extra.json', {})
        self.assertRaises(AssertionError, self.api.check, 'old')


if __name__ == '__main__':
    unittest.main(verbosity=2)
