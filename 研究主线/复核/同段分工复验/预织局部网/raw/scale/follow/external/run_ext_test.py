"""仅使用合成输入和旧封存程序。运行 python -B -X utf8 run_ext_test.py。"""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_ext as r


def file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(json.dumps(data), encoding='utf8')
    return path


def synthetic_plan(root, task, order=None):
    p = root/task
    ids = order or []
    for name in ('private.json', 'coverage.json'):
        file(p/name, {})
    a = dict(order=ids, tokens={m: len(ids) for m in r.K}, counts={}, files={},
             included=len(ids), graph=r.sha(p/'private.json'), coverage=r.sha(p/'coverage.json'),
             pre=r.sha(root/'pre.json'), source=r.sha(root/'source_lock.json'))
    file(r.planfile(task), a)
    return a


class ExternalTests(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.parent = Path(ctx.enter_context(tempfile.TemporaryDirectory(prefix='ext_synthetic_')))
        ctx.enter_context(patch.object(r, 'E', self.parent/'paper'))
        ctx.enter_context(patch.object(r, 'CACHE', self.parent/'cache'))
        file(r.E/'pre.json', {})
        file(r.E/'source_lock.json', {})
        for task in r.TASKS:
            synthetic_plan(r.E, task)
        ctx.enter_context(redirect_stdout(io.StringIO()))

    def prepare_empty(self):
        import observations as o
        import fit_job
        import score_a
        import isolated
        file(r.E/'soft.py', b'no worker in test')
        weights = file(r.E/'fake_weights.json', {})
        mock_model = self.parent/'toy'
        tok = file(mock_model/'tokenizer.json', {})
        fake = {m: dict(tokenizer=r.sha(tok)) for m in r.K}
        self.ctx.enter_context(patch.object(o, 'folder', lambda m: mock_model))
        self.ctx.enter_context(patch.object(o, 'MODELS', fake))
        self.ctx.enter_context(patch.object(fit_job, 'verify', return_value=weights))
        self.ctx.enter_context(patch.object(score_a, 'tokenizer', return_value=(None, r.sha(tok))))
        self.ctx.enter_context(patch.object(r, 'protocol', return_value={'synthetic': True}))
        for module, name in ((o.pool, 'run'), (o.rh.batch, 'launch'), (isolated, 'launch')):
            self.ctx.enter_context(patch.object(module, name, side_effect=AssertionError('不应启动工人')))
        method = r.lock()
        r.gpu('numeric', 'n1')
        r.cpu('c1')
        r.gpu('joint', 'b1')
        return method

    def test_zero_full_roundtrip_and_missing_one(self):
        import observations as o
        initial = (o.X, o.ROOT, o.cs.G, o.rh.P, o.pool.B, o.rh.batch.B, tempfile.tempdir)
        method = self.prepare_empty()
        for task in r.TASKS:
            r.observed(task, True)
        self.assertEqual(initial, (o.X, o.ROOT, o.cs.G, o.rh.P, o.pool.B, o.rh.batch.B, tempfile.tempdir))
        for stage in ('a', 'b'):
            r.workers(stage, method, 'r1')
        # 只缺最后一个触发也不得打开任一私图。
        with r.configured('numeric', method) as o:
            r.worker('t', r.Q[0], 'r1', method, o)
        with self.assertRaises(FileNotFoundError):
            r.verify_blind(True)
        with self.assertRaises(FileNotFoundError):
            r.score(True)
        self.assertFalse((r.E/'numeric/qwen_a.json').exists())
        self.assertFalse((r.E/'joint/qwen_b.json').exists())
        r.workers('t', method, 'r1')
        with self.assertRaises(FileNotFoundError):
            r.score(True)
        r.verify_blind(True, True)
        old = r.score(True)
        self.assertEqual(old, r.score(False))
        self.assertEqual(old, r.score(True))
        self.assertEqual(len(r.read(r.E/'blind_lock.json')['protocol']['receipts']), 8)
        for stage, m in r.STAGES:
            _, a, b = r.receipt(r.destination(stage, m))
            self.assertTrue(a['empty'] and b['empty'])
            self.assertEqual(b['outputs'], {})
        self.assertFalse(r.read(r.E/'joint/summary_b.json')['passes'])
        self.assertFalse(r.read(r.E/'numeric/summary_a.json')['passes'])
        self.assertEqual(r.read(r.E/'numeric/common_a.json')['common']['n'], 0)
        # 任何盲收据后改，连已有分数的复核也应拒绝。
        file(r.destination('b', 'smol')/'r1/run.log', b'changed')
        with self.assertRaisesRegex(ValueError, '日志'):
            r.score(False)

    def test_lock_before_use_and_hash_only(self):
        p = r.E/'joint'
        plan = r.read(r.planfile('joint'))
        # 有效摘要的非 JSON 内容，盲流程若解析此处会报 JSONDecodeError。
        plan['graph'] = r.sha(file(p/'private.json', b'not JSON, test hash only'))
        plan['coverage'] = r.sha(file(p/'coverage.json', b'not JSON either'))
        file(r.planfile('joint'), plan)
        self.assertEqual(r.plan('joint'), plan)
        file(p/'private.json', b'changed')
        with self.assertRaisesRegex(ValueError, 'graph'):
            r.plan('joint')
        file(r.cached('numeric')/'runs_hold/qwen/receipt.json', {})
        with self.assertRaisesRegex(ValueError, '禁止事后'):
            r.allow_lock()

    def test_empty_cannot_substitute_nonempty(self):
        method = self.prepare_empty()
        for stage in r.MODELS:
            r.workers(stage, method, 'r1')
        synthetic_plan(r.E, 'numeric', ['a'*64])
        with self.assertRaisesRegex(ValueError, '空窗状态'):
            r.gate(method)

    def test_no_retroactive_seal(self):
        method = self.prepare_empty()
        for stage in r.MODELS:
            r.workers(stage, method, 'r1')
        file(r.E/'joint/smol_b.json', {'synthetic': True})
        with self.assertRaisesRegex(ValueError, '已有评分'):
            r.verify_blind(True)
        self.assertFalse((r.E/'blind_lock.json').exists())

    def test_real_isolation_verifier_with_synthetic_receipt(self):
        import isolated as iso
        method = 'synthetic'
        stage, m = 'b', 'dec'
        root = r.destination(stage, m)
        work = root/'try1'
        h = 'b'*64
        synthetic_plan(r.E, 'joint', [h])
        code = {'soft.py': file(self.parent/'soft.py', b'synthetic')}
        inputs = {'weights.json': file(self.parent/'weights.json', {})}
        source = file(self.parent/'sample.txt', b'text')
        files = {'data/'+h+'/input.txt': (source, r.sha(source))}
        pin = dict(model=m, lock=method, observations='toy')
        setup = (code, inputs, files, 'soft.py', ['standard'], {h+'.json'}, pin)
        hashes = {k: r.sha(v) for k, v in {**code, **inputs}.items()}
        hashes.update({k: v for k, (_, v) in files.items()})
        start = file(work/'start.json', dict(inputs=hashes, entry='soft.py', args=['standard'], pin=pin))
        target = file(work/(h+'.json'), {'synthetic': True})
        done = dict(start=r.sha(start), log=r.sha(file(work/'run.log', b'ok')), rc=0,
                    stop=None, peak=60, low=6000, outputs={target.name:r.sha(target)})
        file(root/'seal.json', dict(tag='try1', receipt=r.sha(file(work/'done.json', done))))
        with patch.object(r, 'build', return_value=setup), patch.object(iso, 'launch') as launch:
            self.assertEqual(r.worker(stage, m, 'try2', method, None), work)
            launch.assert_not_called()
            file(target, {'changed': True})
            with self.assertRaises(AssertionError):
                r.worker(stage, m, '', method, None)

    def test_training_chain(self):
        import numpy as np
        m = 'qwen'
        base = r.E/'fit'/m
        work = base/'f1'
        path = work/'weights.json'
        tok = file(self.parent/'tokenizer.json', b'tok')
        code = {'soft.py': file(r.E/'soft.py', b'synthetic'), 'relations.py': r.X/'relations.py',
                'propose.py': r.G/'propose.py', 'frames.py': r.G/'frames.py', 'tokenizer.json': tok}
        training = {n: r.sha(p) for n, p in code.items()}
        z = dict(training=training, version=np.__version__, inputs=['train'],
                 methods={n: {} for n in r.SOFT}, bloom=False)
        file(path, z)
        a = dict(entry='soft.py', args=['fit', 'standard'],
                 inputs={**training, 'data/train/input.txt': 'train'})
        d = dict(rc=0, stop=None, outputs={'weights.json': r.sha(path)},
                 start=r.sha(file(work/'start.json', a)), log=r.sha(file(work/'run.log', b'ok')))
        file(base/'seal.json', dict(tag='f1', receipt=r.sha(file(work/'done.json', d))))
        self.assertEqual(len(r.weight_record(m, path, {'new'}, tok)), 5)
        with self.assertRaisesRegex(ValueError, '重叠'):
            r.weight_record(m, path, {'train'}, tok)
        file(path, dict(z, bloom=True))
        with self.assertRaisesRegex(ValueError, '权重'):
            r.weight_record(m, path, set(), tok)

    def test_nonempty_argument_contract(self):
        import fit_job
        import rank_job
        h = 'b'*64
        m = 'bloom'
        method = 'digest'
        token = file(self.parent/'tokenizer.json', {})
        wt = file(self.parent/'weights.json', {})
        files = {'output.json': 'a', 'observations.npz': 'b'}
        state = dict(logs={}, files={h: files})
        synthetic_plan(r.E, 'joint', [h])
        file(r.E/'joint/states.json', dict(models={m: state}))
        o = SimpleNamespace(cs=SimpleNamespace(verified=lambda t, m: ({h: dict(files=files)}, {})),
                            folder=lambda _: self.parent,
                            MODELS={model: dict(tokenizer=r.sha(token)) for model in r.K})
        with patch.object(fit_job, 'verify', return_value=wt):
            code, extra, files, entry, args, expected, pin = r.build('b', m, method, o)
        self.assertEqual(set(code), {'relations.py', 'propose.py', 'frames.py', 'soft.py'})
        self.assertEqual(extra, {'tokenizer.json': token, 'weights.json': wt})
        self.assertEqual((entry, args, expected), ('soft.py', ['bloom'], {h+'.json'}))
        self.assertEqual(set(pin), {'lock', 'observations', 'model'})
        self.assertEqual(set(files), {'data/'+h+'/'+n for n in ('input.txt', 'output.json', 'observations.npz')})
        synthetic_plan(r.E, 'numeric', [h])
        file(r.E/'numeric/complete.json', {})
        def inputs(model, kind):
            return {(h if kind == 'test' else 'c'*64): ({'input.txt': token}, {'input.txt': 'abc'})}
        with patch.object(rank_job, 'origin_set', side_effect=inputs):
            a = r.build('a', 'qwen', method, o)
            t = r.build('t', 'qwen', method, o)
        self.assertEqual(a[5], {h+'.json', 'train.json'})
        self.assertEqual(t[5], {h+'.json'})
        self.assertEqual(a[3], 'anchors.py')
        self.assertEqual(t[3], 'trigger_a.py')
        self.assertNotIn('weights.json', a[1])
        self.assertTrue(all(k.startswith('test/') for k in t[2]))


if __name__ == '__main__':
    unittest.main()
