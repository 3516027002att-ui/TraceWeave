"""Small CPU-only tests. No corpus, seal, model directory, network or disk writes."""
from types import SimpleNamespace
import copy
import hashlib
import io
import json
from pathlib import PurePosixPath
import unittest
from unittest.mock import patch

import numpy as np
import score_a as sc


class Char:
    def __init__(self, fail=None):
        self.fail = fail

    def encode(self, s, add_special_tokens=False):
        ids = list(map(ord, s))
        if len(s) == self.fail:
            ids[-1] = 0
        return SimpleNamespace(ids=ids, offsets=[(i, i+1) for i in range(len(s))])


def fake():
    s = 'a\t0.11\t0.12\t0.21\t0.22\n\n0.11 and 0.22 end.'
    enc = Char().encode(s)
    n = len(s)
    spans = [[m.start(), m.end(), 'num', m.start(), m.end()-1, m[0]]
             for m in sc.NUMBER.finditer(s)]
    assert len(spans) == 6
    native = dict(ids=enc.ids, offsets=enc.offsets, best=enc.ids[1:]+[0],
                  rank=[1]*(n-1), logp=[-.1]*(n-1))
    z = np.zeros((n, 2))
    arrays = dict(T=np.arange(n), vocab=np.array([49, 50]), z=z)
    edges = [dict(kind='num', src=spans[i][:2], dst=spans[j][:2], key=spans[i][-1],
                  orientation='table_first', group=[7, 'T1'], cell=[0, i+1])
             for i, j in ((0, 4), (3, 5))]
    pick = dict(bounds=[100, 100+n], hash='synthetic', edges=edges)
    proposals = []
    for j, top in enumerate(([], [0], [0, 1], [0, 1], [0, 1], [2, 3])):
        if not j:
            continue
        t = spans[j][0]+2
        z[t-1, int(j == 5)] = 1.
        picks = {k: None for k in sc.ALL}
        picks['nativeend'] = top[-1] if j == 5 else top[0]
        picks['tree'] = top[0]
        proposals.append(dict(t=t, j=j, mode='pre', top=top, picks=picks, has_anchor=j == 5,
                              copied=[0]*len(top), cross=[int(j >= 4)]*len(top),
                              n=j, nids=1 if j < 3 else 2, prior=j-1))
        if j >= 4:
            i = 0 if j == 4 else 3
            proposals.append(dict(t=spans[j][4], j=j, mode='end', top=[i], n=1, nids=1,
                                  prior=j-1, picks={k: i for k in sc.ALL}))
    return dict(name='fake', doc={'doi': 'd'}, pick=pick, s=s, spans=spans, native=native,
                proposals=proposals, arrays=arrays, tk=Char())


def mock_units(n):
    return [dict(doi=str(i), hit={k: k == sc.MAIN for k in sc.ALL}) for i in range(n)]


class TestA(unittest.TestCase):
    def test_score_round_trip_no_files(self):
        store = {}
        class Output(io.BytesIO):
            def __init__(self, path):
                super().__init__()
                self.path = path

            def close(self):
                store[self.path] = self.getvalue()
                super().close()

        class Path(PurePosixPath):
            def read_bytes(self):
                return store[self]

            def exists(self):
                return self in store

            def open(self, mode):
                if mode == 'rb':
                    return io.BytesIO(store[self])
                if mode != 'xb' or self.exists():
                    raise AssertionError('unsafe mode')
                return Output(self)

        def put(path, obj):
            store[path] = json.dumps(obj, ensure_ascii=False).encode()

        x = fake()
        p, root, blind = map(Path, ('numeric', 'root', 'blind'))
        raw = x['s'].encode()
        h = hashlib.sha256(raw).hexdigest()
        x['pick'].update(hash=h, tokens={'qwen': len(raw)})
        x['doc']['picks'] = {sc.MODE: x['pick']}
        put(p/'private.json', {'test': x['doc']})
        put(p/'input.json', dict(graph=sc.sha(p/'private.json'), order=[h],
                                 counts={'base_table_first_n': 2}))
        store[p/'text'/(h+'.txt')] = raw
        put(root/'runs_hold'/'qwen'/h/'output.json', x['native'])
        rd = root/'reads_hold'/'qwen'/h
        with (rd/'read.npz').open('xb') as f:
            np.savez(f, **x['arrays'])
        put(rd/'read.json', dict(sha=sc.sha(rd/'read.npz'), spans=x['spans']))
        put(blind/(h+'.json'), x['proposals'])
        load = np.load
        with patch.object(sc, 'tokenizer', return_value=(Char(), 'mock')), patch.object(
                sc.np, 'load', side_effect=lambda path, **kw: load(io.BytesIO(store[path]), **kw)):
            args = p, root, blind, 'qwen'
            rec = sc.score(*args, True)
            self.assertEqual(rec, sc.score(*args, False))
            self.assertEqual(rec['point']['n'], 2)
            self.assertEqual(rec['group']['n'], 1)
            self.assertFalse(rec['meets'])
            with self.assertRaises(FileExistsError):
                sc.score(*args, True)
            store[p/'qwen_a.json'] = b'{}'
            with self.assertRaises(AssertionError):
                sc.score(*args, False)

    def test_reference_and_groups(self):
        x = fake()
        rows, window = sc.window(**x)
        a, b = rows
        self.assertEqual(a['full_src'], [102, 106])
        self.assertEqual(a['group'], [7, 'T1'])
        self.assertTrue(a['first'] and not b['first'] and b['has_anchor'])
        self.assertTrue(a['primary'] and b['primary'] and b['same_row'])
        self.assertFalse(b['same_piece'] or b['same_col'] or b['hit']['tree'])
        self.assertTrue(b['end']['hit']['tree'])
        summary, groups = sc.summarize(rows, {'synthetic': window})
        self.assertEqual(summary['point']['hits']['nativeend'], 2)
        self.assertEqual(summary['point']['hits']['tree'], 1)
        self.assertEqual(summary['group']['hits']['tree'], 0)
        self.assertEqual(summary['group']['hits']['nativeend'], 1)
        self.assertEqual(groups[0]['members'], [4, 5])
        self.assertEqual(summary['scan']['pre_proposed'], 5)
        self.assertFalse(summary['meets'])
        blob = [summary, groups, rows, window]
        self.assertEqual(json.loads(json.dumps(blob, allow_nan=False)), blob)

    def test_first_dropped_and_end_separate(self):
        x = fake()
        x['tk'] = Char(fail=x['spans'][4][0]+2)
        rows, window = sc.window(**x)
        a, b = rows
        self.assertEqual(a['why'], 'prefix')
        self.assertFalse(a['hit']['nativeend'] or b['first'])
        self.assertTrue(a['end']['hit']['nativeend'] and b['primary'])
        summary, groups = sc.summarize(rows, {'synthetic': window})
        self.assertEqual(summary['group']['n'], 0)
        self.assertEqual(groups[0]['members'], [5])
        self.assertEqual(summary['diagnostic']['group']['reduced_to_one']['n'], 1)
        self.assertEqual(summary['diagnostic']['group']['complete_multi']['hits']['nativeend'], 0)

    def test_wrong_piece_not_removed(self):
        x = fake()
        t = x['spans'][5][0]+2
        x['arrays']['z'][t-1] = [1., 0.]
        q = next(r for r in x['proposals'] if r['mode'] == 'pre' and r['j'] == 5)
        q.update(top=[0, 1, 4], copied=[0]*3, cross=[1, 1, 0], picks={k: 0 for k in sc.ALL})
        x['native']['best'][t-1] = ord('1')
        b = sc.window(**x)[0][1]
        self.assertTrue(b['primary'])
        self.assertFalse(b['correct_top'] or b['vocab_top'] or any(b['hit'].values()))

    def test_missing_and_tampered(self):
        x = fake()
        x['proposals'] = [q for q in x['proposals'] if (q['mode'], q['j']) != ('pre', 4)]
        rows, win = sc.window(**x)
        self.assertEqual(rows[0]['why'], 'no_candidate')
        self.assertFalse(sc.summarize(rows, {'synthetic': win})[0]['coverage'])
        x = fake()
        x['proposals'][0]['top'] = [1]
        with self.assertRaises(AssertionError):
            sc.window(**x)
        x = fake()
        del x['proposals'][0]['picks']['native']
        with self.assertRaises(AssertionError):
            sc.window(**x)

    def test_rebuilt_ties(self):
        z = np.array([[2., 2.-sc.EPS/2]])
        args = ([0, 1, 2], {0: 11, 1: 12, 2: 12}, 1, z, {0: 0}, {11: 0, 12: 1})
        self.assertEqual(sc.top_pool(*args)[0], [0, 1, 2])
        z[0, 1] = 2.-2*sc.EPS
        self.assertEqual(sc.top_pool(*args)[0], [0])

    def test_inference(self):
        self.assertFalse(sc.stats([], True)['meets'])
        self.assertFalse(sc.stats(mock_units(19), True)['meets'])
        rows = mock_units(20)
        self.assertTrue(sc.stats(rows, True)['meets'])
        for u in rows:
            u['hit']['native'] = True
        out = sc.stats(rows, True)
        self.assertFalse(out['meets'])
        self.assertEqual(out['vs_max'], [0., 0.])
        self.assertEqual(out['comparisons'][sc.MAIN]['vs_old'], [1., 1.])
        extra = copy.deepcopy(rows[0])
        extra['hit'][sc.MAIN] = False
        self.assertAlmostEqual(sc.stats(rows+[extra])['macro'][sc.MAIN], .975)

    def test_draw_specific_strongest(self):
        rows = mock_units(20)
        for i, r in enumerate(rows):
            r['hit']['anchor' if i < 10 else 'native'] = True
        out = sc.stats(rows, True)
        sampled = np.random.default_rng(241224).integers(20, size=(20000, 20))
        before = np.array([str(i) for i in range(20)])
        share = (np.sort(before).astype(int)[sampled] < 10).mean(1)
        expected = np.quantile(1-np.maximum(share, 1-share), [.025, .975])
        np.testing.assert_allclose(out['vs_max'], expected)

    def test_no_control_cannot_pass(self):
        rows, win = sc.window(**fake())
        pool = []
        for i in range(20):
            for row in copy.deepcopy(rows):
                row.update(doi=str(i), h=str(i))
                for key in sc.TEXT:
                    row['picks'][key] = None
                    row['hit'][key] = False
                pool.append(row)
        report = sc.summarize(pool, {'synthetic': win})[0]
        self.assertEqual(report['point']['vs_max'], [1., 1.])
        self.assertFalse(report['meets'] or report['group']['control_available'])


if __name__ == '__main__':
    unittest.main()
