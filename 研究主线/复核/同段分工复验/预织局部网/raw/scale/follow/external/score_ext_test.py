"""纯内存外刊 B 自测。运行 python -B -X utf8 score_ext_test.py。"""
from collections import Counter
from pathlib import PurePosixPath
from unittest.mock import patch
import hashlib
import io
import json
import re
import unittest

import numpy as np
import score_ext as s


def dump(obj):
    return json.dumps(obj, ensure_ascii=False).encode()


def pin(raw):
    return hashlib.sha256(raw).hexdigest()


class Memory(PurePosixPath):
    """只模拟本测试用到的那几个路径操作。"""
    content = {}

    def exists(self):
        return str(self) in self.content

    def read_bytes(self):
        return self.content[str(self)]

    def open(self, mode):
        if mode == 'rb':
            return io.BytesIO(self.read_bytes())
        if mode != 'xb':
            raise AssertionError(mode)
        if self.exists():
            raise FileExistsError(self)
        path = str(self)
        class Sink(io.BytesIO):
            def close(inner):
                if not inner.closed:
                    Memory.content[path] = inner.getvalue()
                super().close()
        return Sink()


class Synthetic:
    def __init__(self):
        self.docs = {}
        self.blind = {}
        self.text = {}

    def add(self, name, doi, p, ids=('1', '2'), gold=('1', '2'), same_pack=False,
            unresolved=False, reverse=False):
        text = ' '.join(['Window', name, *['H'+x for x in ids],
                         *['0.'+str(20+i) for i in range(len(gold))]])+'.'
        h = pin(text.encode())
        self.text[h] = text.encode()
        def truth(code):
            return 1 if code == '1' else -1
        M = [dict(h=a[1], line=[0, len(text)], span=list(a.span()),
                  decisions={'linked': [None if unresolved and a[1] == '2' else truth(a[1]), []]})
             for a in re.finditer(r'H(\d+)', text)]
        golds = {a: truth(a) for a in set(gold)}
        ref, items, rows, clusters = [], [], [], []
        numeric = list(s.B.NUM.finditer(text))
        for j, a in enumerate(numeric):
            code = gold[j]
            ref.append(dict(w=0, row=j, h=code, y=truth(code), tid='t', cell=2, hcell=0))
            status = ('few_mentioned' if len(set(ids)) < 2 else
                      'not_visible' if code not in ids else 'eligible')
            items.append(dict(value=a[0], pos=list(a.span()), h=code, y=truth(code), tid='t',
                              cell=[0, j, 1, 0, 4], decision=2, idcol=0, status=status))
            if not same_pack or not j:
                candidates = {str(i): {'grade': [0], 'distance': i+1, '12': .5-i, 'end': .4-i}
                              for i in range(len(M))}
                clusters.append(dict(candidates=candidates, members=[]))
            clusters[-1]['members'].append(j)
            old = [ids[0], M[0]['decisions']['linked'][0]] if ids else [None, None]
            picks = {method: old[:] for method in s.ORIGINAL}
            scores = {}
            for method in s.SOFT:
                target = code if method == 'softhidden' and not reverse else (ids[0] if ids else None)
                scores[method] = [[i, float(x['h'] == target)] for i, x in enumerate(M)]
                if target in ids:
                    picks[method] = [target, M[ids.index(target)]['decisions']['linked'][0]]
                elif not ids or len(set(ids)) > 1:
                    picks[method] = [None, None]
                else:
                    picks[method] = old[:]
            rows.append(dict(span=list(a.span()), cluster=len(clusters)-1, picks=picks, scores=scores))
        good = [x for x in items if x['status'] == 'eligible']
        para = dict(p=p, span=[0, len(text)], codes=[[x['h'], x['span']] for x in M],
                    items=items, primary=len({x['h'] for x in good}) >= 2,
                    mixed=len({x['y'] for x in good}) >= 2)
        self.docs[name] = dict(doi=doi, hash=h, uses=[], table=dict(rows=ref, gold=golds),
                               alignment=dict(paragraphs=[para],
                                              counts=dict(Counter(x['status'] for x in items))))
        data = self.blind[h] = dict(sha=h, methods=list(s.METHODS), rows=rows, mentions=M,
                                    clusters=clusters)
        return data

    def install(self):
        fs = Memory.content = {}
        fs['p/private.json'] = dump(self.docs)
        fs['p/plan.json'] = dump(dict(order=sorted(self.text), graph=pin(fs['p/private.json'])))
        for h in self.text:
            fs['p/text/'+h+'.txt'] = self.text[h]
            fs['blind/'+h+'.json'] = dump(self.blind[h])

    def run(self):
        return s.evaluate(self.docs, {'order': sorted(self.text)},
                          lambda h: (self.text[h], dump(self.blind[h])))


class TestExternal(unittest.TestCase):
    def setUp(self):
        self.f = Synthetic()

    def test_multi_window_same_doi_and_io(self):
        f = self.f
        f.add('a', 'fake/A', 4, ids=('1', '1', '2'), same_pack=True)
        f.add('b', 'FAKE/a', 7, reverse=True)
        f.add('c', 'fake/c', 4)
        f.install()
        with patch.object(s, 'Path', Memory):
            summary = s.score('p', 'blind', 'model', True)
            self.assertEqual(summary, s.score('p', 'blind', 'model', False))
            with self.assertRaises(FileExistsError):
                s.score('p', 'blind', 'model', True)
            body = Memory.content['p/model_b.json']
            self.assertEqual(summary['score'], pin(body))
            Memory.content['p/model_b.json'] = body+b' '
            with self.assertRaisesRegex(ValueError, '重算'):
                s.score('p', 'blind', 'model', False)
            Memory.content['p/private.json'] += b' '
            with self.assertRaisesRegex(ValueError, '封印'):
                s.score('p', 'blind', 'model', False)
        r = json.loads(body)
        a = r['reports']['primary']
        self.assertEqual((a['articles'], a['groups'], a['items']), (2, 3, 6))
        self.assertEqual(a['macro'][s.MAIN], .75)
        self.assertEqual(a['individual'][s.MAIN], .875)
        self.assertEqual(r['counts']['multi_window'], 1)
        d = r['diagnostics']['primary']
        self.assertEqual(d['correct']['triple'][s.MAIN]['paper'], ['fake/c'])
        self.assertEqual(d['ceilings']['triple']['all']['counts']['group'], 3)
        old = d['ceilings']['triple']['link12']
        self.assertEqual((old['counts']['item'], old['max_joint_hits']), (6, 5))
        self.assertEqual(len(old['independent_groups']), 3)
        self.assertEqual(old['group'], ['b:7', 'c:4'])
        self.assertEqual(old['paper'], ['fake/c'])
        self.assertEqual(len(old['pack_conflicts']), 1)
        cats = d['transitions']['triple']['softhidden_vs_softnative']
        self.assertEqual(cats['group']['counts']['gain'], 2)
        self.assertEqual(cats['paper']['counts']['gain'], 1)
        self.assertEqual(cats['group']['counts']['unchanged'], 1)
        f.docs['b']['alignment']['paragraphs'][0]['p'] = 4
        with self.assertRaisesRegex(ValueError, '重复入窗'):
            f.run()

    def test_ties_repeated_mention_and_empty(self):
        f = self.f
        data = f.add('z', 'fake/z', 1, ids=('1', '1', '2'))
        f.add('none', 'fake/n', 2, ids=())
        f.add('one', 'fake/one', 3, ids=('1',), gold=('1',))
        row = data['rows'][0]
        row['scores'][s.MAIN] = [[2, -s.EPS], [1, 0.], [0, -10.]]
        row['picks'][s.MAIN] = [None, None]
        r = f.run()
        self.assertEqual(r['counts']['soft_ties'], 1)
        self.assertEqual(r['counts']['no_candidate'], 2)
        self.assertEqual(r['reports']['no_codes']['items'], 2)
        t = r['diagnostics']['primary']['transitions']['id']['softhidden_vs_linked']
        self.assertEqual(t['item']['counts']['abstain'], 1)
        self.assertEqual(t['item']['counts']['minus'], 1)
        row['scores'][s.MAIN][0][1] = -1.01*s.EPS
        row['picks'][s.MAIN] = ['1', 1]
        self.assertEqual(f.run()['counts']['soft_ties'], 0)
        row['scores'][s.MAIN] = [[0, 1.], [1, 1.], [2, 0.]]
        self.assertEqual(f.run()['counts']['soft_ties'], 0)
        row['picks'][s.MAIN] = ['1', -1]
        with self.assertRaisesRegex(ValueError, 'linked'):
            f.run()

    def test_layer_and_sign_bounds(self):
        f = self.f
        data = f.add('z', 'fake/z', 1, unresolved=True)
        data['clusters'][0]['candidates']['1']['grade'] = [2]
        data['clusters'][0]['candidates']['0']['12'] = None
        data['rows'][0]['picks']['link12'] = ['2', None]
        data['clusters'][1]['candidates']['1']['grade'] = [1]
        d = f.run()['diagnostics']['primary']
        self.assertEqual(d['ceilings']['id']['grade']['counts']['item'], 1)
        self.assertEqual(d['ceilings']['id']['link12']['counts']['item'], 0)
        self.assertEqual(d['ceilings']['id']['all']['counts']['item'], 2)
        self.assertEqual(d['ceilings']['triple']['all']['counts']['item'], 1)
        self.assertEqual(d['correct']['id'][s.MAIN]['counts']['group'], 1)
        self.assertEqual(d['correct']['triple'][s.MAIN]['counts']['group'], 0)
        self.assertEqual(d['transitions']['id']['link12_vs_linked']['item']['counts']['zero'], 2)

    def test_invalid_scores(self):
        data = self.f.add('test', 'fake/bad', 7)
        row = data['rows'][0]
        for scores in ([[0, .2]], [[0, .2], [0, .2]], [[0, .2], [2, .1]],
                       [[0, .2], [1, float('nan')]], [[0, .2], [1, float('inf')]],
                       [[False, 1.], [1, 0.]], [[0, .1], [1, .2]]):
            with self.subTest(scores=scores):
                row['scores']['softnative'] = scores
                with self.assertRaises(ValueError):
                    self.f.run()

    def test_minimum_and_competition(self):
        for i in range(19):
            self.f.add('d'+str(i), 'fake/'+str(i), 2)
        self.assertFalse(self.f.run()['meets'])
        data = self.f.add('d19', 'fake/19', 2)
        record = self.f.run()
        self.assertTrue(record['meets'])
        self.assertEqual(record['reports']['primary'][s.MAIN]['ci'], [1., 1.])
        # 第七个对照与主法一致时，严格下界不能通过。
        for x in self.f.blind.values():
            for row in x['rows']:
                row['scores']['softnative'] = row['scores'][s.MAIN]
                row['picks']['softnative'] = row['picks'][s.MAIN]
        result = self.f.run()
        self.assertFalse(result['meets'])
        self.assertEqual(result['reports']['primary']['best'], 'softnative')
        self.assertEqual(result['reports']['primary'][s.MAIN]['ci'], [0., 0.])
        rates = {m: [0.]*6 for m in s.METHODS}
        rates[s.MAIN] = [1.]*6
        rates['softtext'] = [1.]*3+[0.]*3
        rates['softnative'] = [0.]*3+[1.]*3
        picks = np.random.default_rng(241224).integers(6, size=(20000, 6))
        q = (picks < 3).mean(1)
        np.testing.assert_allclose(s.B.interval(rates), np.quantile(1-np.maximum(q, 1-q), [.025, .975]))

    def test_no_primary_and_missing(self):
        self.assertFalse(self.f.run()['meets'])
        data = self.f.add('m', 'fake/missing', 3)
        data['rows'].pop()
        data['clusters'].pop()
        r = self.f.run()
        self.assertEqual(r['counts']['primary_missing_row'], 1)
        self.assertEqual(r['reports']['primary']['items'], 2)
        self.assertEqual(r['reports']['primary']['full'][s.MAIN], 0)


if __name__ == '__main__':
    unittest.main()
