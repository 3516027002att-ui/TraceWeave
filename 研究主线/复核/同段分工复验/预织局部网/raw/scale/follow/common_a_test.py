"""Run with python -B common_a_test.py. Synthetic rows and in-memory paths only."""
import copy
import io
import json
from pathlib import PurePosixPath
import unittest

import common_a as ca
import score_a as sc


def sample(count=1):
    docs, scores = {}, {}
    for i in range(count):
        edges = [dict(src=[k*5, k*5+4], dst=[50+k*5, 54+k*5],
                      orientation='table_first', group=[4, 'T1'], cell=[k, 2],
                      earlier_whole=k+int(i % 2 == 0)) for k in range(5)]
        docs[str(i)] = dict(doi='d'+str(i), picks={
            sc.MODE: dict(hash='h'+str(i), bounds=[20, 130], edges=edges)})
    for model, omit in [('qwen', 3), ('dec', 2)]:
        rows = []
        for ref in ca.references(docs).values():
            k = ref['order']
            included = k != omit and k != 4
            hit = {name: False for name in sc.ALL}
            hit.update(native=k == 0, nativeend=k == 1, tree=(model == 'dec' and k == 1))
            row = dict(ref, i=k, j=k+5, primary=included, valid=True, value='0.22',
                       src_value='0.22', top=[0, 1] if included else [0], variants=2,
                       excluded=None if included else 'single_address', hit=hit,
                       picks={name: k if yes else None for name, yes in hit.items()},
                       correct_top=True, vocab_top=False, piece=25)
            rows.append(row)
        groups = sc.group_units(rows)
        summary = dict(point=sc.stats([r for r in rows if r['primary']], True),
                       group=sc.stats([g for g in groups if g['n'] >= 2], True))
        scores[model] = dict(model=model, main=sc.MAIN, controls=list(sc.TEXT), source='code',
                             input='manifest', rows=rows[::-1] if model == 'dec' else rows, summary=summary)
    return docs, scores


class CommonTests(unittest.TestCase):
    def test_subsets_and_whole_first(self):
        docs, scores = sample(6)
        res = ca.analyze(docs, scores)
        self.assertEqual(res['common']['n'], 12)
        self.assertEqual(res['neither']['n'], 6)
        self.assertEqual(res['own']['qwen']['only']['n'], 6)
        self.assertEqual(res['own']['dec']['only']['n'], 6)
        self.assertEqual(len(res['common']['false_first']), 3)
        self.assertEqual(res['metrics']['whole_first']['n'], 3)
        self.assertEqual(res['metrics']['whole_later']['n'], 9)
        point = res['metrics']['point']
        self.assertEqual(point['shared'], 'native')
        self.assertEqual(point['by']['dec']['best'], 'tree')
        for model in scores:
            stat = point['by'][model]['paired']['native']
            self.assertEqual(stat['ci'], [0., 0.])
            self.assertEqual(stat['transitions']['within']['offset'], 6)
            self.assertEqual(stat['transitions']['net'], 0)
            self.assertEqual(res['metrics']['group']['by'][model]['hits']['nativeend'], 0)
        later = res['metrics']['whole_later']['by']['dec']
        self.assertEqual(later['macro']['nativeend'], .75)
        self.assertEqual(later['macro']['native'], .25)
        self.assertEqual(later['paired']['native']['gap'], .50)
        self.assertIsNone(res['metrics']['whole_first']['by']['dec']['vs_max'])
        self.assertEqual(json.loads(json.dumps(res, allow_nan=False)), res)

    def test_reject_mismatch(self):
        docs, scores = sample()
        for field in ('cell', 'i', 'first', 'order', 'h', 'full_dst', 'full_src'):
            altered = copy.deepcopy(scores)
            altered['qwen']['rows'][0][field] = [-1, -1]
            with self.assertRaises(AssertionError):
                ca.align(docs, altered)
        docs['0']['picks'][sc.MODE]['edges'][0]['earlier_whole'] = 2
        with self.assertRaises(AssertionError):
            ca.references(docs)
        docs, scores = sample()
        scores['dec']['rows'].pop()
        with self.assertRaises(AssertionError):
            ca.align(docs, scores)

    def test_empty(self):
        r = ca.analyze(*sample(0))
        self.assertEqual(r['common']['multi'], 0)
        self.assertIsNone(r['metrics']['point']['shared'])

    def test_write_check(self):
        store = {}
        class Buffer(io.BytesIO):
            def close(self):
                store[dest] = self.getvalue()
                super().close()
        class MemoryPath(PurePosixPath):
            def read_bytes(self):
                return store[self]
            def exists(self):
                return self in store
            def open(self, mode):
                if mode == 'rb':
                    return io.BytesIO(store[self])
                if mode != 'xb' or self in store or self != dest:
                    raise AssertionError('unexpected write')
                return Buffer()
        docs, scores = sample()
        p = MemoryPath('fake')
        dest = p/'common_a.json'
        store[p/'private.json'] = json.dumps(docs).encode()
        for model, r in scores.items():
            r['graph'] = ca.sha(p/'private.json')
            store[p/(model+'_a.json')] = json.dumps(r).encode()
        out = ca.compute(p, list(scores), True)
        self.assertEqual(out, ca.compute(p, list(scores), False))
        with self.assertRaises(FileExistsError):
            ca.compute(p, list(scores), True)
        store[dest] = b'{}'
        with self.assertRaises(AssertionError):
            ca.compute(p, list(scores), False)


if __name__ == '__main__':
    unittest.main()
