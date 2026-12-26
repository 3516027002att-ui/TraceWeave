"""只在系统临时目录构造虚拟输入。运行 python -B -X utf8 score_b_test.py。"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import tempfile
import unittest
import numpy as np

import score_b as b


def put(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf8')


def load(path):
    return json.loads(path.read_bytes())


class Fixture:
    def __init__(self, work):
        self.root = Path(work)
        self.blind = self.root/'blind'
        self.blind.mkdir()
        (self.root/'text').mkdir()
        self.graph = {}

    def add(self, key, lines, doi=None, extra=False):
        # 每行是正文和逐数说明。字符串表示未对齐，二元组是编号与符号。
        text = '\n'.join(row[0] for row in lines)
        if extra:
            text += '\nUnlisted 9.99.'
        h = hashlib.sha256(text.encode()).hexdigest()
        (self.root/'text'/(h+'.txt')).write_bytes(text.encode())
        paragraphs, rows, references, gold = [], [], [], {}
        offset = 0
        count = Counter()
        for p, (s, records) in enumerate(lines):
            codes = [[a[1], [offset+a.start(), offset+a.end()]]
                     for a in re.finditer(r'H ?(\d+[a-f]?)', s)]
            distinct = {h for h, _ in codes}
            nums = list(re.finditer(r'[−-]?\d+\.\d{2}', s))
            assert len(records) == len(nums)
            items = []
            for num, record in zip(nums, records):
                pos = [offset+num.start(), offset+num.end()]
                x = dict(pos=pos, value=num[0].replace('−', '-'))
                code, y = None, None
                if isinstance(record, str):
                    status = record
                else:
                    code, y = record
                    status = ('conflict' if y is None else 'few_mentioned' if len(distinct) < 2
                              else 'eligible' if code in distinct else 'not_visible')
                    j = len(references)
                    x.update(h=code, y=y, cell=[0, j, 2, 0, len(num[0])], tid='t', decision=1, idcol=0)
                    for v in ([y] if y is not None else [-1, 1]):
                        references.append(dict(h=code, y=v, w=0, row=len(references),
                                               tid='t', hcell=0, cell=1))
                    if y is not None:
                        assert gold.setdefault(code, y) == y
                x['status'] = status
                count[status] += 1
                items.append(x)
                prediction = [code, y] if code in distinct else [None, None]
                rows.append(dict(span=pos, picks={m: prediction for m in b.METHODS}))
            good = [x for x in items if x['status'] == 'eligible']
            paragraphs.append(dict(p=p, span=[offset, offset+len(s)], codes=codes, items=items,
                                   primary=len({x['h'] for x in good}) >= 2,
                                   mixed=len({x['y'] for x in good}) >= 2))
            offset += len(s)+1
        if extra:
            start = text.index('9.99')
            rows.append(dict(span=[start, start+4], picks={m: [None, None] for m in b.METHODS}))
        self.graph[key] = dict(doi=doi or 'fake/'+key, hash=h,
                               table=dict(rows=references, gold=gold),
                               alignment=dict(paragraphs=paragraphs, counts=dict(count)))
        self.save(key, rows)
        return rows

    def save(self, key, rows):
        h = self.graph[key]['hash']
        put(self.blind/(h+'.json'), dict(sha=h, methods=list(b.METHODS), rows=rows))

    def seal(self):
        put(self.root/'private.json', self.graph)
        pin = hashlib.sha256((self.root/'private.json').read_bytes()).hexdigest()
        put(self.root/'plan.json', dict(graph=pin, order=sorted(
            d['hash'] for d in self.graph.values() if 'hash' in d)))

    def run(self, write=True):
        return b.score(self.root, self.blind, 'mock', write)

    def record(self):
        return load(self.root/'mock_b.json')


class TestB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='synthetic_score_b_')
        self.addCleanup(tmp.cleanup)
        self.f = Fixture(tmp.name)

    def test_primary_and_diagnostics(self):
        f = self.f
        data = f.add('d', [
            ('H1 H 2 H1 −0.11 0.22 0.33 0.44 0.55.',
             [('1', 1), ('2', -1), ('1', 1), ('3', 1), ('4', None)]),
            ('H3 H1 0.46 0.47.', [('3', 1), ('1', 1)]),
            ('H1 H2 0.48 0.49.', [('1', 1), ('1', 1)]),
            ('0.51 0.52.', [('1', 1), ('8', -1)]),
            ('H2 0.61.', [('2', -1)]),
            ('0.71 0.72 0.73 0.73 0.74.',
             ['no_table', 'repeat_table', 'repeat_paragraph', 'repeat_paragraph', 'no_decision'])
        ], extra=True)
        # 同一符号不能补错编号。猜到不可见真号也不能计可见编号命中。
        data[0]['picks']['near'] = ['2', 1]
        data[1]['picks']['near'] = [None, -1]
        data[2]['picks']['near'] = ['1', None]
        data[3]['picks']['near'] = ['3', 1]
        data[0]['picks']['syntax'] = ['1', -1]
        data[2]['picks']['linkend'] = [None, None]
        f.save('d', list(reversed(data)))
        f.graph['d']['uses'] = [{'p': 0}, {'p': 0}, {'p': 2}, {'p': 4}]
        f.graph['excluded'] = dict(doi='fake/skip', reason='cap')
        f.seal()
        a = f.run()
        r = f.record()
        self.assertEqual(a, f.run(False))
        self.assertEqual(a['score'], hashlib.sha256((f.root/'mock_b.json').read_bytes()).hexdigest())
        self.assertEqual(r['skip_counts'], {'cap': 1})
        self.assertEqual(r['counts']['extra_rows'], 1)
        self.assertEqual(r['counts']['missing_id'], 3)
        self.assertEqual(r['counts']['eligible_nonprimary'], 2)
        self.assertEqual(r['counts']['items_no_codes'], 7)
        self.assertEqual(r['counts']['missing_row'], 0)
        self.assertEqual(r['docs']['d']['paragraphs'][0]['items'][0]['value'], '-0.11')
        self.assertEqual(len(r['docs']['d']['extra']), 1)
        p = r['reports']['primary']
        self.assertEqual((p['articles'], p['groups'], p['items']), (1, 2, 5))
        self.assertEqual(p['details']['near']['sign_wrong_id'], 1)
        self.assertEqual(p['details']['near']['sign_no_id'], 1)
        self.assertEqual(p['details']['near']['id_no_sign'], 1)
        self.assertEqual(p['details']['syntax']['id_wrong_sign'], 1)
        self.assertEqual(p['projections']['sign']['hits']['near'], 4)
        self.assertEqual(p['projections']['id']['hits']['near'], 3)
        self.assertEqual(p['hits']['near'], 2)
        self.assertEqual(p['full']['linkend'], 1)
        self.assertEqual(p['full']['link12'], 2)
        self.assertEqual(p['main_versus']['near']['group']['plus'], ['d:0'])
        self.assertEqual(len(p['main_versus']['near']['item']['plus']), 3)
        self.assertEqual(r['reports']['primary_all']['full']['near'], 1)
        self.assertEqual(r['reports']['not_visible']['projections']['id']['hits']['near'], 0)
        self.assertEqual(r['reports']['not_visible']['projections']['sign']['hits']['near'], 1)
        for name, n in dict(mixed=3, same=2, single_value=2, reuse=3, repeat_mention=3,
                            regular=2, primary_all=6, primary_with_hidden=4, eligible=7,
                            eligible_nonprimary=2, all_linkable=11, few_mentioned=3,
                            not_visible=1, missing_id=3, no_codes=2, other_paragraph=2,
                            absent_window=1, original_primary=3, unlisted_primary=2,
                            unlisted_linkable=4).items():
            self.assertEqual(r['reports'][name]['items'], n, name)

    def test_missing_row_still_counts_and_doi_weights(self):
        f = self.f
        f.add('x', [('H1 H2 0.10 0.20.', [('1', 1), ('2', -1)])], doi='TEST/P')
        rows = f.add('y', [('H2 H1 0.35 0.45 0.55.', [('2', -1), ('1', 1), ('1', 1)])],
                     doi='test/p')
        f.save('y', rows[:2])
        f.add('z', [('H1 H2 0.61 0.62.', [('1', 1), ('2', -1)])])
        f.seal()
        result = f.run()
        p = result['primary']
        self.assertEqual((p['articles'], p['groups'], p['items']), (2, 3, 7))
        self.assertEqual(p['macro']['link12'], .75)
        self.assertAlmostEqual(p['individual']['link12'], .9)
        self.assertEqual(result['counts']['primary_missing_row'], 1)
        self.assertEqual(f.record()['reports']['primary']['details']['link12']['missing_row'], 1)
        self.assertEqual(p['link12']['ci'], [0., 0.])
        self.assertFalse(result['meets'])

    def test_no_primary_and_tampering(self):
        f = self.f
        rows = f.add('z', [('0.00 alone.', [('1', -1)])])
        f.seal()
        result = f.run()
        self.assertFalse(result['meets'])
        self.assertEqual(result['primary']['groups'], 0)
        self.assertIsNone(result['primary']['link12']['ci'])
        self.assertIsNone(result['primary']['best'])
        before = (f.root/'mock_b.json').read_bytes()
        with self.assertRaises(FileExistsError):
            f.run()
        f.save('z', rows+rows)
        with self.assertRaisesRegex(ValueError, '重复提议'):
            f.run(False)
        rows[0]['picks']['pure12'] = [None, 1]
        f.save('z', rows)
        with self.assertRaisesRegex(ValueError, '重算'):
            f.run(False)
        self.assertEqual(before, (f.root/'mock_b.json').read_bytes())
        put(f.root/'private.json', {})
        with self.assertRaisesRegex(ValueError, '封印'):
            f.run(False)

    def test_sign_only_no_ids_and_no_window(self):
        f = self.f
        f.graph['drop'] = dict(doi='fake/drop', reason='no_prose')
        f.seal()
        self.assertFalse(f.run()['meets'])
        self.assertEqual(f.record()['counts']['selected'], 0)
        with tempfile.TemporaryDirectory(prefix='synthetic_b_sign_') as temp:
            f = Fixture(temp)
            rows = f.add('other', [('Only 0.11 and 0.12.', [('2', -1), ('3', 1)])])
            for row, y in zip(rows, (-1, 1)):
                row['picks']['link12'] = [None, y]
            f.save('other', rows)
            f.seal()
            f.run()
            s = f.record()['reports']['no_codes']
            self.assertEqual(s['projections']['sign']['full']['link12'], 1)
            self.assertEqual(s['full']['link12'], 0)
            self.assertEqual(s['details']['link12']['sign_no_id'], 2)

    def test_invalid_inputs(self):
        f = self.f
        rows = f.add('d', [('H1 H2 0.11 0.12.', [('1', 1), ('2', -1)])])
        f.seal()
        for bad in (['H1', 1], ['1', True], ['1', 0], ['1'], [1, 1]):
            rows[0]['picks']['link12'] = bad
            f.save('d', rows)
            with self.assertRaises(ValueError):
                f.run()
        rows[0]['picks']['link12'] = ['1', 1]
        f.save('d', rows)
        f.graph['d']['alignment']['paragraphs'][0]['primary'] = False
        f.seal()
        with self.assertRaisesRegex(ValueError, '主组'):
            f.run()
        self.assertFalse((f.root/'mock_b.json').exists())

    def test_every_draw_selects_best_and_threshold(self):
        # 两种文字法在前后半样本分别独对，其余三法全错。
        rates = {m: [0.]*6 for m in b.METHODS}
        rates['near'] = [1., 1., 1., 0., 0., 0.]
        rates['syntax'] = [0., 0., 0., 1., 1., 1.]
        rates['link12'] = [1.]*6
        take = np.random.default_rng(241224).integers(6, size=(20000, 6))
        near = (take < 3).mean(1)
        independent = np.quantile(1-np.maximum(near, 1-near), [.025, .975])
        np.testing.assert_allclose(b.interval(rates), independent)
        self.assertNotEqual(b.interval(rates), np.quantile(1-near, [.025, .975]).tolist())
        for n in (14, 15):
            with tempfile.TemporaryDirectory(prefix='synthetic_b_gate_') as temp:
                f = Fixture(temp)
                for i in range(n):
                    key = f'd{i}'
                    rows = f.add(key, [(f'Case {i} H1 H2 0.11 0.12.', [('1', 1), ('2', -1)])])
                    for method in b.TEXT:
                        rows[0]['picks'][method] = [None, None]
                    f.save(key, rows)
                f.seal()
                r = f.run()
                self.assertEqual(r['meets'], n == 15)
                self.assertEqual(r['primary']['link12']['ci'], [1., 1.])
                self.assertEqual(r['primary']['link12']['plus'], n)


if __name__ == '__main__':
    unittest.main()
