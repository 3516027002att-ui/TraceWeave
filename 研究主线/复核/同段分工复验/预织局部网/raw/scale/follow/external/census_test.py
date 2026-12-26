"""Tests only. Compare with in-memory weave on synthetic XML and earlier papers."""
import copy
import io
import json
from pathlib import PurePosixPath
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import census as c
import weave as w
from weave_test import TK, REC, PAR, TAB


def fixture(body, name='x', rec=REC, tk=TK):
    root = ET.fromstring('<article><body>'+body+'</body></article>') if isinstance(body,str) else body
    copy0 = copy.deepcopy(root)
    w.xml_view(copy0)
    packed,coverage = w.choose_b(name,rec,copy0,tk)
    docs = {k:q for k,(q,_) in packed.items()}
    by_hash = {q['hash']:s for q,s in packed.values()}
    return [name,root,coverage,json.loads(json.dumps(docs)),tk,by_hash.__getitem__]


class Audit(unittest.TestCase):
    def verify(self,data):
        result = c.paper(*data)
        self.assertEqual(result['issues'],[])
        self.assertEqual(result,json.loads(json.dumps(result,allow_nan=False)))
        return result

    def test_plain(self):
        r = self.verify(fixture(TAB+PAR))
        self.assertEqual(r['counts']['included_primary'],1)
        self.assertEqual(r['counts']['included_mixed'],1)

    def test_namespace_whitespace_and_ordinal(self):
        table = TAB.replace('<table>','<table xmlns="http://www.w3.org/1999/xhtml">')
        table = table.replace('<alternatives>','<alternatives><caption><p>not retained</p></caption>')
        table = table.replace('0.11','  0.11\t')
        r = self.verify(fixture(table+PAR+PAR))
        self.assertEqual(r['locations']['0.11'],[[0,0,2,2,6]])
        self.assertEqual(r['layout']['detached'],[0])
        self.assertEqual([x['xml_p'] for x in r['rows']],[1,2])
        self.assertEqual(r['counts']['cell_whitespace_adjustments'],2)

    def test_omissions_and_boundaries(self):
        data = fixture(TAB+PAR+'<fig id="e"><caption><p>unknown</p></caption></fig>'+PAR)
        doc = data[3]['x_01']
        group = doc['alignment']['paragraphs'][0]
        group['items'][0]['cell'][-1] += 1
        group['items'].pop()
        data[3].pop('x_02')
        doc['bounds'][1] += 12
        data[2]['ledger'][0]['xml_p'] = 9
        issue = c.paper(*data)['issues']
        fields = [v['field'] for v in issue]
        self.assertIn('ledger',fields)
        self.assertIn('foreign_block',fields)
        self.assertIn('missing_window',fields)
        self.assertEqual(fields.count('number'),2)

    def test_full_denominator(self):
        xml = (TAB+'<p>H1, .11 or - 0.12</p><p>H1 and H2, 0.11, 0.11.</p>'
               '<p>H1 0.22.</p><p>H3 and H4, 0.22.</p>'
               '<fn><p>H1 H2 0.22</p></fn><p>host '+PAR+'</p>'+PAR)
        r = self.verify(fixture(xml))
        self.assertEqual(r['counts']['candidates_paragraphs'],3)
        self.assertEqual(r['number_status']['all_body']['repeat_paragraph'],2)
        self.assertEqual(r['number_status']['all_body']['not_visible'],1)
        self.assertEqual(r['statuses']['inside_fn'],1)
        self.assertEqual(r['statuses']['inside_paragraph'],1)
        self.assertEqual(r['counts']['blocked_apparent_candidates'],3)
        self.assertGreater(r['counts']['all_body_broader'],0)

    def test_conflict_and_repetition(self):
        tab2 = TAB.replace('id="t1"','id="t2"').replace('supported','rejected').replace('0.11','0.31')
        r = self.verify(fixture(TAB+tab2+PAR))
        self.assertEqual(r['table']['conflicts'],['1'])
        self.assertEqual(r['number_status']['candidates']['conflict'],1)
        self.assertEqual(r['number_status']['candidates']['repeat_table'],1)
        self.assertEqual(r['counts']['candidates_primary'],0)

    def test_window_limit_and_long(self):
        xml = TAB+(PAR+'<fig/>')*5+'<p>H1 H2 0.11 0.22 '+('x'*2200)+'</p>'
        r = self.verify(fixture(xml))
        self.assertEqual(r['counts']['included_primary'],4)
        self.assertEqual(r['counts']['candidates_primary'],6)
        self.assertEqual(r['statuses']['too_long'],1)
        self.assertEqual(r['statuses']['window_cap'],1)

    def test_doi(self):
        numeric = {1:dict(doi='a',picks={'base_table_first':dict(bounds=[2,6],hash='A')}),
                   2:dict(doi='b',picks={})}
        windows = {'a1':dict(doi='a',bounds=[1,3],hash='B'),
                   'a2':dict(doi='a',bounds=[6,7],hash='C'),
                   'b':dict(doi='b',bounds=[0,3],hash='D')}
        q = c.shared(numeric,windows)
        self.assertEqual([q[k] for k in ('a','b','common','union','overlap_doi','overlap_windows')],
                         [1,2,1,2,1,1])

    def test_old_articles(self):
        tk,_ = c.codecs()
        for name in ('e00','e130','h30','e138','e116'):
            file = c.P.parent/'raw'/(name+'.xml')
            root = ET.parse(file).getroot()
            doi = root.findtext('front/article-meta/article-id[@pub-id-type="doi"]').strip().casefold()
            rec = dict(doi=doi,path=file.relative_to(c.D).as_posix(),source=c.sha(file))
            self.verify(fixture(root,name,rec,tk))

    def test_synthetic_manifest_and_hash(self):
        store = {}
        class MemPath(PurePosixPath):
            def open(self, mode):
                self_mode = mode
                if self_mode != 'rb':
                    raise AssertionError('no disk writes')
                return io.BytesIO(store[self])
            def read_bytes(self):
                return store[self]
            def glob(self,pattern):
                return [f for f in store if f.parent==self and f.match(pattern)]

        p = MemPath('fixture')
        def put(name,obj):
            f = p/name
            store[f] = json.dumps(obj).encode()
            return c.sha(f)

        name,root,ledger,docs,tk,fetch = fixture(TAB+PAR)
        front = ET.fromstring('<front><article-meta><article-id pub-id-type="doi">10.test</article-id></article-meta></front>')
        root.insert(0,front)
        store[p/'mock.xml'] = ET.tostring(root)
        source = c.sha(p/'mock.xml')
        src = put('sources.json',{'x':dict(doi='10.test',path='mock.xml',source=source)})
        lock = put('source_lock.json',{'source':src})
        pre = put('pre.json',{})
        a = put('numeric/private.json',{'x':dict(doi='10.test',xml=source,picks={})})
        put('numeric/input.json',dict(pre=pre,graph=a,source=lock))
        d = docs['x_01']
        d.update(doi='10.test',path='mock.xml',source=source)
        store[p/'joint/text'/(d['hash']+'.txt')] = fetch(d['hash']).encode()
        b = put('joint/private.json',docs)
        cov = put('joint/coverage.json',dict(papers={'x':ledger},counts=dict(eligible_paragraphs=1,
                  primary_paragraphs=1),status=dict(included=1)))
        put('joint/plan.json',dict(pre=pre,graph=b,source=lock,coverage=cov,order=[d['hash']],
                                   tokens=d['n'],included=1))
        with patch.object(c,'P',p), patch.object(c,'D',p), patch.object(c,'codecs',return_value=(tk,{})), \
                patch.object(c.ET,'parse',side_effect=lambda f: ET.ElementTree(ET.fromstring(store[f]))):
            out = c.inspect()
        self.assertEqual(out['issues'],[])
        self.assertEqual(out['counts']['included_primary'],1)
        self.assertEqual(out,json.loads(json.dumps(out)))


if __name__ == '__main__':
    unittest.main()
