"""Synthetic XML and explicitly named older papers only. Never opens new journal material."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import xml.etree.ElementTree as ET

import weave as w


class Char:
    def __init__(self, ratio=1):
        self.ratio = ratio

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(range(len(text)*self.ratio)),
                               offsets=[(i,i+1) for i in range(len(text)) for _ in range(self.ratio)])


TK = {m:Char() for m in w.g.K}
TEST = Path(__file__).resolve()
# Within a synthetic test, the parser adapter supplies an in-memory element tree.
# The file argument is this test itself, so upstream file identity checks still run.
REC = dict(doi='10.test/synthetic', source=w.sha(TEST), path=TEST.relative_to(w.g.D).as_posix())
PAR = '<p>H1 and H2 were tested, 0.11 and 0.22.</p>'
TAB = ('<table-wrap id="t1"><alternatives><table><tbody>'
       '<tr><td>H1</td><td>supported</td><td>0.11</td></tr>'
       '<tr><td>H2</td><td>rejected</td><td>0.22</td></tr>'
       '</tbody></table></alternatives></table-wrap>')


def tree(body):
    return ET.fromstring('<article><body>'+body+'</body></article>')


def build(text, tk=TK):
    root = tree(text)
    w.xml_view(root)
    return w.choose_b('w004', REC, root, tk)


class WeaveTest(unittest.TestCase):
    def test_plain_and_namespaced_alternatives(self):
        para = '<p><xref ref-type="table" rid="t1">Table 1</xref> H1 0.11, H2 0.22.</p>'
        outputs = []
        for table in (TAB,TAB.replace('<table>', '<table xmlns="'+w.HTML+'">')):
            root = tree(table+para)
            info = w.xml_view(root)
            self.assertEqual(bool(info['xhtml']), 'xmlns' in table)
            self.assertEqual(info['alternatives'], 1)
            a, text = w.choose_a(REC, root, TK)
            self.assertEqual(a['whole_edges'], 2)
            self.assertEqual([e['earlier_whole'] for e in a['picks'][w.MODE]['edges']], [0,1])
            b = w.choose_b('w004', REC, root, TK)[0]['w004_01'][0]
            self.assertTrue(b['alignment']['paragraphs'][0]['mixed'])
            outputs.append((a, text, b))
        self.assertEqual(outputs[0], outputs[1])

    def test_unlabeled_and_bridges(self):
        bridge = '<p>No codes here 4.56.</p><title>Title</title>'
        raw = PAR+bridge+PAR
        q, coverage = build(raw)
        obj, s = q['w004_01']
        self.assertIn('4.56.\nTitle\n', s)
        self.assertEqual(len(obj['uses']), 4)
        self.assertEqual(obj['table']['gold'], {})
        self.assertEqual(obj['alignment']['counts']['no_table'], 5)
        self.assertEqual(coverage['ledger'][1]['status'], 'no_code')
        self.assertEqual(coverage['ledger'][1]['covered'], 1)
        alt = build(TAB+raw)[0]['w004_01']
        self.assertEqual(alt[1], s)
        self.assertEqual(alt[0]['n'], obj['n'])

    def test_nested_figures_and_notes(self):
        for blocked in ('<fig id="F"><caption>'+PAR+'</caption></fig>',
                        '<fn>'+PAR+'</fn>', '<notes>'+PAR+'</notes>',
                        '<p>outside '+PAR+'</p>', '<p>inside '+TAB+'</p>',
                        '<p>foo<fn>0.45</fn>H1 H2 0.21</p>'):
            result, ledger = build(PAR+blocked+PAR)
            self.assertEqual(len(result), 2)
            self.assertEqual(ledger['candidates'],2)
            self.assertEqual(result['w004_01'][1], result['w004_02'][1])

    def test_numeric_and_subids(self):
        text = ('<p>H1 and H1 0.11</p><p>H1(a) H2-1 0.11</p><p>H1 H2 .11 0.1</p>'
                '<p>H1a H2b 0.11</p>')
        result, ledger = build(text)
        self.assertEqual([r['status'] for r in ledger['ledger']],
                         ['one_code','no_code','no_decimal','included'])
        self.assertEqual(result['w004_01'][0]['selected'], [3])

    def test_overlength_and_cap(self):
        long = '<p>H1 and H2 0.11 '+('x'*1050)+'</p>'
        tk = dict(TK, bloom=Char(2))
        selected, detail = build(long+('<fig/>'+PAR)*5, tk)
        self.assertEqual(len(selected), 4)
        self.assertEqual([r['status'] for r in detail['ledger']],
                         ['too_long']+['included']*4+['window_cap'])
        self.assertTrue(all(max(obj['n'].values()) <= 2048 for obj, _ in selected.values()))

    def test_latest_fitting_endpoint(self):
        selected, detail = build(PAR+'<p>'+('x'*1750)+'</p>'+PAR+'<p>'+('x'*320)+'</p>'+PAR)
        self.assertEqual([r['paragraphs'] for r in detail['windows']], [[0,2],[4]])
        self.assertEqual(selected['w004_02'][0]['bounds'][0], detail['ledger'][4]['bounds'][0])

    def test_collect_dedup_and_no_label_filter(self):
        root = tree(PAR+'<fig/>'+PAR)
        docs = dict(w004=REC)
        with patch.object(w, 'inspect_source', return_value=(root, w.xml_view(root))):
            private, report, texts, totals = w.collect('b', docs, TK)
        self.assertEqual(len(private), 2)
        self.assertEqual(len(texts),1)
        self.assertEqual(report['counts']['unique_windows'],1)
        self.assertEqual(totals['qwen'], len(next(iter(texts.values()))))

    def test_unusual_layout_and_nested_a(self):
        root = tree('<table-wrap id="t"><table xmlns="urn:other"><tr/></table></table-wrap>')
        info = w.xml_view(root)
        self.assertEqual(info['layout'][0]['reason'], 'unsupported_table')
        root = tree('<p>Before'+TAB+'</p>'+PAR)
        a, text = w.choose_a(REC, root, TK)
        self.assertEqual(a['reason'], 'nested')
        self.assertIsNone(text)

    def test_unreadable_table_does_not_drop_prose(self):
        root = tree('<table-wrap id="t"><table xmlns="urn:unknown"><tr/></table></table-wrap>'+PAR)
        info = w.xml_view(root)
        with patch.object(w, 'inspect_source', return_value=(root, info)):
            a, summary, _, _ = w.collect('a', {'w001': REC}, TK)
            b, _, _, _ = w.collect('b', {'w001': REC}, TK)
        self.assertEqual(a['w001']['reason'], 'few')
        self.assertEqual(summary['papers']['w001']['format']['layout'][0]['exception'],None)
        self.assertIn('w001_01', b)

    def test_duplicate_xml_id_stays_traceable(self):
        root = tree(TAB+TAB+PAR)
        with patch.object(w, 'inspect_source', return_value=(root, w.xml_view(root))):
            a, summary, _, _ = w.collect('a', {'w001':REC}, TK)
            b, prose, _, _ = w.collect('b', {'w001':REC}, TK)
        error = summary['papers']['w001']['error']
        self.assertEqual(error['exception'],'AssertionError')
        self.assertEqual(error['location'][0],'corpus.py')
        self.assertEqual(error['layout'][0]['reason'],'duplicate_id')
        self.assertIn('element',error['layout'][0])
        self.assertEqual(a['w001']['reason'],'unsupported_layout')
        self.assertEqual(prose['counts']['skip_unsupported_layout'],1)
        self.assertFalse(b)

    def test_overlength_after_cap(self):
        long = '<p>H1 H2 0.11 '+('y'*2050)+'</p>'
        q, coverage = build((PAR+'<fig/>')*5+long)
        self.assertEqual(len(q),4)
        self.assertEqual([v['status'] for v in coverage['ledger']][-2:],['window_cap','too_long'])

    def test_old_papers(self):
        tk = w.g.tokenizers()
        for name in ('e00','h30','e130'):
            path = w.X/'raw'/(name+'.xml')
            root = ET.parse(path).getroot()
            doi = root.findtext('front/article-meta/article-id[@pub-id-type="doi"]').strip().casefold()
            record = dict(doi=doi, path=path.relative_to(w.g.D).as_posix(), source=w.sha(path))
            root, info = w.inspect_source(record)
            self.assertFalse(info['xhtml'])
            self.assertEqual(w.choose_a(record,root,tk), w.g.choose_a(record,tk))
            picked, ledger = w.choose_b(name,record,root,tk)
            self.assertLessEqual(len(picked), 4)
            self.assertEqual(len(ledger['ledger']),len(list(root.find('body').iter('p'))))
            for q,s in picked.values():
                self.assertEqual(q['alignment'], w.g.alignment(q,s))
                self.assertEqual(w.digest(s),q['hash'])


if __name__ == '__main__':
    unittest.main()
