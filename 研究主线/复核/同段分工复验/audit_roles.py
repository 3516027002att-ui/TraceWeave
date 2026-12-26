"""事后诊断。回查原表、标记、提交和构造例，不用语义模型给分。"""
from fractions import Fraction
from itertools import combinations, product
import re
import sys
from xml.etree import ElementTree as ET
from audit_receipts import ROOT, check_digest, read


def words(node):
    return ' '.join(''.join(node.itertext()).split())


def source(doc, targets):
    record = read('原件范围.json')[doc]
    check_digest(record['path'], record['sha'])
    root = ET.parse(ROOT / record['path'])
    article = read('原件逐处.json')[doc]
    doi = root.findtext('.//article-id[@pub-id-type="doi"]')
    tables = {int(t.get('id')[-3:]): t for t in root.findall('.//body//table-wrap')}
    raw = {n: [[words(c) for c in row] for row in table.findall('.//tbody/tr')] for n, table in tables.items()}
    titles = {n: words(t.find('caption')) for n, t in tables.items()}
    outputs = read(f'逐处阅读/{doc}/result.json')
    check_digest(f'逐处阅读/{doc}/result.json', read('盲读齐备.json')['files'][f'逐处阅读/{doc}/result.json'])
    for p, (expected, picked) in targets.items():
        item = article['paragraphs'][p]
        match = [t for t in root.findall('.//body//p') if words(t) == ' '.join(item['text'].split())]
        assert len(match) == 1, (doc, p)
        refs = [x for x in match[0].iter('xref') if x.get('ref-type') == 'table']
        assert [x.get('rid') for x in refs] == item['targets'] == [tables[n].get('id') for n in expected]
        selection = [r for r in outputs if r['p'] == p]
        assert [r['i'] for r in selection] == list(range(len(refs)))
        assert [article['objects'][r['f']]['id'] for r in selection] == [tables[n].get('id') for n in picked]
        print(doc, doi, p, expected, '->', picked)
    return raw, titles, outputs, article['paragraphs'], tables


def point(x):
    return Fraction(re.match(r'^[0-9.]+', x)[0])


def social():
    raw, titles, submitted, text, tables = source('s16', {
        1: ([1,2,3], [1,2,3]), 2: ([2,3,4,5], [2,3,4,5]),
        4: ([2,3,2,3,2,3], [2,3,4,5,2,3]), 6: ([4,5], [4,5])})
    assert 'each covariate' in text[1]['text']
    assert 'stratified by parental educational level and subjective social status' in text[2]['text']
    assert 'For all socioeconomic position measures' in text[4]['text']
    assert 'crude associations between socioeconomic position variables' in text[4]['text']
    assert 'When stratifying' in text[6]['text']
    assert all('按童年社会地位分层' in submitted[n]['use'] for n in (11,12))
    for n in [2,3]:
        assert 'Crude analyses' in words(tables[n].find('.//thead'))
        assert raw[n][18][0].startswith('Subjective Social Status')
        assert [raw[n][i][0] for i in (21,20,19)] == ['Low (ref)', 'Medium', 'High']
        vals = [point(raw[n][i][2]) for i in (21,20,19)]
        assert vals == list(map(Fraction, ['1','1.4','2.3'] if n==2 else ['1','1.3','2.0']))
        assert raw[n][14][0].startswith('Parents highest edu.')
        print('表', n, '主观地位低中高未调整 OR', list(map(float, vals)))
    assert [point(raw[3][i][2]) for i in (17,16,15)] == [1,Fraction('2.4'),Fraction('2.3')]
    for n in (4,5):
        assert 'stratified by childhood social status' in titles[n]
        assert 'Stratification by subjective social status' in words(tables[n].find('.//thead'))
        assert [raw[n][i][4] for i in (0,1)] == ['LTA','PTW']
        assert all(x in words(tables[n]) for x in ['Low subjective','Medium subjective','High subjective'])
        for i in (0,1):
            line = [point(x) for x in raw[n][i][5:8]]
            print('表', n, raw[n][i][4], '各地位组调整 OR', list(map(float, line)))
            assert not line[0] <= line[1] <= line[2]


def finance():
    raw, titles, submitted, text, _ = source('d20', {
        4: ([5,4], [5,5]), 16: ([15,13], [15,15])})
    assert 'regression results in Table 4' in text[4]['text']
    assert 'regression results in Table 13' in text[16]['text']
    assert all('再次指向' in submitted[i]['use'] for i in (5,18))
    assert titles[4] == 'Pearson correlation.'
    assert raw[5][0][0] == 'Index' and [q.split()[0] for q in raw[5][0][1:]] == [
        '0.0553***','0.0909***','0.4225***','0.2324**']
    assert {'Payment','Insurance','Monetary'} <= {row[0] for row in raw[13]}
    assert all('Index*Comp' not in row and 'Index*Epcm' not in row for row in raw[13])
    assert [row[0] for row in raw[15][1:3]] == ['Index*Comp','Index*Epcm']
    assert [x.split()[0] for row in raw[15][1:3] for x in row[1:] if x.strip()] == [
        '0.0001***','0.0004**','-0.2398***','-0.0917']


def margins(counts):
    # 顺序为地位、参与、结果。每个地位与参与的组合各 20 人。
    out = {}
    for s, x in product(range(2), repeat=2):
        y = counts[s][x]
        for result, n in ((0, 20-y), (1, y)):
            z = s, x, result
            for i, j in combinations(range(3), 2):
                k = (i,j,z[i],z[j])
                out[k] = out.get(k, 0) + n
    return out


def contrast():
    tables = [((5,7),(11,17)), ((3,9),(13,15))]
    assert margins(tables[0]) == margins(tables[1])
    def odds(a,b):
        return Fraction(b*(20-a), a*(20-b))
    low, high = [odds(a,b) for a,b in tables[0]]
    assert 1 < low < high and (low, high) == (Fraction(21,13), Fraction(51,11))
    assert [odds(a,b) for a,b in tables[1]] == [high, low]
    print('构造例三份二元表相同，两层比值比顺序相反', low, high)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['--check']
    social()
    finance()
    contrast()
