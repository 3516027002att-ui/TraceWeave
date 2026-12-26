"""事后核对两个已知段落组的输入、原答、表体和算术。只读，非通用语义评分器。"""
from fractions import Fraction
import re
import sys
from xml.etree import ElementTree as ET

from audit_receipts import ROOT, check_digest, read
from audit_roles import source, words


def bound(manifest, name):
    check_digest(name, read(manifest + '.json')['files'][name])


def original_answers():
    bound('核验前总封存', '提议齐备.json')
    bound('提议齐备', '盲读齐备.json')
    bound('提议齐备', '输入封存.json')
    bound('输入封存', '材料封存.json')
    bound('输入封存', 'readers.json')
    bound('指派核算封存', '指派核算前.json')
    for f in ('原件逐处.json', '原件范围.json', '提议齐备.json'):
        bound('指派核算前', f)
    frames = read('原件逐处.json')
    inputs = read('readers.json')
    assert set(inputs) == set(frames) and len(inputs) == 33
    selected = []
    total = correct = 0
    for doc in inputs:
        path = f'逐处阅读/{doc}/result.json'
        bound('盲读齐备', path)
        responses = read(path)
        rec = frames[doc]
        addresses = [(p, i, rid) for p, para in enumerate(rec['paragraphs'])
                     for i, rid in enumerate(para['targets'])]
        for n, (r, (p, i, rid)) in enumerate(zip(responses, addresses, strict=True)):
            assert (r['p'], r['i']) == (p, i)
            assert 0 <= r['f'] < len(rec['objects'])
            right = rec['objects'][r['f']]['id'] == rid
            total += 1
            correct += right
            if '分组回归' in r['use']:
                selected.append((doc, n, right))
    assert (total, correct) == (637, 600)
    assert sorted(selected) == [('d20', 16, True), ('d20', 19, True)]
    print('定位正确', correct, '/', total, '用途含完整字串“分组回归”', selected)
    return inputs


def check_quotes(inputs, doc, responses, paragraphs, slots):
    path = f'盲包/{doc}.json'
    bound('材料封存', path)
    bound('盲读齐备', f'逐处阅读/{doc}-读前.json')
    bound(f'逐处阅读/{doc}-读前', path)
    blind = read(path)
    assert blind == inputs[doc]
    for n, (p, i, f) in slots.items():
        row = responses[n]
        assert (row['p'], row['i'], row['f']) == (p, i, f)
        text = blind['p'][p]
        assert text == paragraphs[p]['visible']
        quote, cap = row['quote'], row['caption']
        assert quote.count('[REF]') == 1 and cap in blind['f'][f]
        assert sum(s.count(cap) for s in blind['f']) == 1
        assert sum(s.count(quote) for s in blind['p']) == 1
        pos = [m.start() for m in re.finditer(r'\[REF\]', text)]
        assert text.index(quote) + quote.index('[REF]') == pos[i]
    return blind


def xml_body(code):
    record = read('原件范围.json')[code]
    check_digest(record['path'], record['sha'])
    return ET.parse(ROOT / record['path']).find('body')


def unique(rows, name):
    row, = [r[1:] for r in rows if r[0] == name]
    return row


def finance(inputs):
    raw, _, answers, paras, tables = source('d20', {
        15: ([14], [14]), 17: ([16], [16])})
    blind = check_quotes(inputs, 'd20', answers, paras, {16:(15,0,15), 19:(17,0,13)})
    assert '交互项的分组回归结果' in answers[16]['use']
    assert '不同金融禀赋下企业突破性创新的分组回归结果' in answers[19]['use']
    assert 'cross-multipliers' in blind['p'][15] and 'grouped regressions' in blind['p'][17]
    assert not any('Index*Depend' in x for x in blind['p'] + blind['f'])
    body = xml_body('d20')
    prose = [words(p) for p in body.iter('p')]
    a, = [i for i,t in enumerate(prose) if '(Index*Depend) in the baseline regression' in t]
    b, = [i for i,t in enumerate(prose) if 'Subgroup regressions are performed' in t]
    assert 'centers digital finance and the degree of corporate external financing dependence' in prose[a]
    assert 'annual median' in prose[b]
    assert a < prose.index(paras[15]['text']) < b < prose.index(paras[17]['text'])
    heads = [[words(c) for c in r] for r in tables[14].findall('.//thead/tr')]
    assert heads == [['', 'Break', 'Patent'], ['(1)', '(2)']]
    assert unique(raw[14], 'Obs') == ['15565', '15565']
    terms = unique(raw[14], 'Index*Depend')
    assert [s.split()[0] for s in terms] == ['0.0002***', '0.0006***']
    assert all(len(row)==3 for row in raw[14])
    for n in (14, 16):
        assert '1%, 5%, and 10%' in words(tables[n].find('table-wrap-foot'))
    groups = [[v for v in row if v] for row in raw[16]
              if any(v.endswith('_Low') for v in row)]
    assert groups == [[f'{k}_Low', f'{k}_High'] * 2 for k in ('Bank','Market')]
    tests = [r[1:] for r in raw[16] if r[0]=='Test for difference in coefficients between groups']
    assert tests == [['P = 0.0224', 'P = 0.0133'], ['P = 0.1399', 'P = 0.0299']]
    print('表14列头与交互项', heads[0][1:], terms, '表16组别与组间检验', groups, tests)


def value(cell):
    return Fraction(cell.replace('–', '-').rstrip('*'))


def labor(inputs):
    raw, _, answers, paras, tables = source('w01', {
        6: ([4],[4]), 7: ([5],[5]), 8: ([4,4],[4,4]), 9: ([4],[4])})
    blind = check_quotes(inputs, 'w01', answers, paras, {
        7:(6,0,0), 8:(7,0,6), 9:(8,0,0), 10:(8,1,0), 11:(9,0,0)})
    assert 'LowerCaste系数及实践表现交互项不显著的结果' in answers[8]['use']
    assert 'the coefficient of LowerCaste is significantly negative' in blind['p'][7]
    assert 'The insignificance of the coefficient' in blind['p'][7]
    assert 'Practice·LowCaste' in paras[7]['text'] and 'Practice·LowCaste' not in blind['p'][7]
    for n in (4,5):
        heads = [[words(c) for c in r] for r in tables[n].findall('.//thead/tr')]
        assert heads[-1][1:] == [f'({k})' for k in range(1,7)]
        assert heads[1][1:] == ['All','Higher caste','Lower caste'] * 2
        assert '10%, 5%, and 1% are denoted by *, **, and ***' in words(tables[n].find('table-wrap-foot'))
    main = unique(raw[5], 'LowerCaste')[0]
    interaction = unique(raw[5], 'Practice·LowerCaste')[3]
    assert (main, interaction) == ('–0.473**', '–0.015')
    print('表5第1列主项与第4列交互项', main, interaction)
    body = xml_body('w01')
    eq = words(body.find('.//disp-formula'))
    assert 'α1LowerCastei+α2Practicei+α3Practicei·LowerCastei' in eq
    assert 'α4Confidencei+α5Confidencei·LowerCastei' in eq
    assert 'LowerCaste=0 for higher caste workers and LowerCaste=1 for lower caste workers' in words(body)
    visits = [(k.tag, words(k)) for k in body.iter() if k.tag in ('td','th','p')]
    found = [(tag, t) for tag,t in visits if '0.831' in t]
    assert found == [('td', '0.831***'), ('p', paras[9]['text'])]
    assert any('evaluation gap due to discrimination decreasing as worker self-confidence increases' in t
               for tag,t in visits[:visits.index(found[0])] if tag=='p')
    assert [i for i,s in enumerate(blind['p']) if '0.831' in s] == [9]
    assert not any('0.831' in s for s in blind['f'])
    assert '1.338' in blind['p'][8] and '2.169' in blind['p'][8]
    assert '1.265' in blind['p'][6] and '1.265' in blind['p'][9]
    assert 'narrow the evaluation gap' in blind['p'][9]
    assert 'irrespective of the caste group to which the employers belong' in blind['p'][8]
    assert '按雇主种姓分列' in answers[10]['use']
    assert '实践表现差距与自信回报差' in answers[11]['use']
    slopes = unique(raw[4], 'Confidence·LowerCaste')
    assert slopes[:3] == ['0.831***', '1.059***', '0.608*']
    print('表4全部雇主及两个雇主组的交互项', slopes[:3])
    vals = [value(unique(raw[4],key)[0]) for key in
            ('LowerCaste', 'Practice', 'Practice·LowerCaste','Confidence', 'Confidence·LowerCaste')]
    intercept, practice, dp, confidence, dc = vals
    assert vals == list(map(Fraction,['-0.257','4.598','-1.265','1.338','0.831']))
    assert practice + dp == Fraction('3.333') and confidence + dc == Fraction('2.169')
    print('按印刷点值复算，两组自信斜率之差', dc, '练习表现斜率之差', dp)
    # 纯假设的舍入对照。每个数独立取至 0.001，避开半点。
    rounded = set()
    for first, second in [('1.3384','2.1686'),('1.3380','2.1690'),('1.3376','2.1694')]:
        x,y = Fraction(first),Fraction(second)
        assert (round(x,3),round(y,3)) == (confidence,confidence+dc)
        rounded.add(round(y-x,3))
    assert rounded == {Fraction(v,1000) for v in (830,831,832)}
    print('构造的差值取三位小数', sorted(map(float,rounded)))
    # 式(1)同一雇主、同一标准化练习与自信水平下两组拟合差。仅作代数代入。
    def gap(p,c):
        return intercept + dp*p + dc*c
    assert gap(0,0) < 0 < gap(0,1) and gap(1,0) < gap(1,1) < 0
    assert abs(gap(0,1)) > abs(gap(0,0)) and abs(gap(1,1)) < abs(gap(1,0))
    print('两处代入，低组减高组', [[float(gap(p,c)) for c in (0,1)] for p in (0,1)])


def pooled_contrast():
    # 另造平衡设计。两类雇主各自每个工人组、每个自信水平恰有一个均值。
    # 列顺序为高组低自信、高组高自信、低组低自信、低组高自信。
    def difference(row):
        a,b,c,d = row
        return (d-c)-(b-a)

    designs = [((3,4,3,5),(3,4,3,5)), ((3,4,3,7),(3,4,3,3))]
    combined = [[Fraction(a+b,2) for a,b in zip(*rows, strict=True)] for rows in designs]
    assert combined[0] == combined[1] == [3,4,3,5]
    assert difference(combined[0]) == 1
    answers = [[difference(r) for r in rows] for rows in designs]
    assert answers == [[1,1],[3,-1]]
    print('另造平衡设计，合并四格均值相同，分组差值', answers)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['--check']
    frozen = original_answers()
    finance(frozen)
    labor(frozen)
    pooled_contrast()
