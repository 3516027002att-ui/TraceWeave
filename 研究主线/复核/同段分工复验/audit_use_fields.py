"""只核给定结构化主张与原件是否相容。不解析任意中文，也不计模型成绩。"""
from collections import Counter
from itertools import product
import re
import sys
from xml.etree import ElementTree as ET
from audit_receipts import ROOT, check_digest, read

# 各字段的取值仅限当前问题。没有覆盖到的原始事实不作闭世界假设。
DOMAINS = {
    'same_figure': (False, True),
    'separate_verification': (False, True),
    'panel_for_27': ('a', 'b', 'c'),
    'reported_mean': ('arithmetic', 'geometric', 'other'),
    'fleet_z0_vs_original': ('<', '=', '>'),
}
UNKNOWN, CONFIRMED, CONFLICT = '未决', '有据', '冲突'


def records():
    locations = read('原件范围.json')
    material = read('原件逐处.json')
    seal = read('盲读齐备.json')['files']
    old = read('只换用途.json')
    for name in ('盲读齐备.json', '全体提议封存.json'):
        check_digest(name, read('提议齐备.json')['files'][name])
    check_digest('原件逐处.json',read('指派核算前.json')['files']['原件逐处.json'])
    for q in old['tests']:
        code, i = q['doc'], q['index']
        path = f'逐处阅读/{code}/result.json'
        check_digest(path, seal[path])
        selection = read(path)[i]
        assert selection['use'] == q['actual']
        if q['constructed']:
            assert q['result'] == old['reference']
        else:
            assert q['result']['empty'] == 1
    for code, ix in (('u02',1), ('u07',2), ('d12',26), ('t11',9)):
        row = read(f'逐处阅读/{code}/result.json')[ix]
        d = locations[code]
        check_digest(d['path'], d['sha'])
        root = ET.parse(ROOT / d['path'])
        p = material[code]['paragraphs'][row['p']]
        one, = [t for t in root.findall('.//body//p')
                if ' '.join(''.join(t.itertext()).split()) == ' '.join(p['text'].split())]
        refs = [x for x in one.iter('xref') if x.get('ref-type') in ('fig', 'table')]
        assert [x.get('rid') for x in refs] == p['targets']
        rid = refs[row['i']].get('rid')
        assert rid == material[code]['objects'][row['f']]['id']
        obj, = root.findall(f".//body//*[@id='{rid}']")
        cap = ' '.join(''.join(obj.find('caption').itertext()).split())
        yield code, p['text'], refs, cap


def read_observations():
    obs = {}
    for k, text, refs, cap in records():
        if k == 'u02':
            assert len(refs)==2
            obs['same_figure'] = refs[0].get('rid') == refs[1].get('rid')
            # 未读到第二份操作记录。不能仅凭图号给独立验证字段赋值。
        elif k == 'u07':
            a, = re.findall(r'as shown in Fig \d+\(([abc])\)\. The central areas, namely the 27 cities', text)
            b, = re.findall(r'\(([abc])\)\s+27 major cities', cap)
            assert a == b
            obs['panel_for_27'] = a
        elif k == 'd12':
            m, = re.findall(r'quarterly price index is calculated in the form of (\w+) average\.', text)
            obs['reported_mean'] = m
        elif k == 't11':
            z, = re.findall(r'let z=0, and get the train operation plan shown in Fig (\d+)\.', text)
            left, sign, right = re.findall(r'fleet size required for the train operation plan shown in Fig (\d+) is (larger|smaller) than the train operation plan shown in Fig (\d+)', text)[0]
            assert left != right and z in (left, right)
            assert cap == 'Train operation plan when z=0.'
            obs['fleet_z0_vs_original'] = '>' if (sign=='larger')==(left==z) else '<'
    assert set(obs) == set(DOMAINS) - {'separate_verification'}
    return obs


def classify(observations, claim):
    assert claim and set(claim) <= set(DOMAINS)
    assert all(v in DOMAINS[f] for f,v in [*claim.items(),*observations.items()])
    # 保留每种相容情形。没有已知取值时保留全部。这里只测试给定字段的合取。
    responses = set()
    for values in product(*DOMAINS.values()):
        state = dict(zip(DOMAINS, values, strict=True))
        if all(state[f] == v for f,v in observations.items()):
            responses.add(all(state[f] == v for f,v in claim.items()))
    if not responses:
        raise ValueError('证据冲突，不能用空集作证')
    return {frozenset([True]):CONFIRMED, frozenset([False]):CONFLICT,
            frozenset([True,False]):UNKNOWN}[frozenset(responses)]


def run():
    obs = read_observations()
    # 声明的结构化对照由研究者据原句写定，不把对照输入冒充自动读出的主张。
    checks = [
        ('同图', dict(same_figure=True), CONFIRMED),
        ('另一图且另行验证', dict(same_figure=False, separate_verification=True), CONFLICT),
        ('同图又做独立验证', dict(same_figure=True, separate_verification=True), UNKNOWN),
        ('同图所以没有另验', dict(same_figure=True, separate_verification=False), UNKNOWN),
        ('城市范围 c', dict(panel_for_27='c'), CONFIRMED),
        ('城市范围 a', dict(panel_for_27='a'), CONFLICT),
        ('报告几何平均', dict(reported_mean='geometric'), CONFIRMED),
        ('报告算术平均', dict(reported_mean='arithmetic'), CONFLICT),
        ('调整后需更多车组', dict(fleet_z0_vs_original='>'), CONFIRMED),
        ('调整后需更少车组', dict(fleet_z0_vs_original='<'), CONFLICT),
    ]
    out = Counter()
    for label, claim, expected in checks:
        verdict = classify(obs, claim)
        assert verdict == expected, (label, verdict, expected)
        print(label, verdict)
        out[verdict] += 1
    assert out == {CONFIRMED:4, CONFLICT:4, UNKNOWN:2}
    # 拿走该项真实证据，不应仍有能力决定真伪。互换观察时判断也须互换。
    for f, v in obs.items():
        withheld = {key: value for key,value in obs.items() if key!=f}
        for alt in DOMAINS[f]:
            assert classify(withheld, {f: alt}) == UNKNOWN
            assert classify({**withheld, f: alt}, {f: v}) == (CONFIRMED if alt==v else CONFLICT)
    return out


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] == ['--check']
    print(run())
