"""旧 cross.json 有 link 的六篇。只重放已接受行及其跨行续行。

python -B -X utf8 grid_check.py selftest | write | check
所有位置从 0 起算。程序不调用模型，不改原统计，不读取新刊。
"""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import re
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
FOLLOW = HERE.parent
OUTPUT = HERE / 'grid_check.json'
CROSS = 'e7bac8ece413632b53ff410a656cd75b60c48c44226294d6764f3332c8aeee68'
POOLS = {'long': FOLLOW.parent / 'decisions/dev', 'hold': FOLLOW.parent / 'decisions/test',
         'main': FOLLOW / 'joint', 'extra': FOLLOW / 'extra/joint'}
PATH = {'hypothesis', 'hypotheses', 'path(hypothesis)', 'paths', 'path', 'relationship',
        'hypothesizedpath'}
DECISION = {'decision', 'supported?', 'supported', 'conclusion', 'result'}
COEF = {'β', 'standardizedpathcoefficient', 'pathcoefficient', 'standardestimate',
        'pathcoefficient(β)'}
SIGNS = {'yes': 1, 'supported': 1, 'accept': 1, 'accepted': 1, 'confirmed': 1,
         'support': 1, 'no': -1, 'notsupported': -1, 'rejected': -1}
NUM = r'[+−-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)'
ARROW = re.compile(r'-+>|→|⇒|➔')
MARK = re.compile(r'(?:Hypothesis\s+)?H([0-9]+[a-z]?)(?:\s*:\s*(.+))?', re.I)
CITES = 'researchwiththesameresultsasthepresentresearch'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def text(x):
    return ''.join(x.itertext()).strip()


def norm(s):
    return re.sub(r'\s+', '', s.casefold())


def unique(items):
    return list(dict.fromkeys(items))


def grid(table):
    """[r,i] 是 XML tr 下第 i 个单元，slots[r][c] 指向它。反向矩形为 [r,c,行数,列数]。"""
    rows = list(table.iter('tr'))
    groups = [(s.tag, list(s.findall('tr'))) for s in table if s.tag in ('thead', 'tbody')]
    assert [r for _, block in groups for r in block] == rows
    assert [tag for tag, _ in groups] == ['thead', 'tbody']
    height = len(groups[0][1])
    width = sum(int(c.get('span', '1')) for c in table.findall('./colgroup/col'))
    assert 0 < height < len(rows) and width > 0
    slots = [[None] * width for _ in rows]
    cells = [[] for _ in rows]
    for r, tr in enumerate(rows):
        c = 0
        for i, cell in enumerate(tr):
            assert cell.tag in ('td', 'th')
            while c < width and slots[r][c] is not None:
                c += 1
            h = int(cell.get('rowspan', '1'))
            w = int(cell.get('colspan', '1'))
            assert h > 0 and w > 0 and c + w <= width
            assert r + h <= (height if r < height else len(rows))
            cells[r].append(dict(text=text(cell), tag=cell.tag, rect=[r, c, h, w]))
            for y in range(r, r + h):
                for x in range(c, c + w):
                    assert slots[y][x] is None
                    slots[y][x] = (r, i)
            c += w
        assert None not in slots[r], ('incomplete row', r)
    reverse = defaultdict(set)
    for r, row in enumerate(slots):
        for c, key in enumerate(row):
            reverse[key].add((r, c))
    for r, row in enumerate(cells):
        for i, a in enumerate(row):
            y, x, h, w = a['rect']
            assert reverse[r, i] == {(j, k) for j in range(y, y+h) for k in range(x, x+w)}
    headers = [unique(slots[r][c] for r in range(height)) for c in range(width)]
    labels = [' / '.join(cells[r][i]['text'] for r, i in chain) for chain in headers]
    assert all(labels)
    return dict(cells=cells, slots=slots, header_rows=height, headers=headers, labels=labels)


def fields(t, r):
    # 每一列保留自顶至底的完整表头。同一表头横跨几列时，按列序取源格并去重。
    out = defaultdict(list)
    for s, src in zip(t['labels'], t['slots'][r], strict=True):
        key = norm(s)
        if src not in out[key]:
            out[key].append(src)
    return dict(out)


def val(t, src):
    r, i = src
    return t['cells'][r][i]['text']


def scalar(s):
    match = re.fullmatch(f'({NUM})[*]*', s.strip())
    return str(Decimal(match[1].replace('−', '-'))) if match else None


def numeric(key, s):
    """只承认整格数值。复合列须完整匹配，分量各自带名称及比较符号。"""
    if key == CITES:
        return {}, 'citations'
    if key in ('t(p)', 't-value(p-value)'):
        match = re.fullmatch(rf'({NUM})\s*\(\s*([<>]?)\s*({NUM})\s*\)', s)
        if match:
            return {'t': scalar(match[1]), 'p'+(match[2] or '='): scalar(match[3])}, None
        return {}, 'unparsed_t_p'
    if key == 'bca95%ci':
        match = re.fullmatch(rf'\[\s*({NUM})\s*,\s*({NUM})\s*\]', s)
        if match:
            return {'lower': scalar(match[1]), 'upper': scalar(match[2])}, None
        return {}, 'unparsed_ci'
    v = scalar(s)
    if v is not None:
        return {'value': v}, None
    if re.fullmatch(r'[*]+', s):
        return {}, 'stars_only'
    return {}, 'non_scalar'


def endpoints(parts):
    # 保留有序节点及内部词边界，只统一箭头、大小写和空白。
    nodes = [re.sub(r'\s+', ' ', s.strip()).casefold() for s in ARROW.split(' '.join(parts))]
    return nodes if len(nodes) >= 2 and all(nodes) else None


def legacy(t, a, old, f):
    """逐字段重算 cross.py 的首行物理下标，和原格真正归属的完整表头对照。"""
    r = a['row']
    heads = [norm(c['text']) for c in t['cells'][0]]
    actual = {}
    audit = {}
    for j, k in enumerate(heads):
        if not k or j >= len(t['cells'][r]) or heads.count(k) != 1 or j in (a['hcell'], a['cell']):
            continue
        src = (r, j)
        actual[k] = val(t, src)
        under = [name for name, cells in f.items() if src in cells]
        assert len(under) == 1
        if k not in under:
            mode = 'wrong_header'
        elif f[k] != [src] and [p for p in f[k] if p != (r, a['hcell'])] == [src]:
            mode = 'without_marker'
        elif f[k] != [src]:
            mode = 'partial'
        else:
            mode = 'exact'
        audit[k] = dict(src=src, under=under[0], mode=mode, value=actual[k])
    assert old['values'] == actual
    return audit


def read_row(t, a, r, old):
    h, w, anchor = a['h'], a['w'], a['row']
    f = fields(t, r)
    marker = (anchor, a['hcell'])
    m = MARK.fullmatch(val(t, marker))
    assert m and m[1] == h
    arrow_cells = unique(src for name in f if name in PATH for src in f[name])
    assert marker in arrow_cells
    parts = [m[2] if src == marker else val(t, src) for src in arrow_cells]
    path = endpoints([s for s in parts if s])
    assert path, (w, r, parts)
    decision, = [src for k in f if k in DECISION for src in f[k]]
    dec = val(t, decision)
    y = SIGNS[norm(dec)]
    group = None
    if 'groups' in f:
        g, = f['groups']
        group = val(t, g)
    obj = dict(w=w, r=r, anchor=anchor, h=h, group=group, marker=marker, decision=decision,
               decision_text=dec, y=y, path=path, fields=f, numbers={}, skipped={})
    if anchor == r:
        assert decision == (r, a['cell']) and y == a['y'] == old['y']
        assert dec == a['decision'] and val(t, marker) == a['marker']
        assert t['tid'] == a['tid'] == old['tid'] and t['caption'] == old['caption']
        obj['old_values'] = legacy(t, a, old, f)
    for k, origins in f.items():
        if k in PATH | DECISION | {'groups'}:
            continue
        src, = origins
        values, reason = numeric(k, val(t, src))
        if values:
            obj['numbers'][k] = values
        if reason:
            obj['skipped'][k] = reason
    return obj


def legacy_pair(a, b):
    x, z = a['values'], b['values']
    common = x.keys() & z.keys()
    different = sorted(k for k in common if norm(x[k]) != norm(z[k]))
    path = sorted(k for k in common if norm(x[k]) == norm(z[k]) and ARROW.search(x[k]))
    numerical = [k for k in different if all(re.search(r'\d\.\d+', t[k]) for t in (x, z))]
    refs = a['unique'] and b['unique'] and any(i != j for i in a['p'] for j in b['p'])
    return dict(w=[a['w'], b['w']], same_y=a['y'] == b['y'], different_refs=refs,
                path=path, different=different, numerical=numerical)


def compare(a, b, freq, grouped):
    u, v = (a['w'], a['r']), (b['w'], b['r'])
    mode = 'unique'
    if a['path'] != b['path']:
        mode = 'different_path'
    elif any(grouped[x['w'], x['group'], tuple(x['path'])] != 1 for x in (a, b)):
        mode = 'duplicate_path'
    elif any(freq[x['w'], tuple(x['path'])] != 1 for x in (a, b)):
        mode = 'by_group'
    pair = dict(rows=[u, v], status=mode, same_y=a['y'] == b['y'])
    if mode == 'by_group':
        pair['groups'] = [a['group'], b['group']]
    elif mode != 'unique':
        return pair
    x, z = a['numbers'], b['numbers']
    common = sorted(x.keys() & z.keys())
    # 只有同列同分量才可比。如 p<.001 和 p=.001 的比较符不同，不能当同一分量。
    changed, equal = [], []
    for k in common:
        for component in sorted(x[k].keys() & z[k].keys()):
            i, j = x[k][component], z[k][component]
            (equal if Decimal(i) == Decimal(j) else changed).append([k, component])
    coef = [k for k in common if k in COEF]
    assert len(coef) <= 1
    pair.update(changed=changed, equal=equal, coefficient='unavailable')
    if coef:
        k, = coef
        pair['coefficient'] = 'changed' if [k, 'value'] in changed else 'equal'
        pair['coefficient_values'] = [x[k]['value'], z[k]['value']]
    return pair


def audit_code(h, link, accepted, tables):
    rows, pairs = [], []
    accepted = [a for a in accepted if a['h'] == h]
    original = link['rows']
    for a, old in zip(accepted, original, strict=True):
        w, r, i = a['w'], a['row'], a['hcell']
        assert (w, r) == (old['w'], old['r'])
        t = tables[w]
        height = t['cells'][r][i]['rect'][2]
        for y in range(r, r + height):
            rows.append(read_row(t, a, y, old))
    freq = Counter((x['w'], tuple(x['path'])) for x in rows)
    grouped = Counter((x['w'], x['group'], tuple(x['path'])) for x in rows)
    old_by_row = {(o['w'], o['r']): o for o in original}
    assert len(old_by_row) == len(original)
    seen = []
    for a, b in combinations(rows, 2):
        if a['w'] == b['w']:
            continue
        pair = compare(a, b, freq, grouped)
        if a['anchor'] == a['r'] and b['anchor'] == b['r']:
            legacy_info = legacy_pair(*(old_by_row[i] for i in pair['rows']))
            pair['old_index'] = len(seen)
            pair['old_same_changed'] = bool(legacy_info['same_y'] and legacy_info['path']
                                            and legacy_info['numerical'])
            pair['old_bare_arrow'] = any(ARROW.fullmatch(a['old_values'][k]['value'])
                                         for k in legacy_info['path'])
            pair['old_numeric_wrong_header'] = any(x['old_values'][k]['mode'] == 'wrong_header'
                                                    for x in (a, b) for k in legacy_info['numerical'])
            seen.append(legacy_info)
        pairs.append(pair)
    assert seen == link['pairs']
    flags = dict(old_same_changed=any(p.get('old_same_changed') for p in pairs),
                 old_conflict=any(not p['same_y'] for p in seen))
    for name, predicate in [
            ('path_comparable', lambda p: True),
            ('numeric_comparable', lambda p: bool(p['changed'] or p['equal'])),
            ('numeric_changed', lambda p: bool(p['changed'])),
            ('coefficient_comparable', lambda p: p['coefficient'] != 'unavailable'),
            ('coefficient_changed', lambda p: p['coefficient'] == 'changed'),
            ('same_y_coefficient_changed', lambda p: p['same_y'] and p['coefficient'] == 'changed'),
            ('same_y_numeric_changed', lambda p: p['same_y'] and bool(p['changed'])),
            ('conflict', lambda p: not p['same_y'])]:
        flags['strict_'+name] = any(p['status'] == 'unique' and predicate(p) for p in pairs)
        flags[name] = any(p['status'] in ('unique', 'by_group') and predicate(p) for p in pairs)
    flags['gained_same_y_numeric'] = flags['same_y_numeric_changed'] and not flags['old_same_changed']
    flags['lost_same_y_numeric'] = flags['old_same_changed'] and not flags['same_y_numeric_changed']
    return dict(flags=flags, rows=rows, pairs=pairs)


def stats(codes):
    c = Counter(codes=len(codes))
    for item in codes.values():
        c.update({'code_'+k: int(v) for k, v in item['flags'].items()})
        for row in item['rows']:
            c['accepted' if row['r'] == row['anchor'] else 'continuations'] += 1
            old = row.get('old_values', {})
            modes = Counter(d['mode'] for d in old.values())
            c.update({'old_values_'+k: n for k, n in modes.items()})
            c['old_rows_wrong_header'] += int(bool(modes['wrong_header']))
            c['old_rows_partial'] += int(bool(modes['partial']))
            c['old_rows_affected'] += int(bool(modes['partial'] or modes['wrong_header']))
            c['old_rows_missing_coefficient'] += int(bool(old) and any(
                k in COEF and (k not in old or old[k]['mode'] != 'exact') for k in row['numbers']))
        for p in item['pairs']:
            c['pairs'] += 1
            c['original_pairs' if 'old_index' in p else 'continuation_pairs'] += 1
            c['pairs_'+p['status']] += 1
            for k in ['old_same_changed', 'old_bare_arrow', 'old_numeric_wrong_header']:
                c['pairs_'+k] += int(p.get(k, False))
            if p['status'] in ('unique', 'by_group'):
                for prefix in ('pairs_', 'pairs_'+p['status']+'_'):
                    c[prefix+'comparable'] += 1
                    c[prefix+'coefficient_'+p['coefficient']] += 1
                    c[prefix+'numeric_changed'] += int(bool(p['changed']))
                    c[prefix+'conflict'] += int(not p['same_y'])
                    c[prefix+'same_y_coefficient_changed'] += int(p['same_y'] and p['coefficient'] == 'changed')
                    c[prefix+'same_y_numeric_changed'] += int(p['same_y'] and bool(p['changed']))
    return c


def audit_doc(doc, q):
    path = FOLLOW.parents[4] / q['path']
    assert path.resolve().is_relative_to(FOLLOW.parent.resolve())
    assert 'external' not in path.parts and path.suffix == '.xml'
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == doc['source'] == q['source'] and q['doi'] == doc['doi']
    wraps = list(ET.fromstring(raw).find('body').iter('table-wrap'))
    link = doc['link']
    accepted = [a for a in q['table']['rows'] if a['h'] in link]
    tables = {}
    for w in sorted({a['w'] for a in accepted}):
        wrap = wraps[w]
        table, = wrap.iter('table')
        assert list(wrap.iter('tr')) == list(table.iter('tr'))
        t = tables[w] = grid(table)
        t.update(tid=wrap.get('id'), label=text(wrap.find('label')), caption=text(wrap.find('caption')))
        t['footnotes'] = [text(foot) for foot in wrap.findall('table-wrap-foot')]
    codes = {h: audit_code(h, link[h], accepted, tables) for h in link}
    reviewed = set()
    unresolved = []
    groups = defaultdict(list)
    for h, item in codes.items():
        for row in item['rows']:
            w, r = row['w'], row['r']
            assert (w, r) not in reviewed
            reviewed.add((w, r))
            t = tables[w]
            for k, reason in row['skipped'].items():
                src, = row['fields'][k]
                unresolved.append(dict(h=h, w=w, src=src, field=k, text=val(t, src), reason=reason))
            groups[h, w, row['group'], tuple(row['path'])].append(r)
    for (h, w, group, path_key), rs in groups.items():
        if len(rs) > 1:
            t = tables[w]
            unresolved.append(dict(h=h, w=w, group=group, path=path_key, rows=rs, reason='duplicate_path',
                                   text=[[a['text'] for a in t['cells'][r]] for r in rs]))
    sections = []
    for w, t in tables.items():
        for r in range(t['header_rows'], len(t['cells'])):
            if (w, r) in reviewed:
                continue
            other, = [src for src in unique(t['slots'][r]) if src not in fields(t, r).get('groups', [])]
            assert t['cells'][other[0]][other[1]]['rect'][3] > 1
            sections.append(dict(w=w, r=r, src=other, text=val(t, other)))
    counts = stats(codes)
    counts.update(papers=1, tables=len(tables), section_rows=len(sections))
    assert len(reviewed) + len(sections) == sum(len(t['cells']) - t['header_rows'] for t in tables.values())
    assert counts['pairs'] == counts['pairs_comparable'] + counts['pairs_different_path'] + counts['pairs_duplicate_path']
    assert counts['pairs_comparable'] == sum(counts['pairs_coefficient_'+s] for s in ('equal', 'changed', 'unavailable'))
    assert counts['accepted'] == len(accepted)
    return dict(doi=doc['doi'], source=doc['source'], path=q['path'], counts=counts,
                tables=tables, sections=sections, unresolved=unresolved, codes=codes)


def run():
    assert digest(HERE / 'cross.json') == CROSS
    old = json.loads((HERE / 'cross.json').read_bytes())
    for key, file in [('program', 'cross.py'), ('job', 'xref_job.py'),
                      ('receipt', 'xref1/output/receipt.json')]:
        assert digest(HERE / file) == old[key]
    selected = {k: d for k, d in old['docs'].items() if d['link']}
    assert len(selected) == old['counts']['multiple_panels'] == 6
    graphs, docs, total = {}, {}, Counter()
    for wave, folder in POOLS.items():
        graphs[wave] = json.loads((folder / 'plan.json').read_bytes())['graph']
        data = (folder / 'private.json').read_bytes()
        assert sha256(data).hexdigest() == graphs[wave]
        pool = json.loads(data)
        for k, doc in selected.items():
            name, key = k.split('/')
            if name != wave:
                continue
            docs[k] = audit_doc(doc, pool[key])
            total.update(docs[k]['counts'])
        del data, pool
    assert docs.keys() == selected.keys()
    assert total['codes'] == old['counts']['code_multi_table'] == 46
    for k in ('same_changed', 'conflict'):
        assert total['code_old_'+k] == old['counts']['code_'+k]
    return dict(program=digest(Path(__file__)), cross=CROSS, graphs=graphs,
                scope='仅旧池 cross 的有 link 篇及同号已接受行、原标号 rowspan 续行。事后原表复核，保留旧件。',
                reading=[
                    '按篇内编号计 codes，至少一对符合即计。各条件可重叠。pairs 为同篇同号跨表行的全部组合，含续行。original_pairs 保留旧顺序索引 old_index。',
                    '表序 w、行号 r、原单元 i、展开列 c 从 0 起算。tables[w].slots[r][c] 指向原 [行,i]，cells[行][i].rect 为 [起行,起列,高,宽]。headers 是每列全层表头原址，labels 为全文。',
                    '例：long/test_c58 的 w=4,r=1，β 的展开列为 4，源格 [1,4]。旧 β 取了 [1,2] 的箭头。wrong_header 表示原格归属其他表头，partial 表示只取同表头的一部分。',
                    'without_marker 为同一表头覆盖编号和完整路径，旧值仅省编号，路径完好。old_rows_affected 按 wrong_header 或 partial 去重。old_rows_missing_coefficient 指原表有系数列而旧值没在该列给出正确源格。',
                    '同号路径去掉标号，按箭头拆全序列，统一大小写及空白。两表内各出现一次且所有节点同序才计 unique，对应 code_strict_*。by_group 单列同表内靠明示分组可唯一定位的比较，例为 n110 总体与 Low-FES。无 strict 的新计数含这部分。',
                    '同组重复路径 duplicate_path 或不同路径 different_path 只展示，不纳入任一新计数。code_old_* 与 pairs_old_* 均回放旧规则，old_index 是每号在 cross.pairs 的下标。',
                    '同表头同分量按十进制数比较，保留正负，接受省略前导零，忽略末尾星号。t 与 p 分开，p 的比较符必须相同，p< 只比较所印界值。区间完整解析才分别比上下界。纯星号、引文和无法整格解析的文本列入 unresolved。',
                    'coefficient 只看明确的 β、Path coefficient、Standardized path coefficient、Path Coefficient (β)、Standard Estimate。unavailable 缺少共同系数列。数字变化可含系数、标准误、t 或区间等。判断冲突只看表中明确判断异号。',
                    '同路径、同表头只表示可逐字逐数比较，不保证同样本、同模型或同估计对象。判断异号不推定作者自相矛盾。未据正文校改原表。'],
                counts=total, docs=docs)


def selftest():
    table = ET.fromstring('''<table><colgroup><col span="4"/></colgroup>
        <thead><tr><th rowspan="2">H</th><th colspan="2">Test</th><th rowspan="2">Decision</th></tr>
        <tr><th>Path</th><th>β</th></tr></thead>
        <tbody><tr><td rowspan="2">H1</td><td>A → B</td><td>−.45**</td><td rowspan="2">Yes</td></tr>
        <tr><td colspan="2">X</td></tr></tbody></table>''')
    t = grid(table)
    assert t['labels'] == ['H', 'Test / Path', 'Test / β', 'Decision']
    assert t['slots'][3] == [(2, 0), (3, 0), (3, 0), (2, 3)]
    assert t['cells'][3][0]['rect'] == [3, 1, 1, 2]
    assert endpoints(['→']) is None and endpoints(['A', '---->', ' b ']) == ['a', 'b']
    assert endpoints(['A → C → B']) != endpoints(['A → B'])
    assert scalar('−.45**') == '-0.45' and scalar('.5') == '0.5' and scalar('***') is None
    assert numeric('bca95%ci', '[0.0 9, 0.36]') == ({}, 'unparsed_ci')
    a = dict(w=0, r=1, path=['a', 'b'], group=None, y=1, numbers={'β': {'value': '0.5'}})
    b = dict(a, w=1, y=-1, numbers={'β': {'value': '0.50'}})
    freq = Counter({(0, ('a', 'b')): 1, (1, ('a', 'b')): 1})
    grouped = Counter({(w, None, k): n for (w, k), n in freq.items()})
    p = compare(a, b, freq, grouped)
    assert p['coefficient'] == 'equal' and not p['same_y']
    freq[1, ('a', 'b')] += 1
    grouped[1, 'Low', ('a', 'b')] += 1
    assert compare(a, dict(b, group='Low'), freq, grouped)['status'] == 'by_group'
    grouped[1, None, ('a', 'b')] += 1
    assert compare(a, b, freq, grouped)['status'] == 'duplicate_path'
    assert compare(a, dict(b, path=['b', 'a']), freq, grouped)['status'] == 'different_path'
    table.find('./tbody/tr/td').set('rowspan', '3')
    try:
        grid(table)
    except AssertionError:
        pass
    else:
        raise AssertionError('越界 rowspan 未被拒绝')


def main():
    if not __debug__ or sys.argv[1:] not in (['selftest'], ['write'], ['check']):
        raise SystemExit('python -B -X utf8 grid_check.py selftest|write|check，须启用断言')
    selftest()
    if sys.argv[1] == 'selftest':
        print('selftest ok')
        return
    if sys.argv[1] == 'write' and OUTPUT.exists():
        raise SystemExit('拒绝覆盖 ' + OUTPUT.name)
    report = run()
    data = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1) + '\n').encode()
    if sys.argv[1] == 'write':
        with OUTPUT.open('xb') as f:
            f.write(data)
    assert OUTPUT.read_bytes() == data, '重放与存档不一致'
    print(sha256(data).hexdigest(), dict(report['counts']))


if __name__ == '__main__':
    main()
