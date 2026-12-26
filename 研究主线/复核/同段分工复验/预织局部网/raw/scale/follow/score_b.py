"""B 研究端评分。只由调用方在盲提议封存并核验后调用 score(p, blind, m, write)。

本模块不导入模型、建图或提议程序。输入为原封 JSON 和连续正文，图外提议不反推
评测位置。主段内同一表行的不同数字逐一评分，不按 H 号折叠。
"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import hashlib
import json
import re

import numpy as np


METHODS = ('near', 'syntax', 'ordered', 'parallel', 'linked', 'pure12', 'link12', 'linkend')
TEXT = METHODS[:5]
MAIN = 'link12'
SEED, DRAWS, MIN_PAPERS = 241224, 20000, 15
NUM = re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
H = re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
SUB = re.compile(r'^(?:[-‐–]\d|\([a-f]\d?\))')
STATUS = ('no_table', 'repeat_table', 'repeat_paragraph', 'no_decision', 'conflict',
          'few_mentioned', 'not_visible', 'eligible')
# 这些诊断彼此可重叠。主组完整分母只用 primary。
TAGS = ('primary', 'mixed', 'same', 'single_value', 'reuse', 'single_mention',
        'repeat_mention', 'regular', 'primary_all', 'primary_with_hidden',
        'eligible', 'eligible_nonprimary', 'all_linkable', 'few_mentioned',
        'not_visible', 'missing_id', 'no_codes', 'other_paragraph', 'absent_window',
        'original_primary', 'unlisted_primary', 'unlisted_linkable')
DETAILS = ('id', 'sign', 'triple', 'sign_wrong_id', 'sign_no_id', 'id_wrong_sign',
           'id_no_sign', 'no_id', 'no_sign', 'outside_id', 'missing_row')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def span(value, text):
    require(isinstance(value, list) and len(value) == 2
            and all(type(i) is int for i in value) and 0 <= value[0] < value[1] <= len(text),
            f'字符区间不合法 {value!r}')
    return tuple(value)


def proposals(data, text, h):
    require(data['sha'] == h and data['methods'] == list(METHODS), '提议正文或方法不一致')
    by_pos = {}
    for i, row in enumerate(data['rows']):
        pos = span(row['span'], text)
        require(pos not in by_pos, f'同一数值地址重复提议 {h} {pos}')
        require(set(row['picks']) == set(METHODS), '方法不全或多出未定义方法')
        for pair in row['picks'].values():
            require(isinstance(pair, list) and len(pair) == 2, '每个方法只能给一个二元首选')
            code, y = pair
            require(code is None or (isinstance(code, str)
                    and re.fullmatch(r'[1-9]\d?[a-f]?', code)), '编号应为去掉 H 的字符串或空')
            require(y is None or (type(y) is int and y in (-1, 1)), '符号应为正负一或空')
        by_pos[pos] = (i, row['picks'])
    return by_pos


def result_flags(item, method):
    code, sign = item['picks'][method]
    id_ok = item['visible'] and code == item['h']
    sign_ok = sign == item['y']
    return dict(id=id_ok, sign=sign_ok, triple=id_ok and sign_ok,
                sign_wrong_id=sign_ok and code is not None and not id_ok,
                sign_no_id=sign_ok and code is None,
                id_wrong_sign=id_ok and sign is not None and not sign_ok,
                id_no_sign=id_ok and sign is None,
                no_id=code is None, no_sign=sign is None,
                outside_id=method in item['outside'], missing_row=item['row'] is None)


def check_paragraph(g, text):
    """按原段重算地址，刻意不以提议是否出现作为选择条件。"""
    lo, hi = span(g['span'], text)
    s = text[lo:hi]
    codes = [[m[1], [lo+m.start(), lo+m.end()]] for m in H.finditer(s)
             if not SUB.match(s[m.end():])]
    require(codes == g['codes'], f"可见编号与私图不一致 {g['p']}")
    numbers = [(m[0].replace('−', '-'), [lo+m.start(), lo+m.end()]) for m in NUM.finditer(s)]
    require(numbers == [(x['value'], x['pos']) for x in g['items']], '段内数字或顺序不一致')
    return Counter(h for h, _ in codes), Counter(v for v, _ in numbers)


def table_index(doc):
    """若附有原表行，额外核对地址和跨表决定，不用正文提议填补冲突。"""
    if 'table' not in doc:
        return None
    rows, verdicts = {}, defaultdict(set)
    for row in doc['table']['rows']:
        coord = row['w'], row['row']
        require(coord not in rows, '表行重复')
        rows[coord] = row
        verdicts[row['h']].add(row['y'])
    gold = {h: next(iter(ys)) for h, ys in verdicts.items() if len(ys) == 1}
    require(doc['table']['gold'] == gold, '表决定冲突处理不一致')
    return rows, gold


def check_reference(item, codes, values, index):
    status = item['status']
    require(status in STATUS, f'未知建图状态 {status}')
    n = values[item['value']]
    if status in ('no_table', 'repeat_table', 'repeat_paragraph', 'no_decision'):
        require('h' not in item and 'y' not in item, '未对齐项不应有判定')
        if status == 'repeat_paragraph':
            require(n > 1, '段内未重复')
        elif status == 'no_decision':
            require(n == 1, '重复值不得作单项对齐')
        return
    code, y = item['h'], item['y']
    require(n == 1 and (y is None or type(y) is int and y in (-1, 1)), '编号决定或唯一性不合法')
    expected = ('conflict' if y is None else 'few_mentioned' if len(codes) < 2
                else 'not_visible' if code not in codes else 'eligible')
    require(status == expected, '私图状态与段内编号不一致')
    if index is not None:
        rows, gold = index
        r = rows[tuple(item['cell'][:2])]
        require((r['h'], r['tid'], r['cell'], r['hcell'], gold.get(code)) ==
                (code, item['tid'], item['decision'], item['idcol'], y), '表格地址或符号不一致')


def subsets(items, codes):
    """只切片，不对同一 H 的多个项做择优或合并。"""
    linked = [x for x in items if x.get('y') in (-1, 1)]
    visible = [x for x in linked if x['status'] == 'eligible']
    hidden = [x for x in linked if not x['visible']]
    hs = Counter(x['h'] for x in visible)
    primary = len(hs) >= 2
    mixed = len({x['y'] for x in visible}) >= 2
    take = {'eligible': visible, 'all_linkable': linked, 'missing_id': hidden,
            'no_codes': linked if not codes else []}
    for status in ('not_visible', 'few_mentioned'):
        take[status] = [x for x in linked if x['status'] == status]
    for location in ('other_paragraph', 'absent_window'):
        take[location] = [x for x in hidden if x['location'] == location]
    if primary:
        take['primary'] = take['mixed' if mixed else 'same'] = visible
        take['primary_all'] = linked
        if hidden:
            take['primary_with_hidden'] = linked
        one = max(hs.values()) == 1
        once = all(codes[h] == 1 for h in hs)
        take['single_value' if one else 'reuse'] = visible
        take['single_mention' if once else 'repeat_mention'] = visible
        if one and once and not hidden and set(codes) == set(hs):
            take['regular'] = visible
    else:
        take['eligible_nonprimary'] = visible
    return primary, mixed, {k: v for k, v in take.items() if v}


def document(key, doc, text, predicted, groups, counts):
    alignment = doc['alignment']
    index = table_index(doc)
    counts['blind_rows'] += len(predicted)
    doi = doc['doi'].strip().casefold()
    require(doi, '文章缺 DOI')
    window_codes = {m[1] for m in H.finditer(text) if not SUB.match(text[m.end():])}
    original = {r['p'] for r in doc['uses']} if 'uses' in doc else None
    used = set()
    seen_paragraphs = set()
    tally = Counter()
    evidence = []
    for g in alignment['paragraphs']:
        p = g['p']
        require(p not in seen_paragraphs, '重复的段号')
        seen_paragraphs.add(p)
        uid = f'{key}:{p}'
        codes, values = check_paragraph(g, text)
        counts['paragraphs'] += 1
        if not codes:
            counts['paragraphs_no_codes'] += 1
        rows = []
        for src in g['items']:
            check_reference(src, codes, values, index)
            a, b = pos = span(src['pos'], text)
            require(pos not in used, '一个数字不能属于多个段')
            used.add(pos)
            status = src['status']
            tally[status] += 1
            counts['items'] += 1
            counts[status] += 1
            ordinal, picks = predicted.get(pos, (None, {m: [None, None] for m in METHODS}))
            if ordinal is None:
                counts['missing_row'] += 1
                counts['missing_row_'+status] += 1
            code = src.get('h')
            visible = code in codes
            location = ('no_reference' if code is None else 'here' if visible else
                        'other_paragraph' if code in window_codes else 'absent_window')
            outside = [m for m, (h, _) in picks.items() if h is not None and h not in codes]
            item = dict(src, key=f'{uid}@{a}', row=ordinal, picks=picks, visible=visible,
                        location=location, outside=outside)
            if src.get('y') in (-1, 1):
                counts['linkable'] += 1
                if not visible:
                    counts['missing_id'] += 1
                    counts[location] += 1
                if not codes:
                    counts['no_codes_linkable'] += 1
                item['correct'] = {m: [f['id'], f['sign'], f['triple']] for m in METHODS
                                   for f in (result_flags(item, m),)}
            if not codes:
                counts['items_no_codes'] += 1
            if outside:
                counts['items_with_outside_id'] += 1
            rows.append(item)
        primary, mixed, parts = subsets(rows, codes)
        require(g['primary'] is primary and g['mixed'] is mixed, '主组或混合组与图不一致')
        listed = p in original if original is not None else None
        if listed is False:
            counts['unlisted_groups'] += 1
            counts['unlisted_items'] += len(rows)
            if 'all_linkable' in parts:
                parts['unlisted_linkable'] = parts['all_linkable']
        if primary and listed is not None:
            parts['original_primary' if listed else 'unlisted_primary'] = parts['primary']
        if primary:
            counts['primary_groups'] += 1
            counts['primary_items'] += len(parts['primary'])
            counts['primary_missing_row'] += sum(x['row'] is None for x in parts['primary'])
        else:
            counts['eligible_nonprimary'] += len(parts.get('eligible', []))
        for name, subset in parts.items():
            groups[name].append((doi, uid, subset))
        # 多个标签引用同一子集，整段证据只保存一次。
        membership = defaultdict(list)
        for tag, subset in parts.items():
            membership[tuple(x['key'] for x in subset)].append(tag)
        by_key = {x['key']: x for x in rows}
        units = []
        for keys, tags in membership.items():
            correct = {m: [all(by_key[k]['correct'][m][i] for k in keys) for i in range(3)]
                       for m in METHODS}
            units.append(dict(tags=tags, keys=list(keys), correct=correct))
        evidence.append(dict(key=uid, p=p, span=g['span'], codes=g['codes'], original=listed, primary=primary,
                             mixed=mixed, items=rows, units=units))
    require(dict(tally) == alignment['counts'], '私图分项计数与实际地址不一致')
    extra = [dict(span=list(pos), row=i, picks=picks) for pos, (i, picks) in predicted.items()
             if pos not in used]
    counts['extra_rows'] += len(extra)
    return dict(doi=doc['doi'], hash=doc['hash'], paragraphs=evidence, extra=extra)


def interval(rates):
    """每次使用相同的篇抽样，五个文字对照在这次样本内取最大。"""
    n = len(rates[MAIN])
    if not n:
        return None
    rng = np.random.default_rng(SEED)
    delta = [np.asarray(rates[MAIN])-np.asarray(rates[m]) for m in TEXT]
    gaps = np.empty(DRAWS)
    for start in range(0, DRAWS, 512):
        stop = min(start+512, DRAWS)
        pick = rng.integers(n, size=(stop-start, n))
        gaps[start:stop] = np.minimum.reduce([d[pick].mean(1) for d in delta])
    return np.quantile(gaps, [.025, .975]).tolist()


def compare(a, b):
    return dict(plus=sorted(a-b), minus=sorted(b-a))


def summarize(groups, primary=False):
    paper_groups, paper_items = Counter(), Counter()
    addresses = {}
    items = {}
    for doi, key, subset in groups:
        require(key not in addresses and subset, '重复组或空组')
        addresses[key] = doi
        paper_groups[doi] += 1
        paper_items[doi] += len(subset)
        for x in subset:
            require(x['key'] not in items, '相同项重复进入同一统计')
            items[x['key']] = doi
    papers = sorted(paper_groups)
    out = dict(articles=len(papers), groups=len(groups), items=len(items))
    full, per_item, rates = {}, {}, {}
    projections = {key: dict(hits={}, full={}, individual={}, macro={})
                   for key in ('id', 'sign', 'triple')}
    details = {}
    for method in METHODS:
        d = Counter({key: 0 for key in DETAILS})
        hit, whole = defaultdict(set), defaultdict(set)
        for _, key, subset in groups:
            for x in subset:
                flags = result_flags(x, method)
                d.update({k: int(v) for k, v in flags.items()})
                for kind in projections:
                    if flags[kind]:
                        hit[kind].add(x['key'])
            for kind in projections:
                if all(x['key'] in hit[kind] for x in subset):
                    whole[kind].add(key)
        require(d['sign'] == d['triple']+d['sign_wrong_id']+d['sign_no_id']
                and d['id'] == d['triple']+d['id_wrong_sign']+d['id_no_sign'],
                '编号和决定的交叉分解不一致')
        details[method] = dict(d)
        for kind, v in projections.items():
            gi = Counter(addresses[key] for key in whole[kind])
            it = Counter(items[key] for key in hit[kind])
            g = [gi[doi]/paper_groups[doi] for doi in papers]
            i = [it[doi]/paper_items[doi] for doi in papers]
            v['full'][method], v['hits'][method] = len(whole[kind]), len(hit[kind])
            v['macro'][method] = mean(g) if papers else None
            v['individual'][method] = mean(i) if papers else None
            if kind == 'triple':
                rates[method] = g
        full[method], per_item[method] = whole['triple'], hit['triple']
    out.update(projections.pop('triple'))
    out.update(projections=projections, details=details)
    best = max(TEXT, key=out['macro'].get) if papers else None
    out['best'] = best
    # 每一法相对点估计最强文字法，另存主法相对每个固定对手。
    if papers:
        out['versus_best'] = {
            m: dict(item=compare(per_item[m], per_item[best]), group=compare(full[m], full[best]))
            for m in METHODS}
        out['main_versus'] = {
            m: dict(item=compare(per_item[MAIN], per_item[m]), group=compare(full[MAIN], full[m]))
            for m in METHODS if m != MAIN}
    else:
        out['versus_best'] = out['main_versus'] = {}
    out[MAIN] = dict(gap=out['macro'][MAIN]-out['macro'][best] if papers else None,
                     plus=len(full[MAIN]-full[best]) if papers else 0,
                     minus=len(full[best]-full[MAIN]) if papers else 0,
                     ci=interval(rates) if primary else None)
    if primary:
        out['by_doi'] = {doi: dict(groups=paper_groups[doi], items=paper_items[doi],
                                    macro={m: rates[m][j] for m in METHODS})
                         for j, doi in enumerate(papers)}
    return out


NOTES = {
    'addresses': '原文窗口按 Unicode 字符从零开始，区间左闭右开。段键为文档键加段号，项键再加数字起点。例如 d:4@20 指文档 d 第 4 段的字符 20。row 是原盲提议文件内的行序号，可回查词片等证据。extra 保留未落在建图段数字上的提议。',
    'status': '按图中首次未通过条件分列无表值、跨格重复、段内重复、表行无单一判断、同号决定冲突、段内不同号不足二、目标号不可见、合格。缺提议仍计原分母。无可见编号、缺提议和给出空首选分别记录，未出现的编号不计正确。',
    'correct': '每方法依次为可见编号对、决定符号对和两者都对。三元还要求数值位置对齐。整组同列要求所有项均对。符号单独评分，不以编号答对为前提。sign_wrong_id 和 sign_no_id 分别为符号对但编号给错或缺失，另列编号对但符号错或缺失。无可核决定的项仅列原始提议和失败原因。',
    'primary': '主组只含同段对齐到至少两个不同可见编号的全部 eligible 数。mixed 与 same 按主组的表决定分。single_value 与 reuse 按每个目标号仅一数或任一目标号多数分，single_mention 与 repeat_mention 按目标号出现次数分。regular 还要求所有段内编号恰好是目标号，无额外不可见匹配。',
    'diagnostics': 'primary_all 纳入主段另有决定但号不可见的项，primary_with_hidden 只保留有此问题的主段。eligible_nonprimary 是可见但不足两种匹配号的 eligible 项。all_linkable 保留所有单值且有统一决定的项，包括 few_mentioned 与 not_visible。missing_id 为目标号在该段不可见，no_codes 为整段无号，other_paragraph 与 absent_window 分指仅在窗口其他位置或窗口内未见。各诊断重叠，禁止加总。',
    'metrics': '默认计完整三元。hits 和 full 是逐项与整组原始命中数，individual 与 macro 分别为先算篇内逐项率、篇内整组率再按 DOI 等权。projections 另计编号和符号。所有增损列表只算三元，plus 为前者独对，minus 为后者独对。versus_best 是各法相对本组整组率最高的固定文字法，main_versus 是主法相对各固定方法。平手按方法次序。',
    'original': 'skipped 是未取窗的文献。original_primary 与 unlisted_primary 按原取窗 uses 是否列出该段拆开主组，unlisted_linkable 包含未列段里所有有一致决定的数。图中无 uses 时此维度记未知。',
    'test': '仅主组整组率按篇配对有放回抽两万次，每次以该次五种文字法的最高值为对手。区间为分差的 2.5% 和 97.5% 分位。meets 仅判断本模型是否满 15 篇且下界严格为正，整体主张还要求 qwen 和 dec 同时满足。少于 15 篇仅描述，无主组时比例、区间为空。',
    'limits': '仅核查与同文表行报告一致性。数字相同不证明量的角色相同，决定不能代表真实机制。只有首选符号而无并列明细时，不能由弃权推断同号并列或确定具体判断来源。',
}


def score(p, blind, m, write):
    """p 为实验根，blind 为上游已验证的提议目录。write=True 独占创建，否则逐字节复核。"""
    p, blind = Path(p), Path(blind)
    require(isinstance(m, str) and re.fullmatch(r'[A-Za-z0-9_-]+', m), '模型名不合法')
    require(type(write) is bool, 'write 必须是布尔值')
    target = p/(m+'_b.json')
    if write and target.exists():
        raise FileExistsError(target)
    plan_pin, graph_pin = sha(p/'plan.json'), sha(p/'private.json')
    plan = read(p/'plan.json')
    require(plan['graph'] == graph_pin, '私图封印不一致')
    graph = read(p/'private.json')
    selected = {k: d for k, d in graph.items() if 'hash' in d}
    order = [d['hash'] for d in selected.values()]
    require(len(set(order)) == len(order) and sorted(order) == plan['order'], '正文清单不一致')
    skipped = {k: dict(doi=q['doi'], reason=q.get('reason')) for k, q in graph.items()
               if 'hash' not in q}
    skip_counts = Counter((x['reason'] or 'unknown') for x in skipped.values())
    counts = Counter({key: 0 for key in STATUS + (
        'blind_rows', 'items', 'paragraphs', 'paragraphs_no_codes', 'items_no_codes',
        'extra_rows', 'missing_row', 'primary_missing_row', 'eligible_nonprimary',
        'primary_items', 'primary_groups', 'linkable', 'missing_id', 'other_paragraph',
        'absent_window', 'no_codes_linkable', 'items_with_outside_id', 'unlisted_items',
        'unlisted_groups')})
    counts.update(selected=len(selected), skipped=len(skipped))
    docs, files, groups = {}, {}, defaultdict(list)
    for key, doc in selected.items():
        h = doc['hash']
        require(re.fullmatch(r'[a-f0-9]{64}', h), '正文哈希格式不合法')
        raw = (p/'text'/(h+'.txt')).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == h, '正文封印不一致')
        text = raw.decode('utf8')
        raw = (blind/(h+'.json')).read_bytes()
        files[h] = hashlib.sha256(raw).hexdigest()
        table = proposals(json.loads(raw), text, h)
        docs[key] = document(key, doc, text, table, groups, counts)
    require(counts['items'] == sum(counts[t] for t in STATUS)
            and counts['items']+counts['extra_rows'] == counts['blind_rows']+counts['missing_row']
            and counts['eligible'] == counts['primary_items']+counts['eligible_nonprimary'],
            '提议或评测项未全部入账')
    reports = {tag: summarize(groups[tag], tag == 'primary') for tag in TAGS}
    a = reports['primary']
    for key in ('groups', 'items'):
        require(counts['primary_'+key] == a[key], '主组分母不一致')
        for left, right in (('mixed', 'same'), ('single_value', 'reuse'),
                            ('single_mention', 'repeat_mention')):
            require(a[key] == reports[left][key]+reports[right][key], '分组遗漏或重复')
    meets = bool(a['articles'] >= MIN_PAPERS and a[MAIN]['ci'][0] > 0)
    require(plan_pin == sha(p/'plan.json') and graph_pin == sha(p/'private.json'), '评分中输入变动')
    record = dict(model=m, scorer=sha(Path(__file__)), plan=plan_pin, graph=graph_pin,
                  proposals=files, methods=list(METHODS), text=list(TEXT), main=MAIN, seed=SEED,
                  draws=DRAWS, min_papers=MIN_PAPERS, notes=NOTES, counts=dict(counts),
                  skip_counts=dict(skip_counts), skipped=skipped, docs=docs,
                  reports=reports, meets=meets)
    raw = (json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'))+'\n').encode('utf8')
    if write:
        with target.open('xb') as stream:
            stream.write(raw)
    require(target.read_bytes() == raw, '重算与原分数不一致')
    fields = ('articles', 'groups', 'items', 'macro', 'individual', 'full', 'hits', 'best', MAIN)
    return dict(score=hashlib.sha256(raw).hexdigest(), meets=meets,
                primary={k: a[k] for k in fields}, counts=dict(counts))
